/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! What a host tier is asked to do and what it reports back.

use crate::shared::Tier;

use crate::{
    CheckpointId, History, PageId, PrefixKey, Result, StateSlotId, index,
    pool::{Announcer, HostPin, LookupTicket, Tier as PoolTier},
};

/// Identifies one transfer or disk job issued by a store. Memory and disk
/// stores own separate transfer queues, so their counters do not intersect.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct JobId(pub u64);

/// Upper bounds in milliseconds for completed DRAM retirement paths.
pub const RETIREMENT_LATENCY_MS: [u64; 8] = [10, 50, 100, 500, 1000, 5000, 15000, 30000];

/// Upper bound per blocking wait inside shutdown drain and close loops so
/// `Duration::MAX` timeouts never overflow platform timers and periodic
/// progress updates stay timely.
pub(crate) const DRAIN_WAIT_CAP: std::time::Duration = std::time::Duration::from_millis(250);

/// Interval between periodic progress lines during multi-second shutdown drains.
pub(crate) const DRAIN_PROGRESS_INTERVAL: std::time::Duration = std::time::Duration::from_secs(2);

/// A GPU checkpoint the scheduler published, as the worker reports it to the store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PublishedCheckpoint {
    pub capture_role: crate::CaptureRole,
    pub id: CheckpointId,
    pub key: PrefixKey,
    /// Every offered GPU ancestor on the checkpoint's parent chain, nearest first
    /// with strictly decreasing consumed tokens, at most [`MAX_PUBLISHED_ANCESTORS`].
    /// A tier links the record under the first ancestor it holds, so a skipped
    /// same-page Endpoint does not force a copy of the whole chain.
    pub ancestors: Vec<PrefixKey>,
    /// Digest of the aligned hash-block boundary at or below the endpoint.
    pub bucket: [u8; 16],
    /// Every page of the checkpoint's chain from the root in ascending order.
    /// The last `tail_pages` entries belong to the checkpoint itself.
    pub chain_pages: Vec<PageId>,
    pub tail_pages: usize,
    /// State slot holding the checkpoint's row.
    pub slot: StateSlotId,
    /// Estimated GPU prefill time saved by restoring this checkpoint from zero
    /// resident tokens, in nanoseconds. `0` disables the write-side spill
    /// profitability gate (unpriced).
    pub prefill_saved_ns: u64,
}

/// Limits the length and memory of each publication's ancestor list.
/// 256 leaves ample room for offered conversation boundaries and is well
/// below the manager's limit of 4096 candidates per put.
pub const MAX_PUBLISHED_ANCESTORS: usize = 256;

/// Why a tier stored a root record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RootReason {
    /// The checkpoint offered no ancestor.
    First = 0,
    /// The tier stored a root despite receiving candidate ancestors.
    NoHeldAncestor = 1,
}

impl RootReason {
    pub const COUNT: usize = 2;

    pub(crate) fn from_nearest(nearest: Option<PrefixKey>) -> Self {
        if nearest.is_some() {
            Self::NoHeldAncestor
        } else {
            Self::First
        }
    }
}

impl PublishedCheckpoint {
    /// Key of the nearest offered GPU ancestor, if any.
    pub fn parent(&self) -> Option<PrefixKey> {
        self.ancestors.first().copied()
    }

    /// Offered GPU ancestors, nearest first.
    pub fn offered(&self) -> impl Iterator<Item = PrefixKey> + '_ {
        self.ancestors.iter().copied()
    }

    /// The pages after `ancestor`'s own: what a record linked under it copies.
    /// `None` when `ancestor` is not below the checkpoint's chain.
    pub fn tail_below(&self, ancestor: &PrefixKey, page_tokens: u64) -> Option<&[PageId]> {
        let first = usize::try_from(ancestor.consumed_tokens / page_tokens).ok()?;
        self.chain_pages.get(first..)
    }
}

/// A host record chain that extends a GPU checkpoint.
#[derive(Clone, Debug, PartialEq)]
pub struct HostHit {
    pub key: PrefixKey,
    pub consumed_tokens: u64,
    /// Consumed count of the GPU checkpoint the chain extends.
    pub resident_tokens: u64,
    /// Pages the restore writes: complete pages at the endpoint minus complete
    /// pages at the resident checkpoint.
    pub pages: usize,
    pub bytes: u64,
    pub tier: Tier,
    /// True when the restore will be served from a remote/shared pool candidate
    /// rather than this instance's local host store.
    pub pooled: bool,
    pub estimated_seconds: f64,
    pub chain: index::Match,
}

/// Destination ids the scheduler reserved for one inbound transfer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InboundTicket {
    pub key: PrefixKey,
    pub pages: Vec<PageId>,
    pub slot: StateSlotId,
}

/// Names one export a manager asked this instance to serve. Assigned by the
/// manager; unique within one manager incarnation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ExportId(pub u64);

/// Why the worker did not pin a GPU checkpoint for an export. Nothing is
/// pinned after any of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExportRefusal {
    /// The checkpoint is gone or was never ready.
    NotFound,
    /// The chain is not contiguous from the physical start, or lacks the wanted row.
    ChainGap,
    /// Pinning would leave too little room for running or queued requests.
    NoHeadroom,
    /// The chain is larger than the staging the manager reserved for it.
    NoWindows,
    /// This instance already serves as many exports as it may.
    Busy,
}

/// One record of an exported chain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExportNode {
    pub key: PrefixKey,
    /// The record's own pages in ascending order.
    pub pages: Vec<PageId>,
}

/// The pinned GPU chain an export reads, root first and trimmed to the
/// physical start: the first record carries all its pages and `skip_pages`
/// of them precede what the export takes. The last node is the endpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExportChain {
    pub nodes: Vec<ExportNode>,
    /// Pages of the first node the requester already holds.
    pub skip_pages: u32,
    /// The endpoint's state slot when the export carries its row.
    pub row: Option<StateSlotId>,
}

/// Completion of work a store accepted earlier.
#[derive(Debug)]
pub enum StoreEvent {
    /// The copy-out of a published checkpoint finished; the worker may unpin it.
    Stored {
        checkpoint: CheckpointId,
        key: PrefixKey,
        result: Result<u64>,
    },
    /// No copy still reads the GPU checkpoint; retry its publication after progress.
    Deferred {
        checkpoint: CheckpointId,
        reason: StoreReason,
    },
    /// The copy-in for an inbound ticket finished; the worker reports it to the scheduler.
    Fetched { key: PrefixKey, result: Result<u64> },
    /// A manager asked this instance to export a GPU checkpoint. The worker
    /// answers with `export_pinned` or `export_refused` in the same iteration.
    ExportRequested {
        export: ExportId,
        key: PrefixKey,
        begin_tokens: u64,
        want_row: bool,
        /// Bytes of staging the manager reserved for the whole export.
        reserved_bytes: u64,
    },
    /// The export finished or was cancelled and no copy still reads its pages:
    /// release its pin, once.
    ExportEnded { export: ExportId },
}

/// Counters every store maintains; rates are bytes per second of completed transfers.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StoreStats {
    pub decode: crate::codec_copy::DecodeStats,
    pub retirement_paths: u64,
    pub retirement_max_depth: u64,
    pub retirement_ns: u64,
    pub retirement_max_ns: u64,
    pub retirement_latency_buckets: [u64; 8],
    pub retirement_pinned_bytes: u64,
    /// Completed restores by GPU, DRAM and NVMe source tier.
    pub restores_by_tier: [u64; 3],
    pub lookups: u64,
    pub hits: u64,
    pub reused_tokens: u64,
    pub stored: u64,
    pub row_refills: u64,
    /// Completion and capacity-release events, including host pins and shared disk budget.
    pub progress: u64,
    pub store_skipped: u64,
    pub store_failed: u64,
    /// DRAM, NVMe holding events.
    pub held: [u64; 2],
    /// Each tier's end_of_chain/oversize/io_error, then DRAM/NVMe pool_refused.
    pub dropped: [u64; 8],
    /// Discarded leaves and exhausted ancestor retries, by refusal reason:
    /// invalid, unlinked, oversize, budget, inflight.
    pub refusal_drops: [u64; 5],
    pub expired: [u64; 2],
    /// Rows eagerly dropped in DRAM and NVMe, excluding pressure compaction.
    pub rows_thinned: [u64; 2],
    /// Successfully stored records using at least one packed share, by DRAM/NVMe tier.
    pub packed_records: [u64; 2],
    pub per_rank_records: [u64; 2],
    /// Disk-only stores abandoned when later pages disagree with the initial packed decision.
    pub abandoned_stores: u64,
    /// Root records by tier (GPU-to-DRAM copy or stored pool put) and [`RootReason`].
    pub root_records: [[u64; RootReason::COUNT]; 2],
    /// Pages those copies carried, by the same indexes.
    pub root_pages: [[u64; RootReason::COUNT]; 2],
    /// Records linked under a later offered ancestor and their tail pages, by tier.
    pub deeper_link_records: [u64; 2],
    pub deeper_link_pages: [u64; 2],
    pub fetched: u64,
    pub fetch_failed: u64,
    pub bytes_out: u64,
    pub bytes_in: u64,
    pub outbound_in_flight: usize,
    /// Records held in memory for a later write to disk: complete, no copy running.
    pub parked_records: usize,
    pub inbound_in_flight: usize,
    pub memory_records: usize,
    pub slots_used: usize,
    pub slots_total: usize,
    pub intake_slots: usize,
    pub memory_bytes: u64,
    /// Ready indexed checkpoint records on disk.
    pub disk_records: usize,
    /// Logical length in bytes of ready indexed checkpoint records on disk.
    pub disk_bytes: u64,
    /// Uncommitted checkpoint records reserved against the disk cache budget.
    pub disk_reserved_records: usize,
    /// Disk cache budget bytes reserved for uncommitted checkpoint records.
    pub disk_reserved_bytes: u64,
    pub outbound_rate: f64,
    pub inbound_rate: f64,
    /// Pool restore rate estimates used for source ranking by source level:
    /// `[NeighbourGpu, HostDram, HostNvme, RemoteNvme]`. `None` for non-pooled stores.
    pub pool_inbound_rates: Option<[f64; 4]>,
    /// Spill writes skipped because standalone restore latency exceeds the profitability
    /// threshold, by destination tier `[local_nvme, pool]`.
    pub spill_skipped_unprofitable: [u64; 2],
    /// Bytes of skipped unprofitable spills, by destination tier `[local_nvme, pool]`.
    pub spill_skipped_unprofitable_bytes: [u64; 2],
}

impl StoreStats {
    /// Accumulate `other` into `self` across every field using exhaustive destructuring so
    /// every `StoreStats` and `DecodeStats` field is accounted for at compile time.
    pub fn merge(&mut self, other: &StoreStats) {
        let Self {
            decode:
                crate::codec_copy::DecodeStats {
                    original_bytes,
                    stored_bytes,
                    transform_ns,
                    failed_windows,
                    stored_failures,
                    original_failures,
                },
            retirement_paths,
            retirement_max_depth,
            retirement_ns,
            retirement_max_ns,
            retirement_latency_buckets,
            retirement_pinned_bytes,
            restores_by_tier,
            lookups,
            hits,
            reused_tokens,
            stored,
            row_refills,
            progress,
            store_skipped,
            store_failed,
            held,
            dropped,
            refusal_drops,
            expired,
            rows_thinned,
            packed_records,
            per_rank_records,
            abandoned_stores,
            root_records,
            root_pages,
            deeper_link_records,
            deeper_link_pages,
            fetched,
            fetch_failed,
            bytes_out,
            bytes_in,
            outbound_in_flight,
            parked_records,
            inbound_in_flight,
            memory_records,
            slots_used,
            slots_total,
            intake_slots,
            memory_bytes,
            disk_records,
            disk_bytes,
            disk_reserved_records,
            disk_reserved_bytes,
            outbound_rate,
            inbound_rate,
            pool_inbound_rates,
            spill_skipped_unprofitable,
            spill_skipped_unprofitable_bytes,
        } = self;
        let Self {
            decode:
                crate::codec_copy::DecodeStats {
                    original_bytes: o_original_bytes,
                    stored_bytes: o_stored_bytes,
                    transform_ns: o_transform_ns,
                    failed_windows: o_failed_windows,
                    stored_failures: o_stored_failures,
                    original_failures: o_original_failures,
                },
            retirement_paths: o_retirement_paths,
            retirement_max_depth: o_retirement_max_depth,
            retirement_ns: o_retirement_ns,
            retirement_max_ns: o_retirement_max_ns,
            retirement_latency_buckets: o_retirement_latency_buckets,
            retirement_pinned_bytes: o_retirement_pinned_bytes,
            restores_by_tier: o_restores_by_tier,
            lookups: o_lookups,
            hits: o_hits,
            reused_tokens: o_reused_tokens,
            stored: o_stored,
            row_refills: o_row_refills,
            progress: o_progress,
            store_skipped: o_store_skipped,
            store_failed: o_store_failed,
            held: o_held,
            dropped: o_dropped,
            refusal_drops: o_refusal_drops,
            expired: o_expired,
            rows_thinned: o_rows_thinned,
            packed_records: o_packed_records,
            per_rank_records: o_per_rank_records,
            abandoned_stores: o_abandoned_stores,
            root_records: o_root_records,
            root_pages: o_root_pages,
            deeper_link_records: o_deeper_link_records,
            deeper_link_pages: o_deeper_link_pages,
            fetched: o_fetched,
            fetch_failed: o_fetch_failed,
            bytes_out: o_bytes_out,
            bytes_in: o_bytes_in,
            outbound_in_flight: o_outbound_in_flight,
            parked_records: o_parked_records,
            inbound_in_flight: o_inbound_in_flight,
            memory_records: o_memory_records,
            slots_used: o_slots_used,
            slots_total: o_slots_total,
            intake_slots: o_intake_slots,
            memory_bytes: o_memory_bytes,
            disk_records: o_disk_records,
            disk_bytes: o_disk_bytes,
            disk_reserved_records: o_disk_reserved_records,
            disk_reserved_bytes: o_disk_reserved_bytes,
            outbound_rate: o_outbound_rate,
            inbound_rate: o_inbound_rate,
            pool_inbound_rates: o_pool_inbound_rates,
            spill_skipped_unprofitable: o_spill_skipped_unprofitable,
            spill_skipped_unprofitable_bytes: o_spill_skipped_unprofitable_bytes,
        } = *other;

        *original_bytes = original_bytes.saturating_add(o_original_bytes);
        *stored_bytes = stored_bytes.saturating_add(o_stored_bytes);
        *transform_ns = transform_ns.saturating_add(o_transform_ns);
        *failed_windows = failed_windows.saturating_add(o_failed_windows);
        *stored_failures = stored_failures.saturating_add(o_stored_failures);
        *original_failures = original_failures.saturating_add(o_original_failures);
        *retirement_paths = retirement_paths.saturating_add(o_retirement_paths);
        *retirement_max_depth = (*retirement_max_depth).max(o_retirement_max_depth);
        *retirement_ns = retirement_ns.saturating_add(o_retirement_ns);
        *retirement_max_ns = (*retirement_max_ns).max(o_retirement_max_ns);
        for (dst, src) in retirement_latency_buckets
            .iter_mut()
            .zip(o_retirement_latency_buckets)
        {
            *dst = dst.saturating_add(src);
        }
        *retirement_pinned_bytes = retirement_pinned_bytes.saturating_add(o_retirement_pinned_bytes);
        for (dst, src) in restores_by_tier.iter_mut().zip(o_restores_by_tier) {
            *dst = dst.saturating_add(src);
        }
        *lookups = lookups.saturating_add(o_lookups);
        *hits = hits.saturating_add(o_hits);
        *reused_tokens = reused_tokens.saturating_add(o_reused_tokens);
        *stored = stored.saturating_add(o_stored);
        *row_refills = row_refills.saturating_add(o_row_refills);
        *progress = progress.saturating_add(o_progress);
        *store_skipped = store_skipped.saturating_add(o_store_skipped);
        *store_failed = store_failed.saturating_add(o_store_failed);
        for (dst, src) in held.iter_mut().zip(o_held) {
            *dst = dst.saturating_add(src);
        }
        for (dst, src) in dropped.iter_mut().zip(o_dropped) {
            *dst = dst.saturating_add(src);
        }
        for (dst, src) in refusal_drops.iter_mut().zip(o_refusal_drops) {
            *dst = dst.saturating_add(src);
        }
        for (dst, src) in expired.iter_mut().zip(o_expired) {
            *dst = dst.saturating_add(src);
        }
        for (dst, src) in rows_thinned.iter_mut().zip(o_rows_thinned) {
            *dst = dst.saturating_add(src);
        }
        for (dst, src) in packed_records.iter_mut().zip(o_packed_records) {
            *dst = dst.saturating_add(src);
        }
        for (dst, src) in per_rank_records.iter_mut().zip(o_per_rank_records) {
            *dst = dst.saturating_add(src);
        }
        *abandoned_stores = abandoned_stores.saturating_add(o_abandoned_stores);
        for (dst_tier, src_tier) in root_records.iter_mut().zip(&o_root_records) {
            for (dst, &src) in dst_tier.iter_mut().zip(src_tier) {
                *dst = dst.saturating_add(src);
            }
        }
        for (dst_tier, src_tier) in root_pages.iter_mut().zip(&o_root_pages) {
            for (dst, &src) in dst_tier.iter_mut().zip(src_tier) {
                *dst = dst.saturating_add(src);
            }
        }
        for (dst, src) in deeper_link_records.iter_mut().zip(o_deeper_link_records) {
            *dst = dst.saturating_add(src);
        }
        for (dst, src) in deeper_link_pages.iter_mut().zip(o_deeper_link_pages) {
            *dst = dst.saturating_add(src);
        }
        *fetched = fetched.saturating_add(o_fetched);
        *fetch_failed = fetch_failed.saturating_add(o_fetch_failed);
        *bytes_out = bytes_out.saturating_add(o_bytes_out);
        *bytes_in = bytes_in.saturating_add(o_bytes_in);
        *outbound_in_flight = outbound_in_flight.saturating_add(o_outbound_in_flight);
        *parked_records = parked_records.saturating_add(o_parked_records);
        *inbound_in_flight = inbound_in_flight.saturating_add(o_inbound_in_flight);
        *memory_records = memory_records.saturating_add(o_memory_records);
        *slots_used = slots_used.saturating_add(o_slots_used);
        *slots_total = slots_total.saturating_add(o_slots_total);
        *intake_slots = intake_slots.saturating_add(o_intake_slots);
        *memory_bytes = memory_bytes.saturating_add(o_memory_bytes);
        *disk_records = disk_records.saturating_add(o_disk_records);
        *disk_bytes = disk_bytes.saturating_add(o_disk_bytes);
        *disk_reserved_records = disk_reserved_records.saturating_add(o_disk_reserved_records);
        *disk_reserved_bytes = disk_reserved_bytes.saturating_add(o_disk_reserved_bytes);
        if o_outbound_rate.is_finite() && o_outbound_rate > 0.0 {
            *outbound_rate += o_outbound_rate;
        }
        if o_inbound_rate.is_finite() && o_inbound_rate > 0.0 {
            *inbound_rate += o_inbound_rate;
        }
        if let Some(rates) = o_pool_inbound_rates {
            let acc = pool_inbound_rates.get_or_insert([0.0; 4]);
            for (dst, src) in acc.iter_mut().zip(rates) {
                if src.is_finite() && src > 0.0 {
                    *dst += src;
                }
            }
        }
        for (dst, src) in spill_skipped_unprofitable
            .iter_mut()
            .zip(o_spill_skipped_unprofitable)
        {
            *dst = dst.saturating_add(src);
        }
        for (dst, src) in spill_skipped_unprofitable_bytes
            .iter_mut()
            .zip(o_spill_skipped_unprofitable_bytes)
        {
            *dst = dst.saturating_add(src);
        }
    }
}

/// Immediate disposition of a publication; only Queued transfers keep a GPU pin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoreOutcome {
    Queued,
    Present,
    Retry(StoreReason),
    Oversize,
    Unprofitable,
}

/// Pool spill destination level and measured restore rate, supplied by [`crate::pool::PooledStore`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PoolSpillPolicy {
    pub level: crate::levels::Level,
    pub rate_bytes_per_sec: f64,
}

impl PoolSpillPolicy {
    /// Whether `self` differs meaningfully from `other` (level change or >= 5% rate change),
    /// avoiding clean-slot rescans on small floating-point rate-recovery ticks.
    pub(crate) fn materially_differs_from(&self, other: &Self) -> bool {
        self.level != other.level
            || (self.rate_bytes_per_sec - other.rate_bytes_per_sec).abs()
                >= 0.05 * other.rate_bytes_per_sec.max(1.0)
    }

    /// Whether a standalone restore of `bytes` from this pool tier beats half of
    /// `prefill_saved_ns` (failing open when `prefill_saved_ns == 0`).
    pub(crate) fn standalone_profitable(&self, bytes: u64, prefill_saved_ns: u64) -> bool {
        let transfer_seconds = bytes as f64 / self.rate_bytes_per_sec.max(1.0);
        standalone_spill_profitable(transfer_seconds, prefill_saved_ns)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoreReason {
    Inflight,
    Slabs,
    Queue,
    Budget,
}

/// A record a host tier would drop under pressure. The tier keeps it, and the
/// chain it needs, until [`TierStore::retired`] says what became of its move.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Retiring {
    pub descendant_row: bool,
    pub capture_role: crate::CaptureRole,
    pub child_paths: u32,
    pub tier: PoolTier,
    pub key: PrefixKey,
    pub parent: Option<PrefixKey>,
    pub ancestor_keys: Vec<PrefixKey>,
    pub bucket: [u8; 16],
    /// Pages the record owns, counted from its parent.
    pub tail_pages: usize,
    pub row: bool,
}

/// How the move of a retiring record ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Retirement {
    /// The next tier holds a committed copy. A pass-through tier drops its own
    /// copy immediately; warm L1 retains an acknowledged copy until local
    /// eviction or removal, so acknowledgment alone does not release its slots.
    Moved,
    /// The leaf moved after an ancestor was refused. Its ancestors stay local.
    MovedLeaf,
    /// The move cannot be completed; discard the source.
    Dropped,
    /// Keep the source and retry after progress.
    Failed,
}

pub(crate) fn headroom(capacity: u64, largest: u64) -> u64 {
    (capacity / 20)
        .max(largest.saturating_mul(2))
        .min(capacity.div_ceil(10))
}

pub(crate) fn retry_once(failures: &mut u8) -> Retirement {
    *failures += 1;
    if *failures == 1 {
        Retirement::Failed
    } else {
        Retirement::Dropped
    }
}

/// A host tier the model worker drives without waiting on it.
///
/// `store` and `fetch` enqueue work and return. `poll` reports completions.
/// The worker pins queued copy-outs until Stored or Deferred.
/// Ticket IDs belong to the scheduler until Fetched.
///
/// A store whose transfers can no longer be trusted reports the failure from
/// `poll` and stops producing events. The worker then stops, so ids and pins
/// held by transfers it cannot account for are never reused or released.
pub trait HostStore {
    /// Selects a single target rank for subsequent `store` / `fetch` transfer jobs on a
    /// shared data-parallel single-host store (`None` targets every local rank).
    fn set_target_rank(&mut self, _rank: Option<usize>) {}
    /// Deepest record chain extending `resident` and strictly below `before`.
    fn lookup(&mut self, history: &dyn History, resident: u64, before: u64) -> Option<HostHit>;
    /// Copy a published checkpoint. Only Queued promises an event and retains
    /// its GPU copy-out pin until Stored or Deferred.
    fn store(&mut self, checkpoint: &PublishedCheckpoint) -> Result<StoreOutcome>;
    /// Whether retrying a publication deferred for [`StoreReason::Slabs`] can
    /// make progress now. Returns `false` only when `store(checkpoint)` would
    /// return `Retry(StoreReason::Slabs)` again without starting new spill work.
    fn can_retry_slabs(&self, _checkpoint: &PublishedCheckpoint) -> bool {
        true
    }
    /// Whether the store currently has an in-flight restore slot available to
    /// accept `hit` without exceeding its inbound concurrency limit.
    fn can_fetch(&self, _hit: &HostHit) -> bool {
        true
    }
    /// Whether the store currently has enough in-flight restore headroom to
    /// accept `ranks` concurrent rank restores of `hit` (used by shared DP-EP
    /// Narrow lockstep fan-out).
    fn can_fetch_ranks(&self, hit: &HostHit, ranks: usize) -> bool {
        ranks > 0 && self.can_fetch(hit)
    }
    /// Number of inbound restore transfers currently in flight.
    ///
    /// Lock-free alternative to [`Self::stats`] for admission gating.
    fn inbound_in_flight(&self) -> usize {
        0
    }
    /// Whether the store currently holds at least one lookup-visible record.
    ///
    /// Defaults to `true` so custom or remote stores are always probed; local
    /// stores override this to let empty-store fast paths skip lookup overhead.
    fn has_records(&self) -> bool {
        true
    }
    /// Whether the store currently has asynchronous background work (pending transfers,
    /// spills, compression, thinning, unlinks, or active announcements) that requires
    /// immediate polling even when no rank-tracked transfers are in flight.
    ///
    /// Defaults to `true` so custom or test stores are always polled.
    fn has_background_work(&self) -> bool {
        true
    }
    /// Refresh the indexed host record for a GPU checkpoint used at admission
    /// or refreshed on request completion. An absent key needs no copy-out.
    fn reused(&mut self, _key: PrefixKey) {}
    /// Copy a looked-up chain into the ticket's ids. An error means no event follows.
    fn fetch(&mut self, hit: HostHit, ticket: InboundTicket) -> Result<()>;
    /// Report completed work. `Err` means the store can no longer report
    /// completions: transfers may still be running, and the worker must stop
    /// rather than free the ids and pins they hold.
    fn poll(&mut self, events: &mut Vec<StoreEvent>) -> Result<()>;
    /// Like [`Self::poll`], pairing each [`StoreEvent::Fetched`] with the
    /// optional DP-EP target rank that submitted the transfer so a shared
    /// single-host store can demux concurrent same-key multi-rank restores.
    fn poll_with_ranks(&mut self, events: &mut Vec<(Option<usize>, StoreEvent)>) -> Result<()> {
        let mut plain = Vec::new();
        self.poll(&mut plain)?;
        events.extend(plain.into_iter().map(|event| (None, event)));
        Ok(())
    }
    fn stats(&self) -> StoreStats;
    /// Drain transfers, join threads, and finish pending disk writes.
    /// On failure the caller must retain the store: transfer jobs may still
    /// reference its registered host buffers and GPU destinations.
    fn close(&mut self) -> Result<()>;

    /// Whether pool lookups start while queued and replace a ticket that will
    /// never be answered when the request is next selected for admission.
    fn pooled(&self) -> bool {
        false
    }
    /// The worker pinned the checkpoint for `export` and describes its chain.
    /// An error means the store cannot serve the export; the worker unpins.
    fn export_pinned(&mut self, _export: ExportId, _chain: ExportChain) -> Result<()> {
        Ok(())
    }
    /// The worker did not pin the checkpoint for `export`.
    fn export_refused(&mut self, _export: ExportId, _reason: ExportRefusal) {}
    /// A published GPU checkpoint left the cache, including when compaction
    /// removed it as an endpoint; `heir` is the single child that took over its
    /// pages, with its updated publication.
    fn evicted(&mut self, _key: PrefixKey, _heir: Option<&PublishedCheckpoint>) {}
    /// Records GPU compaction lineage when `evicted` was compacted into a
    /// surviving descendant `heir` that was not announced as a pool heir
    /// because it was unready or deferred.
    fn compacted(&mut self, _evicted: PrefixKey, _heir: PrefixKey) {}
    /// Some eviction notices were dropped because they queued faster than the
    /// worker delivered them, so the announced holdings may be stale and must be
    /// announced again in full.
    fn evictions_lost(&mut self) {}
    /// Start looking for pool candidates above `resident` when a request
    /// queues, or replace a ticket that will never be answered when the
    /// request is next selected for admission. `None` when no lookup is wanted
    /// or possible.
    fn begin_lookup(&mut self, _history: &dyn History, _resident: u64) -> Option<LookupTicket> {
        None
    }
    /// [`HostStore::lookup`] for a request that holds `ticket`. Without a ticket,
    /// or while its lookup has no answer, this is the local lookup.
    fn lookup_for(
        &mut self,
        _ticket: Option<&LookupTicket>,
        history: &dyn History,
        resident: u64,
        before: u64,
    ) -> Option<HostHit> {
        self.lookup(history, resident, before)
    }
}

/// Internal cooperation between local tiers and the pool.
pub trait TierStore: HostStore {
    /// Persist optional host records before pool teardown, retaining transfer owners.
    fn drain_on_shutdown(&mut self) {}
    /// Switch direct DRAM retention to drain mode and count unpersisted resident and deferred captures.
    fn begin_pool_drain(&mut self) -> Option<(usize, u64)> {
        None
    }
    /// Local DRAM records that still need pool handover before shutdown drain can finish.
    fn pending_pool_drain(&self) -> usize {
        self.stats().memory_records
    }
    /// Announce what this store's tiers hold, now and as they change, through
    /// `announcer`, and serve them as exports. Nothing is recorded before this.
    fn announce_to(&mut self, _announcer: Announcer) {}
    /// Pin the chain a manager asked for from the DRAM or NVMe tier. The pin
    /// holds the records in place until it is dropped; the store releases them
    /// on its own thread. Refused when this store does not hold the chain.
    fn pin_export(
        &mut self,
        _tier: PoolTier,
        _key: PrefixKey,
        _begin_tokens: u64,
        _want_row: bool,
    ) -> std::result::Result<Box<dyn HostPin>, ExportRefusal> {
        Err(ExportRefusal::NotFound)
    }
    /// Whether the last tier may hand its records on to the pool's manager
    /// instead of dropping them. Set whenever the manager's availability changes.
    fn set_spill(&mut self, _enabled: bool) {}
    /// Update the pool spill destination level and measured restore rate.
    fn set_pool_spill_policy(&mut self, _policy: Option<PoolSpillPolicy>) {}
    /// Whether a local record is eligible to spill to the pool under the active policy.
    fn spill_eligible_pool(&self, _key: PrefixKey) -> bool {
        true
    }
    /// Whether a local record is already acknowledged as persisted in the pool.
    fn persisted_in_pool(&self, _key: PrefixKey) -> bool {
        false
    }
    /// Whether a local record is stored in packed (compressed) representation.
    fn record_is_packed(&self, _key: PrefixKey) -> bool {
        false
    }
    /// Records the last local tier wants to move to the manager, coldest first.
    /// Each stays in place until [`TierStore::retired`] reports its move.
    fn take_retiring(&mut self) -> Vec<Retiring> {
        Vec::new()
    }
    /// Retained DRAM record on the selected path, with pool candidates when preparing its put.
    fn retirement_predecessor(&self, _key: PrefixKey, _candidates: bool) -> Option<Retiring> {
        None
    }
    /// The move of a retiring record ended after offering `offered` to the manager.
    fn retired(
        &mut self,
        _key: PrefixKey,
        _tier: PoolTier,
        _how: Retirement,
        _offered: &[Retiring],
    ) {
    }
}

/// Bytes per second assumed for a tier before its first transfers are measured.
pub const INITIAL_MEMORY_RATE: f64 = 20e9;
pub const INITIAL_STAGED_DISK_RATE: f64 = 3e9;
/// Prefill tokens per second assumed before the worker supplies a measurement.
pub const INITIAL_PREFILL_RATE: f64 = 8000.0;

/// A restore is worthwhile when its transfer (plus any accumulated wait)
/// takes less than half the GPU prefill time it replaces.
pub fn worth_restore(transfer_seconds: f64, prefill_saved_seconds: f64) -> bool {
    transfer_seconds.is_finite()
        && prefill_saved_seconds.is_finite()
        && transfer_seconds < 0.5 * prefill_saved_seconds
}

/// A fetch is worthwhile when the transfer takes less than half the prefill it replaces.
pub fn worth_fetching(hit: &HostHit, prefill_tokens_per_second: f64) -> bool {
    worth_transfer(
        hit.consumed_tokens - hit.resident_tokens,
        hit.estimated_seconds,
        prefill_tokens_per_second,
    )
}

/// The same rule for `gained_tokens` of prefill replaced by a transfer of `estimated_seconds`.
pub fn worth_transfer(
    gained_tokens: u64,
    estimated_seconds: f64,
    prefill_tokens_per_second: f64,
) -> bool {
    if !prefill_tokens_per_second.is_finite() {
        return false;
    }
    worth_restore(
        estimated_seconds,
        gained_tokens as f64 / prefill_tokens_per_second.max(1.0),
    )
}

/// Whether persisting a checkpoint whose standalone restore takes `transfer_seconds`
/// beats half of its saved GPU prefill time (`prefill_saved_ns`).
/// `prefill_saved_ns == 0` disables the gate (unpriced).
pub fn standalone_spill_profitable(transfer_seconds: f64, prefill_saved_ns: u64) -> bool {
    if prefill_saved_ns == 0 {
        return true;
    }
    worth_restore(transfer_seconds, prefill_saved_ns as f64 * 1e-9)
}

/// Whether persisting a shared fork prefix once as a parent saves net write bytes
/// compared with duplicating its `pages` across `child_paths` independent roots.
pub fn fork_dedup_profitable(
    pages: u64,
    child_paths: u32,
    page_record_bytes: u64,
    row_record_bytes: u64,
) -> bool {
    pages > 0
        && child_paths >= 2
        && (u64::from(child_paths) - 1)
            .saturating_mul(pages)
            .saturating_mul(page_record_bytes)
            > row_record_bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fetch_policy_compares_transfer_time_with_half_the_prefill_time() {
        let key = PrefixKey {
            consumed_tokens: 8000,
            digest: [0; 16],
        };
        let hit = HostHit {
            key,
            consumed_tokens: 8000,
            resident_tokens: 0,
            pages: 125,
            bytes: 1 << 30,
            tier: Tier::Dram,
            pooled: false,
            estimated_seconds: 0.4,
            chain: index::Match {
                key,
                consumed_tokens: 8000,
                resident_tokens: 0,
                nodes: Vec::new(),
                skip_pages: 0,
                pages: 125,
            },
        };
        assert!(worth_fetching(&hit, 8000.0));
        assert!(!worth_fetching(&hit, 16000.0));
        let mut slow = hit.clone();
        slow.estimated_seconds = 0.6;
        assert!(!worth_fetching(&slow, 8000.0));
        assert!(!worth_transfer(8000, 0.1, f64::NAN));
        assert!(!worth_transfer(8000, f64::NAN, 8000.0));
        assert!(worth_restore(0.49, 1.0));
        assert!(!worth_restore(0.50, 1.0));
        assert!(!worth_restore(0.1, f64::INFINITY));
        assert!(!worth_restore(f64::NAN, 1.0));
    }

    #[test]
    fn spill_profitability_predicates_and_policy_hysteresis() {
        // `prefill_saved_ns == 0` disables the gate (unpriced).
        assert!(standalone_spill_profitable(10.0, 0));
        assert!(standalone_spill_profitable(f64::NAN, 0));
        // With positive `prefill_saved_ns`, transfer must beat half the saved prefill time.
        assert!(standalone_spill_profitable(0.049, 100_000_000));
        assert!(!standalone_spill_profitable(0.050, 100_000_000));
        assert!(!standalone_spill_profitable(0.080, 100_000_000));
        assert!(!standalone_spill_profitable(f64::NAN, 100_000_000));
        assert!(!standalone_spill_profitable(f64::INFINITY, 100_000_000));

        // Fork dedup requires pages > 0, child_paths >= 2, and strict net write savings.
        assert!(!fork_dedup_profitable(0, 100, 16384, 4096));
        assert!(!fork_dedup_profitable(8, 1, 905_216, 122_014_720));
        // qwen38-tp1 geometry: 8 pages * 905,216 B vs 122,014,720 B row -> breaks even at 18 children.
        assert!(!fork_dedup_profitable(8, 17, 905_216, 122_014_720));
        assert!(fork_dedup_profitable(8, 18, 905_216, 122_014_720));
        // deepseek41 geometry: 8 pages * 135,168 B vs 3,043,840 B row -> breaks even at 4 children.
        assert!(!fork_dedup_profitable(8, 3, 135_168, 3_043_840));
        assert!(fork_dedup_profitable(8, 4, 135_168, 3_043_840));
        // Exact equality does not promote.
        assert!(!fork_dedup_profitable(1, 4, 16_384, 49_152));
        assert!(fork_dedup_profitable(1, 5, 16_384, 49_152));

        // PoolSpillPolicy hysteresis ignores <5% rate jitter and triggers on >=5% or level change.
        let base = PoolSpillPolicy {
            level: crate::levels::Level::RemoteNvme,
            rate_bytes_per_sec: 1_000_000_000.0,
        };
        assert!(!PoolSpillPolicy {
            rate_bytes_per_sec: 1_049_000_000.0,
            ..base
        }
        .materially_differs_from(&base));
        assert!(PoolSpillPolicy {
            rate_bytes_per_sec: 1_050_000_000.0,
            ..base
        }
        .materially_differs_from(&base));
        assert!(PoolSpillPolicy {
            level: crate::levels::Level::HostNvme,
            ..base
        }
        .materially_differs_from(&base));
    }

    #[test]
    fn store_stats_merge_accumulates_all_fields() {
        let mut a = StoreStats {
            decode: crate::codec_copy::DecodeStats {
                original_bytes: 100,
                stored_bytes: 40,
                transform_ns: 1000,
                failed_windows: 1,
                stored_failures: 2,
                original_failures: 3,
            },
            retirement_paths: 5,
            retirement_max_depth: 12,
            retirement_ns: 500,
            retirement_max_ns: 200,
            retirement_latency_buckets: [1, 2, 3, 4, 5, 6, 7, 8],
            retirement_pinned_bytes: 1024,
            restores_by_tier: [1, 2, 3],
            lookups: 10,
            hits: 7,
            reused_tokens: 4096,
            stored: 4,
            row_refills: 2,
            progress: 11,
            store_skipped: 1,
            store_failed: 2,
            held: [3, 4],
            dropped: [1, 2, 3, 4, 5, 6, 7, 8],
            refusal_drops: [1, 1, 2, 2, 3],
            expired: [4, 5],
            rows_thinned: [6, 7],
            packed_records: [8, 9],
            per_rank_records: [2, 3],
            abandoned_stores: 1,
            root_records: [[1, 2], [5, 6]],
            root_pages: [[10, 20], [50, 60]],
            deeper_link_records: [2, 3],
            deeper_link_pages: [20, 30],
            fetched: 6,
            fetch_failed: 1,
            bytes_out: 8192,
            bytes_in: 16384,
            outbound_in_flight: 1,
            parked_records: 2,
            inbound_in_flight: 3,
            memory_records: 4,
            slots_used: 5,
            slots_total: 64,
            intake_slots: 8,
            memory_bytes: 32768,
            disk_records: 9,
            disk_bytes: 65536,
            disk_reserved_records: 1,
            disk_reserved_bytes: 4096,
            outbound_rate: 1.5e9,
            inbound_rate: 2.5e9,
            pool_inbound_rates: None,
            spill_skipped_unprofitable: [2, 3],
            spill_skipped_unprofitable_bytes: [4096, 8192],
        };
        let b = StoreStats {
            decode: crate::codec_copy::DecodeStats {
                original_bytes: 200,
                stored_bytes: 60,
                transform_ns: 2000,
                failed_windows: 2,
                stored_failures: 3,
                original_failures: 4,
            },
            retirement_paths: 7,
            retirement_max_depth: 9,
            retirement_ns: 700,
            retirement_max_ns: 450,
            retirement_latency_buckets: [8, 7, 6, 5, 4, 3, 2, 1],
            retirement_pinned_bytes: 2048,
            restores_by_tier: [4, 5, 6],
            lookups: 20,
            hits: 13,
            reused_tokens: 8192,
            stored: 6,
            row_refills: 3,
            progress: 19,
            store_skipped: 2,
            store_failed: 1,
            held: [5, 6],
            dropped: [8, 7, 6, 5, 4, 3, 2, 1],
            refusal_drops: [4, 3, 2, 1, 0],
            expired: [1, 2],
            rows_thinned: [3, 4],
            packed_records: [5, 6],
            per_rank_records: [7, 8],
            abandoned_stores: 2,
            root_records: [[2, 3], [6, 7]],
            root_pages: [[1, 2], [5, 6]],
            deeper_link_records: [4, 5],
            deeper_link_pages: [40, 50],
            fetched: 8,
            fetch_failed: 2,
            bytes_out: 4096,
            bytes_in: 8192,
            outbound_in_flight: 2,
            parked_records: 3,
            inbound_in_flight: 4,
            memory_records: 5,
            slots_used: 6,
            slots_total: 64,
            intake_slots: 8,
            memory_bytes: 16384,
            disk_records: 3,
            disk_bytes: 32768,
            disk_reserved_records: 2,
            disk_reserved_bytes: 8192,
            outbound_rate: f64::NAN,
            inbound_rate: 1.0e9,
            pool_inbound_rates: Some([1.0, -5.0, f64::INFINITY, 4.0]),
            spill_skipped_unprofitable: [3, 4],
            spill_skipped_unprofitable_bytes: [1024, 2048],
        };

        a.merge(&b);
        assert_eq!(a.decode.original_bytes, 300);
        assert_eq!(a.decode.stored_bytes, 100);
        assert_eq!(a.decode.transform_ns, 3000);
        assert_eq!(a.decode.failed_windows, 3);
        assert_eq!(a.decode.stored_failures, 5);
        assert_eq!(a.decode.original_failures, 7);
        assert_eq!(a.retirement_paths, 12);
        assert_eq!(a.retirement_max_depth, 12);
        assert_eq!(a.retirement_ns, 1200);
        assert_eq!(a.retirement_max_ns, 450);
        assert_eq!(a.retirement_latency_buckets, [9; 8]);
        assert_eq!(a.retirement_pinned_bytes, 3072);
        assert_eq!(a.restores_by_tier, [5, 7, 9]);
        assert_eq!(a.lookups, 30);
        assert_eq!(a.hits, 20);
        assert_eq!(a.reused_tokens, 12288);
        assert_eq!(a.stored, 10);
        assert_eq!(a.row_refills, 5);
        assert_eq!(a.progress, 30);
        assert_eq!(a.store_skipped, 3);
        assert_eq!(a.store_failed, 3);
        assert_eq!(a.held, [8, 10]);
        assert_eq!(a.dropped, [9; 8]);
        assert_eq!(a.refusal_drops, [5, 4, 4, 3, 3]);
        assert_eq!(a.expired, [5, 7]);
        assert_eq!(a.rows_thinned, [9, 11]);
        assert_eq!(a.packed_records, [13, 15]);
        assert_eq!(a.per_rank_records, [9, 11]);
        assert_eq!(a.abandoned_stores, 3);
        assert_eq!(a.root_records, [[3, 5], [11, 13]]);
        assert_eq!(a.root_pages, [[11, 22], [55, 66]]);
        assert_eq!(a.deeper_link_records, [6, 8]);
        assert_eq!(a.deeper_link_pages, [60, 80]);
        assert_eq!(a.fetched, 14);
        assert_eq!(a.fetch_failed, 3);
        assert_eq!(a.bytes_out, 12288);
        assert_eq!(a.bytes_in, 24576);
        assert_eq!(a.outbound_in_flight, 3);
        assert_eq!(a.parked_records, 5);
        assert_eq!(a.inbound_in_flight, 7);
        assert_eq!(a.memory_records, 9);
        assert_eq!(a.slots_used, 11);
        assert_eq!(a.slots_total, 128);
        assert_eq!(a.intake_slots, 16);
        assert_eq!(a.memory_bytes, 49152);
        assert_eq!(a.disk_records, 12);
        assert_eq!(a.disk_bytes, 98304);
        assert_eq!(a.disk_reserved_records, 3);
        assert_eq!(a.disk_reserved_bytes, 12288);
        assert_eq!(a.outbound_rate, 1.5e9);
        assert_eq!(a.inbound_rate, 3.5e9);
        assert_eq!(a.pool_inbound_rates, Some([1.0, 0.0, 0.0, 4.0]));
        assert_eq!(a.spill_skipped_unprofitable, [5, 7]);
        assert_eq!(a.spill_skipped_unprofitable_bytes, [5120, 10240]);
    }
}

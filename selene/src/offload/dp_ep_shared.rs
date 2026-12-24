/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Cross-rank shared single-host [`HostStore`] adapter for DP-EP serving.
//!
//! Under single-host DP-EP, every rank holds an identical single-rank KV and
//! state-row layout (`CacheGeometry::same_layout`). Wrapping one local
//! `MemoryStore`, `DiskStore`, or `CompositeStore` in [`share_across_dp_ep_ranks`]
//! lets all ranks share one portable host-DRAM slab pool, one NVMe directory,
//! and one `PrefixIndex`, while routing each rank's GPU copy-out/copy-in jobs
//! exclusively to that rank's CUDA transfer worker and demuxing completions back
//! to the originating rank with its original `CheckpointId`.

use std::{
    collections::{HashMap, HashSet, VecDeque},
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use crate::{
    CheckpointId, Error, History, HostHit, HostStore, InboundTicket, PrefixKey,
    PublishedCheckpoint, Result, StoreEvent, StoreOutcome, StoreReason, StoreStats,
    copier::CLOSE_TIMEOUT,
};

/// Minimum interval between maintenance-only inner polls when no transfers are in flight
/// and the underlying store reports no background work.
const IDLE_MAINTENANCE_INTERVAL: Duration = Duration::from_millis(50);

struct SharedDpEpInner {
    store: Box<dyn HostStore + Send>,
    world_size: usize,
    next_outbound_tag: u64,
    /// Maps a globally unique synthetic `CheckpointId` submitted into `store` back
    /// to `(originating_rank, rank_local_checkpoint_id, prefix_key)`.
    ///
    /// Relies on the [`HostStore::store`] contract that every [`StoreOutcome::Queued`]
    /// publication eventually emits exactly one [`StoreEvent::Stored`] or
    /// [`StoreEvent::Deferred`] for its tag (and drains on `close()`).
    outbound_by_tag: HashMap<CheckpointId, (usize, CheckpointId, PrefixKey)>,
    /// Tracks active outbound `PrefixKey`s so duplicate concurrent publications
    /// from another rank retry cleanly instead of copying identical bytes twice.
    outbound_keys: HashMap<PrefixKey, CheckpointId>,
    /// Tracks active `(prefix_key, originating_rank)` inbound restores so
    /// multiple DP-EP ranks can DMA the same immutable host record in parallel
    /// while each rank's completion demuxes strictly back to that rank.
    inbound_owners: HashSet<(PrefixKey, usize)>,
    pending_events: Vec<VecDeque<StoreEvent>>,
    /// Scratch buffer reused across `poll_with_ranks` drains.
    poll_scratch: Vec<(Option<usize>, StoreEvent)>,
    last_maintenance_poll: Option<Instant>,
    open_ranks: usize,
    closed_ranks: Vec<bool>,
    closed_inner: bool,
    fatal_poll_error: Option<String>,
    /// Lock-free mirror of `self.store.has_records()` updated under `self` mutex so
    /// cold-start admission checks avoid contending on the shared store mutex.
    has_records: Arc<AtomicBool>,
}

impl SharedDpEpInner {
    fn has_in_flight_for_rank(&self, rank: usize) -> bool {
        self.outbound_by_tag
            .values()
            .any(|&(owner, _, _)| owner == rank)
            || self.inbound_owners.iter().any(|&(_, owner)| owner == rank)
    }

    fn latch_fatal_error(&mut self, message: String) -> Error {
        self.has_records.store(false, Ordering::Release);
        self.fatal_poll_error = Some(message.clone());
        Error::new(message)
    }

    fn drain_inner(&mut self, check_maintenance: bool) -> Result<()> {
        if let Some(message) = &self.fatal_poll_error {
            return Err(Error::new(message.clone()));
        }
        if self.closed_inner {
            return Ok(());
        }
        if self.outbound_by_tag.is_empty() && self.inbound_owners.is_empty() {
            if !check_maintenance {
                return Ok(());
            }
            if !self.store.has_background_work()
                && self
                    .last_maintenance_poll
                    .is_some_and(|t| t.elapsed() < IDLE_MAINTENANCE_INTERVAL)
            {
                return Ok(());
            }
        }
        let mut raw = std::mem::take(&mut self.poll_scratch);
        raw.clear();
        let poll_result = self.store.poll_with_ranks(&mut raw);
        if let Err(error) = poll_result {
            raw.clear();
            self.poll_scratch = raw;
            return Err(self.latch_fatal_error(error.to_string()));
        }
        let mut demux_error = None;
        for (target_rank, event) in raw.drain(..) {
            match event {
                StoreEvent::Stored {
                    checkpoint: tag,
                    key,
                    result,
                } => {
                    if let Some((owner, local_id, tracked_key)) = self.outbound_by_tag.remove(&tag)
                    {
                        if self.outbound_keys.get(&tracked_key) == Some(&tag) {
                            self.outbound_keys.remove(&tracked_key);
                        }
                        if self.outbound_keys.get(&key) == Some(&tag) {
                            self.outbound_keys.remove(&key);
                        }
                        if owner < self.world_size {
                            self.pending_events[owner].push_back(StoreEvent::Stored {
                                checkpoint: local_id,
                                key,
                                result,
                            });
                        }
                    }
                }
                StoreEvent::Deferred {
                    checkpoint: tag,
                    reason,
                } => {
                    if let Some((owner, local_id, tracked_key)) = self.outbound_by_tag.remove(&tag)
                    {
                        if self.outbound_keys.get(&tracked_key) == Some(&tag) {
                            self.outbound_keys.remove(&tracked_key);
                        }
                        if owner < self.world_size {
                            self.pending_events[owner].push_back(StoreEvent::Deferred {
                                checkpoint: local_id,
                                reason,
                            });
                        }
                    }
                }
                StoreEvent::Fetched { key, result } => {
                    let owner = match target_rank {
                        Some(rank) => {
                            if !self.inbound_owners.remove(&(key, rank)) {
                                demux_error = Some(format!(
                                    "shared DP-EP store received unexpected Fetched completion for untracked rank {rank}"
                                ));
                                break;
                            }
                            rank
                        }
                        None => {
                            let mut matches = self
                                .inbound_owners
                                .iter()
                                .copied()
                                .filter(|&(k, _)| k == key);
                            let Some(first) = matches.next() else {
                                demux_error = Some(
                                    "shared DP-EP store received untagged Fetched completion with no matching in-flight rank"
                                        .to_string(),
                                );
                                break;
                            };
                            if matches.next().is_some() {
                                demux_error = Some(
                                    "shared DP-EP store received ambiguous untagged Fetched completion for a key with multiple in-flight ranks"
                                        .to_string(),
                                );
                                break;
                            }
                            self.inbound_owners.remove(&first);
                            first.1
                        }
                    };
                    if owner >= self.world_size {
                        demux_error = Some(format!(
                            "shared DP-EP store resolved out-of-range Fetched owner rank {owner} (world_size={})",
                            self.world_size
                        ));
                        break;
                    }
                    self.pending_events[owner].push_back(StoreEvent::Fetched { key, result });
                }
                StoreEvent::ExportRequested { .. } | StoreEvent::ExportEnded { .. } => {
                    demux_error = Some(
                        "shared DP-EP store received unexpected pool export event".to_string(),
                    );
                    break;
                }
            }
        }
        raw.clear();
        self.poll_scratch = raw;
        if let Some(message) = demux_error {
            return Err(self.latch_fatal_error(message));
        }
        self.last_maintenance_poll = Some(Instant::now());
        self.has_records
            .store(self.store.has_records(), Ordering::Release);
        Ok(())
    }
}

/// Per-rank [`HostStore`] handle onto a single shared DP-EP host prefix store.
pub struct SharedDpEpRankStore {
    rank: usize,
    shared: Arc<Mutex<SharedDpEpInner>>,
    has_records: Arc<AtomicBool>,
}

/// Wraps one single-rank-layout local [`HostStore`] for concurrent use across
/// `world_size` DP-EP rank threads.
pub fn share_across_dp_ep_ranks(
    store: Box<dyn HostStore + Send>,
    world_size: usize,
) -> Result<Vec<SharedDpEpRankStore>> {
    if world_size == 0 {
        return Err(Error::new("shared DP-EP host store requires at least one rank"));
    }
    let has_records = Arc::new(AtomicBool::new(store.has_records()));
    let shared = Arc::new(Mutex::new(SharedDpEpInner {
        store,
        world_size,
        next_outbound_tag: 1,
        outbound_by_tag: HashMap::new(),
        outbound_keys: HashMap::new(),
        inbound_owners: HashSet::new(),
        pending_events: (0..world_size).map(|_| VecDeque::new()).collect(),
        poll_scratch: Vec::new(),
        last_maintenance_poll: None,
        open_ranks: world_size,
        closed_ranks: vec![false; world_size],
        closed_inner: false,
        fatal_poll_error: None,
        has_records: Arc::clone(&has_records),
    }));
    Ok((0..world_size)
        .map(|rank| SharedDpEpRankStore {
            rank,
            shared: Arc::clone(&shared),
            has_records: Arc::clone(&has_records),
        })
        .collect())
}

impl HostStore for SharedDpEpRankStore {
    fn set_target_rank(&mut self, _rank: Option<usize>) {}

    fn lookup(&mut self, history: &dyn History, resident: u64, before: u64) -> Option<HostHit> {
        let mut inner = self
            .shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if inner.closed_inner || inner.fatal_poll_error.is_some() {
            return None;
        }
        inner.store.lookup(history, resident, before)
    }

    fn store(&mut self, checkpoint: &PublishedCheckpoint) -> Result<StoreOutcome> {
        let mut inner = self
            .shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        inner.drain_inner(false)?;
        if inner.closed_inner {
            return Err(Error::new("shared DP-EP host store is closed"));
        }
        if inner.outbound_keys.contains_key(&checkpoint.key) {
            return Ok(StoreOutcome::Retry(StoreReason::Inflight));
        }
        let tag = CheckpointId::new(inner.next_outbound_tag);
        inner.next_outbound_tag = inner.next_outbound_tag.wrapping_add(1).max(1);
        let mut tagged = checkpoint.clone();
        tagged.id = tag;
        inner.store.set_target_rank(Some(self.rank));
        let outcome = inner.store.store(&tagged)?;
        if outcome == StoreOutcome::Queued {
            inner
                .outbound_by_tag
                .insert(tag, (self.rank, checkpoint.id, checkpoint.key));
            inner.outbound_keys.insert(checkpoint.key, tag);
        }
        if inner.store.has_records() {
            self.has_records.store(true, Ordering::Release);
        }
        Ok(outcome)
    }

    fn can_retry_slabs(&self, checkpoint: &PublishedCheckpoint) -> bool {
        let inner = self
            .shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if inner.closed_inner || inner.outbound_keys.contains_key(&checkpoint.key) {
            return false;
        }
        inner.store.can_retry_slabs(checkpoint)
    }

    fn can_fetch(&self, hit: &HostHit) -> bool {
        let inner = self
            .shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if inner.closed_inner
            || inner.fatal_poll_error.is_some()
            || inner.inbound_owners.contains(&(hit.key, self.rank))
        {
            return false;
        }
        inner.store.can_fetch(hit)
    }

    fn can_fetch_ranks(&self, hit: &HostHit, ranks: usize) -> bool {
        let inner = self
            .shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if inner.closed_inner
            || inner.fatal_poll_error.is_some()
            || ranks == 0
            || inner.inbound_owners.iter().any(|&(k, _)| k == hit.key)
        {
            return false;
        }
        inner.store.can_fetch_ranks(hit, ranks)
    }

    fn inbound_in_flight(&self) -> usize {
        let inner = self
            .shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        inner
            .inbound_owners
            .len()
            .max(inner.store.inbound_in_flight())
    }

    fn has_records(&self) -> bool {
        self.has_records.load(Ordering::Acquire)
    }

    fn reused(&mut self, key: PrefixKey) {
        let mut inner = self
            .shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if !inner.closed_inner {
            inner.store.reused(key);
        }
    }

    fn fetch(&mut self, hit: HostHit, ticket: InboundTicket) -> Result<()> {
        let mut inner = self
            .shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        inner.drain_inner(false)?;
        if inner.closed_inner {
            return Err(Error::new("shared DP-EP host store is closed"));
        }
        if inner.inbound_owners.contains(&(ticket.key, self.rank)) {
            return Err(Error::new(
                "this DP-EP rank already has an inbound restore in flight for this prefix key",
            ));
        }
        let key = ticket.key;
        inner.store.set_target_rank(Some(self.rank));
        inner.store.fetch(hit, ticket)?;
        inner.inbound_owners.insert((key, self.rank));
        Ok(())
    }

    fn poll(&mut self, events: &mut Vec<StoreEvent>) -> Result<()> {
        let mut inner = self
            .shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let result = inner.drain_inner(true);
        if let Some(queue) = inner.pending_events.get_mut(self.rank) {
            events.extend(queue.drain(..));
        }
        result
    }

    fn stats(&self) -> StoreStats {
        let inner = self
            .shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        inner.store.stats()
    }

    fn evicted(&mut self, key: PrefixKey, heir: Option<&PublishedCheckpoint>) {
        let mut inner = self
            .shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if !inner.closed_inner {
            inner.store.evicted(key, heir);
        }
    }

    fn compacted(&mut self, evicted: PrefixKey, heir: PrefixKey) {
        let mut inner = self
            .shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if !inner.closed_inner {
            inner.store.compacted(evicted, heir);
        }
    }

    fn evictions_lost(&mut self) {
        let mut inner = self
            .shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if !inner.closed_inner {
            inner.store.evictions_lost();
        }
    }

    fn close(&mut self) -> Result<()> {
        let deadline = Instant::now() + CLOSE_TIMEOUT;
        loop {
            let mut inner = self
                .shared
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if inner.closed_ranks[self.rank] {
                return Ok(());
            }
            if let Err(error) = inner.drain_inner(true) {
                return Err(error);
            }
            if !inner.has_in_flight_for_rank(self.rank) {
                inner.closed_ranks[self.rank] = true;
                inner.open_ranks = inner.open_ranks.saturating_sub(1);
                if inner.open_ranks == 0 && !inner.closed_inner {
                    inner.closed_inner = true;
                    return inner.store.close();
                }
                return Ok(());
            }
            if Instant::now() >= deadline {
                return Err(Error::new(format!(
                    "shared DP-EP rank {} host transfers did not drain within {:?}",
                    self.rank, CLOSE_TIMEOUT
                )));
            }
            drop(inner);
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ExportId, PageId, StateSlotId, Tier, index::Match};

    #[derive(Default)]
    struct MockSharedState {
        has_records: bool,
        next_events: Vec<(Option<usize>, StoreEvent)>,
        poll_error: Option<String>,
        poll_calls: usize,
        has_background_work: bool,
    }

    struct MockHostStore {
        state: Arc<Mutex<MockSharedState>>,
    }

    impl HostStore for MockHostStore {
        fn lookup(&mut self, _history: &dyn History, _resident: u64, _before: u64) -> Option<HostHit> {
            None
        }
        fn store(&mut self, _checkpoint: &PublishedCheckpoint) -> Result<StoreOutcome> {
            Ok(StoreOutcome::Present)
        }
        fn can_fetch(&self, _hit: &HostHit) -> bool {
            true
        }
        fn has_records(&self) -> bool {
            self.state.lock().unwrap().has_records
        }
        fn has_background_work(&self) -> bool {
            self.state.lock().unwrap().has_background_work
        }
        fn fetch(&mut self, _hit: HostHit, _ticket: InboundTicket) -> Result<()> {
            Ok(())
        }
        fn poll(&mut self, _events: &mut Vec<StoreEvent>) -> Result<()> {
            Ok(())
        }
        fn poll_with_ranks(&mut self, events: &mut Vec<(Option<usize>, StoreEvent)>) -> Result<()> {
            let mut state = self.state.lock().unwrap();
            state.poll_calls += 1;
            if let Some(message) = state.poll_error.take() {
                return Err(Error::new(message));
            }
            events.append(&mut state.next_events);
            Ok(())
        }
        fn stats(&self) -> StoreStats {
            StoreStats::default()
        }
        fn close(&mut self) -> Result<()> {
            Ok(())
        }
    }

    fn sample_hit_and_ticket(key: PrefixKey) -> (HostHit, InboundTicket) {
        let hit = HostHit {
            key,
            consumed_tokens: key.consumed_tokens,
            resident_tokens: 0,
            pages: 1,
            bytes: 4096,
            tier: Tier::Dram,
            pooled: false,
            estimated_seconds: 0.01,
            chain: Match {
                key,
                consumed_tokens: key.consumed_tokens,
                resident_tokens: 0,
                nodes: vec![key],
                skip_pages: 0,
                pages: 1,
            },
        };
        let ticket = InboundTicket {
            key,
            pages: vec![PageId(0)],
            slot: StateSlotId(0),
        };
        (hit, ticket)
    }

    fn key(id: u8) -> PrefixKey {
        PrefixKey {
            consumed_tokens: 64,
            digest: [id; 16],
        }
    }

    #[test]
    fn stray_target_rank_fetched_fails_instead_of_stealing_other_rank() {
        let state = Arc::new(Mutex::new(MockSharedState {
            has_records: true,
            has_background_work: true,
            ..Default::default()
        }));
        let mut handles = share_across_dp_ep_ranks(
            Box::new(MockHostStore {
                state: Arc::clone(&state),
            }),
            2,
        )
        .unwrap();
        let k = key(1);
        let (hit, ticket) = sample_hit_and_ticket(k);
        handles[0].fetch(hit, ticket).unwrap();
        assert!(handles[0].has_records());

        // Inject a stray Fetched tagged for Rank 1 while only Rank 0 has `k` in flight.
        state.lock().unwrap().next_events.push((
            Some(1),
            StoreEvent::Fetched {
                key: k,
                result: Ok(4096),
            },
        ));
        let mut ev0 = Vec::new();
        let err = handles[0].poll(&mut ev0).unwrap_err();
        assert!(
            err.to_string().contains("untracked rank 1"),
            "unexpected error: {err}"
        );
        assert!(ev0.is_empty(), "stray rank completion must not be delivered to rank 0");
        assert!(
            handles.iter().all(|h| !h.has_records()),
            "fatal demux error must clear has_records mirror"
        );
    }

    #[test]
    fn ambiguous_untagged_fetched_fails_when_multiple_ranks_in_flight() {
        let state = Arc::new(Mutex::new(MockSharedState {
            has_records: true,
            has_background_work: true,
            ..Default::default()
        }));
        let mut handles = share_across_dp_ep_ranks(
            Box::new(MockHostStore {
                state: Arc::clone(&state),
            }),
            2,
        )
        .unwrap();
        let k = key(2);
        let (hit, ticket0) = sample_hit_and_ticket(k);
        let (_, ticket1) = sample_hit_and_ticket(k);
        handles[0].fetch(hit.clone(), ticket0).unwrap();
        handles[1].fetch(hit, ticket1).unwrap();

        // Untagged Fetched (`None`) while two ranks concurrently fetch `k` must fail loudly.
        state.lock().unwrap().next_events.push((
            None,
            StoreEvent::Fetched {
                key: k,
                result: Ok(4096),
            },
        ));
        let mut ev0 = Vec::new();
        let err = handles[0].poll(&mut ev0).unwrap_err();
        assert!(
            err.to_string().contains("ambiguous untagged Fetched"),
            "unexpected error: {err}"
        );
        assert!(ev0.is_empty());
        let mut ev1 = Vec::new();
        assert!(handles[1].poll(&mut ev1).is_err());
        assert!(ev1.is_empty());
        assert!(handles.iter().all(|h| !h.has_records()));
    }

    #[test]
    fn unique_untagged_fetched_routes_to_sole_in_flight_owner() {
        let state = Arc::new(Mutex::new(MockSharedState {
            has_records: true,
            has_background_work: true,
            ..Default::default()
        }));
        let mut handles = share_across_dp_ep_ranks(
            Box::new(MockHostStore {
                state: Arc::clone(&state),
            }),
            2,
        )
        .unwrap();
        let k = key(3);
        let (hit, ticket1) = sample_hit_and_ticket(k);
        handles[1].fetch(hit, ticket1).unwrap();

        state.lock().unwrap().next_events.push((
            None,
            StoreEvent::Fetched {
                key: k,
                result: Ok(4096),
            },
        ));
        let mut ev0 = Vec::new();
        handles[0].poll(&mut ev0).unwrap();
        assert!(ev0.is_empty());
        let mut ev1 = Vec::new();
        handles[1].poll(&mut ev1).unwrap();
        assert_eq!(ev1.len(), 1);
        assert!(matches!(
            ev1[0],
            StoreEvent::Fetched {
                key: got,
                result: Ok(4096)
            } if got == k
        ));
    }

    #[test]
    fn fatal_poll_error_and_unexpected_export_event_clear_has_records_mirror() {
        // 1. Underlying poll error clears has_records mirror and latches error across ranks.
        let state = Arc::new(Mutex::new(MockSharedState {
            has_records: true,
            has_background_work: true,
            poll_error: Some("simulated storage fault".to_string()),
            ..Default::default()
        }));
        let mut handles = share_across_dp_ep_ranks(
            Box::new(MockHostStore {
                state: Arc::clone(&state),
            }),
            2,
        )
        .unwrap();
        assert!(handles[0].has_records());
        assert!(handles[1].has_records());
        let err = handles[0].poll(&mut Vec::new()).unwrap_err();
        assert!(err.to_string().contains("simulated storage fault"));
        assert!(
            !handles[0].has_records() && !handles[1].has_records(),
            "fatal poll error must clear has_records mirror"
        );
        let latched = handles[1].poll(&mut Vec::new()).unwrap_err();
        assert!(latched.to_string().contains("simulated storage fault"));

        // 2. Unexpected pool ExportRequested/ExportEnded fails loudly and clears has_records.
        let export_state = Arc::new(Mutex::new(MockSharedState {
            has_records: true,
            has_background_work: true,
            next_events: vec![(
                None,
                StoreEvent::ExportEnded {
                    export: ExportId(1),
                },
            )],
            ..Default::default()
        }));
        let mut export_handles = share_across_dp_ep_ranks(
            Box::new(MockHostStore {
                state: Arc::clone(&export_state),
            }),
            2,
        )
        .unwrap();
        assert!(export_handles[0].has_records());
        let export_err = export_handles[0].poll(&mut Vec::new()).unwrap_err();
        assert!(
            export_err.to_string().contains("unexpected pool export event"),
            "unexpected error: {export_err}"
        );
        assert!(!export_handles[0].has_records());
    }

    #[test]
    fn idle_poll_short_circuits_when_store_has_no_in_flight_or_background_work() {
        let state = Arc::new(Mutex::new(MockSharedState {
            has_records: false,
            has_background_work: false,
            ..Default::default()
        }));
        let mut handles = share_across_dp_ep_ranks(
            Box::new(MockHostStore {
                state: Arc::clone(&state),
            }),
            4,
        )
        .unwrap();
        // First poll establishes maintenance timestamp; immediate sibling polls skip inner poll.
        handles[0].poll(&mut Vec::new()).unwrap();
        assert_eq!(state.lock().unwrap().poll_calls, 1);
        for handle in &mut handles[1..] {
            handle.poll(&mut Vec::new()).unwrap();
        }
        assert_eq!(
            state.lock().unwrap().poll_calls,
            1,
            "idle sibling polls within the maintenance interval must short-circuit"
        );
    }
}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Native rank coordination over process-local CUDA executors and control sockets.

#[cfg(test)]
mod socket_tests;
#[cfg(test)]
mod tests;
mod wire;

use std::{
    collections::VecDeque,
    sync::Arc,
    time::{Duration, Instant},
};

use super::{
    ExecutionManifest, FrameCompletion, GraphExecutor, OwnedUpload, RankStream, SleepController,
    SleepLevel, SleepOutcome, Upload, WakeOutcome,
    threaded::protocol,
    watchdog::{
        RankWedgeWatchdog, WATCHDOG_GRACE, WATCHDOG_POLL, WatchdogCallGuard, WatchdogState,
    },
};
use crate::{AdmissionError, Error, Result, Shutdown, cache::Fence};
use wire::*;

fn encode_recoverable_error(err: &Error) -> Vec<u8> {
    let code = match err {
        Error::Admission(AdmissionError::Capacity(_) | AdmissionError::Unavailable(_)) => {
            REPLY_RECOVERABLE_CAPACITY
        }
        _ => REPLY_RECOVERABLE_INVALID,
    };
    let msg = err.to_string();
    let mut out = Vec::with_capacity(1 + msg.len());
    out.push(code);
    out.extend_from_slice(msg.as_bytes());
    out
}

fn decode_recoverable_status<'a>(rank: usize, reply: &'a [u8]) -> Result<&'a [u8]> {
    let (&status, rest) = reply
        .split_first()
        .ok_or_else(|| invalid(format!("rank {rank} returned empty sleep/wake reply")))?;
    match status {
        REPLY_OK => Ok(rest),
        REPLY_RECOVERABLE_INVALID => Err(Error::admission(
            AdmissionError::Invalid,
            format!("rank {rank}: {}", String::from_utf8_lossy(rest)),
        )),
        REPLY_RECOVERABLE_CAPACITY => Err(Error::admission(
            AdmissionError::Capacity,
            format!("rank {rank}: {}", String::from_utf8_lossy(rest)),
        )),
        other => Err(invalid(format!(
            "rank {rank} returned unknown sleep/wake status {other}"
        ))),
    }
}

struct Peer {
    channel: Channel,
}

struct Pending {
    fence: Fence,
    graph: usize,
    grammar: bool,
    uploads: Vec<OwnedUpload>,
    dispatched: Instant,
    committed: bool,
    queued: bool,
    ready: Vec<bool>,
    completions: Vec<Option<FrameCompletion>>,
}
impl Pending {
    fn uploads(&self) -> Vec<Upload<'_>> {
        self.uploads.iter().map(|upload| Upload {
            buffer: &upload.buffer, offset: upload.offset, bytes: &upload.bytes,
        }).collect()
    }
}
impl protocol::PendingFrame for Pending {
    fn fence(&self) -> Fence {
        self.fence
    }
    fn graph(&self) -> usize {
        self.graph
    }
    fn blocks_following(&self) -> bool {
        self.grammar
    }
    fn committed(&self) -> bool {
        self.committed
    }
    fn ready(&self) -> &[bool] {
        &self.ready
    }
    fn ready_mut(&mut self) -> &mut [bool] {
        &mut self.ready
    }
    fn completions(&self) -> &[Option<FrameCompletion>] {
        &self.completions
    }
    fn completions_mut(&mut self) -> &mut [Option<FrameCompletion>] {
        &mut self.completions
    }
}
fn ready_frame(pending: &mut VecDeque<Pending>, rank: usize, fence: Fence, graph: usize) -> Result<()> {
    protocol::record_ready(pending, rank, fence, graph)
}
#[cfg(test)]
fn completion_frame(pending: &mut VecDeque<Pending>, rank: usize, fence: Fence, graph: usize) -> Result<&mut Pending> {
    let frame = pending.iter_mut().find(|frame| frame.completions[rank + 1].is_none())
        .ok_or_else(|| invalid("unexpected rank completion"))?;
    if !frame.committed || frame.fence != fence || frame.graph != graph {
        return Err(invalid("rank completion order or identity differs"));
    }
    Ok(frame)
}
#[cfg(test)]
fn window_available(pending: &VecDeque<Pending>, grammar: bool, manifest: &ExecutionManifest) -> bool {
    protocol::can_submit_pending(pending, grammar, manifest)
}

fn identity(fence: Fence, graph: usize) -> Vec<u8> {
    let mut bytes = Vec::new();
    number(&mut bytes, fence.0 as usize);
    number(&mut bytes, graph);
    bytes
}
fn read_identity(bytes: &[u8]) -> Result<(Fence, usize)> {
    let mut reader = Reader(bytes);
    let value = (Fence(reader.number()? as u64), reader.number()?);
    reader.end()?;
    Ok(value)
}

trait ParallelRankEngine {
    fn manifest(&self) -> &ExecutionManifest;
    fn split_proposal_flags(&self) -> Option<&[bool]> {
        None
    }
    fn outstanding(&self) -> usize;
    fn park(&self) -> bool;
    fn can_submit(&self, grammar: bool) -> bool;
    fn next_fence(&self) -> Result<Fence>;
    fn validate_submission(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        grammar: bool,
    ) -> Result<Option<Fence>>;
    fn submit(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        grammar: bool,
    ) -> Result<Option<Fence>>;
    fn poll(&mut self) -> Result<Option<FrameCompletion>>;
    fn run_tuning_graph(&mut self, _index: usize) -> Result<()> {
        Ok(())
    }
    fn finish_startup(&mut self) -> Result<()> {
        Ok(())
    }
    fn synchronize_idle(&self) -> Result<()> {
        Ok(())
    }
    fn close(&mut self) -> Shutdown;
    fn abandon(&mut self, error: Error) -> Shutdown;
}

impl ParallelRankEngine for GraphExecutor {
    fn manifest(&self) -> &ExecutionManifest {
        GraphExecutor::manifest(self)
    }
    fn split_proposal_flags(&self) -> Option<&[bool]> {
        Some(GraphExecutor::split_proposal_flags(self))
    }
    fn outstanding(&self) -> usize {
        GraphExecutor::outstanding(self)
    }
    fn park(&self) -> bool {
        GraphExecutor::park(self)
    }
    fn can_submit(&self, grammar: bool) -> bool {
        GraphExecutor::can_submit(self, grammar)
    }
    fn next_fence(&self) -> Result<Fence> {
        GraphExecutor::next_fence(self)
    }
    fn validate_submission(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        grammar: bool,
    ) -> Result<Option<Fence>> {
        GraphExecutor::validate_submission(self, graph, uploads, grammar)
    }
    fn submit(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        grammar: bool,
    ) -> Result<Option<Fence>> {
        GraphExecutor::submit(self, graph, uploads, grammar)
    }
    fn poll(&mut self) -> Result<Option<FrameCompletion>> {
        GraphExecutor::poll(self)
    }
    fn run_tuning_graph(&mut self, index: usize) -> Result<()> {
        GraphExecutor::run_tuning_graph(self, index)
    }
    fn finish_startup(&mut self) -> Result<()> {
        GraphExecutor::finish_startup(self)
    }
    fn synchronize_idle(&self) -> Result<()> {
        GraphExecutor::synchronize_idle(self)
    }
    fn close(&mut self) -> Shutdown {
        GraphExecutor::close(self)
    }
    fn abandon(&mut self, error: Error) -> Shutdown {
        GraphExecutor::abandon(self, error)
    }
}

struct ParallelCoordinator<E: ParallelRankEngine> {
    local: E,
    peers: Vec<Peer>,
    pending: VecDeque<Pending>,
    watchdog_state: Arc<WatchdogState>,
    watchdog: Option<RankWedgeWatchdog>,
    poison: Option<Error>,
    shutdown: Option<Shutdown>,
    timeout: Duration,
}

/// Rank zero owns request scheduling; peer processes execute identical graph steps.
/// Two frame slots include preparation and unconsumed all-rank completions.
pub struct TensorParallelExecutor(ParallelCoordinator<GraphExecutor>);

impl TensorParallelExecutor {
    /// # Safety
    /// GraphExecutor's ownership contract applies. Each socket must connect to a
    /// distinct prepared rank in order 1..world; every owner includes its b12x IPC
    /// runtime and remains retained until coordinated shutdown confirms drain.
    pub unsafe fn new(manifest: ExecutionManifest, sockets: Vec<RankStream>) -> Result<Self> {
        ParallelCoordinator::new_with(manifest, sockets, |manifest| {
            // SAFETY: The caller retains all rank-local prepared resources through drain.
            unsafe { GraphExecutor::new_unstarted(manifest) }
        })
        .map(Self)
    }
}

impl<E: ParallelRankEngine> ParallelCoordinator<E> {
    fn new_with(
        manifest: ExecutionManifest,
        sockets: Vec<RankStream>,
        make_local: impl FnOnce(ExecutionManifest) -> Result<E>,
    ) -> Result<Self> {
        let world = sockets.len() + 1;
        if world > 16 {
            return Err(invalid("tensor parallelism supports at most sixteen ranks"));
        }
        if world < 2 {
            return Err(invalid("tensor parallelism requires at least two ranks"));
        }
        if !manifest.persistent_workers.is_empty() {
            return Err(invalid(
                "persistent workers are only supported on single-rank cores",
            ));
        }
        manifest.validate()?;
        wire::validate_completion_packet(&manifest)?;
        let expected = layout(&manifest);
        let mut peers = Vec::new();
        for (index, socket) in sockets.into_iter().enumerate() {
            let mut channel = Channel::new(socket)?;
            let hello = channel.receive(HELLO)?;
            let mut reader = Reader(&hello);
            if reader.number()? != index + 1 || reader.number()? != world || reader.0 != expected {
                return Err(invalid(
                    "tensor-parallel rank identity, graph I/O schema, or cache ownership layout differs",
                ));
            }
            peers.push(Peer {
                channel,
            });
        }
        // SAFETY: The caller retains all rank-local prepared resources through drain.
        let mut local = make_local(manifest)?;
        let startup = (|| -> Result<()> {
            for index in local.manifest().referenced_tuning_graphs() {
                let mut bytes = Vec::new();
                number(&mut bytes, index);
                for (sent, peer) in peers.iter_mut().enumerate() {
                    if let Err(error) = peer.channel.send(TUNE, &bytes) {
                        // A failed socket write may have delivered the complete command.
                        eprintln!("startup rank {sent} dispatch is unconfirmed: {error}; terminating the CUDA process");
                        std::process::abort();
                    }
                }
                let mut failure = local.run_tuning_graph(index).err();
                for peer in &mut peers {
                    match peer.channel.receive(TUNED) {
                        Ok(reply) if reply.starts_with(&bytes) => {
                            if reply.len() != bytes.len() {
                                failure.get_or_insert_with(|| invalid(String::from_utf8_lossy(&reply[bytes.len()..]).into_owned()));
                            }
                        }
                        reply => {
                            let message = reply.err().map_or_else(|| "rank tuning completion identity differs".to_string(), |error| error.to_string());
                            eprintln!("startup rank completion is unconfirmed: {message}; terminating the CUDA process");
                            std::process::abort();
                        }
                    }
                }
                if let Some(error) = failure { return Err(error); }
            }
            for peer in &mut peers { peer.channel.send(READY, &[])?; }
            local.finish_startup()?;
            for peer in &mut peers {
                if !peer.channel.receive(STARTED)?.is_empty() {
                    return Err(invalid("rank startup completion payload is not empty"));
                }
            }
            Ok(())
        })();
        if let Err(error) = startup {
            // Tuning completion is confirmed on every rank before ordinary errors.
            let sent: Vec<_> = peers.iter_mut().map(|peer| peer.channel.send(DRAIN, &[]).is_ok()).collect();
            for (peer, sent) in peers.iter_mut().zip(sent) {
                if sent {
                    loop {
                        match peer.channel.wait(false) {
                            Ok((STARTED, bytes)) if bytes.is_empty() => continue,
                            Ok((DRAINED, bytes)) if bytes.is_empty() => {
                                let _ = peer.channel.send(RELEASE, &[]);
                                break;
                            }
                            _ => break,
                        }
                    }
                }
                let _ = peer.channel.stream.shutdown(std::net::Shutdown::Both);
            }
            if !local.close().drained {
                eprintln!("startup coordinator cleanup did not drain; terminating the CUDA process");
                std::process::abort();
            }
            return Err(error);
        }
        let watchdog_state = Arc::new(WatchdogState::new());
        let watchdog = RankWedgeWatchdog::spawn(
            "flare-watchdog",
            || false,
            Arc::clone(&watchdog_state),
            TIMEOUT + WATCHDOG_GRACE,
            WATCHDOG_GRACE,
            WATCHDOG_POLL,
            move |reason| {
                eprintln!(
                    "tensor-parallel socket coordinator wedged ({reason:?}); terminating the CUDA process",
                );
                std::process::abort();
            },
        )?;
        Ok(Self {
            local,
            peers,
            pending: VecDeque::with_capacity(2),
            watchdog_state,
            watchdog: Some(watchdog),
            poison: None,
            shutdown: None,
            timeout: TIMEOUT,
        })
    }
}

impl TensorParallelExecutor {
    pub fn outstanding(&self) -> usize {
        self.0.outstanding()
    }

    /// Park on rank zero's own running frame; peers' completions arrive over their sockets
    /// and are polled by the caller as before. See [`GraphExecutor::park`].
    pub fn park(&self) -> bool {
        self.0.park()
    }

    pub fn manifest(&self) -> &ExecutionManifest {
        self.0.manifest()
    }

    pub fn can_submit(&self, grammar: bool) -> bool {
        self.0.can_submit(grammar)
    }

    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn can_submit_step(
        &self,
        graph: usize,
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> bool {
        self.0
            .can_submit_step(graph, requires_empty_queue, blocks_following)
    }

    pub fn next_fence(&self) -> Result<Fence> {
        self.0.next_fence()
    }

    pub fn submit(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        grammar: bool,
    ) -> Result<Option<Fence>> {
        self.0.submit(graph, uploads, grammar)
    }

    pub fn poll(&mut self) -> Result<Option<FrameCompletion>> {
        self.0.poll()
    }

    pub(crate) fn is_poisoned(&self) -> bool {
        self.0.poison.is_some()
    }

    pub(crate) fn synchronize_idle(&self) -> Result<()> {
        self.0.synchronize_idle()
    }

    pub(crate) fn validate_peers_sleep(&mut self, level: SleepLevel) -> Result<()> {
        self.0.validate_peers_sleep(level)
    }

    pub(crate) fn sleep_peers(
        &mut self,
        level: SleepLevel,
        timeout: Duration,
    ) -> Result<SleepOutcome> {
        self.0.sleep_peers(level, timeout)
    }

    pub(crate) fn downgrade_peers(&mut self, timeout: Duration) -> Result<SleepOutcome> {
        self.0.downgrade_peers(timeout)
    }

    pub(crate) fn wake_peers(
        &mut self,
        current_level: SleepLevel,
        timeout: Duration,
    ) -> Result<WakeOutcome> {
        self.0.wake_peers(current_level, timeout)
    }

    pub fn close(&mut self) -> Shutdown {
        self.0.close()
    }
}

fn drain_peers_on_close(
    peers: &mut [Peer],
    watchdog: Option<&WatchdogState>,
) -> Result<()> {
    let mut first_error: Option<Error> = None;
    let mut sent = vec![false; peers.len()];
    for (peer, did_send) in peers.iter_mut().zip(&mut sent) {
        match peer
            .channel
            .nonblocking(false)
            .and_then(|()| peer.channel.send(DRAIN, &[]))
        {
            Ok(()) => {
                *did_send = true;
            }
            Err(error) => {
                first_error.get_or_insert(error);
            }
        }
        if let Some(watchdog) = watchdog {
            watchdog.record_progress();
        }
    }
    for (peer, did_send) in peers.iter_mut().zip(sent) {
        if !did_send {
            continue;
        }
        match peer.channel.receive(DRAINED) {
            Ok(bytes) if bytes.is_empty() => {}
            Ok(_) => {
                first_error.get_or_insert_with(|| invalid("unexpected rank drain payload"));
            }
            Err(error) => {
                first_error.get_or_insert(error);
            }
        }
        if let Some(watchdog) = watchdog {
            watchdog.record_progress();
        }
    }
    match first_error {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

impl<E: ParallelRankEngine> ParallelCoordinator<E> {
    fn outstanding(&self) -> usize {
        self.pending.len()
    }

    fn park(&self) -> bool {
        self.local.park()
    }

    fn manifest(&self) -> &ExecutionManifest {
        self.local.manifest()
    }

    #[inline]
    fn is_split_proposal(&self, graph: usize) -> bool {
        match self.local.split_proposal_flags() {
            Some(flags) => flags.get(graph).copied().unwrap_or(false),
            None => self
                .local
                .manifest()
                .graphs
                .get(graph)
                .is_some_and(|g| self.local.manifest().is_split_proposal(g)),
        }
    }

    fn can_submit(&self, grammar: bool) -> bool {
        self.poison.is_none()
            && self.shutdown.is_none()
            && protocol::can_submit_pending_with_flags(
                &self.pending,
                grammar,
                self.local.manifest(),
                self.local.split_proposal_flags(),
            )
            && self.local.can_submit(grammar)
    }

    fn can_submit_step(
        &self,
        graph: usize,
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> bool {
        let Some(descriptor) = self.local.manifest().graphs.get(graph) else {
            return false;
        };
        let barrier = requires_empty_queue
            || blocks_following
            || !descriptor.kind.pipelines()
            || self.is_split_proposal(graph);
        self.can_submit(barrier)
    }

    fn next_fence(&self) -> Result<Fence> {
        if let Some(error) = &self.poison {
            return Err(error.clone());
        }
        if self.shutdown.is_some() {
            return Err(invalid("tensor-parallel executor is closed"));
        }
        match self.pending.back() {
            Some(frame) if !frame.committed => Ok(Fence(frame.fence.0 + 1)),
            _ => self.local.next_fence(),
        }
    }

    fn submit(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        grammar: bool,
    ) -> Result<Option<Fence>> {
        if let Some(error) = &self.poison {
            return Err(error.clone());
        }
        if self.shutdown.is_some() {
            return Err(invalid("tensor-parallel executor is closed"));
        }
        let mut wd_guard =
            WatchdogCallGuard::enter(&self.watchdog_state, !self.pending.is_empty());
        let is_split_proposal = self.is_split_proposal(graph);
        let grammar = grammar || is_split_proposal;
        let barrier = grammar
            || !self
                .local
                .manifest()
                .graphs
                .get(graph)
                .is_some_and(|g| g.kind.pipelines());
        if !self.can_submit(barrier) { return Ok(None); }
        let Some(fence) = self.local.validate_submission(graph, uploads, grammar)? else {
            return Ok(None);
        };
        let queued = !self.pending.is_empty();
        self.pending.push_back(Pending {
            fence, graph, grammar, dispatched: Instant::now(), committed: false, queued,
            uploads: uploads.iter().map(|u| OwnedUpload {
                buffer: u.buffer.to_owned(), offset: u.offset, bytes: u.bytes.to_vec(),
            }).collect(),
            ready: vec![false; self.peers.len()],
            completions: (0..=self.peers.len()).map(|_| None).collect(),
        });
        let result = wire::prepare(self.local.manifest(), fence, graph, grammar, uploads, |tag, bytes| {
            for peer in &mut self.peers { peer.channel.send(tag, bytes)?; }
            Ok(())
        });
        if let Err(error) = result {
            self.poison = Some(error.clone());
            return Err(error);
        }
        self.watchdog_state.record_progress();
        wd_guard.keep_busy = true;
        Ok(Some(fence))
    }

    fn poll(&mut self) -> Result<Option<FrameCompletion>> {
        if let Some(error) = &self.poison {
            return Err(error.clone());
        }
        if self.shutdown.is_some() {
            return Err(invalid("tensor-parallel executor is closed"));
        }
        let mut wd_guard =
            WatchdogCallGuard::enter(&self.watchdog_state, !self.pending.is_empty());
        let outcome = match self.poll_ranks() {
            Ok(None) => Ok(None),
            Ok(Some(completion)) => {
                self.watchdog_state.record_progress();
                Ok(Some(completion))
            }
            Err(error) => {
                self.poison = Some(error.clone());
                Err(error)
            }
        };
        wd_guard.keep_busy = !self.pending.is_empty();
        outcome
    }

    fn poll_ranks(&mut self) -> Result<Option<FrameCompletion>> {
        if let Some((frame, elapsed)) = self.pending.iter().find_map(|frame| {
            let elapsed = frame.dispatched.elapsed();
            (elapsed > self.timeout).then_some((frame, elapsed))
        }) {
            return Err(invalid(protocol::format_completion_deadline_error(
                frame,
                self.local.manifest(),
                elapsed,
                self.pending.len(),
            )));
        }
        if let Some(completion) = self.local.poll()? {
            protocol::record_local_completion(&mut self.pending, completion)?;
            self.watchdog_state.record_progress();
        }
        for (index, peer) in self.peers.iter_mut().enumerate() {
            peer.channel.nonblocking(true)?;
            let result = (|| -> Result<()> {
                while let Some((tag, bytes)) = peer.channel.poll()? {
                    if tag == READY {
                        let (fence, graph) = read_identity(&bytes)?;
                        ready_frame(&mut self.pending, index, fence, graph)?;
                        self.watchdog_state.record_progress();
                    } else if tag == COMPLETE {
                        let mut reader = Reader(&bytes);
                        let fence = Fence(reader.number()? as u64);
                        let graph = reader.number()?;
                        let timing = wire::timing(&mut reader)?;
                        let proposal_confidence = wire::proposal_confidence(&mut reader, self.local.manifest().request_capacity(), self.local.manifest().completion_token_capacity)?;
                        let speculative_survival = wire::speculative_survival(&mut reader, self.local.manifest().request_capacity(), self.local.manifest().completion_token_capacity)?;
                        let completion_bytes = self.local.manifest().completion_bytes();
                        if reader.0.len() < completion_bytes {
                            return Err(invalid("rank completion size differs from its ABI"));
                        }
                        let record_bytes = reader.bytes(completion_bytes)?;
                        let is_split_proposal = match self.local.split_proposal_flags() {
                            Some(flags) => flags.get(graph).copied().unwrap_or(false),
                            None => self
                                .local
                                .manifest()
                                .graphs
                                .get(graph)
                                .is_some_and(|g| self.local.manifest().is_split_proposal(g)),
                        };
                        let packed_grammar_drafts = wire::packed_grammar_drafts(
                            &mut reader,
                            self.local.manifest(),
                            is_split_proposal,
                        )?;
                        let completion = FrameCompletion {
                            logprobs: None, prompt_logprobs: None, proposal_confidence, speculative_survival,
                            packed_grammar_drafts,
                            fence, graph_index: graph, timing,
                            records: super::transport::decode_frame_records(
                                is_split_proposal,
                                record_bytes,
                                fence,
                                self.local.manifest().request_capacity(),
                                self.local.manifest().completion_fields(),
                                self.local.manifest().completion_token_capacity,
                            )?,
                        };
                        protocol::record_peer_completion(&mut self.pending, index, completion)?;
                        self.watchdog_state.record_progress();
                    } else { return Err(invalid("unexpected rank message")); }
                }
                Ok(())
            })();
            peer.channel.nonblocking(false)?;
            result?;
        }
        for frame in &mut self.pending {
            if frame.committed { continue; }
            if !protocol::ready_to_commit(frame) { break; }
            let uploads = frame.uploads();
            if self.local.validate_submission(frame.graph, &uploads, frame.grammar)? != Some(frame.fence) {
                return Err(invalid("rank-zero reservation changed before commit"));
            }
            let payload = identity(frame.fence, frame.graph);
            protocol::commit_and_launch(
                &mut self.peers,
                |peer| peer.channel.send(COMMIT, &payload),
                || {
                    if self.local.submit(frame.graph, &uploads, frame.grammar)?
                        != Some(frame.fence)
                    {
                        return Err(invalid(
                            "rank-zero submission changed after coordinated validation",
                        ));
                    }
                    Ok(())
                },
            )?;
            frame.committed = true;
            self.watchdog_state.record_progress();
        }
        let Some(mut frame) = protocol::pop_completed_front(&mut self.pending) else {
            return Ok(None);
        };
        let mut root = frame.completions[0].take().unwrap();
        for (index, completion) in frame.completions.into_iter().skip(1).enumerate() {
            let completion = completion.unwrap();
            let agreement = if uses_speculative_agreement(&self.local.manifest().graphs[root.graph_index]) {
                agree_speculative
            } else { agree };
            agreement(&root, &completion).map_err(|error| invalid(format!("rank {}: {error}", index + 1)))?;
            root.timing.merge_rank(index + 1, completion.timing)?;
        }
        root.timing.queued = frame.queued;
        root.timing.wall_ns = frame.dispatched.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        Ok(Some(root))
    }

    fn synchronize_idle(&self) -> Result<()> {
        if !self.pending.is_empty() || self.local.outstanding() != 0 {
            return Err(invalid(
                "cannot synchronize parallel executor while frames are outstanding",
            ));
        }
        self.local.synchronize_idle()
    }

    /// Broadcast an idle control message to every peer and collect every reply within `timeout`.
    ///
    /// Transport/framing failures poison the coordinator. Recoverable peer rejections encoded in
    /// the reply body are returned without poisoning so callers can roll back or retry cleanly.
    fn exchange_idle_peers(
        &mut self,
        sync_local: bool,
        send_tag: u8,
        payload: &[u8],
        reply_tag: u8,
        timeout: Duration,
    ) -> Result<Vec<Vec<u8>>> {
        if let Some(error) = &self.poison {
            return Err(error.clone());
        }
        if !self.pending.is_empty() || self.local.outstanding() != 0 {
            return Err(invalid(
                "cannot run idle rank control while frames are outstanding",
            ));
        }
        if sync_local {
            self.local.synchronize_idle()?;
        }
        let deadline = Instant::now() + timeout.max(Duration::from_secs(1));
        let operation = (|| -> Result<Vec<Vec<u8>>> {
            for peer in &mut self.peers {
                peer.channel.nonblocking(false)?;
                peer.channel.send(send_tag, payload)?;
            }
            let mut replies = Vec::with_capacity(self.peers.len());
            for peer in &mut self.peers {
                let remaining = deadline
                    .checked_duration_since(Instant::now())
                    .ok_or_else(|| invalid("tensor-parallel control deadline expired"))?;
                replies.push(peer.channel.receive_with_timeout(reply_tag, remaining)?);
            }
            Ok(replies)
        })();
        match operation {
            Ok(replies) => Ok(replies),
            Err(error) => {
                self.poison = Some(error.clone());
                Err(error)
            }
        }
    }

    fn validate_peers_sleep(&mut self, level: SleepLevel) -> Result<()> {
        let replies = self.exchange_idle_peers(
            false,
            SLEEP,
            &[SLEEP_OP_VALIDATE, level.as_u8()],
            SLEPT,
            TIMEOUT,
        )?;
        let mut recoverable_err: Option<Error> = None;
        for (index, reply) in replies.iter().enumerate() {
            match decode_recoverable_status(index + 1, reply) {
                Ok(payload) => {
                    if let Err(err) = Reader(payload).end() {
                        self.poison = Some(err.clone());
                        return Err(err);
                    }
                }
                Err(err @ Error::Admission(_)) => {
                    if recoverable_err.is_none() {
                        recoverable_err = Some(err);
                    }
                }
                Err(err) => {
                    self.poison = Some(err.clone());
                    return Err(err);
                }
            }
        }
        if let Some(err) = recoverable_err {
            return Err(err);
        }
        Ok(())
    }

    fn sleep_peers(&mut self, level: SleepLevel, timeout: Duration) -> Result<SleepOutcome> {
        self.sleep_peers_inner(level, timeout, false, true)
    }

    /// Downgrade already-sleeping peers from level 1 to level 2 without ever invoking `wake_peers`
    /// on failure. If every peer rejects with a recoverable admission error, peers stay at level 1
    /// and the coordinator remains healthy; if any peer already dropped level-1 backups while
    /// another peer failed, poison the coordinator and fail closed.
    fn downgrade_peers(&mut self, timeout: Duration) -> Result<SleepOutcome> {
        self.sleep_peers_inner(SleepLevel::Level2, timeout, true, false)
    }

    fn sleep_peers_inner(
        &mut self,
        level: SleepLevel,
        timeout: Duration,
        is_downgrade: bool,
        allow_rollback: bool,
    ) -> Result<SleepOutcome> {
        let wait = timeout.saturating_add(SLEEP_TIMEOUT_PAD).max(TIMEOUT);
        let replies = self.exchange_idle_peers(
            !is_downgrade && allow_rollback,
            SLEEP,
            &[SLEEP_OP_EXECUTE, level.as_u8()],
            SLEPT,
            wait,
        )?;
        let mut reclaimed_bytes = 0u64;
        let mut kept_mapped_bytes = 0u64;
        let mut host_backup_bytes = 0u64;
        let mut recoverable_err: Option<Error> = None;
        let mut any_slept = false;
        for (index, reply) in replies.iter().enumerate() {
            match decode_recoverable_status(index + 1, reply) {
                Ok(payload) => {
                    any_slept = true;
                    let parsed = (|| -> Result<(u64, u64, u64)> {
                        let mut reader = Reader(payload);
                        let reclaimed = reader.number()? as u64;
                        let kept = reader.number()? as u64;
                        let backup = reader.number()? as u64;
                        reader.end()?;
                        Ok((reclaimed, kept, backup))
                    })();
                    match parsed {
                        Ok((reclaimed, kept, backup)) => {
                            reclaimed_bytes = reclaimed_bytes.saturating_add(reclaimed);
                            kept_mapped_bytes = kept_mapped_bytes.saturating_add(kept);
                            host_backup_bytes = host_backup_bytes.saturating_add(backup);
                        }
                        Err(err) => {
                            self.poison = Some(err.clone());
                            return Err(err);
                        }
                    }
                }
                Err(err @ Error::Admission(_)) => {
                    if recoverable_err.is_none() {
                        recoverable_err = Some(err);
                    }
                }
                Err(err) => {
                    self.poison = Some(err.clone());
                    return Err(err);
                }
            }
        }
        if let Some(err) = recoverable_err {
            if is_downgrade {
                if any_slept {
                    let split = invalid(format!(
                        "partial level-1 -> level-2 downgrade split peer ranks: {err}"
                    ));
                    self.poison = Some(split.clone());
                    return Err(split);
                }
                return Err(err);
            }
            if any_slept && allow_rollback {
                // Roll back peers that already slept so the cluster remains awake and consistent.
                if let Err(wake_err) = self.wake_peers_inner(None, WAKE_TIMEOUT) {
                    let fatal = invalid(format!(
                        "sleep rollback failed to wake already-sleeping peers: {wake_err}"
                    ));
                    self.poison = Some(fatal.clone());
                    return Err(fatal);
                }
            }
            return Err(err);
        }
        Ok(SleepOutcome {
            level: level.as_u8(),
            reclaimed_bytes,
            kept_mapped_bytes,
            host_backup_bytes,
        })
    }

    fn wake_peers(
        &mut self,
        current_level: SleepLevel,
        timeout: Duration,
    ) -> Result<WakeOutcome> {
        self.wake_peers_inner(Some(current_level), timeout)
    }

    fn wake_peers_inner(
        &mut self,
        rollback_level: Option<SleepLevel>,
        timeout: Duration,
    ) -> Result<WakeOutcome> {
        let wait = timeout.max(WAKE_TIMEOUT);
        let replies = self.exchange_idle_peers(false, WAKE, &[], WOKEN, wait)?;
        let mut restored_bytes = 0u64;
        let mut recoverable_err: Option<Error> = None;
        let mut any_woken = false;
        for (index, reply) in replies.iter().enumerate() {
            match decode_recoverable_status(index + 1, reply) {
                Ok(payload) => {
                    any_woken = true;
                    let parsed = (|| -> Result<u64> {
                        let mut reader = Reader(payload);
                        let restored = reader.number()? as u64;
                        reader.end()?;
                        Ok(restored)
                    })();
                    match parsed {
                        Ok(restored) => {
                            restored_bytes = restored_bytes.saturating_add(restored);
                        }
                        Err(err) => {
                            self.poison = Some(err.clone());
                            return Err(err);
                        }
                    }
                }
                Err(err @ Error::Admission(_)) => {
                    if recoverable_err.is_none() {
                        recoverable_err = Some(err);
                    }
                }
                Err(err) => {
                    self.poison = Some(err.clone());
                    return Err(err);
                }
            }
        }
        if let Some(err) = recoverable_err {
            if any_woken
                && let Some(level) = rollback_level
                && let Err(resleep_err) = self.sleep_peers_inner(level, WAKE_TIMEOUT, false, false)
            {
                let fatal = invalid(format!(
                    "wake rollback failed to re-sleep already-awake peers after peer rejected ({err}): {resleep_err}"
                ));
                self.poison = Some(fatal.clone());
                return Err(fatal);
            }
            return Err(err);
        }
        Ok(WakeOutcome { restored_bytes })
    }

    fn close(&mut self) -> Shutdown {
        if let Some(shutdown) = &self.shutdown {
            return shutdown.clone();
        }
        self.watchdog_state.begin_close();
        let pending_result = (|| -> Result<()> {
            while !self.pending.is_empty() {
                self.poll()?;
                std::thread::sleep(std::time::Duration::from_micros(50));
            }
            Ok(())
        })();
        self.watchdog_state.record_progress();
        let poison = self.poison.clone();
        // When no frame remains pending, send DRAIN to idle peers even on poisoned close so
        // healthy peers synchronize their local streams instead of hitting raw socket EOF,
        // while keeping local abandoned and withholding RELEASE to preserve FailureRetainsOwnership.
        let drain_result = match pending_result {
            Ok(()) => drain_peers_on_close(&mut self.peers, Some(&self.watchdog_state)),
            Err(error) => Err(error),
        };
        let result = match (poison, drain_result) {
            (Some(error), _) => Err(error),
            (None, other) => other,
        };
        self.watchdog_state.record_progress();
        let shutdown = match result {
            Err(error) => self.local.abandon(error),
            Ok(()) => self.local.close(),
        };
        if shutdown.drained {
            // All GPU streams have drained. A lost release can retain a peer's
            // owner, but cannot make any rank free resources still used by CUDA.
            for peer in &mut self.peers {
                let _ = peer.channel.send(RELEASE, &[]);
            }
        }
        for peer in &self.peers {
            let _ = peer.channel.stream.shutdown(std::net::Shutdown::Both);
        }
        drop(self.watchdog.take());
        self.shutdown = Some(shutdown.clone());
        shutdown
    }
}

impl<E: ParallelRankEngine> Drop for ParallelCoordinator<E> {
    fn drop(&mut self) {
        self.close();
    }
}

pub(super) fn agree(root: &FrameCompletion, peer: &FrameCompletion) -> Result<()> {
    if root.fence != peer.fence || root.graph_index != peer.graph_index {
        return Err(invalid("rank completion identity differs"));
    }
    if root.records.len() != peer.records.len() {
        return Err(invalid("rank completion record counts differ"));
    }
    match (&root.proposal_confidence, &peer.proposal_confidence) {
        (None, None) => {}
        (Some(root_values), Some(peer_values)) => {
            for (values, records) in [(root_values, &root.records), (peer_values, &peer.records)] {
                if values.len() != records.len() || values.iter().zip(records.iter()).any(|(row, record)|
                    record.vector.as_ref().is_none_or(|vector| row.len() + 1 != vector.tokens.len())) {
                    return Err(invalid("proposal confidence geometry differs from completion capacity"));
                }
            }
            // Only the root completion is returned to the shared scheduler.
            // Peer estimates do not select execution or enter the root's curve;
            // their floating-point agreement is not a control-plane invariant.
            // Validate every reported probability and keep exact request-state
            // agreement below, without requiring replicated arithmetic identity.
            for (row, (a, b)) in root_values.iter().zip(peer_values).enumerate() {
                for (draft, (&a, &b)) in a.iter().zip(b).enumerate() {
                    if !(0.0..=1.0).contains(&a) || !(0.0..=1.0).contains(&b) {
                        return Err(invalid(format!(
                            "tensor-parallel proposal confidence is invalid at row {row}, draft {draft}: root {a:?}, peer {b:?}; graph {}, fence {}",
                            root.graph_index, root.fence.0,
                        )));
                    }
                }
            }
        }
        _ => return Err(invalid("tensor-parallel proposal confidence presence differs")),
    }
    match (&root.speculative_survival, &peer.speculative_survival) {
        (None, None) => {}
        (Some(root_values), Some(peer_values)) => {
            super::validate_speculative_survival(root_values, &root.records)?;
            super::validate_speculative_survival(peer_values, &peer.records)?;
            if root_values.iter().flatten().zip(peer_values.iter().flatten())
                .any(|(a, b)| (*a == -1.0) != (*b == -1.0)) {
                return Err(invalid("tensor-parallel speculative survival observation extents differ"));
            }
        }
        _ => return Err(invalid("tensor-parallel speculative survival presence differs")),
    }
    for (lane, (a, b)) in root.records.iter().zip(peer.records.iter()).enumerate() {
        if a.generation != b.generation
            || a.submission_sequence != b.submission_sequence
            || a.consumed_tokens != b.consumed_tokens
            || a.error_code != b.error_code
            || !(a.status == b.status || a.status == 2 && b.status == 1)
        {
            return Err(invalid(format!(
                "tensor-parallel request epochs, consumption, or status differ at graph {}, fence {}, lane {lane}: root {a:?}, peer {b:?}",
                root.graph_index, root.fence.0,
            )));
        }
    }
    Ok(())
}

pub(super) fn uses_speculative_agreement(graph: &super::GraphDescriptor) -> bool {
    graph.kind == super::GraphKind::Speculative
        || (graph.kind == super::GraphKind::Mixed && graph.token_capacity > 1)
}

pub(super) fn agree_speculative(root: &FrameCompletion, peer: &FrameCompletion) -> Result<()> {
    agree(root, peer)?;
    if root.packed_grammar_drafts != peer.packed_grammar_drafts {
        return Err(invalid(format!(
            "tensor-parallel packed grammar drafts differ at graph {}, fence {}",
            root.graph_index, root.fence.0,
        )));
    }
    for (a, b) in root.records.iter().zip(peer.records.iter()) {
        // Inactive token/vector payload is undefined. Retain the base
        // transport agreement above, and compare only committed active values.
        if a.status == 0 && b.status == 0 { continue; }
        if a.generation != b.generation || a.submission_sequence != b.submission_sequence
            || a.consumed_tokens != b.consumed_tokens || a.generated_tokens != b.generated_tokens
            || a.token_id != b.token_id || a.status != b.status || a.error_code != b.error_code
            || a.reserved != b.reserved || a.vector != b.vector {
            return Err(invalid("speculative rank completion prefixes or committed state differ"));
        }
    }
    Ok(())
}

fn startup_message<E: ParallelRankEngine>(channel: &mut Channel, executor: &mut E, expected: u8) -> Result<Option<Vec<u8>>> {
    let (tag, bytes) = channel.wait(false)?;
    if tag == DRAIN && bytes.is_empty() {
        let shutdown = executor.close();
        if !shutdown.drained {
            return Err(shutdown.error.unwrap_or_else(|| invalid("startup rank did not drain")));
        }
        channel.send(DRAINED, &[])?;
        if !channel.receive(RELEASE)?.is_empty() {
            return Err(invalid("unexpected startup release payload"));
        }
        return Ok(None);
    }
    if tag != expected { return Err(invalid("unexpected startup rank command")); }
    Ok(Some(bytes))
}

fn serve_rank_loop<E: ParallelRankEngine>(
    executor: &mut E,
    channel: &mut Channel,
    leases: &mut crate::offload::PeerGraphLeases,
    watchdog_state: &Arc<WatchdogState>,
    timeout: Duration,
    sleep_controller: Option<&Arc<dyn SleepController>>,
) -> Result<()> {
    let mut prepared: Option<(Fence, usize, bool, Vec<OwnedUpload>)> = None;
    let mut ready_pending = false;
    let mut prepared_at: Option<Instant> = None;
    let mut started = VecDeque::new();
    loop {
        let active = executor.outstanding() != 0 || prepared.is_some();
        if active {
            watchdog_state.mark_busy();
        } else {
            watchdog_state.mark_idle();
        }
        channel.nonblocking(active)?;
        let message = if active { channel.poll()? } else { Some(channel.wait(true)?) };
        channel.nonblocking(false)?;
        if let Some((tag, bytes)) = message {
            if tag == DRAIN {
                watchdog_state.begin_close();
            } else if tag == SLEEP || tag == WAKE {
                // Sleep backup and level-2 disk reload can legitimately exceed the 150 s step
                // watchdog stall timeout; keep the watchdog idle across idle VMM transitions
                // while retaining peer-exit and active-step stall detection.
                watchdog_state.mark_idle();
                watchdog_state.record_progress();
            } else {
                watchdog_state.mark_busy();
                watchdog_state.record_progress();
            }
            match tag {
                DRAIN if bytes.is_empty() => {
                    if active { return Err(invalid("rank drain arrived with outstanding frames")); }
                    let shutdown = executor.close();
                    if !shutdown.drained {
                        return Err(shutdown.error.unwrap_or_else(|| invalid("rank did not drain")));
                    }
                    watchdog_state.record_progress();
                    channel.send(DRAINED, &[])?;
                    watchdog_state.record_progress();
                    if !channel.receive(RELEASE)?.is_empty() {
                        return Err(invalid("unexpected rank release payload"));
                    }
                    return Ok(());
                }
                PREPARE | PREPARE_MORE => {
                    if prepared.is_some() { return Err(invalid("rank already has a prepared frame")); }
                    let (fence, graph, grammar, owned) =
                        receive_prepare(channel, executor.manifest(), tag, bytes)?;
                    let uploads: Vec<_> = owned.iter().map(|upload| Upload {
                        buffer: &upload.buffer, offset: upload.offset, bytes: &upload.bytes,
                    }).collect();
                    if executor.validate_submission(graph, &uploads, grammar)? != Some(fence) {
                        return Err(invalid("rank submission sequence or capacity differs"));
                    }
                    prepared = Some((fence, graph, grammar, owned));
                    if leases.should_drain_for_offload() {
                        ready_pending = true;
                        prepared_at = None;
                    } else {
                        channel.send(READY, &identity(fence, graph))?;
                        prepared_at = Some(Instant::now());
                    }
                    watchdog_state.record_progress();
                }
                COMMIT => {
                    if ready_pending {
                        return Err(invalid("rank commit arrived before READY"));
                    }
                    let (fence, graph) = read_identity(&bytes)?;
                    prepared_at = None;
                    let (expected, expected_graph, grammar, owned) = prepared.take()
                        .ok_or_else(|| invalid("rank commit arrived without preparation"))?;
                    if fence != expected || graph != expected_graph {
                        return Err(invalid("rank commit identity differs"));
                    }
                    let uploads: Vec<_> = owned.iter().map(|upload| Upload {
                        buffer: &upload.buffer, offset: upload.offset, bytes: &upload.bytes,
                    }).collect();
                    let submitted = leases.with_submit_lease(
                        graph,
                        executor,
                        |executor| {
                            if executor.submit(graph, &uploads, grammar)? != Some(fence) {
                                return Err(invalid("rank lost its prepared submission"));
                            }
                            Ok(Some(fence))
                        },
                        |_| true,
                    )?;
                    debug_assert_eq!(submitted, Some(fence));
                    started.push_back(Instant::now());
                    watchdog_state.record_progress();
                }
                SLEEP => {
                    if active {
                        return Err(invalid("rank sleep arrived with outstanding frames"));
                    }
                    if bytes.len() != 2 {
                        return Err(invalid("invalid rank sleep payload"));
                    }
                    let op = bytes[0];
                    let level = SleepLevel::from_u8(bytes[1])?;
                    let Some(controller) = sleep_controller else {
                        let reply = encode_recoverable_error(&Error::admission(
                            crate::AdmissionError::Invalid,
                            "peer rank has no VMM sleep controller",
                        ));
                        channel.send(SLEPT, &reply)?;
                        watchdog_state.record_progress();
                        continue;
                    };
                    match op {
                        SLEEP_OP_VALIDATE => {
                            let reply = match controller.validate(level) {
                                Ok(()) => vec![REPLY_OK],
                                Err(err) if matches!(err, Error::Admission(_)) => {
                                    encode_recoverable_error(&err)
                                }
                                Err(err) => return Err(err),
                            };
                            channel.send(SLEPT, &reply)?;
                        }
                        SLEEP_OP_EXECUTE => {
                            executor.synchronize_idle()?;
                            let reply = match controller.sleep(level) {
                                Ok(outcome) => {
                                    let mut out = Vec::with_capacity(25);
                                    out.push(REPLY_OK);
                                    number(&mut out, outcome.reclaimed_bytes as usize);
                                    number(&mut out, outcome.kept_mapped_bytes as usize);
                                    number(&mut out, outcome.host_backup_bytes as usize);
                                    out
                                }
                                Err(err) if matches!(err, Error::Admission(_)) => {
                                    encode_recoverable_error(&err)
                                }
                                Err(err) => return Err(err),
                            };
                            channel.send(SLEPT, &reply)?;
                        }
                        _ => return Err(invalid("invalid rank sleep operation")),
                    }
                    watchdog_state.record_progress();
                }
                WAKE if bytes.is_empty() => {
                    if active {
                        return Err(invalid("rank wake arrived with outstanding frames"));
                    }
                    let Some(controller) = sleep_controller else {
                        let reply = encode_recoverable_error(&Error::admission(
                            crate::AdmissionError::Invalid,
                            "peer rank has no VMM sleep controller",
                        ));
                        channel.send(WOKEN, &reply)?;
                        watchdog_state.record_progress();
                        continue;
                    };
                    let reply = match controller.wake() {
                        Ok(outcome) => {
                            let mut out = Vec::with_capacity(9);
                            out.push(REPLY_OK);
                            number(&mut out, outcome.restored_bytes as usize);
                            out
                        }
                        Err(err) if matches!(err, Error::Admission(_)) => {
                            encode_recoverable_error(&err)
                        }
                        Err(err) => return Err(err),
                    };
                    channel.send(WOKEN, &reply)?;
                    watchdog_state.record_progress();
                }
                _ => return Err(invalid("unexpected rank command")),
            }
        }
        if let Some(completed) = executor.poll()? {
            leases.release_through(completed.fence);
            started.pop_front();
            channel.send(COMPLETE, &completion(&completed))?;
            watchdog_state.record_progress();
        }
        if ready_pending && !leases.should_drain_for_offload() {
            if let Some((fence, graph, _, _)) = prepared.as_ref() {
                channel.send(READY, &identity(*fence, *graph))?;
                prepared_at = Some(Instant::now());
                watchdog_state.record_progress();
            }
            ready_pending = false;
        }
        if prepared_at.is_some_and(|time| time.elapsed() > timeout) {
            return Err(invalid("rank commit deadline expired after preparation"));
        }
        if started.front().is_some_and(|time| time.elapsed() > timeout) {
            return Err(invalid("rank graph completion deadline expired"));
        }
        // A peer waiting only on its own running frame (or draining active frames
        // before sending READY for an offload turn) parks on it; a ready frame waits
        // for rank zero's commit over the socket, which cannot end a park. The yield keeps
        // the old loop's cooperative handoff after either.
        if executor.outstanding() != 0 || prepared.is_some() {
            watchdog_state.mark_busy();
            if prepared.is_none() || ready_pending { executor.park(); }
            std::thread::yield_now();
        }
    }
}

/// Run a peer's native control loop until coordinated drain and release.
///
/// # Safety
/// The caller retains all graph owners and b12x IPC mappings when drained is
/// false. A failed collective requires coordinated process termination before
/// reclaiming those resources; this function never synchronizes a stranded graph.
pub unsafe fn serve_rank(
    manifest: ExecutionManifest,
    socket: RankStream,
    rank: usize,
    world: usize,
) -> Shutdown {
    unsafe { serve_rank_with_sleep(manifest, socket, rank, world, None) }
}

/// Run a peer's native control loop with optional VMM sleep/wake control.
///
/// # Safety
/// Same ownership and drain obligations as [`serve_rank`].
pub unsafe fn serve_rank_with_sleep(
    manifest: ExecutionManifest,
    socket: RankStream,
    rank: usize,
    world: usize,
    sleep_controller: Option<Arc<dyn SleepController>>,
) -> Shutdown {
    if !manifest.persistent_workers.is_empty() {
        return Shutdown {
            drained: true,
            error: Some(invalid(
                "persistent workers are only supported on single-rank cores",
            )),
        };
    }
    if let Err(error) = manifest.validate().and_then(|_| wire::validate_completion_packet(&manifest)) {
        return Shutdown { drained: true, error: Some(error) };
    }
    let leases = crate::offload::PeerGraphLeases::new(
        manifest.offload.as_ref().and_then(|b| b.copy_gate()),
        manifest.peer_copy_graphs.clone(),
    );
    let mut executor = match unsafe { GraphExecutor::new_unstarted(manifest) } {
        Ok(executor) => executor,
        Err(error) => {
            return Shutdown {
                drained: true,
                error: Some(error),
            };
        }
    };
    executor.copy_logprobs = false;
    serve_rank_with_controller(socket, rank, world, leases, executor, sleep_controller)
}

#[cfg(test)]
fn serve_rank_with<E: ParallelRankEngine>(
    socket: RankStream,
    rank: usize,
    world: usize,
    leases: crate::offload::PeerGraphLeases,
    executor: E,
) -> Shutdown {
    serve_rank_with_controller(socket, rank, world, leases, executor, None)
}

fn serve_rank_with_controller<E: ParallelRankEngine>(
    socket: RankStream,
    rank: usize,
    world: usize,
    leases: crate::offload::PeerGraphLeases,
    executor: E,
    sleep_controller: Option<Arc<dyn SleepController>>,
) -> Shutdown {
    // Rebind in original serve_rank declaration order so local-variable LIFO drop
    // guarantees executor always drops before leases on return, error, or unwind.
    let mut leases = leases;
    let mut executor = executor;
    let watchdog_state = Arc::new(WatchdogState::new());
    let mut watchdog: Option<RankWedgeWatchdog> = None;
    let result = (|| -> Result<()> {
        if world < 2 || !(1..world).contains(&rank) {
            return Err(invalid("invalid tensor-parallel peer identity"));
        }
        let mut channel = Channel::new(socket)?;
        let result = (|| -> Result<()> {
            let mut hello = Vec::new();
            number(&mut hello, rank);
            number(&mut hello, world);
            hello.extend(layout(executor.manifest()));
            channel.send(HELLO, &hello)?;
            for index in executor.manifest().referenced_tuning_graphs() {
                let Some(bytes) = startup_message(&mut channel, &mut executor, TUNE)? else { return Ok(()); };
                let mut reader = Reader(&bytes);
                if reader.number()? != index { return Err(invalid("rank startup tuning order differs")); }
                reader.end()?;
                let mut reply = bytes;
                if let Err(error) = executor.run_tuning_graph(index) {
                    reply.extend(error.to_string().as_bytes());
                }
                channel.send(TUNED, &reply)?;
            }
            let Some(ready) = startup_message(&mut channel, &mut executor, READY)? else { return Ok(()); };
            if !ready.is_empty() {
                return Err(invalid("unexpected coordinator readiness payload"));
            }
            executor.finish_startup()?;
            channel.send(STARTED, &[])?;
            watchdog = Some(RankWedgeWatchdog::spawn(
                "flare-peer-wd",
                || false,
                Arc::clone(&watchdog_state),
                TIMEOUT + WATCHDOG_GRACE,
                WATCHDOG_GRACE,
                WATCHDOG_POLL,
                move |reason| {
                    eprintln!(
                        "tensor-parallel peer rank {rank} wedged ({reason:?}); terminating the CUDA process",
                    );
                    std::process::abort();
                },
            )?);
            serve_rank_loop(
                &mut executor,
                &mut channel,
                &mut leases,
                &watchdog_state,
                TIMEOUT,
                sleep_controller.as_ref(),
            )
        })();
        if let Err(error) = &result {
            watchdog_state.begin_close();
            let _ = channel.nonblocking(false);
            let _ = channel.send(FAILED, error.to_string().as_bytes());
        }
        result
    })();
    watchdog_state.begin_close();
    let shutdown = match result {
        Ok(()) => executor.close(),
        Err(error) => executor.abandon(error),
    };
    leases.finish_shutdown(&shutdown);
    drop(watchdog.take());
    shutdown
}

#[cfg(test)]
mod split_proposal_parallel_tests {
    use super::*;
    use crate::execution::{
        BufferDescriptor, COMPLETION_METADATA_FIELDS, CompletionRecord, Dtype, ExecutionTiming,
        GraphDescriptor, GraphKind, SamplingMode, manifest::PACKED_GRAMMAR_DRAFTS,
    };

    struct LocalSplitEngine {
        manifest: ExecutionManifest,
        split_proposal_graphs: Vec<bool>,
        next_fence: u64,
        in_flight: VecDeque<(Fence, usize, bool)>,
        completed: VecDeque<FrameCompletion>,
        drafts: Option<Vec<Vec<i32>>>,
    }

    impl LocalSplitEngine {
        fn new(manifest: ExecutionManifest, drafts: Option<Vec<Vec<i32>>>) -> Self {
            let split_proposal_graphs = manifest.split_proposal_flags();
            Self {
                manifest,
                split_proposal_graphs,
                next_fence: 1,
                in_flight: VecDeque::new(),
                completed: VecDeque::new(),
                drafts,
            }
        }
    }

    impl ParallelRankEngine for LocalSplitEngine {
        fn manifest(&self) -> &ExecutionManifest {
            &self.manifest
        }
        fn split_proposal_flags(&self) -> Option<&[bool]> {
            Some(&self.split_proposal_graphs)
        }
        fn outstanding(&self) -> usize {
            self.in_flight.len()
        }
        fn park(&self) -> bool {
            false
        }
        fn can_submit(&self, grammar: bool) -> bool {
            self.in_flight.len() < 2
                && (!grammar || self.in_flight.is_empty())
                && !self.in_flight.iter().any(|(_, _, blocks)| *blocks)
        }
        fn next_fence(&self) -> Result<Fence> {
            Ok(Fence(self.next_fence))
        }
        fn validate_submission(
            &mut self,
            graph: usize,
            _uploads: &[Upload<'_>],
            grammar: bool,
        ) -> Result<Option<Fence>> {
            let barrier = grammar
                || !self.manifest.graphs[graph].kind.pipelines()
                || self.split_proposal_graphs[graph];
            if !self.can_submit(barrier) {
                return Ok(None);
            }
            Ok(Some(Fence(self.next_fence)))
        }
        fn submit(
            &mut self,
            graph: usize,
            _uploads: &[Upload<'_>],
            grammar: bool,
        ) -> Result<Option<Fence>> {
            let barrier = grammar
                || !self.manifest.graphs[graph].kind.pipelines()
                || self.split_proposal_graphs[graph];
            if !self.can_submit(barrier) {
                return Ok(None);
            }
            let fence = Fence(self.next_fence);
            self.next_fence += 1;
            self.in_flight.push_back((fence, graph, barrier));
            let is_prop = self.split_proposal_graphs[graph];
            let req_cap = self.manifest.request_capacity();
            let token_cap = self.manifest.completion_token_capacity;
            self.completed.push_back(FrameCompletion {
                fence,
                graph_index: graph,
                timing: ExecutionTiming {
                    gpu_ns: [Some(120), None, None, None, None, None, None, None, None, None, None, None, None, None, None, None],
                    readiness: None,
                    wall_ns: 250,
                    queued: false,
                },
                records: vec![CompletionRecord::idle(token_cap); req_cap].into(),
                logprobs: None,
                prompt_logprobs: None,
                proposal_confidence: None,
                speculative_survival: None,
                packed_grammar_drafts: if is_prop { self.drafts.clone() } else { None },
            });
            Ok(Some(fence))
        }
        fn poll(&mut self) -> Result<Option<FrameCompletion>> {
            if self.in_flight.pop_front().is_some() {
                Ok(self.completed.pop_front())
            } else {
                Ok(None)
            }
        }
        fn close(&mut self) -> Shutdown {
            Shutdown {
                drained: true,
                error: None,
            }
        }
        fn abandon(&mut self, error: Error) -> Shutdown {
            Shutdown {
                drained: false,
                error: Some(error),
            }
        }
    }

    fn split_parallel_manifest() -> ExecutionManifest {
        let mut manifest = crate::execution::tests::manifest();
        manifest.completion_token_capacity = 8;
        manifest.max_active = 4;
        let req_cap = manifest.request_capacity();
        let fields = COMPLETION_METADATA_FIELDS + 8;
        let comp = manifest
            .buffers
            .iter_mut()
            .find(|b| b.name == "completion_records")
            .unwrap();
        comp.shape = vec![2, req_cap, fields];
        comp.strides = vec![req_cap * fields, fields, 1];
        comp.nbytes = 2 * req_cap * fields * 8;
        manifest.buffers.push(BufferDescriptor {
            name: PACKED_GRAMMAR_DRAFTS.into(),
            address: 0x5000_0000,
            nbytes: 2 * 7 * 4,
            dtype: Dtype::Int32,
            shape: vec![2, 7],
            strides: vec![7, 1],
        });
        let base_inputs = manifest.graphs[0].input_bindings.clone();
        let make = |name: &str, kind: GraphKind, tokens: usize, packed: usize, drafts: usize, conf: usize, handle: usize| {
            GraphDescriptor {
                name: name.into(),
                kind,
                sampling_mode: SamplingMode::General,
                handle,
                batch_capacity: 2,
                token_capacity: tokens,
                packed_token_capacity: packed,
                prefill_capacity: 0,
                draft_tokens: drafts,
                confidence_width: conf,
                estimated_duration_ns: 0,
                input_bindings: base_inputs.clone(),
                tuned_bindings: vec![],
            }
        };
        manifest.graphs = vec![
            make("decode2", GraphKind::Decode, 1, 0, 0, 0, 1),
            make("packed-proposal2x8-drafts7", GraphKind::Speculative, 8, 2, 7, 7, 2),
            make("packed-verify2x8-drafts7-tokens16", GraphKind::Speculative, 8, 16, 7, 0, 3),
        ];
        manifest
    }

    fn idle_completion(
        manifest: &ExecutionManifest,
        fence: Fence,
        graph_index: usize,
        drafts: Option<Vec<Vec<i32>>>,
    ) -> FrameCompletion {
        FrameCompletion {
            fence,
            graph_index,
            timing: ExecutionTiming {
                gpu_ns: [Some(120), None, None, None, None, None, None, None, None, None, None, None, None, None, None, None],
                readiness: None,
                wall_ns: 250,
                queued: false,
            },
            records: vec![
                CompletionRecord::idle(manifest.completion_token_capacity);
                manifest.request_capacity()
            ]
            .into(),
            logprobs: None,
            prompt_logprobs: None,
            proposal_confidence: None,
            speculative_survival: None,
            packed_grammar_drafts: drafts,
        }
    }

    #[test]
    fn agree_speculative_requires_exact_packed_grammar_drafts_even_for_idle_records() {
        let manifest = split_parallel_manifest();
        let drafts = vec![vec![1, 2, 3, -1, -1, -1, -1], vec![4, 5, 6, 7, -1, -1, -1]];
        let root = idle_completion(&manifest, Fence(1), 1, Some(drafts.clone()));
        let same = idle_completion(&manifest, Fence(1), 1, Some(drafts.clone()));
        agree_speculative(&root, &same).unwrap();

        let missing = idle_completion(&manifest, Fence(1), 1, None);
        assert!(
            agree_speculative(&root, &missing)
                .unwrap_err()
                .to_string()
                .contains("packed grammar drafts differ")
        );

        let mut changed = drafts;
        changed[1][2] = 999;
        let divergent = idle_completion(&manifest, Fence(1), 1, Some(changed));
        assert!(
            agree_speculative(&root, &divergent)
                .unwrap_err()
                .to_string()
                .contains("packed grammar drafts differ")
        );
    }

    #[test]
    fn parallel_coordinator_enforces_split_proposal_barriers_and_decodes_wire_drafts() {
        let manifest = split_parallel_manifest();
        let drafts = vec![vec![10, 11, 12, -1, -1, -1, -1], vec![20, 21, -1, -1, -1, -1, -1]];
        let (root_stream, peer_stream) = crate::execution::rank_stream::test_pair().unwrap();
        let mut peer_chan = Channel::new(peer_stream).unwrap();
        let mut coord = ParallelCoordinator {
            local: LocalSplitEngine::new(manifest.clone(), Some(drafts.clone())),
            peers: vec![Peer {
                channel: Channel::new(root_stream).unwrap(),
            }],
            pending: VecDeque::with_capacity(2),
            watchdog_state: Arc::new(WatchdogState::new()),
            watchdog: None,
            poison: None,
            shutdown: None,
            timeout: Duration::from_secs(5),
        };

        // Submit pipelined Decode (frame 1).
        assert_eq!(coord.submit(0, &[], false).unwrap(), Some(Fence(1)));
        let (tag, _) = peer_chan.wait(false).unwrap();
        assert_eq!(tag, PREPARE);
        peer_chan.send(READY, &identity(Fence(1), 0)).unwrap();
        assert!(coord.poll().unwrap().is_none());
        let (tag, _) = peer_chan.wait(false).unwrap();
        assert_eq!(tag, COMMIT);
        assert!(coord.pending[0].committed);

        // While Decode is still pending on peer, SplitProposal (graph 1) must be refused.
        assert!(!coord.can_submit_step(1, false, false));
        assert_eq!(coord.submit(1, &[], false).unwrap(), None);
        assert!(coord.poison.is_none());

        // Complete Decode on peer.
        let done1 = idle_completion(&manifest, Fence(1), 0, None);
        peer_chan.send(COMPLETE, &wire::completion(&done1)).unwrap();
        let completed1 = coord.poll().unwrap().expect("frame 1 must complete");
        assert_eq!(completed1.fence, Fence(1));

        // Now submit SplitProposal (graph 1) with grammar=false: coordinator upgrades grammar=true
        // in Pending and PREPARE, blocking verify (graph 2) until SplitProposal drains.
        assert!(coord.can_submit_step(1, false, false));
        assert_eq!(coord.submit(1, &[], false).unwrap(), Some(Fence(2)));
        assert!(coord.pending[0].grammar);
        let (tag, prep_bytes) = peer_chan.wait(false).unwrap();
        assert_eq!(tag, PREPARE);
        let mut prep_reader = Reader(&prep_bytes);
        assert_eq!(prep_reader.number().unwrap(), 2);
        assert_eq!(prep_reader.number().unwrap(), 1);
        assert_eq!(prep_reader.number().unwrap(), 1, "SplitProposal PREPARE must set barrier=1");
        peer_chan.send(READY, &identity(Fence(2), 1)).unwrap();
        assert!(coord.poll().unwrap().is_none());
        let (tag, _) = peer_chan.wait(false).unwrap();
        assert_eq!(tag, COMMIT);

        // While SplitProposal is in flight on peer, verify (graph 2) cannot be submitted.
        assert!(!coord.can_submit_step(2, false, false));
        assert_eq!(coord.submit(2, &[], false).unwrap(), None);
        assert!(coord.poison.is_none());

        // Peer sends matching packed_grammar_drafts over wire: poll_ranks decodes and accepts.
        let done2 = idle_completion(&manifest, Fence(2), 1, Some(drafts.clone()));
        peer_chan.send(COMPLETE, &wire::completion(&done2)).unwrap();
        let completed2 = coord.poll().unwrap().expect("frame 2 must complete");
        assert_eq!(completed2.fence, Fence(2));
        assert_eq!(completed2.packed_grammar_drafts, Some(drafts.clone()));

        // Submit SplitProposal (frame 3) and send divergent drafts from peer: must reject!
        assert_eq!(coord.submit(1, &[], false).unwrap(), Some(Fence(3)));
        let (tag, _) = peer_chan.wait(false).unwrap();
        assert_eq!(tag, PREPARE);
        peer_chan.send(READY, &identity(Fence(3), 1)).unwrap();
        assert!(coord.poll().unwrap().is_none());
        let (tag, _) = peer_chan.wait(false).unwrap();
        assert_eq!(tag, COMMIT);
        let mut bad_drafts = drafts;
        bad_drafts[0][0] = 777;
        let done3 = idle_completion(&manifest, Fence(3), 1, Some(bad_drafts));
        peer_chan.send(COMPLETE, &wire::completion(&done3)).unwrap();
        let err = coord.poll().unwrap_err().to_string();
        assert!(err.contains("packed grammar drafts differ"), "{err}");
        assert!(coord.poison.is_some());
        drop(peer_chan);
        let _ = coord.close();
    }
}

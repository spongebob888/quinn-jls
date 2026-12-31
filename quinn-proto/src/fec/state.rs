//! ShadowQUIC FEC state machine, independent of packet acknowledgment and congestion state.

use std::{collections::VecDeque, ops::Index};

use bytes::{Bytes, BytesMut};

use crate::{Instant, TransportError, frame::StreamMeta};

use super::{
    codec,
    config::{DirectionalConfig, FecConfig},
    frame::{MAX_FEC_BLOCK, RepairSymbol, SourceSymbolId},
};

pub(super) const BLOCK_ID_MODULUS: u64 = MAX_FEC_BLOCK + 1;
pub(super) const HALF_BLOCK_ID_RANGE: u64 = BLOCK_ID_MODULUS / 2;
pub(super) const MAX_BLOCKS: usize = 32;
pub(super) const MAX_METADATA: usize = 256;
pub(super) const MAX_BYTES: usize = 4 * 1024 * 1024;
const MAX_WORK: usize = 128 * 1024 * 1024;
const SOURCE_OVERHEAD: usize = 64;
const REPAIR_OVERHEAD: usize = 128;
const MAX_POOLED_SOURCE_VECS: usize = 4;

/// Statistics for FEC traffic and recovery, not network packet acknowledgments.
#[derive(Default, Debug, Clone, Copy)]
#[non_exhaustive]
pub struct FecStats {
    /// Protected source symbols sent.
    pub sources_tx: u64,
    /// Source markers received over the network.
    pub sources_rx: u64,
    /// Repair symbols sent.
    pub repairs_tx: u64,
    /// Repair symbols received over the network.
    pub repairs_rx: u64,
    /// Missing source symbols reconstructed.
    pub recovered: u64,
    /// Blocks retired without all sources or sufficient independent repairs.
    pub failed_blocks: u64,
    /// Blocks/repairs discarded because of resource or lifetime limits.
    pub evicted: u64,
}

/// Compact sorted map of received repair symbols `(row_index, payload)` for a single block.
/// Avoids `BTreeMap` heap node allocations while preserving sorted `u8` row iteration.
#[derive(Default)]
pub(super) struct RepairList {
    entries: Vec<(u8, Bytes)>,
}

impl RepairList {
    #[inline]
    fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    fn get(&self, index: &u8) -> Option<&Bytes> {
        let pos = self.entries.binary_search_by_key(index, |(r, _)| *r).ok()?;
        Some(&self.entries[pos].1)
    }

    fn insert(&mut self, index: u8, data: Bytes) {
        if self.entries.last().is_none_or(|(last, _)| *last < index) {
            self.entries.push((index, data));
            return;
        }
        match self.entries.binary_search_by_key(&index, |(r, _)| *r) {
            Ok(pos) => self.entries[pos].1 = data,
            Err(pos) => self.entries.insert(pos, (index, data)),
        }
    }

    #[inline]
    pub(super) fn values(&self) -> impl Iterator<Item = &Bytes> {
        self.entries.iter().map(|(_, b)| b)
    }

    #[inline]
    fn iter(&self) -> impl Iterator<Item = (&u8, &Bytes)> {
        self.entries.iter().map(|(r, b)| (r, b))
    }
}

pub(super) struct ReceiveBlock {
    deadline: Instant,
    // Budget charge for the block, source slots, and stored symbols.
    pub(super) bytes: usize,
    pub(super) sources: Vec<Option<Bytes>>,
    present_sources: usize,
    highest_source: Option<u64>,
    repair_bound: Option<u64>,
    k_eff: Option<usize>,
    min_repair_width: Option<usize>,
    pub(super) repairs: RepairList,
}

impl ReceiveBlock {
    #[inline]
    pub(super) fn repair_width(&self) -> Option<usize> {
        self.min_repair_width
    }
}

/// Contiguous sorted ledger of active receive blocks (bounded by `MAX_BLOCKS = 32`).
#[derive(Default)]
pub(super) struct ReceiveLedger {
    entries: VecDeque<(u64, ReceiveBlock)>,
}

impl ReceiveLedger {
    #[inline]
    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn find_index(&self, id: u64) -> Result<usize, usize> {
        if let Some((last_id, _)) = self.entries.back() {
            if id > *last_id {
                return Err(self.entries.len());
            }
            if id == *last_id {
                return Ok(self.entries.len() - 1);
            }
        }
        if let Some((first_id, _)) = self.entries.front() {
            if id < *first_id {
                return Err(0);
            }
            if id == *first_id {
                return Ok(0);
            }
        }
        let (a, b) = self.entries.as_slices();
        if let Some((last_a, _)) = a.last()
            && id <= *last_a
        {
            return a.binary_search_by_key(&id, |(k, _)| *k);
        }
        match b.binary_search_by_key(&id, |(k, _)| *k) {
            Ok(idx) => Ok(a.len() + idx),
            Err(idx) => Err(a.len() + idx),
        }
    }

    #[inline]
    pub(super) fn contains_key(&self, id: &u64) -> bool {
        self.find_index(*id).is_ok()
    }

    #[inline]
    fn get(&self, id: &u64) -> Option<&ReceiveBlock> {
        let idx = self.find_index(*id).ok()?;
        Some(&self.entries[idx].1)
    }

    #[inline]
    fn get_mut(&mut self, id: &u64) -> Option<&mut ReceiveBlock> {
        let idx = self.find_index(*id).ok()?;
        Some(&mut self.entries[idx].1)
    }

    fn or_insert_with(&mut self, id: u64, f: impl FnOnce() -> ReceiveBlock) -> &mut ReceiveBlock {
        match self.find_index(id) {
            Ok(idx) => &mut self.entries[idx].1,
            Err(pos) => {
                let block = f();
                if pos == self.entries.len() {
                    self.entries.push_back((id, block));
                } else if pos == 0 {
                    self.entries.push_front((id, block));
                } else {
                    self.entries.insert(pos, (id, block));
                }
                &mut self.entries[pos].1
            }
        }
    }

    fn remove(&mut self, id: &u64) -> Option<ReceiveBlock> {
        let idx = self.find_index(*id).ok()?;
        if idx == 0 {
            self.entries.pop_front().map(|(_, b)| b)
        } else if idx + 1 == self.entries.len() {
            self.entries.pop_back().map(|(_, b)| b)
        } else {
            self.entries.remove(idx).map(|(_, b)| b)
        }
    }

    #[inline]
    pub(super) fn values(&self) -> impl Iterator<Item = &ReceiveBlock> {
        self.entries.iter().map(|(_, b)| b)
    }

    #[inline]
    fn iter(&self) -> impl Iterator<Item = (&u64, &ReceiveBlock)> {
        self.entries.iter().map(|(k, b)| (k, b))
    }
}

impl Index<&u64> for ReceiveLedger {
    type Output = ReceiveBlock;

    fn index(&self, id: &u64) -> &Self::Output {
        self.get(id).expect("ReceiveBlock not found")
    }
}

pub(super) struct SentBlock {
    deadline: Instant,
    // Largest peer packet number received when the first repair was sent.
    feedback_after: Option<u64>,
    pub(super) streams: Vec<StreamMeta>,
}

impl SentBlock {
    fn bytes(&self) -> usize {
        128 + self.streams.capacity() * size_of::<StreamMeta>()
    }
}

/// Monotonic ring-backed ledger of sealed transmit blocks (bounded by `MAX_METADATA = 256`).
/// Gives $O(1)$ front expiration, $O(1)$ minimum deadline lookup, and $O(1)$ back lookup on send.
#[derive(Default)]
pub(super) struct SentLedger {
    entries: VecDeque<(u64, SentBlock)>,
}

impl SentLedger {
    #[inline]
    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }

    fn find_index(&self, id: u64) -> Result<usize, usize> {
        if let Some((last_id, _)) = self.entries.back() {
            if id > *last_id {
                return Err(self.entries.len());
            }
            if id == *last_id {
                return Ok(self.entries.len() - 1);
            }
        }
        if let Some((first_id, _)) = self.entries.front() {
            if id < *first_id {
                return Err(0);
            }
            if id == *first_id {
                return Ok(0);
            }
        }
        let (a, b) = self.entries.as_slices();
        if let Some((last_a, _)) = a.last()
            && id <= *last_a
        {
            return a.binary_search_by_key(&id, |(k, _)| *k);
        }
        match b.binary_search_by_key(&id, |(k, _)| *k) {
            Ok(idx) => Ok(a.len() + idx),
            Err(idx) => Err(a.len() + idx),
        }
    }

    #[cfg(test)]
    pub(super) fn contains_key(&self, id: &u64) -> bool {
        self.find_index(*id).is_ok()
    }

    #[inline]
    fn get(&self, id: &u64) -> Option<&SentBlock> {
        let idx = self.find_index(*id).ok()?;
        Some(&self.entries[idx].1)
    }

    #[inline]
    fn get_mut(&mut self, id: &u64) -> Option<&mut SentBlock> {
        let idx = self.find_index(*id).ok()?;
        Some(&mut self.entries[idx].1)
    }

    fn insert(&mut self, id: u64, block: SentBlock) {
        match self.find_index(id) {
            Ok(idx) => self.entries[idx].1 = block,
            Err(pos) => {
                if pos == self.entries.len() {
                    self.entries.push_back((id, block));
                } else {
                    self.entries.insert(pos, (id, block));
                }
            }
        }
    }

    #[inline]
    fn pop_first(&mut self) -> Option<(u64, SentBlock)> {
        self.entries.pop_front()
    }

    fn remove(&mut self, id: &u64) -> Option<SentBlock> {
        let idx = self.find_index(*id).ok()?;
        if idx == 0 {
            self.entries.pop_front().map(|(_, b)| b)
        } else if idx + 1 == self.entries.len() {
            self.entries.pop_back().map(|(_, b)| b)
        } else {
            self.entries.remove(idx).map(|(_, b)| b)
        }
    }

    #[inline]
    fn front_deadline(&self) -> Option<Instant> {
        self.entries.front().map(|(_, b)| b.deadline)
    }

    #[inline]
    fn expire_before(&mut self, now: Instant, retained_bytes: &mut usize) {
        // Deadlines are assigned monotonically (`now + config.lifetime()`).
        while self.entries.front().is_some_and(|(_, b)| b.deadline <= now) {
            let (_, expired) = self.entries.pop_front().unwrap();
            *retained_bytes -= expired.bytes();
        }
    }

    #[cfg(test)]
    pub(super) fn values(&self) -> impl Iterator<Item = &SentBlock> {
        self.entries.iter().map(|(_, b)| b)
    }
}

/// Zero-node-allocation sorted ring set of recently retired receive block IDs (`<= MAX_METADATA`).
#[derive(Default)]
pub(super) struct RetiredSet {
    entries: VecDeque<u64>,
}

impl RetiredSet {
    #[inline]
    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub(super) fn contains(&self, id: &u64) -> bool {
        let target = *id;
        if let Some(&last) = self.entries.back() {
            if target > last {
                return false;
            }
            if target == last {
                return true;
            }
        } else {
            return false;
        }
        if let Some(&first) = self.entries.front() {
            if target < first {
                return false;
            }
            if target == first {
                return true;
            }
        }
        let (a, b) = self.entries.as_slices();
        if a.last().is_some_and(|&last_a| target <= last_a) {
            a.binary_search(&target).is_ok()
        } else {
            b.binary_search(&target).is_ok()
        }
    }

    fn insert(&mut self, id: u64) {
        if let Some(&last) = self.entries.back() {
            if id > last {
                self.entries.push_back(id);
                return;
            }
            if id == last {
                return;
            }
        } else {
            self.entries.push_back(id);
            return;
        }
        let (a, b) = self.entries.as_slices();
        let pos = if a.last().is_some_and(|&last_a| id <= last_a) {
            match a.binary_search(&id) {
                Ok(_) => return,
                Err(idx) => idx,
            }
        } else {
            match b.binary_search(&id) {
                Ok(_) => return,
                Err(idx) => a.len() + idx,
            }
        };
        if pos == 0 {
            self.entries.push_front(id);
        } else {
            self.entries.insert(pos, id);
        }
    }

    #[inline]
    fn pop_first(&mut self) -> Option<u64> {
        self.entries.pop_front()
    }
}

/// Contiguous sorted ledger of recovered block dedup masks (`<= MAX_METADATA`).
#[derive(Default)]
pub(super) struct RecoveredLedger {
    entries: VecDeque<(u64, (u64, [u64; 4]))>,
}

impl RecoveredLedger {
    #[inline]
    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn find_index(&self, id: u64) -> Result<usize, usize> {
        if let Some((last_id, _)) = self.entries.back() {
            if id > *last_id {
                return Err(self.entries.len());
            }
            if id == *last_id {
                return Ok(self.entries.len() - 1);
            }
        }
        let (a, b) = self.entries.as_slices();
        if a.last().is_some_and(|(last_a, _)| id <= *last_a) {
            a.binary_search_by_key(&id, |(k, _)| *k)
        } else {
            match b.binary_search_by_key(&id, |(k, _)| *k) {
                Ok(idx) => Ok(a.len() + idx),
                Err(idx) => Err(a.len() + idx),
            }
        }
    }

    #[inline]
    fn get(&self, id: &u64) -> Option<&(u64, [u64; 4])> {
        if self.entries.is_empty() {
            return None;
        }
        let idx = self.find_index(*id).ok()?;
        Some(&self.entries[idx].1)
    }

    fn insert(&mut self, id: u64, val: (u64, [u64; 4])) {
        match self.find_index(id) {
            Ok(idx) => self.entries[idx].1 = val,
            Err(pos) => {
                if pos == self.entries.len() {
                    self.entries.push_back((id, val));
                } else {
                    self.entries.insert(pos, (id, val));
                }
            }
        }
    }

    #[inline]
    fn retain_above(&mut self, dedup_floor: u64) {
        if self.entries.is_empty() {
            return;
        }
        self.entries.retain(|(_, (bound, _))| *bound > dedup_floor);
    }
}

pub(super) struct Recovery {
    pub(super) block: u64,
    pub(super) payloads: Vec<Bytes>,
}

pub(super) struct State {
    pub(super) config: DirectionalConfig,
    // Internal block sequences are extended beyond the 32-bit wire IDs.
    pub(super) next_block: u64,
    pub(super) highest_receive_block: u64,
    send_deadline: Option<Instant>,
    pub(super) sources: Vec<Bytes>,
    tx_arena: BytesMut,
    tx_plan: Option<codec::EncoderPlan>,
    source_bytes: usize,
    pub(super) streams: Vec<StreamMeta>,
    // Budget charge for pending repairs and the sent and receive block maps.
    retained_bytes: usize,
    // Pending repairs retain their extended block sequence until sent.
    pub(super) pending: VecDeque<(Instant, RepairSymbol)>,
    pub(super) sent: SentLedger,
    pub(super) receive: ReceiveLedger,
    free_source_vecs: Vec<Vec<Option<Bytes>>>,
    pub(super) retired: RetiredSet,
    pub(super) floor: u64,
    // Indexes reconstructed locally and the exclusive upper bound on their packet numbers.
    pub(super) recovered: RecoveredLedger,
    feedback: VecDeque<(Instant, u64)>,
    work: usize,
    pub(super) stats: FecStats,
}

impl State {
    pub(super) fn new(config: DirectionalConfig) -> Self {
        Self {
            config,
            next_block: 0,
            highest_receive_block: 0,
            send_deadline: None,
            sources: Vec::new(),
            tx_arena: BytesMut::new(),
            tx_plan: None,
            source_bytes: 0,
            streams: Vec::new(),
            retained_bytes: 0,
            pending: VecDeque::new(),
            sent: SentLedger::default(),
            receive: ReceiveLedger::default(),
            free_source_vecs: Vec::new(),
            retired: RetiredSet::default(),
            floor: 0,
            recovered: RecoveredLedger::default(),
            feedback: VecDeque::new(),
            work: MAX_WORK,
            stats: FecStats::default(),
        }
    }

    pub(super) fn reset_work(&mut self) {
        self.work = MAX_WORK;
    }

    pub(super) fn reserve(&self) -> usize {
        if self.config.tx.is_some() {
            SourceSymbolId::SIZE
        } else {
            0
        }
    }

    pub(super) fn protect(
        &mut self,
        now: Instant,
        data: &[u8],
        streams: &[StreamMeta],
    ) -> Option<SourceSymbolId> {
        let config = self.config.tx?;
        if data.is_empty() {
            return None;
        }
        let source_bytes = data.len() + SOURCE_OVERHEAD;
        if self
            .bytes()
            .saturating_add(source_bytes + 2 * size_of_val(streams))
            > MAX_BYTES
        {
            self.stats.evicted += 1;
            return None;
        }
        let id = SourceSymbolId {
            index: self.sources.len() as u8,
            block: self.next_block & MAX_FEC_BLOCK,
        };
        // Allocate from a reusable `BytesMut` arena; once `seal` clears `self.sources`,
        // `tx_arena` reclaims its backing capacity in-place with zero per-packet `malloc`.
        self.tx_arena.reserve(data.len());
        self.tx_arena.extend_from_slice(data);
        self.sources.push(self.tx_arena.split().freeze());
        self.source_bytes += source_bytes;

        // Coalesce contiguous stream ranges on the same stream ID to keep `SentBlock::streams` compact.
        for meta in streams {
            if let Some(last) = self.streams.last_mut()
                && last.id == meta.id
                && last.offsets.end == meta.offsets.start
                && !last.fin
            {
                last.offsets.end = meta.offsets.end;
                last.fin = meta.fin;
            } else {
                self.streams.push(meta.clone());
            }
        }

        self.stats.sources_tx += 1;
        self.send_deadline
            .get_or_insert_with(|| now.checked_add(config.flush_timeout).unwrap_or(now));
        if self.sources.len() == config.k as usize || config.flush_timeout.is_zero() {
            self.seal(now);
        }
        Some(id)
    }

    fn seal(&mut self, now: Instant) {
        self.send_deadline = None;
        if self.sources.is_empty() {
            return;
        }
        let config = self
            .config
            .tx
            .expect("nonempty FEC block requires transmit configuration");
        let block = self.next_block;
        self.next_block += 1;
        let k = config.k;
        let k_eff = self.sources.len();
        let count = config.repair_count(k_eff);
        let width = self.sources.iter().map(Bytes::len).max().unwrap();
        let cost = count * k_eff * (width + 32);
        let repair_bytes = count * (width + REPAIR_OVERHEAD);
        if cost <= self.work
            && self.pending.len() + count <= MAX_METADATA
            && self.bytes() + repair_bytes <= MAX_BYTES
        {
            self.work -= cost;
            let deadline = now.checked_add(config.lifetime()).unwrap_or(now);
            let max_repairs = usize::from(config.n - k);
            let plan = match &mut self.tx_plan {
                Some(plan) if plan.matches(k, max_repairs) => plan,
                slot => slot.insert(codec::EncoderPlan::new(k, max_repairs)),
            };
            for (i, data) in plan
                .encode(count, &self.sources, width)
                .into_iter()
                .enumerate()
            {
                self.pending.push_back((
                    deadline,
                    RepairSymbol {
                        k_eff: k_eff as u8,
                        index: k + i as u8,
                        block,
                        data,
                    },
                ));
            }
            self.retained_bytes += repair_bytes;
            if !self.streams.is_empty() {
                if self.sent.len() == MAX_METADATA {
                    self.retained_bytes -= self.sent.pop_first().unwrap().1.bytes();
                }
                let entry = SentBlock {
                    deadline,
                    feedback_after: None,
                    streams: std::mem::take(&mut self.streams),
                };
                self.retained_bytes += entry.bytes();
                self.sent.insert(block, entry);
            }
        } else {
            self.stats.evicted += 1;
            self.streams = Vec::new();
        }
        self.sources.clear();
        self.source_bytes = 0;
    }

    pub(super) fn has_repair(&self, capacity: usize) -> bool {
        self.pending
            .front()
            .is_some_and(|(_, x)| x.size() <= capacity)
    }

    pub(super) fn pop_repair(
        &mut self,
        capacity: usize,
        largest_peer_pn: u64,
    ) -> Option<RepairSymbol> {
        if !self.has_repair(capacity) {
            return None;
        }
        let (_, mut repair) = self.pending.pop_front()?;
        self.retained_bytes -= repair.data.len() + REPAIR_OVERHEAD;
        if let Some(block) = self.sent.get_mut(&repair.block) {
            block.feedback_after.get_or_insert(largest_peer_pn);
        }
        repair.block &= MAX_FEC_BLOCK;
        self.stats.repairs_tx += 1;
        Some(repair)
    }

    pub(super) fn discard_oversize(&mut self, capacity: usize) {
        if self
            .pending
            .iter()
            .all(|(_, repair)| repair.size() <= capacity)
        {
            return;
        }
        self.retain_pending(|_, repair| repair.size() <= capacity);
    }

    fn retain_pending(&mut self, mut keep: impl FnMut(Instant, &RepairSymbol) -> bool) {
        let before = self.pending.len();
        self.pending.retain(|(deadline, repair)| {
            let keep = keep(*deadline, repair);
            if !keep {
                self.retained_bytes -= repair.data.len() + REPAIR_OVERHEAD;
            }
            keep
        });
        self.stats.evicted += (before - self.pending.len()) as u64;
    }

    pub(super) fn ack(
        &mut self,
        now: Instant,
        pn: u64,
        wire_block: u64,
    ) -> Result<Vec<StreamMeta>, TransportError> {
        if self.config.tx.is_none() {
            return Err(TransportError::PROTOCOL_VIOLATION("inactive FEC feedback"));
        }
        let Some(last) = self.next_block.checked_sub(1) else {
            return Ok(Vec::new());
        };
        // Feedback refers to the local transmit sequence, not the peer's source blocks.
        // Use the last sealed block as the reference, even if feedback has been sparse.
        let block = reconstruct_block_id(wire_block, last);
        if self.sent.get(&block).is_some_and(|b| {
            // An old, reordered ACK must not acknowledge a newer use of the same ID.
            b.feedback_after
                .is_some_and(|after| block < BLOCK_ID_MODULUS || pn > after)
                && now < b.deadline
        }) {
            let entry = self.sent.remove(&block).unwrap();
            self.retained_bytes -= entry.bytes();
            return Ok(entry.streams);
        }
        Ok(Vec::new())
    }

    pub(super) fn queue_ack(&mut self, now: Instant, recovery: u64) {
        if let Some(config) = self.config.rx
            && self.feedback.len() < MAX_BLOCKS
        {
            let deadline = now.checked_add(config.lifetime()).unwrap_or(now);
            self.feedback.push_back((deadline, recovery));
        }
    }

    pub(super) fn has_ack(&self) -> bool {
        !self.feedback.is_empty()
    }

    pub(super) fn pop_ack(&mut self) -> Option<u64> {
        self.feedback
            .pop_front()
            .map(|(_, block)| block & MAX_FEC_BLOCK)
    }

    pub(super) fn bytes(&self) -> usize {
        self.retained_bytes + self.source_bytes + self.streams.capacity() * size_of::<StreamMeta>()
    }

    pub(super) fn extend_receive_block(&mut self, wire_block: u64) -> u64 {
        let block = reconstruct_block_id(wire_block, self.highest_receive_block);
        self.highest_receive_block = self.highest_receive_block.max(block);
        block
    }

    fn recycle_source_vec(&mut self, mut sources: Vec<Option<Bytes>>) {
        if self.free_source_vecs.len() < MAX_POOLED_SOURCE_VECS {
            sources.clear();
            self.free_source_vecs.push(sources);
        }
    }

    fn retire(&mut self, id: u64) {
        if let Some(block) = self.receive.remove(&id) {
            self.retained_bytes -= block.bytes;
            self.recycle_source_vec(block.sources);
        }
        if id >= self.floor {
            self.retired.insert(id);
        }
        if self.retired.len() > MAX_METADATA {
            self.floor = self.retired.pop_first().unwrap() + 1;
            while self
                .receive
                .entries
                .front()
                .is_some_and(|(front_id, _)| *front_id < self.floor)
            {
                let (_, block) = self.receive.entries.pop_front().unwrap();
                self.retained_bytes -= block.bytes;
                self.recycle_source_vec(block.sources);
            }
        }
    }

    fn admit(&mut self, now: Instant, id: u64, extra: usize, config: FecConfig) -> bool {
        if id < self.floor || self.retired.contains(&id) {
            return false;
        }
        let exists = self.receive.contains_key(&id);
        let block_bytes = if exists {
            0
        } else {
            256 + config.k as usize * size_of::<Option<Bytes>>()
        };
        if (!exists && self.receive.len() >= MAX_BLOCKS)
            || self.bytes() + extra + block_bytes + REPAIR_OVERHEAD > MAX_BYTES
        {
            self.retire(id);
            self.stats.evicted += 1;
            return false;
        }
        if !exists {
            let mut sources = self.free_source_vecs.pop().unwrap_or_default();
            sources.resize(config.k as usize, None);
            let deadline = now.checked_add(config.lifetime()).unwrap_or(now);
            self.retained_bytes += block_bytes;
            self.receive.or_insert_with(id, || ReceiveBlock {
                deadline,
                bytes: block_bytes,
                sources,
                present_sources: 0,
                highest_source: None,
                repair_bound: None,
                k_eff: None,
                min_repair_width: None,
                repairs: RepairList::default(),
            });
        }
        true
    }

    pub(super) fn prune_recovered(&mut self, dedup_floor: u64) {
        self.recovered.retain_above(dedup_floor);
    }

    pub(super) fn source(
        &mut self,
        now: Instant,
        pn: u64,
        id: SourceSymbolId,
        data: Bytes,
    ) -> Result<(bool, Option<Recovery>), TransportError> {
        let Some(config) = self.config.rx else {
            return Err(TransportError::PROTOCOL_VIOLATION("inactive FEC source"));
        };
        self.stats.sources_rx += 1;
        let i = id.index as usize;
        if i >= config.k as usize {
            return Err(invalid("invalid FEC source ID"));
        }
        let block = self.extend_receive_block(id.block);
        if let Some((bound, mask)) = self.recovered.get(&block)
            && mask[i / 64] & (1 << (i % 64)) != 0
        {
            if pn >= *bound {
                return Err(invalid("original FEC symbol sent after repair"));
            }
            return Ok((true, None));
        }
        if let Some(b) = self.receive.get(&block) {
            if b.k_eff.is_some_and(|k| i >= k)
                || b.repair_bound.is_some_and(|r| pn >= r)
                || b.repair_width().is_some_and(|width| data.len() > width)
            {
                return Err(invalid("inconsistent FEC source"));
            }
            if let Some(existing) = &b.sources[i] {
                if existing != &data {
                    return Err(invalid("conflicting FEC source"));
                }
                return Ok((true, None));
            }
        }
        let data_len = data.len();
        if !self.admit(now, block, data_len, config) {
            return Ok((false, None));
        }
        let b = self.receive.get_mut(&block).unwrap();
        let target_k = b.k_eff.unwrap_or(config.k as usize);
        if b.present_sources + 1 == target_k {
            // Fast path: the arriving source completes the block with zero missing slots,
            // so retire immediately without storing `data` or scanning `sources`.
            self.retire(block);
            return Ok((false, None));
        }
        b.highest_source = Some(pn.max(b.highest_source.unwrap_or(0)));
        b.sources[i] = Some(data);
        b.present_sources += 1;
        b.bytes += data_len;
        self.retained_bytes += data_len;
        Ok((false, self.try_recover(block, config.k)))
    }

    pub(super) fn repair(
        &mut self,
        now: Instant,
        pn: u64,
        symbol: RepairSymbol,
    ) -> Result<Option<Recovery>, TransportError> {
        let Some(config) = self.config.rx else {
            return Err(TransportError::PROTOCOL_VIOLATION("inactive FEC repair"));
        };
        self.stats.repairs_rx += 1;
        let k_eff = symbol.k_eff as usize;
        if k_eff == 0
            || symbol.k_eff > config.k
            || !(config.k..config.n).contains(&symbol.index)
            || symbol.data.is_empty()
        {
            return Err(invalid("invalid FEC repair dimensions"));
        }
        let block = self.extend_receive_block(symbol.block);
        let incoming_len = symbol.data.len();
        if let Some(b) = self.receive.get(&block) {
            if b.k_eff.is_some_and(|k| k != k_eff)
                || b.highest_source.is_some_and(|s| s >= pn)
                || b.sources[k_eff..].iter().any(Option::is_some)
                || b.sources.iter().flatten().any(|s| s.len() > incoming_len)
            {
                return Err(invalid("inconsistent FEC repair"));
            }
            if let Some(width) = b.repair_width() {
                // Only bytes beyond the shortest repair can be treated as wire padding.
                let valid_padding = if incoming_len < width {
                    b.repairs
                        .values()
                        .all(|r| r[incoming_len..width].iter().all(|&byte| byte == 0))
                } else {
                    symbol.data[width..].iter().all(|&byte| byte == 0)
                };
                if !valid_padding {
                    return Err(invalid("inconsistent FEC repair padding"));
                }
            }
            if let Some(existing) = b.repairs.get(&symbol.index) {
                let existing_len = existing.len();
                let shared = existing_len.min(incoming_len);
                if existing[..shared] != symbol.data[..shared] {
                    return Err(invalid("conflicting FEC repair"));
                }
                if incoming_len < existing_len {
                    let freed = existing_len - incoming_len;
                    let b = self.receive.get_mut(&block).unwrap();
                    b.repairs.insert(symbol.index, symbol.data);
                    b.min_repair_width = Some(
                        b.min_repair_width
                            .map_or(incoming_len, |w| w.min(incoming_len)),
                    );
                    b.bytes -= freed;
                    self.retained_bytes -= freed;
                }
                return Ok(None);
            }
        }
        if !self.admit(now, block, incoming_len, config) {
            return Ok(None);
        }
        let b = self.receive.get_mut(&block).unwrap();
        b.k_eff = Some(k_eff);
        b.repair_bound = Some(pn.min(b.repair_bound.unwrap_or(pn)));
        b.min_repair_width = Some(
            b.min_repair_width
                .map_or(incoming_len, |w| w.min(incoming_len)),
        );
        b.repairs.insert(symbol.index, symbol.data);
        let bytes = incoming_len + REPAIR_OVERHEAD;
        b.bytes += bytes;
        self.retained_bytes += bytes;
        Ok(self.try_recover(block, config.k))
    }

    fn try_recover(&mut self, id: u64, k: u8) -> Option<Recovery> {
        let b = &self.receive[&id];
        let target_k = b.k_eff.unwrap_or(k as usize);
        let source = &b.sources[..target_k];
        debug_assert_eq!(
            b.present_sources,
            source.iter().filter(|s| s.is_some()).count()
        );
        let missing = target_k - b.present_sources;
        if missing == 0 {
            self.retire(id);
            return None;
        }
        if b.repairs.len() < missing {
            return None;
        }
        let width = b.repair_width()?;
        let cost = missing * (source.len() * (width + 32) + missing * (width + missing));
        if self.recovered.len() == MAX_METADATA
            || cost > self.work
            || self.bytes() + (missing + 1) * (width + missing + 128) > MAX_BYTES
        {
            self.retire(id);
            self.stats.evicted += 1;
            return None;
        }
        self.work -= cost;
        let output = codec::recover(k, source, b.repairs.iter(), width)?;
        let mut mask = [0; 4];
        for (i, _) in &output {
            mask[*i / 64] |= 1 << (*i % 64);
        }
        self.recovered.insert(id, (b.repair_bound.unwrap(), mask));
        self.stats.recovered += output.len() as u64;
        self.retire(id);
        Some(Recovery {
            block: id,
            payloads: output.into_iter().map(|(_, data)| data).collect(),
        })
    }

    pub(super) fn deadline(&self) -> Option<Instant> {
        // `pending`, `sent`, and `feedback` have monotonically assigned deadlines, so their
        // `front()` already holds the minimum in O(1); `receive` holds at most `MAX_BLOCKS = 32`.
        let mut min_dl = self.send_deadline;
        let mut take_min = |cand: Option<Instant>| {
            if let Some(t) = cand {
                min_dl = Some(min_dl.map_or(t, |cur| cur.min(t)));
            }
        };
        take_min(self.pending.front().map(|(t, _)| *t));
        take_min(self.sent.front_deadline());
        take_min(self.feedback.front().map(|(t, _)| *t));
        for b in self.receive.values() {
            take_min(Some(b.deadline));
        }
        min_dl
    }

    pub(super) fn expire(&mut self, now: Instant) {
        let next_block = self.next_block;
        // Both `deadline` and `repair.block` increase monotonically from front to back.
        while let Some((t, repair)) = self.pending.front() {
            if *t > now && next_block - repair.block <= HALF_BLOCK_ID_RANGE {
                break;
            }
            let (_, repair) = self.pending.pop_front().unwrap();
            self.retained_bytes -= repair.data.len() + REPAIR_OVERHEAD;
            self.stats.evicted += 1;
        }

        if !self.feedback.is_empty() {
            while self.feedback.front().is_some_and(|(t, _)| *t <= now) {
                self.feedback.pop_front();
            }
            if self.highest_receive_block >= HALF_BLOCK_ID_RANGE {
                let highest = self.highest_receive_block;
                self.feedback
                    .retain(|(_, block)| highest - *block < HALF_BLOCK_ID_RANGE);
            }
        }

        self.sent.expire_before(now, &mut self.retained_bytes);

        if !self.receive.is_empty() {
            let mut expired = [0u64; MAX_BLOCKS];
            let mut count = 0usize;
            for (&id, b) in self.receive.iter() {
                if b.deadline <= now {
                    expired[count] = id;
                    count += 1;
                }
            }
            for &id in &expired[..count] {
                self.retire(id);
                self.stats.evicted += 1;
                self.stats.failed_blocks += 1;
            }
        }

        if self.send_deadline.is_some_and(|t| t <= now) {
            self.seal(now);
        }
    }
}

// Choose the closest generation, breaking half-window ties toward the larger ID.
pub(super) fn reconstruct_block_id(wire_block: u64, largest: u64) -> u64 {
    let candidate = (largest & !MAX_FEC_BLOCK) | wire_block;
    if largest >= HALF_BLOCK_ID_RANGE
        && candidate <= largest - HALF_BLOCK_ID_RANGE
        && candidate <= u64::MAX - BLOCK_ID_MODULUS
    {
        candidate + BLOCK_ID_MODULUS
    } else if candidate > largest.saturating_add(HALF_BLOCK_ID_RANGE)
        && candidate >= BLOCK_ID_MODULUS
    {
        candidate - BLOCK_ID_MODULUS
    } else {
        candidate
    }
}

fn invalid(reason: &'static str) -> TransportError {
    TransportError::FRAME_ENCODING_ERROR(reason)
}

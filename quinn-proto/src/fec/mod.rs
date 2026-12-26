//! ShadowQUIC FEC state, independent of packet acknowledgment and congestion state.
#[cfg(test)]
mod bench;
mod codec;
mod config;
#[cfg(test)]
mod tests;
pub(crate) use config::DirectionalConfig;
pub use config::{FecConfig, FecError};

use bytes::Bytes;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::{
    Instant, TransportError,
    frame::{MAX_FEC_BLOCK, RepairSymbol, SourceSymbolId, StreamMeta},
};

const BLOCK_ID_MODULUS: u64 = MAX_FEC_BLOCK + 1;
const HALF_BLOCK_ID_RANGE: u64 = BLOCK_ID_MODULUS / 2;
const MAX_BLOCKS: usize = 32;
const MAX_METADATA: usize = 256;
const MAX_BYTES: usize = 4 * 1024 * 1024;
const MAX_WORK: usize = 128 * 1024 * 1024;
const SOURCE_OVERHEAD: usize = 64;
const REPAIR_OVERHEAD: usize = 128;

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

struct ReceiveBlock {
    deadline: Instant,
    // Budget charge for the block, source slots, and stored symbols.
    bytes: usize,
    sources: Vec<Option<Bytes>>,
    highest_source: Option<u64>,
    repair_bound: Option<u64>,
    k_eff: Option<usize>,
    repairs: BTreeMap<u8, Bytes>,
}

impl ReceiveBlock {
    fn repair_width(&self) -> Option<usize> {
        self.repairs.values().map(Bytes::len).min()
    }
}

struct SentBlock {
    deadline: Instant,
    // Largest peer packet number received when the first repair was sent.
    feedback_after: Option<u64>,
    streams: Vec<StreamMeta>,
}

impl SentBlock {
    fn bytes(&self) -> usize {
        128 + self.streams.capacity() * size_of::<StreamMeta>()
    }
}

pub(crate) struct Recovery {
    pub(crate) block: u64,
    pub(crate) payloads: Vec<Bytes>,
}

pub(crate) struct State {
    pub(crate) config: DirectionalConfig,
    // Internal block sequences are extended beyond the 40-bit wire IDs.
    next_block: u64,
    highest_receive_block: Option<u64>,
    send_deadline: Option<Instant>,
    sources: Vec<Bytes>,
    source_bytes: usize,
    streams: Vec<StreamMeta>,
    // Budget charge for pending repairs and the sent and receive block maps.
    retained_bytes: usize,
    // Pending repairs retain their extended block sequence until sent.
    pending: VecDeque<(Instant, RepairSymbol)>,
    sent: BTreeMap<u64, SentBlock>,
    receive: BTreeMap<u64, ReceiveBlock>,
    retired: BTreeSet<u64>,
    floor: u64,
    // Indexes reconstructed locally and the exclusive upper bound on their packet numbers.
    recovered: BTreeMap<u64, (u64, [u64; 4])>,
    feedback: VecDeque<(Instant, u64)>,
    work: usize,
    pub(crate) stats: FecStats,
}

impl State {
    pub(crate) fn new(config: DirectionalConfig) -> Self {
        Self {
            config,
            next_block: 0,
            highest_receive_block: None,
            send_deadline: None,
            sources: Vec::new(),
            source_bytes: 0,
            streams: Vec::new(),
            retained_bytes: 0,
            pending: VecDeque::new(),
            sent: BTreeMap::new(),
            receive: BTreeMap::new(),
            retired: BTreeSet::new(),
            floor: 0,
            recovered: BTreeMap::new(),
            feedback: VecDeque::new(),
            work: MAX_WORK,
            stats: FecStats::default(),
        }
    }

    pub(crate) fn reset_work(&mut self) {
        self.work = MAX_WORK;
    }

    pub(crate) fn reserve(&self) -> usize {
        if self.config.tx.is_some() {
            SourceSymbolId::SIZE
        } else {
            0
        }
    }

    pub(crate) fn protect(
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
        self.sources.push(Bytes::copy_from_slice(data));
        self.source_bytes += source_bytes;
        self.streams.extend_from_slice(streams);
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
        let count = (k_eff * usize::from(config.n - k)).div_ceil(k as usize);
        let width = self.sources.iter().map(Bytes::len).max().unwrap();
        let cost = count * k_eff * (width + 32);
        let repair_bytes = count * (width + REPAIR_OVERHEAD);
        if cost <= self.work
            && self.pending.len() + count <= MAX_METADATA
            && self.bytes() + repair_bytes <= MAX_BYTES
        {
            self.work -= cost;
            let deadline = now.checked_add(config.lifetime()).unwrap_or(now);
            for (i, data) in codec::encode_block(k, count, &self.sources, width)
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
        }
        self.sources = Vec::new();
        self.source_bytes = 0;
        self.streams = Vec::new();
    }

    pub(crate) fn has_repair(&self, capacity: usize) -> bool {
        self.pending
            .front()
            .is_some_and(|(_, x)| x.size() <= capacity)
    }

    pub(crate) fn pop_repair(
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

    pub(crate) fn discard_oversize(&mut self, capacity: usize) {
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

    pub(crate) fn ack(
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
        // Resolve to the most recent sealed block with this wire ID.
        let Some(block) = last.checked_sub(last.wrapping_sub(wire_block) & MAX_FEC_BLOCK) else {
            return Ok(Vec::new());
        };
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

    pub(crate) fn queue_ack(&mut self, now: Instant, recovery: u64) {
        if let Some(config) = self.config.rx
            && self.feedback.len() < MAX_BLOCKS
        {
            let deadline = now.checked_add(config.lifetime()).unwrap_or(now);
            self.feedback.push_back((deadline, recovery));
        }
    }

    pub(crate) fn has_ack(&self) -> bool {
        !self.feedback.is_empty()
    }

    pub(crate) fn pop_ack(&mut self) -> Option<u64> {
        self.feedback
            .pop_front()
            .map(|(_, block)| block & MAX_FEC_BLOCK)
    }

    fn bytes(&self) -> usize {
        self.retained_bytes + self.source_bytes + self.streams.capacity() * size_of::<StreamMeta>()
    }

    fn extend_receive_block(&mut self, wire_block: u64) -> Option<u64> {
        let block = if let Some(highest) = self.highest_receive_block {
            // Choose the closest generation. Exactly half a cycle is ambiguous.
            let forward = wire_block.wrapping_sub(highest) & MAX_FEC_BLOCK;
            match forward.cmp(&HALF_BLOCK_ID_RANGE) {
                std::cmp::Ordering::Less => highest + forward,
                std::cmp::Ordering::Equal => return None,
                std::cmp::Ordering::Greater => highest.checked_sub(BLOCK_ID_MODULUS - forward)?,
            }
        } else {
            // Leave room for reordering across a wrap when the first packet carries a low ID.
            BLOCK_ID_MODULUS + wire_block
        };
        self.highest_receive_block = Some(block.max(self.highest_receive_block.unwrap_or(0)));
        Some(block)
    }

    fn retire(&mut self, id: u64) {
        if let Some(block) = self.receive.remove(&id) {
            self.retained_bytes -= block.bytes;
        }
        if id >= self.floor {
            self.retired.insert(id);
        }
        if self.retired.len() > MAX_METADATA {
            self.floor = self.retired.pop_first().unwrap() + 1;
            self.receive.retain(|&id, block| {
                let keep = id >= self.floor;
                if !keep {
                    self.retained_bytes -= block.bytes;
                }
                keep
            });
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
        self.receive.entry(id).or_insert_with(|| {
            self.retained_bytes += block_bytes;
            ReceiveBlock {
                deadline: now.checked_add(config.lifetime()).unwrap_or(now),
                bytes: block_bytes,
                sources: vec![None; config.k as usize],
                highest_source: None,
                repair_bound: None,
                k_eff: None,
                repairs: BTreeMap::new(),
            }
        });
        true
    }

    pub(crate) fn prune_recovered(&mut self, dedup_floor: u64) {
        self.recovered.retain(|_, (bound, _)| *bound > dedup_floor);
    }

    pub(crate) fn source(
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
        let Some(block) = self.extend_receive_block(id.block) else {
            return Ok((false, None));
        };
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
        if !self.admit(now, block, data.len(), config) {
            return Ok((false, None));
        }
        let b = self.receive.get_mut(&block).unwrap();
        b.highest_source = Some(pn.max(b.highest_source.unwrap_or(0)));
        b.sources[i] = Some(Bytes::copy_from_slice(&data));
        b.bytes += data.len();
        self.retained_bytes += data.len();
        Ok((false, self.try_recover(block, config.k)))
    }

    pub(crate) fn repair(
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
        let Some(block) = self.extend_receive_block(symbol.block) else {
            return Ok(None);
        };
        if let Some(b) = self.receive.get(&block) {
            if b.k_eff.is_some_and(|k| k != k_eff)
                || b.highest_source.is_some_and(|s| s >= pn)
                || b.sources[k_eff..].iter().any(Option::is_some)
                || b.sources
                    .iter()
                    .flatten()
                    .any(|s| s.len() > symbol.data.len())
            {
                return Err(invalid("inconsistent FEC repair"));
            }
            if let Some(width) = b.repair_width() {
                // Only bytes beyond the shortest repair can be treated as wire padding.
                let incoming = symbol.data.len();
                let valid_padding = if incoming < width {
                    b.repairs
                        .values()
                        .all(|r| r[incoming..width].iter().all(|&byte| byte == 0))
                } else {
                    symbol.data[width..].iter().all(|&byte| byte == 0)
                };
                if !valid_padding {
                    return Err(invalid("inconsistent FEC repair padding"));
                }
            }
            if let Some(existing) = b.repairs.get(&symbol.index) {
                let shared = existing.len().min(symbol.data.len());
                if existing[..shared] != symbol.data[..shared] {
                    return Err(invalid("conflicting FEC repair"));
                }
                if symbol.data.len() < existing.len() {
                    let freed = existing.len() - symbol.data.len();
                    let b = self.receive.get_mut(&block).unwrap();
                    b.repairs
                        .insert(symbol.index, Bytes::copy_from_slice(&symbol.data));
                    b.bytes -= freed;
                    self.retained_bytes -= freed;
                }
                return Ok(None);
            }
        }
        if !self.admit(now, block, symbol.data.len(), config) {
            return Ok(None);
        }
        let b = self.receive.get_mut(&block).unwrap();
        b.k_eff = Some(k_eff);
        b.repair_bound = Some(pn.min(b.repair_bound.unwrap_or(pn)));
        b.repairs
            .insert(symbol.index, Bytes::copy_from_slice(&symbol.data));
        let bytes = symbol.data.len() + REPAIR_OVERHEAD;
        b.bytes += bytes;
        self.retained_bytes += bytes;
        Ok(self.try_recover(block, config.k))
    }

    fn try_recover(&mut self, id: u64, k: u8) -> Option<Recovery> {
        let b = &self.receive[&id];
        let source = &b.sources[..b.k_eff.unwrap_or(k as usize)];
        let missing = source.iter().filter(|s| s.is_none()).count();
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

    pub(crate) fn deadline(&self) -> Option<Instant> {
        self.send_deadline
            .into_iter()
            .chain(self.pending.iter().map(|(t, _)| *t))
            .chain(self.receive.values().map(|b| b.deadline))
            .chain(self.sent.values().map(|b| b.deadline))
            .chain(self.feedback.iter().map(|(t, _)| *t))
            .min()
    }

    pub(crate) fn expire(&mut self, now: Instant) {
        let next_block = self.next_block;
        self.retain_pending(|t, repair| {
            t > now && next_block - repair.block <= HALF_BLOCK_ID_RANGE
        });
        self.feedback.retain(|(t, block)| {
            *t > now && self.highest_receive_block.unwrap_or(*block) - block < HALF_BLOCK_ID_RANGE
        });
        self.sent.retain(|_, b| {
            let keep = b.deadline > now;
            if !keep {
                self.retained_bytes -= b.bytes();
            }
            keep
        });
        let expired: Vec<_> = self
            .receive
            .iter()
            .filter_map(|(&id, b)| (b.deadline <= now).then_some(id))
            .collect();
        for id in expired {
            self.retire(id);
            self.stats.evicted += 1;
            self.stats.failed_blocks += 1;
        }
        if self.send_deadline.is_some_and(|t| t <= now) {
            self.seal(now);
        }
    }
}

fn invalid(reason: &'static str) -> TransportError {
    TransportError::FRAME_ENCODING_ERROR(reason)
}

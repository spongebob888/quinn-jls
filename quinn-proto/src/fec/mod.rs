//! Draft-04 FEC state, independent of packet acknowledgment and congestion state.
mod codec;
pub(crate) mod config;
#[cfg(test)]
mod tests;
pub use config::{FecConfig, FecScheme};

use crate::{
    Instant, TransportError, VarInt,
    frame::{RepairSymbol, SourceSymbolId},
    transport_parameters::TransportParameters,
};
use bytes::Bytes;
use std::collections::{BTreeMap, VecDeque};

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
    sources: Vec<Option<Bytes>>,
    repairs: BTreeMap<u64, (Vec<u8>, Bytes)>,
}
#[derive(Default)]
struct Flow {
    // Anything below this floor is too old to be delivered as an unreliable datagram.
    floor: u64,
    retired: BTreeMap<u64, [u64; 4]>,
}

pub(crate) struct State {
    config: FecConfig,
    pub(crate) encoder: Option<FecScheme>,
    decoder: Option<FecScheme>,
    peer_sources: usize,
    next_block: u64,
    send_deadline: Option<Instant>,
    send_sources: Vec<Bytes>,
    send_rows: Vec<Vec<u8>>,
    pending: VecDeque<(Instant, RepairSymbol)>,
    receive: BTreeMap<(u64, u64), ReceiveBlock>,
    flows: BTreeMap<u64, Flow>,
    work: usize,
    pub(crate) stats: FecStats,
}
impl State {
    pub(crate) fn new(config: FecConfig) -> Self {
        Self {
            config,
            encoder: None,
            decoder: None,
            peer_sources: 0,
            next_block: 0,
            send_deadline: None,
            send_sources: Vec::new(),
            send_rows: Vec::new(),
            pending: VecDeque::new(),
            receive: BTreeMap::new(),
            flows: BTreeMap::new(),
            work: 0,
            stats: FecStats::default(),
        }
    }
    pub(crate) fn reset_work(&mut self) {
        self.work = 8 * 1024 * 1024;
    }
    pub(crate) fn negotiate(
        &mut self,
        server: bool,
        peer: &TransportParameters,
        local: Option<TransportParameters>,
    ) -> Result<(), TransportError> {
        if server {
            if let Some(local) = local {
                self.encoder = local.fec_encode.and_then(|x| x.singleton());
                self.decoder = local.fec_decode.and_then(|x| x.singleton());
            }
        } else {
            let validate =
                |selection: Option<config::Schemes>, offered: config::Schemes| match selection {
                    None => Ok(None),
                    Some(value) => value
                        .singleton()
                        .filter(|&s| offered.contains(s))
                        .map(Some)
                        .ok_or_else(|| {
                            TransportError::TRANSPORT_PARAMETER_ERROR(
                                "invalid server FEC selection",
                            )
                        }),
                };
            self.encoder = validate(peer.fec_decode, self.config.encode)?;
            self.decoder = validate(peer.fec_encode, self.config.decode)?;
        }
        self.peer_sources = peer.fec_sources.map_or(0, |x| x.0 as usize);
        if self.peer_sources == 0 {
            self.decoder = None;
        }
        if self.decoder == Some(FecScheme::ReedSolomon) && self.peer_sources >= 255 {
            return Err(TransportError::TRANSPORT_PARAMETER_ERROR(
                "RS source block too large",
            ));
        }
        if let Some(scheme) = self.encoder {
            let k = self.config.sources as usize;
            let r = if scheme == FecScheme::Xor {
                1
            } else {
                self.config.repairs as usize
            };
            if k * r + r * size_of::<Vec<u8>>() + 4 * k > self.config.max_bytes {
                // An undersized local budget must not prevent ordinary QUIC.
                self.encoder = None;
            } else {
                self.send_rows = codec::repair_rows(k, r, scheme);
            }
        }
        Ok(())
    }
    /// Worst-case repair envelope, excluding the packet header and AEAD.
    pub(crate) fn reserve(&self) -> usize {
        if self.encoder.is_none() {
            return 0;
        }
        44 + if self.encoder == Some(FecScheme::ReedSolomon) {
            self.config.sources as usize
        } else {
            0
        }
    }
    pub(crate) fn protect(&mut self, now: Instant, payload: &[u8]) -> Option<SourceSymbolId> {
        let scheme = self.encoder?;
        if payload.is_empty() || self.next_block > VarInt::MAX.0 >> 8 {
            return None;
        }
        let new_block = self.send_sources.is_empty();
        if new_block && self.blocks() >= self.config.max_blocks {
            self.stats.evicted += 1;
            return None;
        }
        let required = self.send_sources.iter().map(Bytes::len).sum::<usize>() + payload.len();
        let repair_budget = payload
            .len()
            .max(self.send_sources.iter().map(Bytes::len).max().unwrap_or(0))
            * self.send_rows.len()
            + self.send_rows.len() * (self.config.sources as usize + 128)
            + self.config.sources as usize * size_of::<Bytes>();
        let cost = self.config.sources as usize
            * self.send_rows.len()
            * payload
                .len()
                .max(self.send_sources.iter().map(Bytes::len).max().unwrap_or(0));
        if self
            .bytes()
            .saturating_add(payload.len())
            .saturating_add(repair_budget)
            > self.config.max_bytes
            || required > self.config.max_bytes
            || cost > self.work
        {
            self.abandon_send();
            self.stats.evicted += 1;
            return None;
        }
        let id = SourceSymbolId {
            flow: 0,
            payload: (self.next_block << 8) | self.send_sources.len() as u64,
        };
        self.send_deadline.get_or_insert(now + self.config.lifetime);
        if new_block {
            self.send_sources
                .reserve_exact(self.config.sources as usize);
        }
        self.send_sources.push(Bytes::copy_from_slice(payload));
        self.stats.sources_tx += 1;
        if self.send_sources.len() == self.config.sources as usize {
            self.work -= cost;
            let symbols = codec::encode(&self.send_sources, &self.send_rows);
            self.pending.reserve_exact(self.send_rows.len());
            for (index, (row, data)) in self.send_rows.iter().zip(symbols).enumerate() {
                self.pending.push_back((
                    now + self.config.lifetime,
                    RepairSymbol {
                        flow: 0,
                        block: self.next_block,
                        index: index as u64,
                        key: if scheme == FecScheme::Xor {
                            Bytes::new()
                        } else {
                            Bytes::copy_from_slice(row)
                        },
                        data,
                    },
                ));
            }
            self.abandon_send();
        }
        Some(id)
    }
    fn abandon_send(&mut self) {
        if !self.send_sources.is_empty() {
            self.next_block += 1;
        }
        self.send_sources = Vec::new();
        self.send_deadline = None;
    }
    pub(crate) fn has_repair(&self, capacity: usize) -> bool {
        self.pending
            .front()
            .is_some_and(|(_, x)| x.size() <= capacity)
    }
    pub(crate) fn pop_repair(&mut self, capacity: usize) -> Option<RepairSymbol> {
        if !self.has_repair(capacity) {
            return None;
        }
        self.stats.repairs_tx += 1;
        let symbol = self.pending.pop_front().map(|(_, x)| x);
        if self.pending.is_empty() {
            self.pending = VecDeque::new();
        }
        symbol
    }
    pub(crate) fn discard_oversize(&mut self, capacity: usize) {
        let count = self.pending.len();
        self.pending.retain(|(_, x)| x.size() <= capacity);
        self.stats.evicted += (count - self.pending.len()) as u64;
        if self.pending.is_empty() {
            self.pending = VecDeque::new();
        }
    }
    fn blocks(&self) -> usize {
        let mut previous = None;
        let pending = self
            .pending
            .iter()
            .filter(|(_, r)| {
                let new = previous != Some(r.block);
                previous = Some(r.block);
                new
            })
            .count();
        self.receive.len() + pending + usize::from(!self.send_sources.is_empty())
    }
    fn bytes(&self) -> usize {
        self.send_rows.iter().map(Vec::len).sum::<usize>()
            + self.send_rows.capacity() * size_of::<Vec<u8>>()
            + self.send_sources.capacity() * size_of::<Bytes>()
            + self
                .flows
                .values()
                .map(|f| 128 + f.retired.len() * 128)
                .sum::<usize>()
            + self.send_sources.iter().map(Bytes::len).sum::<usize>()
            + self.pending.capacity() * size_of::<(Instant, RepairSymbol)>()
            + self
                .pending
                .iter()
                .map(|(_, r)| r.data.len() + r.key.len())
                .sum::<usize>()
            + self
                .receive
                .values()
                .map(|b| {
                    128 + b.sources.iter().flatten().map(Bytes::len).sum::<usize>()
                        + b.sources.len() * size_of::<Option<Bytes>>()
                        + b.repairs
                            .values()
                            .map(|(row, data)| 128 + row.len() + data.len())
                            .sum::<usize>()
                })
                .sum::<usize>()
    }
    fn retired(&self, flow: u64, block: u64) -> bool {
        self.flows
            .get(&flow)
            .is_some_and(|f| block < f.floor || f.retired.contains_key(&block))
    }
    fn retire(&mut self, flow: u64, block: u64) {
        let mut seen = [0; 4];
        if let Some(b) = self.receive.remove(&(flow, block)) {
            if b.sources.iter().any(Option::is_none) {
                self.stats.failed_blocks += 1;
            }
            for (i, source) in b.sources.iter().enumerate() {
                if source.is_some() {
                    seen[i / 64] |= 1 << (i % 64);
                }
            }
        }
        let f = self.flows.entry(flow).or_default();
        f.retired.entry(block).or_insert(seen);
        while f.retired.len() > self.config.max_blocks {
            let oldest = *f.retired.first_key_value().unwrap().0;
            f.floor = f.floor.max(oldest + 1);
            f.retired.remove(&oldest);
        }
        let floor = f.floor;
        self.receive.retain(|&(id, b), _| id != flow || b >= floor);
        // Retirement metadata is part of the same aggregate memory budget.
        while self.bytes() > self.config.max_bytes {
            let Some((flow, block)) = self
                .flows
                .iter()
                .filter_map(|(&id, f)| f.retired.first_key_value().map(|(&b, _)| (id, b)))
                .min_by_key(|&(_, b)| b)
            else {
                break;
            };
            let f = self.flows.get_mut(&flow).unwrap();
            f.retired.remove(&block);
            f.floor = f.floor.max(block + 1);
            self.receive
                .retain(|&(id, b), _| id != flow || b >= f.floor);
        }
    }
    fn admit(&mut self, now: Instant, flow: u64, block: u64, extra: usize) -> bool {
        if self.retired(flow, block) {
            return false;
        }
        if !self.flows.contains_key(&flow)
            && (self.flows.len() == 8 || self.bytes() + 256 > self.config.max_bytes)
        {
            return false;
        }
        self.flows.entry(flow).or_default();
        let overhead = if self.receive.contains_key(&(flow, block)) {
            128
        } else {
            256 + self.peer_sources * size_of::<Option<Bytes>>()
        };
        if extra + overhead > self.config.max_bytes {
            self.retire(flow, block);
            self.stats.evicted += 1;
            return false;
        }
        while self.bytes() + extra + overhead > self.config.max_bytes
            || (!self.receive.contains_key(&(flow, block))
                && self.blocks() >= self.config.max_blocks)
        {
            let Some((&(f, b), _)) = self.receive.iter().min_by_key(|(_, b)| b.deadline) else {
                self.retire(flow, block);
                self.stats.evicted += 1;
                return false;
            };
            self.retire(f, b);
            self.stats.evicted += 1;
            if self.retired(flow, block) {
                return false;
            }
        }
        self.receive
            .entry((flow, block))
            .or_insert_with(|| ReceiveBlock {
                deadline: now + self.config.lifetime,
                sources: vec![None; self.peer_sources],
                repairs: BTreeMap::new(),
            });
        true
    }
    /// Return whether DATAGRAM delivery should be suppressed, plus newly recovered payloads.
    pub(crate) fn source(
        &mut self,
        now: Instant,
        id: SourceSymbolId,
        data: Bytes,
    ) -> Result<(bool, Vec<Bytes>), TransportError> {
        if self.decoder.is_none() {
            return Err(TransportError::PROTOCOL_VIOLATION(
                "unnegotiated FEC source",
            ));
        }
        self.stats.sources_rx += 1;
        let block = id.payload >> 8;
        let index = (id.payload & 255) as usize;
        if index >= self.peer_sources {
            return Err(TransportError::FRAME_ENCODING_ERROR(
                "FEC source index out of bounds",
            ));
        }
        if self.retired(id.flow, block) {
            let f = self.flows.get_mut(&id.flow).unwrap();
            if block < f.floor {
                return Ok((true, Vec::new()));
            }
            let seen = f.retired.get_mut(&block).unwrap();
            let mask = 1 << (index % 64);
            let duplicate = seen[index / 64] & mask != 0;
            seen[index / 64] |= mask;
            return Ok((duplicate, Vec::new()));
        }
        if let Some(old) = self
            .receive
            .get(&(id.flow, block))
            .and_then(|b| b.sources[index].as_ref())
        {
            if old != &data {
                return Err(TransportError::FRAME_ENCODING_ERROR(
                    "conflicting source symbol",
                ));
            }
            return Ok((true, Vec::new()));
        }
        if self
            .receive
            .get(&(id.flow, block))
            .is_some_and(|b| b.repairs.values().any(|(_, r)| data.len() > r.len()))
        {
            return Err(TransportError::FRAME_ENCODING_ERROR(
                "source exceeds repair symbol length",
            ));
        }
        if !self.admit(now, id.flow, block, data.len()) {
            if let Some(seen) = self
                .flows
                .get_mut(&id.flow)
                .and_then(|f| f.retired.get_mut(&block))
            {
                seen[index / 64] |= 1 << (index % 64);
            }
            return Ok((false, Vec::new()));
        }
        // Detach from the authenticated packet buffer so SID/trailing frames do not consume
        // unaccounted backing storage for the entire lifetime of an incomplete block.
        self.receive.get_mut(&(id.flow, block)).unwrap().sources[index] =
            Some(Bytes::copy_from_slice(&data));
        Ok((false, self.try_recover(id.flow, block)))
    }
    pub(crate) fn repair(
        &mut self,
        now: Instant,
        symbol: RepairSymbol,
    ) -> Result<Vec<Bytes>, TransportError> {
        let Some(scheme) = self.decoder else {
            return Err(TransportError::PROTOCOL_VIOLATION(
                "unnegotiated FEC repair",
            ));
        };
        self.stats.repairs_rx += 1;
        let k = self.peer_sources;
        let row = match scheme {
            FecScheme::Xor if symbol.key.is_empty() && symbol.index == 0 => vec![1; k],
            FecScheme::ReedSolomon if symbol.key.len() == k && symbol.index < (255 - k) as u64 => {
                symbol.key.to_vec()
            }
            _ => {
                return Err(TransportError::FRAME_ENCODING_ERROR(
                    "invalid FEC repair key or index",
                ));
            }
        };
        if symbol.block > VarInt::MAX.0 >> 8 {
            return Err(TransportError::FRAME_ENCODING_ERROR(
                "FEC block cannot be represented in SID",
            ));
        }
        if self.retired(symbol.flow, symbol.block) {
            return Ok(Vec::new());
        }
        if let Some(old) = self
            .receive
            .get(&(symbol.flow, symbol.block))
            .and_then(|b| b.repairs.get(&symbol.index))
        {
            if old != &(row, symbol.data) {
                return Err(TransportError::FRAME_ENCODING_ERROR(
                    "conflicting repair symbol",
                ));
            }
            return Ok(Vec::new());
        }
        if self
            .receive
            .get(&(symbol.flow, symbol.block))
            .is_some_and(|b| {
                b.sources
                    .iter()
                    .flatten()
                    .any(|s| s.len() > symbol.data.len())
                    || b.repairs
                        .values()
                        .any(|(_, r)| r.len() != symbol.data.len())
            })
        {
            return Err(TransportError::FRAME_ENCODING_ERROR(
                "inconsistent repair symbol length",
            ));
        }
        if !self.admit(
            now,
            symbol.flow,
            symbol.block,
            symbol.data.len() + row.len(),
        ) {
            return Ok(Vec::new());
        }
        self.receive
            .get_mut(&(symbol.flow, symbol.block))
            .unwrap()
            .repairs
            .insert(symbol.index, (row, Bytes::copy_from_slice(&symbol.data)));
        Ok(self.try_recover(symbol.flow, symbol.block))
    }
    fn try_recover(&mut self, flow: u64, block: u64) -> Vec<Bytes> {
        let b = &self.receive[&(flow, block)];
        let present = b.sources.iter().flatten().count();
        if present == self.peer_sources {
            self.retire(flow, block);
            return Vec::new();
        }
        if present + b.repairs.len() < self.peer_sources {
            return Vec::new();
        }
        let size = b
            .sources
            .iter()
            .flatten()
            .map(Bytes::len)
            .chain(b.repairs.values().map(|(_, d)| d.len()))
            .max()
            .unwrap_or(0);
        let k = self.peer_sources;
        let xor = self.decoder == Some(FecScheme::Xor);
        let (cost, workspace) = if xor {
            (k * size, size + 128)
        } else {
            (
                k * k * (size + 3 * k + b.repairs.len()),
                k * size + 12 * k * k + 256 * k,
            )
        };
        if cost > self.work || self.bytes() + workspace > self.config.max_bytes {
            self.stats.evicted += 1;
            self.retire(flow, block);
            return Vec::new();
        }
        self.work -= cost;
        let recovered = if xor {
            codec::recover_xor(&b.sources, b.repairs.values().next().map(|(_, data)| data))
        } else {
            codec::recover(
                &b.sources,
                b.repairs.values().map(|(row, data)| (row.as_slice(), data)),
            )
        };
        let Some(recovered) = recovered else {
            return Vec::new();
        };
        self.stats.recovered += recovered.len() as u64;
        for (index, data) in &recovered {
            self.receive.get_mut(&(flow, block)).unwrap().sources[*index] = Some(data.clone());
        }
        self.retire(flow, block);
        if let Some(seen) = self.flows.get_mut(&flow).unwrap().retired.get_mut(&block) {
            *seen = [u64::MAX; 4];
        }
        recovered.into_iter().map(|(_, data)| data).collect()
    }
    pub(crate) fn deadline(&self) -> Option<Instant> {
        self.send_deadline
            .into_iter()
            .chain(self.pending.iter().map(|(t, _)| *t))
            .chain(self.receive.values().map(|b| b.deadline))
            .min()
    }
    pub(crate) fn expire(&mut self, now: Instant) {
        if self.send_deadline.is_some_and(|t| t <= now) {
            self.abandon_send();
            self.stats.evicted += 1;
        }
        let count = self.pending.len();
        self.pending.retain(|(t, _)| *t > now);
        self.stats.evicted += (count - self.pending.len()) as u64;
        if self.pending.is_empty() {
            self.pending = VecDeque::new();
        }
        let expired: Vec<_> = self
            .receive
            .iter()
            .filter(|(_, b)| b.deadline <= now)
            .map(|(&key, _)| key)
            .collect();
        for (flow, block) in expired {
            self.retire(flow, block);
            self.stats.evicted += 1;
        }
    }
}

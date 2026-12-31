//! ShadowQUIC FEC module and connection integration hooks.
#[cfg(test)]
mod bench;
mod codec;
mod config;
mod frame;
mod state;
#[cfg(test)]
mod tests;

use std::mem;

use bytes::Bytes;
use tracing::warn;

use crate::{Instant, TransportError, connection::FrameStats, frame::StreamMeta};

pub(crate) use config::DirectionalConfig;
#[cfg(any(test, feature = "__test-fec"))]
pub(crate) use config::PacketObserver;
pub use config::{FecConfig, FecError};
#[cfg(any(test, feature = "__test-fec"))]
pub(crate) use frame::PacketObservation;
#[cfg(test)]
pub(crate) use frame::{SourceSymbolId, validate_recovered};
pub(crate) use frame::{Frame, RecoveredFrame, deliver_recovered_payload};
pub use state::FecStats;

use frame::{REPAIR_ACK_SIZE, encode_repair_ack, scan_incoming_packet};
#[cfg(not(test))]
use frame::{SourceSymbolId, validate_recovered};
use state::{Recovery, State};

/// Per-packet transmit plan returned by [`Controller::populate_packet`].
pub(crate) enum PacketPlan {
    /// A standalone repair symbol was written; no further frames should be added.
    RepairWritten,
    /// Continue populating a normal packet.
    Continue {
        /// Bytes reserved at the packet tail for a source symbol ID.
        reserve: usize,
        /// Whether a `REPAIR_ACK` frame was written into the packet.
        wrote_ack: bool,
    },
}

/// Per-packet FEC receive context produced by [`Controller::on_packet_received`].
#[derive(Default)]
pub(crate) struct PacketRx {
    source_end: usize,
    suppress_datagrams: bool,
    recovered: Option<Recovery>,
}

impl PacketRx {
    /// Whether a `DATAGRAM` ending at `offset` should be delivered to the application.
    #[inline]
    pub(crate) fn should_deliver_datagram(&self, offset: usize) -> bool {
        !self.suppress_datagrams || offset > self.source_end
    }

    /// Validate and deliver any recovered application frames, returning the recovered block ID
    /// for feedback queuing.
    #[inline]
    pub(crate) fn deliver_recovered(
        self,
        mut deliver: impl FnMut(RecoveredFrame) -> Result<(), TransportError>,
    ) -> Result<Option<u64>, TransportError> {
        let Some(recovered) = self.recovered else {
            return Ok(None);
        };
        for payload in &recovered.payloads {
            validate_recovered(payload.clone())?;
        }
        for payload in recovered.payloads {
            deliver_recovered_payload(payload, &mut deliver)?;
        }
        Ok(Some(recovered.block))
    }
}

/// Connection-level FEC facade isolating ShadowQUIC FEC lifecycle, framing, and recovery from
/// core QUIC connection logic.
pub(crate) struct Controller {
    initial: DirectionalConfig,
    state: Option<Box<State>>,
}

impl Controller {
    pub(crate) fn new(initial: DirectionalConfig) -> Self {
        Self {
            initial,
            state: None,
        }
    }

    #[inline]
    pub(crate) fn is_active(&self) -> bool {
        self.state.is_some()
    }

    #[inline]
    pub(crate) fn source_reserve(&self) -> usize {
        self.state.as_deref().map_or(0, State::reserve)
    }

    #[inline]
    pub(crate) fn stats(&self) -> FecStats {
        self.state
            .as_deref()
            .map_or_else(FecStats::default, |s| s.stats)
    }

    #[inline]
    pub(crate) fn poll_timeout(&self, current: Option<Instant>, is_closed: bool) -> Option<Instant> {
        let fec_deadline = self
            .state
            .as_deref()
            .filter(|_| !is_closed)
            .and_then(State::deadline);
        match (current, fec_deadline) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    #[inline]
    pub(crate) fn reset_work(&mut self) {
        if let Some(state) = self.state.as_deref_mut() {
            state.reset_work();
        }
    }

    #[inline]
    pub(crate) fn handle_timeout(&mut self, now: Instant) {
        if let Some(state) = self.state.as_deref_mut() {
            state.reset_work();
            state.expire(now);
        }
    }

    #[inline]
    pub(crate) fn prepare_transmit(&mut self, now: Instant, capacity: usize) {
        if let Some(state) = self.state.as_deref_mut() {
            state.reset_work();
            state.expire(now);
            state.discard_oversize(capacity);
        }
    }

    #[inline]
    pub(crate) fn can_send_ack(&self, has_1rtt_crypto: bool, frame_space: usize) -> bool {
        has_1rtt_crypto
            && frame_space >= REPAIR_ACK_SIZE
            && self.state.as_deref().is_some_and(State::has_ack)
    }

    #[inline]
    pub(crate) fn can_send_repair(&self, has_1rtt_crypto: bool, max_size: usize) -> bool {
        has_1rtt_crypto
            && self
                .state
                .as_deref()
                .is_some_and(|s| s.has_repair(max_size))
    }

    pub(crate) fn arm_receive(
        &mut self,
        can_activate: bool,
        config: FecConfig,
    ) -> Result<(), FecError> {
        self.configure(
            can_activate,
            DirectionalConfig {
                rx: Some(config),
                tx: None,
            },
        )
    }

    pub(crate) fn enable_transmit(
        &mut self,
        can_activate: bool,
        config: FecConfig,
    ) -> Result<(), FecError> {
        self.configure(
            can_activate,
            DirectionalConfig {
                tx: Some(config),
                rx: None,
            },
        )
    }

    /// Activate preconfigured initial FEC settings once 1-RTT is established.
    /// Returns `true` if transmit-side FEC was enabled.
    pub(crate) fn activate_initial(&mut self, can_activate: bool) -> bool {
        let initial = mem::take(&mut self.initial);
        if initial.is_empty() {
            return false;
        }
        self.configure(can_activate, initial).is_ok() && initial.tx.is_some()
    }

    fn configure(
        &mut self,
        can_activate: bool,
        config: DirectionalConfig,
    ) -> Result<(), FecError> {
        if !can_activate {
            return Err(FecError::NotEstablished);
        }
        if let Some(state) = self.state.as_deref_mut() {
            state.config.merge(config)?;
        } else {
            self.state = Some(Box::new(State::new(config)));
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn populate_packet(
        &mut self,
        is_1rtt: bool,
        buf: &mut Vec<u8>,
        max_size: usize,
        largest_peer_pn: u64,
        stats: &mut FrameStats,
    ) -> PacketPlan {
        if !is_1rtt {
            return PacketPlan::Continue {
                reserve: 0,
                wrote_ack: false,
            };
        }
        let Some(state) = self.state.as_deref_mut() else {
            return PacketPlan::Continue {
                reserve: 0,
                wrote_ack: false,
            };
        };
        // Repairs are standalone and use the same packet builder and congestion accounting.
        if let Some(repair) = state.pop_repair(max_size.saturating_sub(buf.len()), largest_peer_pn)
        {
            repair.encode(buf);
            stats.repair_symbol += 1;
            return PacketPlan::RepairWritten;
        }
        let reserve = state.reserve();
        let effective_max = max_size.saturating_sub(reserve);
        let wrote_ack = if buf.len() + REPAIR_ACK_SIZE <= effective_max
            && let Some(block) = state.pop_ack()
        {
            encode_repair_ack(buf, block);
            stats.repair_ack += 1;
            true
        } else {
            false
        };
        PacketPlan::Continue { reserve, wrote_ack }
    }

    #[inline]
    pub(crate) fn protect_packet(
        &mut self,
        now: Instant,
        buffer: &mut Vec<u8>,
        payload_start: usize,
        max_size: usize,
        stream_frames: &[StreamMeta],
        stats: &mut FrameStats,
    ) {
        if buffer.len() + SourceSymbolId::SIZE <= max_size
            && let Some(state) = self.state.as_deref_mut()
            && let Some(id) = state.protect(now, &buffer[payload_start..], stream_frames)
        {
            id.encode(buffer);
            stats.source_symbol_id += 1;
        }
    }

    #[inline]
    pub(crate) fn on_packet_received(
        &mut self,
        now: Instant,
        number: u64,
        is_1rtt: bool,
        dedup_floor: u64,
        payload: &Bytes,
    ) -> Result<PacketRx, TransportError> {
        let Some(state) = self.state.as_deref_mut() else {
            return Ok(PacketRx::default());
        };
        state.expire(now);
        state.prune_recovered(dedup_floor);
        // On an armed receiver, discover the terminal SID before delivering any DATAGRAMs.
        // The coded prefix includes controls that recovery must not replay.
        if is_1rtt && state.config.rx.is_some() {
            scan_incoming_packet(payload, |id, source| state.source(now, number, id, source))
        } else {
            Ok(PacketRx::default())
        }
    }

    pub(crate) fn on_frame(
        &mut self,
        now: Instant,
        number: u64,
        frame: Frame,
        rx: &mut PacketRx,
    ) -> Result<Vec<StreamMeta>, TransportError> {
        match frame {
            Frame::SourceSymbolId(_) => {
                if rx.source_end == 0 {
                    warn!("ignoring SRC_SYMBOL_ID before receive-side FEC is enabled");
                }
                Ok(Vec::new())
            }
            Frame::RepairAck(block) => {
                let state = self.state.as_deref_mut().ok_or_else(|| {
                    TransportError::PROTOCOL_VIOLATION("inactive FEC feedback")
                })?;
                state.ack(now, number, block)
            }
            Frame::RepairSymbol(symbol) => {
                if let Some(state) = self
                    .state
                    .as_deref_mut()
                    .filter(|s| s.config.rx.is_some())
                {
                    rx.recovered = state.repair(now, number, symbol)?;
                } else {
                    warn!("ignoring REPAIR_SYMBOL before receive-side FEC is enabled");
                }
                Ok(Vec::new())
            }
        }
    }

    #[inline]
    pub(crate) fn queue_ack(&mut self, now: Instant, block: u64) {
        if let Some(state) = self.state.as_deref_mut() {
            state.queue_ack(now, block);
        }
    }
}

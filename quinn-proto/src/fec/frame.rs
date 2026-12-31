use bytes::{Buf, BufMut, Bytes};

use crate::{
    FrameType, TransportError,
    coding::{BufExt, BufMutExt},
    connection::FrameStats,
    frame::{self, IterErr},
};

use super::{PacketRx, state::Recovery};
#[cfg(any(test, feature = "__test-fec"))]
use super::config::PacketObserver;

pub(crate) const REPAIR_ACK_SIZE: usize = 6;
pub(crate) const MAX_FEC_BLOCK: u64 = u32::MAX as u64;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct SourceSymbolId {
    pub index: u8,
    pub block: u64,
}

impl SourceSymbolId {
    pub(crate) const SIZE: usize = 7;

    pub(crate) fn encode(&self, out: &mut impl BufMut) {
        out.write(FrameType::SRC_SYMBOL_ID);
        out.put_u8(self.index);
        put_block(out, self.block);
    }
}

#[derive(Clone, Debug)]
pub(crate) struct RepairSymbol {
    pub k_eff: u8,
    pub block: u64,
    pub index: u8,
    pub data: Bytes,
}

impl RepairSymbol {
    pub(crate) const HEADER_SIZE: usize = 7;

    pub(crate) fn size(&self) -> usize {
        Self::HEADER_SIZE + self.data.len()
    }

    pub(crate) fn encode(&self, out: &mut impl BufMut) {
        out.write(FrameType::REPAIR_SYMBOL);
        out.put_u8(self.k_eff);
        out.put_u8(self.index);
        put_block(out, self.block);
        out.put_slice(&self.data);
    }
}

pub(crate) fn encode_repair_ack(out: &mut impl BufMut, block: u64) {
    out.write(FrameType::REPAIR_ACK);
    put_block(out, block);
}

fn put_block(out: &mut impl BufMut, block: u64) {
    debug_assert!(block <= MAX_FEC_BLOCK);
    out.put_u32(block as u32);
}

fn get_block(input: &mut Bytes) -> Result<u64, IterErr> {
    if input.remaining() < size_of::<u32>() {
        return Err(IterErr::Malformed);
    }
    Ok(u64::from(input.get_u32()))
}

#[derive(Clone, Debug)]
pub(crate) enum Frame {
    SourceSymbolId(SourceSymbolId),
    RepairSymbol(RepairSymbol),
    RepairAck(u64),
}

impl Frame {
    pub(crate) fn ty(&self) -> FrameType {
        match self {
            Self::SourceSymbolId(_) => FrameType::SRC_SYMBOL_ID,
            Self::RepairSymbol(_) => FrameType::REPAIR_SYMBOL,
            Self::RepairAck(_) => FrameType::REPAIR_ACK,
        }
    }

    pub(crate) fn is_ack_eliciting(&self) -> bool {
        !matches!(self, Self::RepairAck(_))
    }

    pub(crate) fn decode(ty: FrameType, bytes: &mut Bytes) -> Result<Self, IterErr> {
        Ok(match ty {
            FrameType::SRC_SYMBOL_ID => {
                let index = bytes.get::<u8>()?;
                let block = get_block(bytes)?;
                if bytes.iter().any(|&byte| byte != 0) {
                    return Err(IterErr::Malformed);
                }
                Self::SourceSymbolId(SourceSymbolId { index, block })
            }
            FrameType::REPAIR_SYMBOL => {
                let k_eff = bytes.get::<u8>()?;
                let index = bytes.get::<u8>()?;
                let block = get_block(bytes)?;
                let data = std::mem::take(bytes);
                if data.is_empty() {
                    return Err(IterErr::Malformed);
                }
                Self::RepairSymbol(RepairSymbol {
                    k_eff,
                    block,
                    index,
                    data,
                })
            }
            FrameType::REPAIR_ACK => Self::RepairAck(get_block(bytes)?),
            _ => unreachable!("non-FEC frame type passed to fec::Frame::decode"),
        })
    }

    pub(crate) fn record_stat(&self, stats: &mut FrameStats) {
        match self {
            Self::SourceSymbolId(_) => stats.source_symbol_id += 1,
            Self::RepairSymbol(_) => stats.repair_symbol += 1,
            Self::RepairAck(_) => stats.repair_ack += 1,
        }
    }
}

/// Application frame recovered from an FEC block, excluding control frames.
pub(crate) enum RecoveredFrame {
    Stream {
        frame: frame::Stream,
        payload_len: usize,
    },
    Datagram {
        frame: frame::Datagram,
        frame_size: usize,
    },
}

/// Validate reconstruction before delivery; implicit lengths would consume coding padding.
pub(crate) fn validate_recovered(payload: Bytes) -> Result<(), TransportError> {
    let mut iter = frame::Iter::new(payload.clone())?;
    let mut offset = 0;
    let mut has_data = false;
    while let Some((frame, size)) = iter.next_with_size() {
        let frame = frame?;
        match frame {
            frame::Frame::Stream(_) | frame::Frame::Datagram(_) => {
                let ty = (&payload[offset..]).get_var().map_err(|_| {
                    TransportError::FRAME_ENCODING_ERROR("invalid recovered frame type")
                })?;
                let explicit = if matches!(frame, frame::Frame::Stream(_)) {
                    ty & 2 != 0
                } else {
                    ty & 1 != 0
                };
                if !explicit {
                    return Err(TransportError::FRAME_ENCODING_ERROR(
                        "implicit-length recovered data",
                    ));
                }
                has_data = true;
            }
            frame::Frame::Fec(Frame::SourceSymbolId(_) | Frame::RepairSymbol(_)) => {
                return Err(TransportError::FRAME_ENCODING_ERROR("nested FEC symbol"));
            }
            _ => {}
        }
        offset += size;
    }
    if !has_data {
        return Err(TransportError::FRAME_ENCODING_ERROR(
            "recovered symbol has no data frame",
        ));
    }
    Ok(())
}

/// Extract reconstructed application frames without replaying control effects.
pub(crate) fn deliver_recovered_payload(
    payload: Bytes,
    mut deliver: impl FnMut(RecoveredFrame) -> Result<(), TransportError>,
) -> Result<(), TransportError> {
    let payload_len = payload.len();
    let mut frames = frame::Iter::new(payload)?;
    while let Some((result, frame_size)) = frames.next_with_size() {
        match result? {
            frame::Frame::Stream(frame) => {
                deliver(RecoveredFrame::Stream { frame, payload_len })?;
            }
            frame::Frame::Datagram(frame) => {
                deliver(RecoveredFrame::Datagram { frame, frame_size })?;
            }
            // Including ACK, ECN, path, crypto, and FEC frames: never replay control effects.
            _ => {}
        }
    }
    Ok(())
}

/// Scan an incoming 1-RTT packet payload for a terminal SID or standalone repair symbol.
pub(super) fn scan_incoming_packet(
    payload: &Bytes,
    mut on_source: impl FnMut(SourceSymbolId, Bytes) -> Result<(bool, Option<Recovery>), TransportError>,
) -> Result<PacketRx, TransportError> {
    let mut scan = frame::Iter::new(payload.clone())?;
    let mut offset = 0;
    let mut only_padding = true;
    let mut has_data = false;
    let mut rx = PacketRx::default();
    while let Some((result, size)) = scan.next_with_size() {
        let frame = result?;
        match frame {
            frame::Frame::Fec(Frame::SourceSymbolId(id)) => {
                if !has_data {
                    return Err(TransportError::FRAME_ENCODING_ERROR(
                        "SID without protected data",
                    ));
                }
                rx.source_end = offset;
                (rx.suppress_datagrams, rx.recovered) = on_source(id, payload.slice(..offset))?;
            }
            frame::Frame::Fec(Frame::RepairSymbol(_)) if !only_padding => {
                return Err(TransportError::FRAME_ENCODING_ERROR(
                    "repair must be standalone",
                ));
            }
            frame::Frame::Stream(_) | frame::Frame::Datagram(_) => has_data = true,
            _ => {}
        }
        only_padding &= matches!(frame, frame::Frame::Padding);
        offset += size;
    }
    Ok(rx)
}

#[cfg(any(test, feature = "__test-fec"))]
pub(crate) struct PacketObservation(Option<(bool, bool)>);

#[cfg(any(test, feature = "__test-fec"))]
impl PacketObservation {
    pub(crate) fn begin(
        short_header: bool,
        observer: &Option<PacketObserver>,
        plaintext_payload: &[u8],
    ) -> Self {
        if !short_header || observer.is_none() {
            return Self(None);
        }
        let payload = Bytes::copy_from_slice(plaintext_payload);
        let mut source = false;
        let mut repair = false;
        for frame in frame::Iter::new(payload).expect("outgoing frame payload") {
            match frame.expect("outgoing frame") {
                frame::Frame::Fec(Frame::SourceSymbolId(_)) => source = true,
                frame::Frame::Fec(Frame::RepairSymbol(_)) => repair = true,
                _ => {}
            }
        }
        Self(Some((source, repair)))
    }

    pub(crate) fn finish(self, observer: &Option<PacketObserver>, encrypted_packet: &[u8]) {
        if let Some((source, repair)) = self.0 {
            observer.as_ref().unwrap()(encrypted_packet, source, repair);
        }
    }
}

#[cfg(test)]
mod test {
    use assert_matches::assert_matches;
    use bytes::Bytes;
    use hex_literal::hex;

    use super::*;
    use crate::frame::{Frame as QuicFrame, Iter};

    fn frames(buf: Vec<u8>) -> Vec<QuicFrame> {
        Iter::new(Bytes::from(buf))
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap()
    }

    #[test]
    fn fec_wire_frames() {
        let mut buf = Vec::new();
        let id = SourceSymbolId {
            index: 7,
            block: 0x01020304,
        };
        id.encode(&mut buf);
        assert_eq!(buf, hex!("7f01 07 01020304"));
        assert_eq!(buf.len(), SourceSymbolId::SIZE);
        assert_matches!(
            &frames(buf.clone())[0],
            QuicFrame::Fec(Frame::SourceSymbolId(x)) if *x == id
        );
        buf.extend_from_slice(&[0, 0]);
        assert_matches!(
            frames(buf.clone()).as_slice(),
            [QuicFrame::Fec(Frame::SourceSymbolId(x)), QuicFrame::Padding] if *x == id
        );
        buf.push(1);
        assert!(Iter::new(buf.into()).unwrap().next().unwrap().is_err());

        let repair = RepairSymbol {
            k_eff: 2,
            block: 0x01020304,
            index: 8,
            data: Bytes::from_static(b"abc\0"),
        };
        let mut buf = Vec::new();
        repair.encode(&mut buf);
        assert_eq!(buf, hex!("3d 02 08 01020304 61626300"));
        assert_eq!(buf.len(), repair.size());
        assert_matches!(
            &frames(buf.clone())[0],
            QuicFrame::Fec(Frame::RepairSymbol(x))
            if x.block == repair.block && x.k_eff == repair.k_eff && x.index == repair.index
                && x.data == repair.data
        );
        for end in 1..=RepairSymbol::HEADER_SIZE {
            assert!(
                Iter::new(Bytes::copy_from_slice(&buf[..end]))
                    .unwrap()
                    .next()
                    .unwrap()
                    .is_err()
            );
        }
        let mut buf = Vec::new();
        encode_repair_ack(&mut buf, MAX_FEC_BLOCK);
        assert_eq!(buf, hex!("7f02 ffffffff"));
        assert_eq!(buf.len(), REPAIR_ACK_SIZE);
        buf.push(1);
        let parsed = frames(buf);
        assert_matches!(
            parsed.as_slice(),
            [QuicFrame::Fec(Frame::RepairAck(MAX_FEC_BLOCK)), QuicFrame::Ping]
        );
        assert!(!parsed[0].is_ack_eliciting());
        assert!(!parsed[0].allow_in_0rtt());
    }
}

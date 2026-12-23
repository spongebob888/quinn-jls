use bytes::{Buf, BufMut};

use crate::{
    Duration,
    coding::{BufExt, BufMutExt},
    transport_parameters::{Error, TransportParameters},
};

/// Coding schemes supported by draft-zheng-quic-fec-extension-04.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum FecScheme {
    /// Systematic Reed–Solomon over GF(256).
    ReedSolomon = 8,
    /// One XOR parity symbol per block.
    Xor = 11,
}

impl FecScheme {
    pub(crate) fn from_id(id: u64) -> Option<Self> {
        match id {
            8 => Some(Self::ReedSolomon),
            11 => Some(Self::Xor),
            _ => None,
        }
    }
}

/// Opt-in fixed-block FEC configuration.
///
/// The wire framework follows draft-04. Symbol construction and repair keys use
/// xquic's conventions: plaintext before SID, zero padding, and RS coefficient
/// rows. These scheme-specific conventions are not specified by draft-04.
/// Encoding initially groups connection-wide data under flow ID zero. Repairs
/// obey congestion control; incomplete blocks expire without being flushed.
#[derive(Clone, Debug)]
pub struct FecConfig {
    pub(crate) encode: Schemes,
    pub(crate) decode: Schemes,
    pub(crate) sources: u16,
    pub(crate) repairs: u16,
    pub(crate) max_blocks: usize,
    pub(crate) max_bytes: usize,
    pub(crate) lifetime: Duration,
}

impl Default for FecConfig {
    fn default() -> Self {
        Self {
            encode: Schemes::new(&[FecScheme::ReedSolomon, FecScheme::Xor]),
            decode: Schemes::new(&[FecScheme::ReedSolomon, FecScheme::Xor]),
            sources: 8,
            repairs: 2,
            max_blocks: 32,
            max_bytes: 4 * 1024 * 1024,
            lifetime: Duration::from_secs(1),
        }
    }
}

impl FecConfig {
    /// Set encoder preferences; an empty slice disables sending protected data.
    pub fn encoder_schemes(&mut self, schemes: &[FecScheme]) -> &mut Self {
        self.encode = Schemes::new(schemes);
        self
    }
    /// Set decoder preferences; an empty slice disables receiving protected data.
    pub fn decoder_schemes(&mut self, schemes: &[FecScheme]) -> &mut Self {
        self.decode = Schemes::new(schemes);
        self
    }
    /// Set sources per full block, in 1..=256 (RS additionally needs k+r <= 255).
    pub fn source_symbols(&mut self, count: u16) -> &mut Self {
        assert!((1..=256).contains(&count));
        self.sources = count;
        self
    }
    /// Set RS repairs per block. XOR always emits exactly one repair.
    pub fn repair_symbols(&mut self, count: u16) -> &mut Self {
        assert!((1..=254).contains(&count));
        self.repairs = count;
        self
    }
    /// Set aggregate active block limit, in 1..=1024.
    pub fn max_blocks(&mut self, count: usize) -> &mut Self {
        assert!((1..=1024).contains(&count));
        self.max_blocks = count;
        self
    }
    /// Set aggregate FEC buffer budget in bytes; must be nonzero.
    pub fn max_buffer_bytes(&mut self, bytes: usize) -> &mut Self {
        assert!(bytes != 0);
        self.max_bytes = bytes;
        self
    }
    /// Set maximum block and queued repair lifetime; must be nonzero.
    pub fn block_lifetime(&mut self, duration: Duration) -> &mut Self {
        assert!(!duration.is_zero());
        self.lifetime = duration;
        self
    }
    pub(crate) fn validate(&self) {
        assert!(self.sources > 0 && self.sources <= 256);
        if self.encode.contains(FecScheme::ReedSolomon) {
            assert!(
                self.sources + self.repairs <= 255,
                "RS requires source + repair count <= 255"
            );
        }
    }
}

/// Copyable list storing recognized IDs, while retaining the wire count so a
/// server cannot hide an unknown selection in an otherwise singleton list.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct Schemes {
    ids: [Option<FecScheme>; 2],
    pub(crate) wire_count: u64,
}
impl Schemes {
    pub(crate) fn new(values: &[FecScheme]) -> Self {
        let mut list = Self::default();
        for &value in values {
            list.insert(value);
        }
        list.wire_count = list.iter().count() as u64;
        list
    }
    fn insert(&mut self, value: FecScheme) {
        if !self.contains(value) {
            if let Some(slot) = self.ids.iter_mut().find(|x| x.is_none()) {
                *slot = Some(value);
            }
        }
    }
    pub(crate) fn iter(&self) -> impl Iterator<Item = FecScheme> + '_ {
        self.ids.iter().copied().flatten()
    }
    pub(crate) fn contains(&self, scheme: FecScheme) -> bool {
        self.iter().any(|x| x == scheme)
    }
    pub(crate) fn select(&self, peer: &Self) -> Self {
        match self.iter().find(|&x| peer.contains(x)) {
            Some(scheme) => Self::new(&[scheme]),
            None => Self::default(),
        }
    }
    pub(crate) fn singleton(&self) -> Option<FecScheme> {
        if self.wire_count == 1 {
            self.iter().next()
        } else {
            None
        }
    }
    pub(crate) fn write(&self, out: &mut impl BufMut) {
        out.write_var(self.iter().count() as u64);
        for scheme in self.iter() {
            out.write_var(scheme as u64);
        }
    }
    pub(crate) fn read(input: &mut impl Buf) -> Result<Self, Error> {
        let mut result = Self::default();
        result.wire_count = input.get_var()?;
        if result.wire_count > input.remaining() as u64 {
            return Err(Error::Malformed);
        }
        for _ in 0..result.wire_count {
            if let Some(scheme) = FecScheme::from_id(input.get_var()?) {
                result.insert(scheme);
            }
        }
        if input.has_remaining() {
            return Err(Error::Malformed);
        }
        Ok(result)
    }
}

impl TransportParameters {
    pub(crate) fn clear_fec(&mut self) {
        self.fec_encode = None;
        self.fec_decode = None;
        self.fec_sources = None;
    }
    pub(crate) fn select_fec(&mut self, client: &Self) {
        self.fec_encode = self
            .fec_encode
            .zip(client.fec_decode)
            .map(|(local, peer)| local.select(&peer))
            .filter(|x| x.singleton().is_some());
        self.fec_decode = self
            .fec_decode
            .zip(client.fec_encode)
            .map(|(local, peer)| local.select(&peer))
            .filter(|x| x.singleton().is_some());
        if self.fec_encode.is_none() {
            self.fec_sources = None;
        }
        if client.fec_sources.is_none() {
            self.fec_decode = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unknown_ids_and_directional_selection() {
        let schemes = Schemes::read(&mut &[3, 42, 8, 11][..]).unwrap();
        assert_eq!(schemes.wire_count, 3);
        assert!(schemes.singleton().is_none());
        assert!(Schemes::read(&mut &[1, 8, 11][..]).is_err());
        let mut server = TransportParameters::default();
        server.fec_encode = Some(Schemes::new(&[FecScheme::ReedSolomon, FecScheme::Xor]));
        server.fec_decode = server.fec_encode;
        server.fec_sources = Some(8u32.into());
        let mut client = TransportParameters::default();
        client.fec_encode = Some(Schemes::new(&[FecScheme::Xor]));
        client.fec_decode = Some(Schemes::new(&[FecScheme::ReedSolomon]));
        client.fec_sources = Some(4u32.into());
        server.select_fec(&client);
        assert_eq!(
            server.fec_encode.unwrap().singleton(),
            Some(FecScheme::ReedSolomon)
        );
        assert_eq!(server.fec_decode.unwrap().singleton(), Some(FecScheme::Xor));
    }
}

//! Bounded ClientHello preflight for rustls's construction-time server parameters.
use super::*;
use crate::crypto::Session;

pub(super) struct DeferredSession {
    config: Arc<QuicServerConfig>,
    version: Version,
    offers: TransportParameters,
    selected: Option<TransportParameters>,
    buffered: Vec<u8>,
    session: Option<TlsSession>,
}
impl DeferredSession {
    pub(super) fn new(
        config: Arc<QuicServerConfig>,
        version: Version,
        offers: TransportParameters,
    ) -> Self {
        Self {
            config,
            version,
            offers,
            selected: None,
            buffered: Vec::new(),
            session: None,
        }
    }
    fn confirm(&self, peer: &TransportParameters) -> Result<(), TransportError> {
        let mut expected = self.offers;
        expected.select_fec(peer);
        let selected = self.selected.as_ref().unwrap();
        if expected.fec_encode != selected.fec_encode
            || expected.fec_decode != selected.fec_decode
            || expected.fec_sources != selected.fec_sources
        {
            return Err(TransportError::TRANSPORT_PARAMETER_ERROR(
                "ClientHello FEC selection changed",
            ));
        }
        Ok(())
    }
}
impl Session for DeferredSession {
    fn initial_keys(&self, cid: ConnectionId, side: Side) -> Keys {
        initial_keys(self.version, cid, side, &self.config.initial)
    }
    fn handshake_data(&self) -> Option<Box<dyn Any>> {
        self.session.as_ref()?.handshake_data()
    }
    fn peer_identity(&self) -> Option<Box<dyn Any>> {
        self.session.as_ref()?.peer_identity()
    }
    fn early_crypto(&self) -> Option<(Box<dyn HeaderKey>, Box<dyn crypto::PacketKey>)> {
        self.session.as_ref()?.early_crypto()
    }
    fn early_data_accepted(&self) -> Option<bool> {
        self.session.as_ref()?.early_data_accepted()
    }
    fn is_handshaking(&self) -> bool {
        self.session.as_ref().is_none_or(|s| s.is_handshaking())
    }
    fn read_handshake(&mut self, input: &[u8]) -> Result<bool, TransportError> {
        if let Some(session) = &mut self.session {
            return session.read_handshake(input);
        }
        const LIMIT: usize = 64 * 1024;
        if self.buffered.len().saturating_add(input.len()) > LIMIT {
            return Err(TransportError::CRYPTO_BUFFER_EXCEEDED(
                "FEC ClientHello exceeds 64 KiB",
            ));
        }
        self.buffered.extend_from_slice(input);
        if self.buffered.len() < 4 {
            return Ok(false);
        }
        if self.buffered[0] != 1 {
            return Err(malformed());
        }
        let length = ((self.buffered[1] as usize) << 16)
            | ((self.buffered[2] as usize) << 8)
            | self.buffered[3] as usize;
        if length + 4 > LIMIT {
            return Err(TransportError::CRYPTO_BUFFER_EXCEEDED(
                "FEC ClientHello exceeds 64 KiB",
            ));
        }
        if self.buffered.len() < length + 4 {
            return Ok(false);
        }
        let peer = client_parameters(&self.buffered[4..length + 4], self.version)?;
        let mut selected = self.offers;
        selected.select_fec(&peer);
        let mut session = TlsSession {
            version: self.version,
            got_handshake_data: false,
            next_secrets: None,
            inner: Connection::Server(
                rustls::quic::ServerConnection::new(
                    self.config.inner.clone(),
                    self.version,
                    to_vec(&selected),
                )
                .unwrap(),
            ),
            suite: self.config.initial,
        };
        // Feed the original contiguous CRYPTO bytes once, including any following messages.
        let ready = session.read_handshake(&self.buffered)?;
        self.buffered = Vec::new();
        self.selected = Some(selected);
        self.session = Some(session);
        if let Some(peer) = self.transport_parameters()? {
            self.confirm(&peer)?;
        }
        Ok(ready)
    }
    fn transport_parameters(&self) -> Result<Option<TransportParameters>, TransportError> {
        let Some(session) = &self.session else {
            return Ok(None);
        };
        let peer = session.transport_parameters()?;
        if let Some(peer) = &peer {
            self.confirm(peer)?;
        }
        Ok(peer)
    }
    fn local_transport_parameters(&self) -> Option<TransportParameters> {
        self.selected
    }
    fn write_handshake(&mut self, buf: &mut Vec<u8>) -> Option<Keys> {
        self.session.as_mut()?.write_handshake(buf)
    }
    fn next_1rtt_keys(&mut self) -> Option<KeyPair<Box<dyn crypto::PacketKey>>> {
        self.session.as_mut()?.next_1rtt_keys()
    }
    fn is_valid_retry(&self, cid: ConnectionId, header: &[u8], payload: &[u8]) -> bool {
        self.session
            .as_ref()
            .is_some_and(|s| s.is_valid_retry(cid, header, payload))
    }
    fn export_keying_material(
        &self,
        output: &mut [u8],
        label: &[u8],
        context: &[u8],
    ) -> Result<(), ExportKeyingMaterialError> {
        self.session
            .as_ref()
            .ok_or(ExportKeyingMaterialError)?
            .export_keying_material(output, label, context)
    }
    fn is_jls(&self) -> Option<bool> {
        self.session.as_ref().and_then(|s| s.is_jls())
    }
    fn is_jls_enabled(&self) -> bool {
        self.session
            .as_ref()
            .map_or(self.config.inner.jls_config.enable, |s| s.is_jls_enabled())
    }
    fn jls_upstream_addr(&self) -> Option<String> {
        self.session.as_ref().and_then(|s| s.jls_upstream_addr())
    }
    fn jls_chosen_user(&self) -> Option<String> {
        self.session.as_ref().and_then(|s| s.jls_chosen_user())
    }
}
fn malformed() -> TransportError {
    TransportError::PROTOCOL_VIOLATION("malformed ClientHello preflight")
}
fn take<'a>(input: &mut &'a [u8], len: usize) -> Result<&'a [u8], TransportError> {
    if len > input.len() {
        return Err(malformed());
    }
    let (value, remaining) = input.split_at(len);
    *input = remaining;
    Ok(value)
}
fn u16_length(input: &mut &[u8]) -> Result<usize, TransportError> {
    let bytes = take(input, 2)?;
    Ok(u16::from_be_bytes([bytes[0], bytes[1]]) as usize)
}
fn client_parameters(
    mut hello: &[u8],
    version: Version,
) -> Result<TransportParameters, TransportError> {
    take(&mut hello, 34)?; // legacy_version and random
    let length = take(&mut hello, 1)?[0] as usize;
    take(&mut hello, length)?;
    let length = u16_length(&mut hello)?;
    take(&mut hello, length)?;
    let length = take(&mut hello, 1)?[0] as usize;
    take(&mut hello, length)?;
    let length = u16_length(&mut hello)?;
    let mut extensions = take(&mut hello, length)?;
    if !hello.is_empty() {
        return Err(malformed());
    }
    let expected = if matches!(version, Version::V1Draft) {
        0xffa5
    } else {
        0x0039
    };
    let mut params = None;
    while !extensions.is_empty() {
        let ty = u16_length(&mut extensions)?;
        let length = u16_length(&mut extensions)?;
        let value = take(&mut extensions, length)?;
        if ty == expected {
            if params.is_some() {
                return Err(malformed());
            }
            params = Some(
                TransportParameters::read(Side::Server, &mut io::Cursor::new(value))
                    .map_err(TransportError::from)?,
            );
        }
    }
    // rustls remains authoritative for required extensions and all TLS validation.
    Ok(params.unwrap_or_else(TransportParameters::default))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn preflight_boundaries_and_duplicate_extensions() {
        let mut params = TransportParameters::default();
        params.fec_encode = Some(crate::fec::config::Schemes::new(&[crate::FecScheme::Xor]));
        params.fec_sources = Some(4u32.into());
        let value = to_vec(&params);
        let mut extensions = vec![0, 0x39];
        extensions.extend_from_slice(&(value.len() as u16).to_be_bytes());
        extensions.extend_from_slice(&value);
        let make = |ext: &[u8]| {
            let mut hello = vec![0; 34];
            hello.extend_from_slice(&[0, 0, 2, 0x13, 1, 1, 0]);
            hello.extend_from_slice(&(ext.len() as u16).to_be_bytes());
            hello.extend_from_slice(ext);
            hello
        };
        let hello = make(&extensions);
        assert_eq!(
            client_parameters(&hello, Version::V1).unwrap().fec_encode,
            params.fec_encode
        );
        for end in 0..hello.len() {
            assert!(client_parameters(&hello[..end], Version::V1).is_err());
        }
        extensions.extend_from_slice(&extensions.clone());
        assert!(client_parameters(&make(&extensions), Version::V1).is_err());
    }
}

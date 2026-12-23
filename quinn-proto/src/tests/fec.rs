use super::*;

fn transport(scheme: FecScheme) -> TransportConfig {
    let mut fec = FecConfig::default();
    fec.source_symbols(4)
        .encoder_schemes(&[scheme])
        .decoder_schemes(&[scheme]);
    let mut transport = TransportConfig::default();
    transport
        .fec_config(Some(fec))
        .enable_segmentation_offload(false)
        .deterministic_packet_numbers(true);
    transport
}

#[test]
fn fec_datagram_loss_and_late_originals() {
    let _guard = subscribe();
    for scheme in [FecScheme::Xor, FecScheme::ReedSolomon] {
        for reverse in [false, true] {
            let mut server = server_config();
            let mut config = transport(scheme);
            let capture = capture_fec(&mut config);
            server.transport_config(Arc::new(config));
            let mut client = client_config();
            let mut config = transport(scheme);
            let client_capture = capture_fec(&mut config);
            client.transport_config(Arc::new(config));
            let mut pair = Pair::new(Default::default(), server);
            let (client_ch, server_ch) = pair.connect_with(client);
            let (sender, ch, receiver, recv_ch, capture) = if reverse {
                (
                    &mut pair.server,
                    server_ch,
                    &mut pair.client,
                    client_ch,
                    capture,
                )
            } else {
                (
                    &mut pair.client,
                    client_ch,
                    &mut pair.server,
                    server_ch,
                    client_capture,
                )
            };
            let expected: Vec<_> = (0..4)
                .map(|i| Bytes::from(vec![i; 100 + i as usize]))
                .collect();
            for data in &expected {
                sender
                    .connections
                    .get_mut(&ch)
                    .unwrap()
                    .datagrams()
                    .send(data.clone(), false)
                    .unwrap();
                sender.drive_outgoing(pair.time);
            }
            let captured = capture.lock().unwrap();
            assert_eq!(captured.iter().filter(|(_, s, _)| *s).count(), 4);
            assert_eq!(
                captured.iter().filter(|(_, _, r)| *r).count(),
                if scheme == FecScheme::Xor { 1 } else { 2 }
            );
            let missing = if scheme == FecScheme::Xor { 1 } else { 2 };
            let mut delayed = Vec::new();
            for (transmit, bytes) in sender.outbound.drain(..) {
                assert!(transmit.segment_size.is_none());
                let source = captured
                    .iter()
                    .any(|(identity, s, _)| *s && identity == &bytes);
                if source && delayed.len() < missing {
                    delayed.push((transmit.ecn, bytes));
                } else {
                    receiver
                        .inbound
                        .push_back((pair.time, transmit.ecn, bytes.into()));
                }
            }
            drop(captured);
            let before = receiver.connections[&recv_ch].stats();
            receiver.drive(pair.time, sender.addr);
            let stats = receiver.connections[&recv_ch].stats();
            assert_eq!(stats.fec.recovered, missing as u64);
            assert_eq!(stats.path.rtt, before.path.rtt);
            assert_eq!(stats.path.cwnd, before.path.cwnd);
            assert_eq!(stats.path.lost_packets, before.path.lost_packets);
            let conn = receiver.connections.get_mut(&recv_ch).unwrap();
            let mut actual: Vec<_> = iter::from_fn(|| conn.datagrams().recv()).collect();
            actual.sort();
            let mut sorted = expected.clone();
            sorted.sort();
            assert_eq!(actual, sorted);
            for (ecn, bytes) in delayed {
                receiver.inbound.push_back((pair.time, ecn, bytes.into()));
            }
            receiver.drive(pair.time, sender.addr);
            assert!(
                receiver
                    .connections
                    .get_mut(&recv_ch)
                    .unwrap()
                    .datagrams()
                    .recv()
                    .is_none()
            );
            assert_eq!(
                receiver.connections[&recv_ch].stats().fec.recovered,
                missing as u64
            );
        }
    }
}

#[test]
fn fec_negotiation_disabled_and_independent_directions() {
    let _guard = subscribe();
    for client_enabled in [false, true] {
        for server_enabled in [false, true] {
            let mut server = server_config();
            if server_enabled {
                server.transport_config(Arc::new(transport(FecScheme::Xor)));
            }
            let mut client = client_config();
            if client_enabled {
                client.transport_config(Arc::new(transport(FecScheme::Xor)));
            }
            let mut pair = Pair::new(Default::default(), server);
            let (c, s) = pair.connect_with(client);
            for _ in 0..4 {
                pair.client_datagrams(c)
                    .send(Bytes::from_static(b"ordinary"), false)
                    .unwrap();
                pair.drive();
            }
            assert_eq!(
                pair.client_conn_mut(c).stats().fec.sources_tx != 0,
                client_enabled && server_enabled
            );
            assert!(pair.server_datagrams(s).recv().is_some());
        }
    }
    let mut server = server_config();
    let mut config = transport(FecScheme::ReedSolomon);
    config
        .fec
        .as_mut()
        .unwrap()
        .decoder_schemes(&[FecScheme::Xor]);
    server.transport_config(Arc::new(config));
    let mut client = client_config();
    let mut config = transport(FecScheme::Xor);
    config
        .fec
        .as_mut()
        .unwrap()
        .decoder_schemes(&[FecScheme::ReedSolomon]);
    client.transport_config(Arc::new(config));
    let mut pair = Pair::new(Default::default(), server);
    let (c, s) = pair.connect_with(client);
    for _ in 0..4 {
        pair.client_datagrams(c)
            .send(Bytes::from_static(b"xor"), false)
            .unwrap();
        pair.server_datagrams(s)
            .send(Bytes::from_static(b"rs"), false)
            .unwrap();
        pair.drive();
    }
    assert_eq!(pair.client_conn_mut(c).stats().fec.repairs_tx, 1);
    assert_eq!(pair.server_conn_mut(s).stats().fec.repairs_tx, 2);
}

#[test]
fn fec_fragmented_client_hello_and_hello_retry() {
    use crypto::{ClientConfig as _, ServerConfig as _};
    let mut params = TransportParameters::default();
    params.fec_encode = Some(crate::fec::config::Schemes::new(&[
        FecScheme::ReedSolomon,
        FecScheme::Xor,
    ]));
    params.fec_decode = params.fec_encode;
    params.fec_sources = Some(4u32.into());
    let client_crypto = Arc::new(client_crypto_with_alpn(vec![b"fec".to_vec()]));
    let mut client = client_crypto
        .start_session(1, "localhost", &params)
        .unwrap();
    let server_crypto = Arc::new(server_crypto_with_alpn(vec![b"fec".to_vec()]));
    let mut server = server_crypto.start_session(1, &params);
    assert!(server.is_handshaking());
    assert!(server.handshake_data().is_none());
    assert!(server.peer_identity().is_none());
    assert!(server.early_crypto().is_none());
    assert!(server.local_transport_parameters().is_none());
    let mut hello = Vec::new();
    assert!(client.write_handshake(&mut hello).is_none());
    for (i, byte) in hello.iter().enumerate() {
        server.read_handshake(&[*byte]).unwrap();
        if i + 1 < hello.len() {
            assert!(server.local_transport_parameters().is_none());
        }
    }
    let selected = server.local_transport_parameters().unwrap();
    assert_eq!(
        selected.fec_encode.unwrap().singleton(),
        Some(FecScheme::ReedSolomon)
    );
    assert_eq!(
        selected.fec_decode.unwrap().singleton(),
        Some(FecScheme::ReedSolomon)
    );
    let mut provider = default_provider();
    provider
        .kx_groups
        .retain(|g| g.name() == rustls::NamedGroup::secp256r1);
    let key = PrivatePkcs8KeyDer::from(CERTIFIED_KEY.signing_key.serialize_der());
    let mut crypto = rustls::ServerConfig::builder_with_provider(Arc::new(provider))
        .with_protocol_versions(&[&rustls::version::TLS13])
        .unwrap()
        .with_no_client_auth()
        .with_single_cert(
            vec![CERTIFIED_KEY.cert.der().clone()],
            PrivateKeyDer::from(key),
        )
        .unwrap();
    crypto.alpn_protocols = vec![b"fec".to_vec()];
    let mut config =
        ServerConfig::with_crypto(Arc::new(QuicServerConfig::try_from(crypto).unwrap()));
    config.transport_config(Arc::new(transport(FecScheme::ReedSolomon)));
    let mut pair = Pair::new(Default::default(), config);
    let mut config = ClientConfig::new(Arc::new(client_crypto_with_alpn(vec![b"fec".to_vec()])));
    config.transport_config(Arc::new(transport(FecScheme::ReedSolomon)));
    let (c, _) = pair.connect_with(config);
    for _ in 0..4 {
        pair.client_datagrams(c)
            .send(Bytes::from_static(b"hello retry"), false)
            .unwrap();
        pair.drive();
    }
    assert_eq!(pair.client_conn_mut(c).stats().fec.repairs_tx, 2);
}

#[test]
fn fec_retry_and_stream_fallback() {
    let _guard = subscribe();
    let mut server = server_config();
    server.transport_config(Arc::new(transport(FecScheme::Xor)));
    let mut client = client_config();
    client.transport_config(Arc::new(transport(FecScheme::Xor)));
    let mut pair = Pair::new(Default::default(), server);
    pair.server.handle_incoming = Box::new(validate_incoming);
    let (c, s) = pair.connect_with(client);
    let stream = pair.client_streams(c).open(Dir::Uni).unwrap();
    let data = vec![7; 16 * 1024];
    assert_eq!(
        pair.client_send(c, stream).write(&data).unwrap(),
        data.len()
    );
    pair.client_send(c, stream).finish().unwrap();
    pair.client.drive_outgoing(pair.time);
    // Ordinary STREAM loss remains repairable by normal QUIC retransmission.
    pair.client.outbound.pop_front();
    pair.drive();
    assert_eq!(pair.server_streams(s).accept(Dir::Uni), Some(stream));
    let mut recv = pair.server_recv(s, stream);
    let mut chunks = recv.read(true).unwrap();
    let mut actual = Vec::new();
    while let Some(chunk) = chunks.next(usize::MAX).unwrap() {
        actual.extend_from_slice(&chunk.bytes);
    }
    assert_eq!(actual, data);
    let _ = chunks.finalize();
}

#[test]
fn fec_resumption_does_not_remember_selections() {
    let _guard = subscribe();
    let mut server = server_config();
    server.transport_config(Arc::new(transport(FecScheme::Xor)));
    let mut client = client_config();
    let mut config = transport(FecScheme::Xor);
    let capture = capture_fec(&mut config);
    client.transport_config(Arc::new(config));
    let mut replacement = server.clone();
    let mut pair = Pair::new(Default::default(), server);
    pair.server.handle_incoming = Box::new(validate_incoming);
    let (c, _) = pair.connect_with(client.clone());
    for _ in 0..4 {
        pair.client_datagrams(c)
            .send(Bytes::from_static(b"coded"), false)
            .unwrap();
        pair.drive();
    }
    assert_eq!(pair.client_conn_mut(c).stats().fec.repairs_tx, 1);
    let now = pair.time;
    pair.client_conn_mut(c).close(now, VarInt(0), Bytes::new());
    pair.drive();
    // Keep the same TLS ticket store, but remove the server's current FEC offers.
    replacement.transport_config(Arc::new(TransportConfig::default()));
    pair.server.set_server_config(Some(Arc::new(replacement)));
    capture.lock().unwrap().clear();
    let c = pair.begin_connect(client);
    assert!(pair.client_conn_mut(c).has_0rtt());
    for _ in 0..4 {
        pair.client_datagrams(c)
            .send(Bytes::from_static(b"early"), false)
            .unwrap();
    }
    pair.client.drive_outgoing(pair.time);
    assert!(capture.lock().unwrap().is_empty());
    pair.drive();
    let s = pair.server.assert_accept();
    assert!(pair.client_conn_mut(c).accepted_0rtt());
    assert_eq!(
        pair.server_datagrams(s).recv(),
        Some(Bytes::from_static(b"early"))
    );
    for _ in 0..4 {
        pair.client_datagrams(c)
            .send(Bytes::from_static(b"ordinary"), false)
            .unwrap();
        pair.drive();
    }
    assert_eq!(pair.client_conn_mut(c).stats().fec.sources_tx, 0);
    assert!(capture.lock().unwrap().is_empty());
}

#[test]
fn fec_custom_crypto_without_selection_support() {
    struct StaticCrypto(Arc<QuicServerConfig>);
    impl crypto::ServerConfig for StaticCrypto {
        fn initial_keys(
            &self,
            version: u32,
            cid: ConnectionId,
        ) -> Result<crypto::Keys, crypto::UnsupportedVersion> {
            self.0.initial_keys(version, cid)
        }
        fn retry_tag(&self, version: u32, cid: ConnectionId, packet: &[u8]) -> [u8; 16] {
            self.0.retry_tag(version, cid, packet)
        }
        fn start_session(
            self: Arc<Self>,
            version: u32,
            params: &TransportParameters,
        ) -> Box<dyn crypto::Session> {
            assert!(params.fec_encode.is_none() && params.fec_decode.is_none());
            self.0.clone().start_session(version, params)
        }
    }
    let mut server = ServerConfig::with_crypto(Arc::new(StaticCrypto(Arc::new(server_crypto()))));
    server.transport_config(Arc::new(transport(FecScheme::Xor)));
    let mut client = client_config();
    client.transport_config(Arc::new(transport(FecScheme::Xor)));
    let mut pair = Pair::new(Default::default(), server);
    let (c, s) = pair.connect_with(client);
    for _ in 0..4 {
        pair.client_datagrams(c)
            .send(Bytes::from_static(b"ordinary"), false)
            .unwrap();
        pair.drive();
    }
    assert!(pair.server_datagrams(s).recv().is_some());
    assert_eq!(pair.client_conn_mut(c).stats().fec.sources_tx, 0);
}

#[test]
fn fec_jls_authenticated_handshake() {
    let _guard = subscribe();
    let key = PrivatePkcs8KeyDer::from(CERTIFIED_KEY.signing_key.serialize_der());
    let mut tls =
        QuicServerConfig::inner(vec![CERTIFIED_KEY.cert.der().clone()], key.into()).unwrap();
    tls.jls_config =
        rustls::jls::JlsServerConfig::new("fec-test".into(), "fec-key".into(), None, None).into();
    let mut server = ServerConfig::with_crypto(Arc::new(QuicServerConfig::try_from(tls).unwrap()));
    server.transport_config(Arc::new(transport(FecScheme::ReedSolomon)));
    let mut roots = RootCertStore::empty();
    roots.add(CERTIFIED_KEY.cert.der().clone()).unwrap();
    let mut tls = rustls::ClientConfig::builder_with_provider(Arc::new(default_provider()))
        .with_protocol_versions(&[&rustls::version::TLS13])
        .unwrap()
        .with_root_certificates(roots)
        .with_no_client_auth();
    tls.jls_config = rustls::jls::JlsClientConfig::new("fec-test", "fec-key");
    let mut client = ClientConfig::new(Arc::new(
        crypto::rustls::QuicClientConfig::try_from(tls).unwrap(),
    ));
    client.transport_config(Arc::new(transport(FecScheme::ReedSolomon)));
    let mut pair = Pair::new(Default::default(), server);
    let (c, s) = pair.connect_with(client);
    for _ in 0..4 {
        pair.client_datagrams(c)
            .send(Bytes::from_static(b"authenticated FEC"), false)
            .unwrap();
        pair.drive();
    }
    assert_eq!(pair.client_conn_mut(c).stats().fec.repairs_tx, 2);
    assert_eq!(iter::from_fn(|| pair.server_datagrams(s).recv()).count(), 4);
}

#[test]
fn fec_stream_retransmission_is_not_recoded() {
    let _guard = subscribe();
    let mut server = server_config();
    server.transport_config(Arc::new(transport(FecScheme::Xor)));
    let mut client = client_config();
    let mut config = transport(FecScheme::Xor);
    let capture = capture_fec(&mut config);
    client.transport_config(Arc::new(config));
    let mut pair = Pair::new(Default::default(), server);
    let (c, s) = pair.connect_with(client);
    let stream = pair.client_streams(c).open(Dir::Uni).unwrap();
    pair.client_send(c, stream)
        .write(b"retransmission fallback")
        .unwrap();
    pair.client_send(c, stream).finish().unwrap();
    pair.client.drive_outgoing(pair.time);
    let identities = capture.lock().unwrap();
    let before = pair.client.outbound.len();
    pair.client.outbound.retain(|(_, data)| {
        !identities
            .iter()
            .any(|(bytes, source, _)| *source && data == bytes)
    });
    assert_eq!(before - pair.client.outbound.len(), 1);
    drop(identities);
    pair.drive();
    assert_eq!(pair.server_streams(s).accept(Dir::Uni), Some(stream));
    let mut recv = pair.server_recv(s, stream);
    let mut chunks = recv.read(true).unwrap();
    assert_eq!(
        chunks.next(usize::MAX).unwrap().unwrap().bytes,
        &b"retransmission fallback"[..]
    );
    assert!(chunks.next(usize::MAX).unwrap().is_none());
    let _ = chunks.finalize();
    assert_eq!(pair.client_conn_mut(c).stats().fec.sources_tx, 1);
    assert_eq!(pair.client_conn_mut(c).stats().fec.repairs_tx, 0);
}

#[test]
fn fec_key_update_and_gso_stream_delivery() {
    let _guard = subscribe();
    for scheme in [FecScheme::Xor, FecScheme::ReedSolomon] {
        let mut server = server_config();
        let mut config = transport(scheme);
        config.enable_segmentation_offload(true);
        let config = Arc::new(config);
        server.transport_config(config.clone());
        let mut client = client_config();
        client.transport_config(config);
        let mut pair = Pair::new(Default::default(), server);
        let (c, s) = pair.connect_with(client);
        for index in 0..4 {
            if index == 2 {
                pair.client_conn_mut(c).force_key_update();
            }
            pair.client_datagrams(c)
                .send(Bytes::from_static(b"key update"), false)
                .unwrap();
            pair.drive();
        }
        assert_eq!(pair.client_conn_mut(c).stats().fec.sources_tx, 4);
        assert_eq!(
            pair.client_conn_mut(c).stats().fec.repairs_tx,
            if scheme == FecScheme::Xor { 1 } else { 2 }
        );
        assert_eq!(iter::from_fn(|| pair.server_datagrams(s).recv()).count(), 4);
        let stream = pair.client_streams(c).open(Dir::Uni).unwrap();
        let data = vec![23; 64 * 1024];
        assert_eq!(
            pair.client_send(c, stream).write(&data).unwrap(),
            data.len()
        );
        pair.client_send(c, stream).finish().unwrap();
        pair.drive();
        assert_eq!(pair.server_streams(s).accept(Dir::Uni), Some(stream));
        let mut recv = pair.server_recv(s, stream);
        let mut chunks = recv.read(true).unwrap();
        let mut received = Vec::new();
        while let Some(chunk) = chunks.next(usize::MAX).unwrap() {
            received.extend_from_slice(&chunk.bytes);
        }
        assert_eq!(received, data);
        let _ = chunks.finalize();
    }
}

#[test]
fn fec_recovered_validation_and_no_control_replay() {
    let _guard = subscribe();
    let mut pair = Pair::default();
    let (_, s) = pair.connect();
    let conn = pair.server_conn_mut(s);
    let before = conn.stats();
    // ACK of a never-sent packet and path/crypto controls must have no effects.
    let controls =
        Bytes::from_static(&[2, 63, 0, 0, 0, 0x1a, 0, 0, 0, 0, 0, 0, 0, 0, 6, 0, 1, 255]);
    conn.test_recovered_payload(controls).unwrap();
    assert_eq!(conn.stats().udp_rx.datagrams, before.udp_rx.datagrams);
    assert_eq!(conn.stats().path.rtt, before.path.rtt);
    assert_eq!(conn.stats().path.cwnd, before.path.cwnd);
    // Explicit-length STREAM with FIN, followed by recovered PADDING.
    conn.test_recovered_payload(Bytes::from_static(&[0x0b, 2, 3, b'a', b'b', b'c', 0, 0]))
        .unwrap();
    assert_eq!(
        conn.test_recovered_payload(Bytes::from_static(&[0x0f, 2, 3, 1, b'd']))
            .unwrap_err()
            .code,
        TransportErrorCode::FINAL_SIZE_ERROR
    );
    // A new stream cannot exceed the negotiated stream receive window.
    let mut payload = Vec::new();
    frame::StreamMeta {
        id: StreamId::new(Side::Client, Dir::Uni, 1),
        offsets: (1 << 40)..((1 << 40) + 1),
        fin: false,
    }
    .encode(true, &mut payload);
    payload.push(1);
    assert_eq!(
        conn.test_recovered_payload(payload.into())
            .unwrap_err()
            .code,
        TransportErrorCode::FLOW_CONTROL_ERROR
    );
}

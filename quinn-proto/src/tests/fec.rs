use std::sync::Mutex;

use super::*;
use crate::fec;

type FecCapture = Arc<Mutex<Vec<(Bytes, bool, bool)>>>;

/// Record encrypted identity after classifying plaintext, never inspect ciphertext for frames.
fn capture_fec(config: &mut TransportConfig) -> FecCapture {
    let packets = Arc::new(Mutex::new(Vec::new()));
    let captured = packets.clone();
    config.fec_packet_observer(Arc::new(move |data, source, repair| {
        if source || repair {
            let mut packets = captured.lock().unwrap();
            assert!(packets.len() < 1024, "test capture bound exceeded");
            packets.push((Bytes::copy_from_slice(data), source, repair));
        }
    }));
    packets
}

fn config() -> FecConfig {
    FecConfig::new(6, 4, Duration::from_millis(10)).unwrap()
}

#[test]
fn fec_datagram_loss_and_late_originals() {
    let _guard = subscribe();
    let mut client = client_config();
    let mut transport = TransportConfig::default();
    transport
        .enable_segmentation_offload(true)
        .deterministic_packet_numbers(true);
    let capture = capture_fec(&mut transport);
    client.transport_config(Arc::new(transport));
    let mut pair = Pair::default();
    let (c, s) = pair.connect_with(client);
    pair.server_conn_mut(s).arm_fec_receive(config()).unwrap();
    let ready = pair.server_streams(s).open(Dir::Uni).unwrap();
    pair.server_send(s, ready).write(b"ready").unwrap();
    pair.server_send(s, ready).finish().unwrap();
    pair.drive();
    assert_eq!(pair.client_streams(c).accept(Dir::Uni), Some(ready));
    let mut recv = pair.client_recv(c, ready);
    let mut chunks = recv.read(true).unwrap();
    assert_eq!(chunks.next(5).unwrap().unwrap().bytes, &b"ready"[..]);
    let _ = chunks.finalize();
    pair.client_conn_mut(c)
        .enable_fec_transmit(config())
        .unwrap();
    let reverse = FecConfig::new(7, 4, Duration::ZERO).unwrap();
    let client = pair.client_conn_mut(c);
    client.arm_fec_receive(reverse).unwrap();
    client.arm_fec_receive(reverse).unwrap();
    assert_eq!(
        client.arm_fec_receive(config()),
        Err(FecError::AlreadyConfigured)
    );
    assert_eq!(
        client.enable_fec_transmit(reverse),
        Err(FecError::AlreadyConfigured)
    );

    let expected: Vec<_> = (0..4).map(|i| Bytes::from(vec![0; 100 + i])).collect();
    for data in &expected {
        pair.client_datagrams(c).send(data.clone(), false).unwrap();
        pair.client.drive_outgoing(pair.time);
    }
    let captured = capture.lock().unwrap();
    assert_eq!(captured.iter().filter(|(_, s, _)| *s).count(), 4);
    assert_eq!(captured.iter().filter(|(_, _, r)| *r).count(), 2);
    let mut delayed = Vec::new();
    for (tx, bytes) in pair.client.outbound.drain(..) {
        if captured.iter().any(|(id, s, _)| *s && id == &bytes) && delayed.len() < 2 {
            delayed.push((tx.ecn, bytes));
        } else {
            pair.server
                .inbound
                .push_back((pair.time, tx.ecn, bytes.into()));
        }
    }
    drop(captured);
    let before = pair.server_conn_mut(s).stats();
    pair.server.drive(pair.time, pair.client.addr);
    let after = pair.server_conn_mut(s).stats();
    assert_eq!(after.fec.recovered, 2);
    assert_eq!(after.frame_tx.repair_ack, 1);
    assert_eq!(after.path.rtt, before.path.rtt);
    assert_eq!(after.path.cwnd, before.path.cwnd);
    assert_eq!(after.path.lost_packets, before.path.lost_packets);
    let mut actual: Vec<_> = iter::from_fn(|| pair.server_datagrams(s).recv()).collect();
    actual.sort();
    assert_eq!(actual, expected);
    for (ecn, bytes) in delayed {
        pair.server
            .inbound
            .push_back((pair.time, ecn, bytes.into()));
    }
    pair.server.drive(pair.time, pair.client.addr);
    assert!(pair.server_datagrams(s).recv().is_none());
    assert_eq!(pair.server_conn_mut(s).stats().fec.sources_tx, 0);
}

#[test]
fn fec_recovers_datagrams_from_gso_batched_repairs() {
    for pad_to_mtu in [false, true] {
        let mut client = client_config();
        let mut transport = TransportConfig::default();
        transport
            .enable_segmentation_offload(true)
            .deterministic_packet_numbers(true)
            .initial_mtu(1400)
            .mtu_discovery_config(None)
            .pad_to_mtu(pad_to_mtu);
        client.transport_config(Arc::new(transport));
        let mut pair = Pair::default();
        let (c, s) = pair.connect_with(client);
        let fec = FecConfig::new(4, 2, Duration::from_millis(10)).unwrap();
        pair.server_conn_mut(s).arm_fec_receive(fec).unwrap();
        let now = pair.time;
        let client = pair.client_conn_mut(c);
        client.enable_fec_transmit(fec).unwrap();
        let expected = [Bytes::from(vec![1; 800]), Bytes::from(vec![2; 794])];
        for data in &expected {
            client.datagrams().send(data.clone(), false).unwrap();
        }
        let mut packet = Vec::new();
        let sources = client.poll_transmit(now, 2, &mut packet).unwrap();
        let segment_size = sources.segment_size.expect("GSO-batched FEC sources");
        assert_eq!(packet.chunks(segment_size).count(), 2);
        assert_eq!(client.stats().fec.sources_tx, 2);
        assert_eq!(client.stats().fec.repairs_tx, 0);

        // Drop both sources and deliver only the two repair segments from the next batch.
        packet.clear();
        let repairs = client.poll_transmit(now, 2, &mut packet).unwrap();
        let segment_size = repairs.segment_size.expect("GSO-batched FEC repairs");
        assert_eq!(packet.chunks(segment_size).count(), 2);
        assert_eq!(client.stats().fec.repairs_tx, 2);
        for datagram in packet.chunks(segment_size) {
            pair.server
                .inbound
                .push_back((now, repairs.ecn, datagram.into()));
        }
        pair.drive_server();
        assert_eq!(pair.server_conn_mut(s).stats().fec.recovered, 2);
        assert_eq!(pair.server_datagrams(s).recv(), Some(expected[0].clone()));
        assert_eq!(pair.server_datagrams(s).recv(), Some(expected[1].clone()));
        assert!(pair.server_datagrams(s).recv().is_none());
    }
}

#[test]
fn fec_activation_requires_established_connection_and_is_directional() {
    let mut pair = Pair::default();
    let c = pair.begin_connect(client_config());
    assert_eq!(
        pair.client_conn_mut(c).enable_fec_transmit(config()),
        Err(FecError::NotEstablished)
    );
    pair.drive();
    let s = pair.server.assert_accept();
    pair.finish_connect(c, s);
    pair.client_datagrams(c)
        .send(Bytes::from_static(b"ordinary"), false)
        .unwrap();
    pair.drive();
    assert_eq!(pair.server_datagrams(s).recv().unwrap(), &b"ordinary"[..]);
    assert_eq!(pair.client_conn_mut(c).stats().fec.sources_tx, 0);
    pair.client_conn_mut(c).arm_fec_receive(config()).unwrap();
    pair.server_conn_mut(s).arm_fec_receive(config()).unwrap();
    pair.client_conn_mut(c)
        .enable_fec_transmit(config())
        .unwrap();
    pair.server_conn_mut(s)
        .enable_fec_transmit(config())
        .unwrap();
    pair.client_datagrams(c)
        .send(Bytes::from_static(b"client"), false)
        .unwrap();
    pair.server_datagrams(s)
        .send(Bytes::from_static(b"server"), false)
        .unwrap();
    pair.drive();
    assert_eq!(pair.server_datagrams(s).recv().unwrap(), &b"client"[..]);
    assert_eq!(pair.client_datagrams(c).recv().unwrap(), &b"server"[..]);
    for conn in [
        pair.client_conn_mut(c).stats(),
        pair.server_conn_mut(s).stats(),
    ] {
        assert_eq!(conn.fec.sources_tx, 1);
        assert_eq!(conn.fec.repairs_tx, 1);
        assert_eq!(conn.frame_tx.repair_ack, 0);
    }
}

#[test]
fn fec_source_and_repair_before_receive_is_armed() {
    let _guard = subscribe();
    for server_tx in [false, true] {
        let mut pair = Pair::default();
        let (c, s) = pair.connect();
        let fec = FecConfig::new(2, 1, Duration::ZERO).unwrap();
        pair.client_conn_mut(c).enable_fec_transmit(fec).unwrap();
        if server_tx {
            pair.server_conn_mut(s).enable_fec_transmit(fec).unwrap();
        }

        let early = Bytes::from_static(b"before arming");
        pair.client_datagrams(c).send(early.clone(), false).unwrap();
        pair.drive();
        let stats = pair.server_conn_mut(s).stats();
        assert_eq!(stats.frame_rx.source_symbol_id, 1);
        assert_eq!(stats.frame_rx.repair_symbol, 1);
        assert_eq!(stats.fec.sources_rx, 0);
        assert_eq!(stats.fec.repairs_rx, 0);
        assert_eq!(pair.server_datagrams(s).recv(), Some(early));

        pair.server_conn_mut(s).arm_fec_receive(fec).unwrap();
        let late = Bytes::from_static(b"after arming");
        pair.client_datagrams(c).send(late.clone(), false).unwrap();
        pair.drive();
        let stats = pair.server_conn_mut(s).stats().fec;
        assert_eq!(stats.sources_rx, 1);
        assert_eq!(stats.repairs_rx, 1);
        assert_eq!(pair.server_datagrams(s).recv(), Some(late));
    }
}

#[test]
fn fec_transmit_repair_count_can_change_without_rearming_peer() {
    let mut pair = Pair::default();
    let (c, s) = pair.connect();
    let fec = FecConfig::new(4, 1, Duration::ZERO).unwrap();
    assert_eq!(
        fec.with_repair_symbols(Some(0)),
        Err(FecError::InvalidRepairCount)
    );
    assert_eq!(
        fec.with_repair_symbols(Some(4)),
        Err(FecError::InvalidRepairCount)
    );
    let punctured = fec.with_repair_symbols(Some(1)).unwrap();
    // The peer's local repair count is irrelevant when it is receiving.
    pair.server_conn_mut(s).arm_fec_receive(punctured).unwrap();

    for (config, expected_repairs) in [
        (fec.with_repair_symbols(Some(3)).unwrap(), 3),
        (punctured, 1),
        (punctured.with_repair_symbols(None).unwrap(), 3),
    ] {
        let before_rx = pair.server_conn_mut(s).stats().fec.repairs_rx;
        let client = pair.client_conn_mut(c);
        client.enable_fec_transmit(config).unwrap();
        let before_tx = client.stats().fec.repairs_tx;
        let data = Bytes::from_static(b"punctured");
        client.datagrams().send(data.clone(), false).unwrap();
        pair.drive();
        assert_eq!(
            pair.client_conn_mut(c).stats().fec.repairs_tx - before_tx,
            expected_repairs
        );
        assert_eq!(
            pair.server_conn_mut(s).stats().fec.repairs_rx - before_rx,
            expected_repairs
        );
        assert_eq!(pair.server_datagrams(s).recv(), Some(data));
    }
}

#[test]
fn fec_stream_fin_and_fallback() {
    let _guard = subscribe();
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Feedback {
        Early,
        Queued,
        InFlight,
        Lost,
        NoRepair,
    }

    for (feedback, fin_only) in [
        (Feedback::Early, false),
        (Feedback::Early, true),
        (Feedback::Queued, false),
        (Feedback::Queued, true),
        (Feedback::InFlight, false),
        (Feedback::Lost, false),
        (Feedback::NoRepair, false),
    ] {
        let retransmit = matches!(
            feedback,
            Feedback::InFlight | Feedback::Lost | Feedback::NoRepair
        );
        let mut client = client_config();
        let mut transport = TransportConfig::default();
        transport
            .deterministic_packet_numbers(true)
            .mtu_discovery_config(None)
            .packet_threshold(2);
        let capture = capture_fec(&mut transport);
        client.transport_config(Arc::new(transport));
        let mut pair = Pair::default();
        let (c, s) = pair.connect_with(client);
        let fec = FecConfig::new(2, 1, Duration::ZERO).unwrap();
        pair.server_conn_mut(s).arm_fec_receive(fec).unwrap();
        pair.client_conn_mut(c).enable_fec_transmit(fec).unwrap();
        let stream = pair.client_streams(c).open(Dir::Uni).unwrap();
        let data = if fin_only {
            &b""[..]
        } else {
            &b"stream contents"[..]
        };
        if !fin_only {
            pair.client_send(c, stream).write(data).unwrap();
        }
        pair.client_send(c, stream).finish().unwrap();
        let before = pair.client_conn_mut(c).stats();
        pair.client.drive_outgoing(pair.time);
        let captured = capture.lock().unwrap();
        assert_eq!(captured.iter().filter(|(_, s, _)| *s).count(), 1);
        assert_eq!(captured.iter().filter(|(_, _, r)| *r).count(), 1);
        let repair = pair
            .client
            .outbound
            .drain(..)
            .find(|(_, bytes)| {
                captured
                    .iter()
                    .any(|(id, _, repair)| *repair && id == bytes)
            })
            .unwrap();
        pair.client.outbound.clear();
        drop(captured);

        let send_repair = |pair: &mut Pair| {
            let (tx, data) = &repair;
            pair.server
                .inbound
                .push_back((pair.time, tx.ecn, data.as_ref().into()));
            pair.drive_server();
            pair.client.drive_incoming(pair.time, pair.server.addr);
        };
        let trigger_loss = |pair: &mut Pair| {
            // ACK later, real packets to declare the withheld original lost, without PTO.
            for _ in 0..2 {
                pair.client_conn_mut(c).ping();
                pair.drive_client();
            }
            pair.drive_server();
            pair.client.drive_incoming(pair.time, pair.server.addr);
            pair.client.deliver_connection_events(c);
        };

        if matches!(feedback, Feedback::Early | Feedback::Lost) {
            send_repair(&mut pair);
            if feedback == Feedback::Lost {
                pair.client.discard_connection_events(c);
            } else {
                pair.client.deliver_connection_events(c);
                let after = pair.client_conn_mut(c).stats();
                assert_eq!(after.frame_rx.repair_ack - before.frame_rx.repair_ack, 1);
                assert_eq!(after.path.lost_packets, before.path.lost_packets);
            }
        }
        trigger_loss(&mut pair);
        let after_loss = pair.client_conn_mut(c).stats();
        assert!(
            after_loss.path.lost_packets > before.path.lost_packets,
            "{feedback:?}"
        );
        assert!(after_loss.path.congestion_events > before.path.congestion_events);
        assert_eq!(after_loss.frame_tx.stream - before.frame_tx.stream, 1);

        if feedback == Feedback::InFlight {
            pair.client.drive_outgoing(pair.time);
            assert_eq!(
                pair.client_conn_mut(c).stats().frame_tx.stream - before.frame_tx.stream,
                2
            );
            // Also lose the already-sent retransmission: feedback must prevent a third send.
            pair.client.outbound.clear();
        }
        if matches!(feedback, Feedback::Queued | Feedback::InFlight) {
            send_repair(&mut pair);
            pair.client.deliver_connection_events(c);
            assert_eq!(
                pair.client_conn_mut(c).stats().frame_rx.repair_ack - before.frame_rx.repair_ack,
                1
            );
        }
        if feedback == Feedback::InFlight {
            trigger_loss(&mut pair);
            assert!(
                pair.client_conn_mut(c).stats().path.lost_packets > after_loss.path.lost_packets
            );
        }
        pair.drive();
        assert_eq!(pair.server_streams(s).accept(Dir::Uni), Some(stream));
        let mut recv = pair.server_recv(s, stream);
        let mut chunks = recv.read(true).unwrap();
        if !fin_only {
            assert_eq!(chunks.next(usize::MAX).unwrap().unwrap().bytes, data);
        }
        assert!(chunks.next(usize::MAX).unwrap().is_none());
        let _ = chunks.finalize();
        let sender = pair.client_conn_mut(c).stats();
        assert_eq!(sender.fec.sources_tx, 1);
        assert_eq!(
            sender.frame_tx.stream - before.frame_tx.stream,
            if retransmit { 2 } else { 1 },
            "{feedback:?}"
        );
    }
}

#[test]
fn fec_stream_fills_mtu_without_padding() {
    const MTU: u16 = 1400;
    let mut transport = TransportConfig::default();
    transport
        .initial_mtu(MTU)
        .mtu_discovery_config(None)
        .pad_to_mtu(false);
    let mut client = client_config();
    client.transport_config(Arc::new(transport));
    let mut pair = Pair::default();
    let (c, _) = pair.connect_with(client);
    let now = pair.time;
    pair.client_conn_mut(c)
        .enable_fec_transmit(config())
        .unwrap();
    let stream = pair.client_streams(c).open(Dir::Uni).unwrap();
    let data = vec![0; 3 * usize::from(MTU)];
    assert_eq!(
        pair.client_send(c, stream).write(&data).unwrap(),
        data.len()
    );

    let conn = pair.client_conn_mut(c);
    let before = conn.stats();
    let mut packet = Vec::new();
    // The second STREAM frame also needs to encode a nonzero offset.
    for _ in 0..2 {
        packet.clear();
        let tx = conn.poll_transmit(now, 1, &mut packet).unwrap();
        assert_eq!(tx.size, usize::from(MTU));
    }
    let after = conn.stats();
    assert_eq!(after.frame_tx.stream - before.frame_tx.stream, 2);
    assert_eq!(after.fec.sources_tx - before.fec.sources_tx, 2);
}

#[test]
fn fec_datagram_uses_exact_frame_budget() {
    const MTU: u16 = 1400;
    let mut transport = TransportConfig::default();
    transport
        .initial_mtu(MTU)
        .mtu_discovery_config(None)
        .deterministic_packet_numbers(true)
        .pad_to_mtu(false);
    let mut client = client_config();
    client.transport_config(Arc::new(transport));
    let mut pair = Pair::default();
    let (c, s) = pair.connect_with(client);
    pair.server_conn_mut(s).arm_fec_receive(config()).unwrap();
    pair.client_conn_mut(c)
        .enable_fec_transmit(config())
        .unwrap();
    // The limit budgets for a four-byte packet number; PN sizing is absolute, so use a
    // four-byte packet number to test the exact fit.
    pair.client_conn_mut(c).test_set_next_packet_number(1 << 24);
    let max_size = pair.client_datagrams(c).max_size().unwrap();
    let data = Bytes::from(vec![1; max_size]);
    pair.client_datagrams(c).send(data.clone(), false).unwrap();
    let mut packet = Vec::new();
    let now = pair.time;
    let tx = pair
        .client_conn_mut(c)
        .poll_transmit(now, 1, &mut packet)
        .unwrap();
    assert_eq!(tx.size, usize::from(MTU));
    assert_eq!(pair.client_conn_mut(c).stats().fec.sources_tx, 1);
    pair.server
        .inbound
        .push_back((now, tx.ecn, packet.as_slice().into()));
    pair.drive_server();
    assert_eq!(pair.server_datagrams(s).recv(), Some(data));
}

#[test]
fn fec_repair_uses_actual_packet_number_length() {
    const MTU: u16 = 1400;
    for (number, repair_fits) in [(254, true), (255, false)] {
        let mut transport = TransportConfig::default();
        transport
            .initial_mtu(MTU)
            .mtu_discovery_config(None)
            .deterministic_packet_numbers(true);
        let mut client = client_config();
        client.transport_config(Arc::new(transport));
        let mut pair = Pair::default();
        let (c, _) = pair.connect_with(client);
        let now = pair.time;
        let conn = pair.client_conn_mut(c);
        conn.enable_fec_transmit(FecConfig::new(2, 1, Duration::ZERO).unwrap())
            .unwrap();
        // PN sizing is absolute: the repair needs a two-byte packet number once its PN
        // reaches 256, shrinking the capacity by a byte.
        conn.test_set_next_packet_number(number);
        // Fill a packet with two DATAGRAM frames. The one-byte packet number saves
        // three bytes relative to the public limit, making room for the second frame header.
        let payload = conn.datagrams().max_size().unwrap();
        for len in [payload / 2, payload - payload / 2] {
            conn.datagrams()
                .send(Bytes::from(vec![0; len]), false)
                .unwrap();
        }
        let mut packet = Vec::new();
        let source = conn.poll_transmit(now, 1, &mut packet).unwrap();
        assert_eq!(source.size, usize::from(MTU));
        assert_eq!(conn.stats().fec.sources_tx, 1);
        let before = conn.stats().fec;

        packet.clear();
        let next_size = conn.poll_transmit(now, 1, &mut packet).map(|tx| tx.size);
        assert_eq!(next_size, repair_fits.then_some(usize::from(MTU)));
        let after = conn.stats().fec;
        assert_eq!(after.repairs_tx - before.repairs_tx, u64::from(repair_fits));
        assert_eq!(after.evicted - before.evicted, u64::from(!repair_fits));
    }
}

#[test]
fn fec_timed_repair_with_padding_and_mtu_reduction() {
    const MTU: u16 = 1400;
    let mut transport = TransportConfig::default();
    transport
        .initial_mtu(MTU)
        .mtu_discovery_config(None)
        .enable_segmentation_offload(true)
        .deterministic_packet_numbers(true)
        .pad_to_mtu(true);
    let mut client = client_config();
    client.transport_config(Arc::new(transport));
    let mut pair = Pair::default();
    let (c, s) = pair.connect_with(client);
    pair.server_conn_mut(s).arm_fec_receive(config()).unwrap();
    let ordinary_max = pair.client_datagrams(c).max_size().unwrap();
    let reverse_max = pair.server_datagrams(s).max_size().unwrap();
    pair.client_datagrams(c)
        .send(Bytes::from(vec![6; ordinary_max]), false)
        .unwrap();
    pair.client_conn_mut(c)
        .enable_fec_transmit(config())
        .unwrap();
    let protected_max = pair.client_datagrams(c).max_size().unwrap();
    assert_eq!(ordinary_max - protected_max, fec::SourceSymbolId::SIZE);
    assert_eq!(pair.server_datagrams(s).max_size(), Some(reverse_max));
    assert_matches!(
        pair.client_datagrams(c)
            .send(Bytes::from(vec![6; protected_max + 1]), false),
        Err(SendDatagramError::TooLarge)
    );
    pair.drive();
    assert!(pair.server_datagrams(s).recv().is_none());
    assert_eq!(pair.client_conn_mut(c).stats().fec.sources_tx, 0);

    let short = Bytes::from_static(b"short\0");
    pair.client_datagrams(c).send(short.clone(), false).unwrap();
    let now = pair.time;
    let mut packet = Vec::new();
    let source = pair
        .client_conn_mut(c)
        .poll_transmit(now, 10, &mut packet)
        .unwrap();
    assert!(source.segment_size.is_none());
    assert_eq!(source.size, usize::from(MTU));
    assert_eq!(pair.client_conn_mut(c).stats().fec.sources_tx, 1);
    assert_eq!(
        pair.client_conn_mut(c).poll_timeout(),
        Some(now + Duration::from_millis(10))
    );
    // Inspect the authenticated original without delivering it to the connection.
    pair.server.capture_inbound_packets = true;
    pair.server
        .inbound
        .push_back((now, source.ecn, packet.as_slice().into()));
    pair.server.drive_incoming(now, pair.client.addr);
    pair.server.discard_connection_events(s);
    let payload = pair.server.captured_packets.pop().unwrap();
    let mut frames = frame::Iter::new(payload.into()).unwrap();
    let mut coded_len = 0;
    let mut has_datagram = false;
    loop {
        let (frame, size) = frames.next_with_size().unwrap();
        match frame.unwrap() {
            Frame::Fec(fec::Frame::SourceSymbolId(_)) => break,
            Frame::Padding => panic!("padding must follow the source marker"),
            Frame::Datagram(_) => has_datagram = true,
            _ => {}
        }
        coded_len += size;
    }
    assert!(has_datagram);
    assert_matches!(frames.next().unwrap().unwrap(), Frame::Padding);
    assert!(frames.all(|frame| matches!(frame.unwrap(), Frame::Padding)));

    packet.clear();
    pair.time = now + Duration::from_millis(10);
    let now = pair.time;
    pair.client_conn_mut(c).handle_timeout(now);
    let repair = pair
        .client_conn_mut(c)
        .poll_transmit(now, 10, &mut packet)
        .unwrap();
    assert!(repair.segment_size.is_none());
    assert_eq!(repair.size, usize::from(MTU));
    pair.server
        .inbound
        .push_back((now, repair.ecn, packet.as_slice().into()));
    pair.drive_server();
    let payload = pair.server.captured_packets.pop().unwrap();
    let mut frames = frame::Iter::new(payload.into()).unwrap();
    let Frame::Fec(fec::Frame::RepairSymbol(repair)) = frames.next().unwrap().unwrap() else {
        panic!("expected repair followed by zero padding");
    };
    assert_eq!(repair.k_eff, 1);
    assert!(repair.data.len() > coded_len);
    assert!(repair.data[coded_len..].iter().all(|&byte| byte == 0));
    assert!(frames.next().is_none());
    assert_eq!(pair.server_datagrams(s).recv().unwrap(), short);
    assert_eq!(pair.server_conn_mut(s).stats().fec.recovered, 1);
    pair.drive();

    // A repair for a wide source no longer fits after a path MTU reduction.
    let wide = Bytes::from(vec![7; 1250]);
    pair.client_datagrams(c).send(wide.clone(), false).unwrap();
    pair.drive_client();
    pair.drive_server();
    assert_eq!(pair.server_datagrams(s).recv().unwrap(), wide);
    assert_eq!(pair.client_conn_mut(c).stats().fec.sources_tx, 2);
    pair.client_conn_mut(c).test_set_path_mtu(1200);
    let max = pair.client_datagrams(c).max_size().unwrap();
    assert_eq!(max, protected_max - 200);
    let protected = Bytes::from(vec![8; max]);
    pair.client_datagrams(c)
        .send(protected.clone(), false)
        .unwrap();
    pair.time += Duration::from_millis(10);
    let now = pair.time;
    pair.client_conn_mut(c).handle_timeout(now);
    pair.drive_client();
    pair.drive_server();
    assert_eq!(pair.server_datagrams(s).recv().unwrap(), protected);
    let stats = pair.client_conn_mut(c).stats();
    assert_eq!(stats.fec.sources_tx, 3);
    assert_eq!(stats.fec.repairs_tx, 1);
    assert!(stats.fec.evicted > 0);
}

#[test]
fn fec_initial_config_recovers_with_different_parameters_in_each_direction() {
    let timeout = Duration::from_millis(10);
    let client_to_server = FecConfig::new(2, 1, Duration::ZERO).unwrap();
    let server_to_client = FecConfig::new(8, 3, timeout).unwrap();
    let mut client = client_config();
    let mut server = server_config();
    let mut client_transport = TransportConfig::default();
    let client_capture = capture_fec(&mut client_transport);
    let mut server_transport = TransportConfig::default();
    let server_capture = capture_fec(&mut server_transport);
    client
        .transport_config(Arc::new(client_transport))
        .initial_fec_transmit(Some(client_to_server))
        .initial_fec_receive(Some(server_to_client));
    server
        .transport_config(Arc::new(server_transport))
        .initial_fec_transmit(Some(server_to_client))
        .initial_fec_receive(Some(client_to_server));
    let mut pair = Pair::new(Default::default(), server);
    let (c, s) = pair.connect_with(client);

    let client_data = Bytes::from_static(b"client 1-RTT");
    let server_data = Bytes::from_static(b"server 1-RTT");
    pair.client_datagrams(c)
        .send(client_data.clone(), false)
        .unwrap();
    pair.server_datagrams(s)
        .send(server_data.clone(), false)
        .unwrap();

    let is_source = |capture: &FecCapture, packet: &BytesMut| {
        capture
            .lock()
            .unwrap()
            .iter()
            .any(|(bytes, source, _)| *source && bytes.as_ref() == packet.as_ref())
    };
    pair.drive_client();
    pair.server
        .inbound
        .retain(|(_, _, packet)| !is_source(&client_capture, packet));
    pair.drive_server();
    pair.client
        .inbound
        .retain(|(_, _, packet)| !is_source(&server_capture, packet));
    assert_eq!(pair.server_datagrams(s).recv(), Some(client_data));
    assert_eq!(pair.client_datagrams(c).recv(), None);
    assert_eq!(pair.server_conn_mut(s).stats().fec.repairs_tx, 0);

    pair.time += timeout;
    let now = pair.time;
    pair.server_conn_mut(s).handle_timeout(now);
    pair.drive();
    assert_eq!(pair.client_datagrams(c).recv(), Some(server_data));
    let client = pair.client_conn_mut(c).stats().fec;
    let server = pair.server_conn_mut(s).stats().fec;
    assert_eq!(
        (client.sources_tx, client.sources_rx, client.recovered),
        (1, 0, 1)
    );
    assert_eq!(
        (server.sources_tx, server.sources_rx, server.recovered),
        (1, 0, 1)
    );
    assert_eq!((client.repairs_tx, server.repairs_tx), (1, 2));
    assert_eq!((client.repairs_rx, server.repairs_rx), (2, 1));
}

#[test]
fn fec_initial_config_skips_0rtt() {
    let fec = FecConfig::new(2, 1, Duration::ZERO).unwrap();
    let mut client = client_config();
    let mut server = server_config();
    client.initial_fec(Some(fec));
    server.initial_fec(Some(fec));
    let mut pair = Pair::new(Default::default(), server);
    let (c, _) = pair.connect_with(client.clone());
    let now = pair.time;
    pair.client_conn_mut(c)
        .close(now, 0u32.into(), Bytes::new());
    pair.drive();

    let c = pair.begin_connect(client);
    assert!(pair.client_conn_mut(c).has_0rtt());
    let early = Bytes::from_static(b"early data");
    pair.client_datagrams(c).send(early.clone(), false).unwrap();
    pair.drive();
    let s = pair.server.assert_accept();
    assert!(pair.client_conn_mut(c).accepted_0rtt());
    assert_eq!(pair.server_datagrams(s).recv(), Some(early));
    assert_eq!(pair.client_conn_mut(c).stats().fec.sources_tx, 0);
    assert_eq!(pair.server_conn_mut(s).stats().fec.sources_rx, 0);

    let data = Bytes::from_static(b"resumed 1-RTT");
    pair.client_datagrams(c).send(data.clone(), false).unwrap();
    pair.drive();
    assert_eq!(pair.server_datagrams(s).recv(), Some(data));
    assert_eq!(pair.client_conn_mut(c).stats().fec.sources_tx, 1);
    assert_eq!(pair.server_conn_mut(s).stats().fec.sources_rx, 1);
}

#[test]
fn fec_activation_is_not_resumed_in_0rtt_or_1rtt() {
    let mut pair = Pair::default();
    let client = client_config();
    let (c, s) = pair.connect_with(client.clone());
    pair.server_conn_mut(s).arm_fec_receive(config()).unwrap();
    pair.client_conn_mut(c)
        .enable_fec_transmit(config())
        .unwrap();
    let now = pair.time;
    pair.client_conn_mut(c)
        .close(now, 0u32.into(), Bytes::new());
    pair.drive();

    let c = pair.begin_connect(client);
    assert!(pair.client_conn_mut(c).has_0rtt());
    assert_eq!(
        pair.client_conn_mut(c).arm_fec_receive(config()),
        Err(FecError::NotEstablished)
    );
    assert_eq!(
        pair.client_conn_mut(c).enable_fec_transmit(config()),
        Err(FecError::NotEstablished)
    );
    let data = Bytes::from_static(b"early data");
    pair.client_datagrams(c).send(data.clone(), false).unwrap();
    pair.drive();
    let s = pair.server.assert_accept();
    assert!(pair.client_conn_mut(c).accepted_0rtt());
    assert_eq!(pair.server_datagrams(s).recv().unwrap(), data);
    let data = Bytes::from_static(b"resumed 1-RTT");
    pair.client_datagrams(c).send(data.clone(), false).unwrap();
    pair.drive();
    assert_eq!(pair.server_datagrams(s).recv().unwrap(), data);
    assert_eq!(pair.client_conn_mut(c).stats().fec.sources_tx, 0);
    assert_eq!(pair.server_conn_mut(s).stats().fec.sources_rx, 0);
}

#[test]
fn fec_recovered_validation_and_no_control_replay() {
    let mut pair = Pair::default();
    let (_, s) = pair.connect();
    let conn = pair.server_conn_mut(s);
    let before = conn.stats();
    // ACK of a never-sent packet and path/crypto controls are never replayed.
    let controls =
        Bytes::from_static(&[2, 63, 0, 0, 0, 0x1a, 0, 0, 0, 0, 0, 0, 0, 0, 6, 0, 1, 255]);
    conn.test_recovered_payload(controls).unwrap();
    assert_eq!(conn.stats().path.rtt, before.path.rtt);
    assert_eq!(conn.stats().path.cwnd, before.path.cwnd);
    assert!(fec::validate_recovered(Bytes::from_static(b"\x30a\0")).is_err());
    assert!(fec::validate_recovered(Bytes::from_static(b"\x31\x01a\0")).is_ok());
    conn.test_recovered_payload(Bytes::from_static(&[0x0b, 2, 3, b'a', b'b', b'c', 0, 0]))
        .unwrap();
    assert_eq!(
        conn.test_recovered_payload(Bytes::from_static(&[0x0f, 2, 3, 1, b'd']))
            .unwrap_err()
            .code,
        TransportErrorCode::FINAL_SIZE_ERROR
    );
}

#[test]
fn fec_jls_authenticated_activation() {
    let key = PrivatePkcs8KeyDer::from(CERTIFIED_KEY.signing_key.serialize_der());
    let mut tls =
        QuicServerConfig::inner(vec![CERTIFIED_KEY.cert.der().clone()], key.into()).unwrap();
    tls.jls_config =
        rustls::jls::JlsServerConfig::new("fec-test".into(), "fec-key".into(), None, None).into();
    let server = ServerConfig::with_crypto(Arc::new(QuicServerConfig::try_from(tls).unwrap()));
    let mut roots = RootCertStore::empty();
    roots.add(CERTIFIED_KEY.cert.der().clone()).unwrap();
    let mut tls = rustls::ClientConfig::builder_with_provider(Arc::new(default_provider()))
        .with_protocol_versions(&[&rustls::version::TLS13])
        .unwrap()
        .with_root_certificates(roots)
        .with_no_client_auth();
    tls.jls_config = rustls::jls::JlsClientConfig::new("fec-test", "fec-key");
    let client = ClientConfig::new(Arc::new(
        crypto::rustls::QuicClientConfig::try_from(tls).unwrap(),
    ));
    let mut pair = Pair::new(Default::default(), server);
    let (c, s) = pair.connect_with(client);
    pair.server_conn_mut(s).arm_fec_receive(config()).unwrap();
    pair.client_conn_mut(c)
        .enable_fec_transmit(config())
        .unwrap();
    pair.client_datagrams(c)
        .send(Bytes::from_static(b"JLS"), false)
        .unwrap();
    pair.drive();
    assert_eq!(pair.server_datagrams(s).recv().unwrap(), &b"JLS"[..]);
    assert_eq!(pair.client_conn_mut(c).stats().fec.repairs_tx, 1);
}

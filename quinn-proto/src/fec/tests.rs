use super::*;

fn state(scheme: FecScheme) -> State {
    let mut config = FecConfig::default();
    config
        .source_symbols(4)
        .encoder_schemes(&[scheme])
        .decoder_schemes(&[scheme]);
    let mut state = State::new(config);
    let mut peer = TransportParameters::default();
    peer.fec_encode = Some(config::Schemes::new(&[scheme]));
    peer.fec_decode = peer.fec_encode;
    peer.fec_sources = Some(4u32.into());
    state.negotiate(false, &peer, None).unwrap();
    state.reset_work();
    state
}

#[test]
fn loss_reordering_and_late_originals() {
    let now = Instant::now();
    for scheme in [FecScheme::Xor, FecScheme::ReedSolomon] {
        let mut send = state(scheme);
        let mut recv = state(scheme);
        let inputs: Vec<_> = (0..4).map(|i| Bytes::from(vec![i as u8; 15 + i])).collect();
        let ids: Vec<_> = inputs
            .iter()
            .map(|p| send.protect(now, p).unwrap())
            .collect();
        let mut repairs = Vec::new();
        while let Some(r) = send.pop_repair(1500) {
            repairs.push(r);
        }
        // Repairs arrive before sources; two independent equations recover two RS erasures.
        for r in repairs {
            assert!(recv.repair(now, r).unwrap().is_empty());
        }
        let missing = if scheme == FecScheme::Xor { 1 } else { 2 };
        let mut recovered = Vec::new();
        for i in missing..4 {
            recovered.extend(recv.source(now, ids[i], inputs[i].clone()).unwrap().1);
        }
        assert_eq!(recovered.len(), missing);
        for (i, payload) in recovered.iter().enumerate() {
            assert_eq!(&payload[..inputs[i].len()], &inputs[i]);
            assert!(payload[inputs[i].len()..].iter().all(|&b| b == 0));
        }
        for i in 0..4 {
            assert!(recv.source(now, ids[i], inputs[i].clone()).unwrap().0);
        }
        assert!(recv.receive.is_empty());
        assert_eq!(recv.stats.recovered, missing as u64);
    }
}

#[test]
fn expiry_eviction_and_rank_failure() {
    let now = Instant::now();
    let mut recv = state(FecScheme::ReedSolomon);
    recv.config.max_blocks = 1;
    let id = SourceSymbolId {
        flow: 0,
        payload: 0,
    };
    recv.source(now, id, Bytes::from_static(b"abc")).unwrap();
    recv.source(
        now,
        SourceSymbolId { payload: 256, ..id },
        Bytes::from_static(b"abc"),
    )
    .unwrap();
    assert_eq!(recv.receive.len(), 1);
    assert_eq!(recv.stats.evicted, 1);
    // Retiring a failed block does not suppress an original never previously delivered.
    assert!(
        !recv
            .source(
                now,
                SourceSymbolId { payload: 1, ..id },
                Bytes::from_static(b"abc")
            )
            .unwrap()
            .0
    );
    assert!(
        recv.source(
            now,
            SourceSymbolId { payload: 1, ..id },
            Bytes::from_static(b"abc")
        )
        .unwrap()
        .0
    );
    recv.expire(now + crate::Duration::from_secs(2));
    assert!(recv.receive.is_empty());
    assert_eq!(recv.stats.failed_blocks, 2);
    let mut recv = state(FecScheme::ReedSolomon);
    for index in 0..4 {
        let r = RepairSymbol {
            flow: 0,
            block: 0,
            index,
            key: Bytes::from_static(&[1, 1, 1, 1]),
            data: Bytes::from_static(b"abc"),
        };
        assert!(recv.repair(now, r).unwrap().is_empty());
    }
    assert_eq!(recv.stats.recovered, 0);
    recv.reset_work();
    recv.source(now, id, Bytes::from_static(b"abc")).unwrap();
    assert!(recv.source(now, id, Bytes::from_static(b"bad")).is_err());
}

#[test]
fn memory_work_and_sender_expiry() {
    let now = Instant::now();
    for scheme in [FecScheme::Xor, FecScheme::ReedSolomon] {
        let mut send = state(scheme);
        send.config.max_bytes = 4096;
        for _ in 0..3 {
            send.protect(now, b"incomplete").unwrap();
        }
        send.expire(now + crate::Duration::from_secs(2));
        assert!(send.pending.is_empty());
        assert_eq!(send.send_sources.capacity(), 0);
        assert_eq!(send.next_block, 1);
        assert_eq!(send.deadline(), None);
        for _ in 0..4 {
            send.protect(now, b"full").unwrap();
        }
        assert!(send.bytes() <= send.config.max_bytes);
        let mut recv = state(scheme);
        recv.work = 0;
        for index in 1..4 {
            recv.source(
                now,
                SourceSymbolId {
                    flow: 0,
                    payload: 256 + index,
                },
                Bytes::from_static(b"full"),
            )
            .unwrap();
        }
        while let Some(repair) = send.pop_repair(1500) {
            recv.repair(now, repair).unwrap();
        }
        assert_eq!(recv.stats.recovered, 0);
        assert!(recv.receive.is_empty());
        assert_eq!(recv.stats.failed_blocks, 1);
        assert_eq!(send.pending.capacity(), 0);
        let mut recv = state(scheme);
        recv.config.max_bytes = 2048;
        for block in 0..1000 {
            recv.source(
                now,
                SourceSymbolId {
                    flow: block % 8,
                    payload: block << 8,
                },
                Bytes::from_static(b"bounded"),
            )
            .unwrap();
            assert!(recv.bytes() <= recv.config.max_bytes);
            assert!(recv.blocks() <= recv.config.max_blocks);
        }
        recv.expire(now + crate::Duration::from_secs(2));
        assert!(recv.bytes() <= recv.config.max_bytes);
    }
    let mut config = FecConfig::default();
    config.max_buffer_bytes(1);
    let mut recv = State::new(config);
    let mut peer = TransportParameters::default();
    peer.fec_decode = Some(config::Schemes::new(&[FecScheme::ReedSolomon]));
    recv.negotiate(false, &peer, None).unwrap();
    assert!(recv.encoder.is_none());
    assert_eq!(recv.bytes(), 0);
}

#[test]
fn xor_maximum_block_recovers_with_bounded_work() {
    let now = Instant::now();
    let mut config = FecConfig::default();
    config
        .encoder_schemes(&[FecScheme::Xor])
        .decoder_schemes(&[FecScheme::Xor])
        .source_symbols(256);
    let mut peer = TransportParameters::default();
    peer.fec_encode = Some(config::Schemes::new(&[FecScheme::Xor]));
    peer.fec_decode = peer.fec_encode;
    peer.fec_sources = Some(256u32.into());
    let mut send = State::new(config.clone());
    let mut recv = State::new(config);
    send.negotiate(false, &peer, None).unwrap();
    recv.negotiate(false, &peer, None).unwrap();
    send.reset_work();
    recv.reset_work();
    for index in 0..256 {
        let data = Bytes::from(vec![index as u8; 32]);
        let id = send.protect(now, &data).unwrap();
        if index != 127 {
            assert!(recv.source(now, id, data).unwrap().1.is_empty());
        }
    }
    let repaired = recv.repair(now, send.pop_repair(1500).unwrap()).unwrap();
    assert_eq!(repaired, vec![Bytes::from(vec![127; 32])]);
    assert_eq!(recv.stats.recovered, 1);
}

#[test]
fn repair_conflicts_lengths_and_retirement() {
    let now = Instant::now();
    let mut recv = state(FecScheme::ReedSolomon);
    let repair = RepairSymbol {
        flow: 0,
        block: 0,
        index: 0,
        key: Bytes::from_static(&[27, 28, 18, 20]),
        data: Bytes::from_static(b"abc"),
    };
    assert!(recv.repair(now, repair.clone()).unwrap().is_empty());
    assert!(recv.repair(now, repair.clone()).unwrap().is_empty());
    let mut conflicting = repair.clone();
    conflicting.data = Bytes::from_static(b"def");
    assert!(recv.repair(now, conflicting).is_err());
    let mut wrong_length = repair.clone();
    wrong_length.index = 1;
    wrong_length.data = Bytes::from_static(b"abcd");
    assert!(recv.repair(now, wrong_length).is_err());
    assert!(
        recv.source(
            now,
            SourceSymbolId {
                flow: 0,
                payload: 0
            },
            Bytes::from_static(b"abcd")
        )
        .is_err()
    );
    let mut overflow = repair.clone();
    overflow.block = (VarInt::MAX.0 >> 8) + 1;
    assert!(recv.repair(now, overflow).is_err());
    recv.expire(now + crate::Duration::from_secs(2));
    assert!(recv.repair(now, repair).unwrap().is_empty());
    assert!(recv.receive.is_empty());
}

#[test]
fn resource_and_wire_validation() {
    let now = Instant::now();
    let mut recv = state(FecScheme::Xor);
    assert!(
        recv.source(
            now,
            SourceSymbolId {
                flow: 0,
                payload: 4
            },
            Bytes::new()
        )
        .is_err()
    );
    let r = RepairSymbol {
        flow: 0,
        block: 0,
        index: 1,
        key: Bytes::new(),
        data: Bytes::from_static(b"abc"),
    };
    assert!(recv.repair(now, r).is_err());
    for flow in 0..20 {
        recv.source(
            now,
            SourceSymbolId { flow, payload: 0 },
            Bytes::from_static(b"abc"),
        )
        .unwrap();
    }
    assert_eq!(recv.flows.len(), 8);
    let mut send = state(FecScheme::Xor);
    send.config.max_blocks = 1;
    for _ in 0..4 {
        assert!(send.protect(now, b"abc").is_some());
    }
    assert!(send.protect(now, b"abc").is_none());
    assert_eq!(send.blocks(), 1);
    send.discard_oversize(1);
    assert!(!send.has_repair(1500));
    send.config.max_bytes = 1;
    assert!(send.protect(now, b"abc").is_none());
    let mut recv = state(FecScheme::Xor);
    recv.source(
        now,
        SourceSymbolId {
            flow: 0,
            payload: (1u64 << 40) << 8,
        },
        Bytes::from_static(b"abc"),
    )
    .unwrap();
    assert_eq!(recv.receive.len(), 1);
}

use super::{codec, config::*, frame::*, state::*};
use crate::{Dir, Duration, Instant, Side, StreamId, frame::StreamMeta};
use bytes::Bytes;

fn state(n: u8, k: u8, ms: u64) -> State {
    let config = FecConfig::new(n, k, Duration::from_millis(ms)).unwrap();
    State::new(DirectionalConfig {
        tx: Some(config),
        rx: Some(config),
    })
}

// Recount independently using the original budget formula.
fn check_bytes(state: &State) -> usize {
    let sources = state.sources.iter().map(|s| s.len() + 64).sum::<usize>();
    let streams = state.streams.capacity() * size_of::<StreamMeta>();
    let pending = state
        .pending
        .iter()
        .map(|(_, repair)| repair.data.len() + 128)
        .sum::<usize>();
    let sent = state
        .sent
        .values()
        .map(|block| 128 + block.streams.capacity() * size_of::<StreamMeta>())
        .sum::<usize>();
    let receive = state
        .receive
        .values()
        .map(|block| {
            let bytes = 256
                + block.sources.len() * size_of::<Option<Bytes>>()
                + block
                    .sources
                    .iter()
                    .flatten()
                    .map(Bytes::len)
                    .sum::<usize>()
                + block.repairs.values().map(|d| d.len() + 128).sum::<usize>();
            assert_eq!(block.bytes, bytes);
            bytes
        })
        .sum::<usize>();
    let total = sources + streams + pending + sent + receive;
    assert_eq!(state.bytes(), total);
    total
}

#[test]
fn transmit_byte_accounting_tracks_removals() {
    let now = Instant::now();
    let mut tx = state(3, 1, 0);
    let stream = StreamMeta {
        id: StreamId::new(Side::Client, Dir::Uni, 0),
        offsets: 0..1,
        fin: false,
    };
    for block in 0..=MAX_METADATA as u64 {
        let id = tx
            .protect(now, b"a", std::slice::from_ref(&stream))
            .unwrap();
        assert_eq!(id.block, block);
        let before = check_bytes(&tx);
        tx.pop_repair(1200, 0).unwrap();
        assert_eq!(check_bytes(&tx), before - 129);
        tx.discard_oversize(0);
        assert_eq!(check_bytes(&tx), before - 258);
    }
    assert_eq!(tx.sent.len(), MAX_METADATA);
    assert!(!tx.sent.contains_key(&0));
    assert_eq!(tx.ack(now, 1, MAX_METADATA as u64).unwrap().len(), 1);
    check_bytes(&tx);

    tx.protect(now, b"a", &[stream]).unwrap();
    assert!(tx.has_repair(1200));
    tx.expire(now + Duration::from_secs(1));
    assert_eq!(check_bytes(&tx), 0);
}

#[test]
fn transmit_and_receive_share_byte_budget() {
    let now = Instant::now();
    let mut fec = state(3, 2, 10);
    let repair = RepairSymbol {
        k_eff: 2,
        index: 2,
        block: 0,
        data: vec![0; MAX_BYTES - (256 + 2 * size_of::<Option<Bytes>>() + 128 + 65)].into(),
    };
    assert!(fec.repair(now, 2, repair).unwrap().is_none());
    assert_eq!(check_bytes(&fec), MAX_BYTES - 65);
    assert!(fec.protect(now, b"a", &[]).is_some());
    assert_eq!(check_bytes(&fec), MAX_BYTES);
    assert!(fec.protect(now, b"b", &[]).is_none());
    assert_eq!(check_bytes(&fec), MAX_BYTES);

    // Sealing also fails while the source is charged, then releases its charge.
    fec.expire(now + Duration::from_millis(10));
    assert!(fec.pending.is_empty());
    assert_eq!(fec.stats.evicted, 2);
    assert_eq!(check_bytes(&fec), MAX_BYTES - 65);
    fec.expire(now + Duration::from_secs(1));
    assert_eq!(check_bytes(&fec), 0);
}

#[test]
fn shortened_timer_and_punctured_recovery() {
    let now = Instant::now();
    let mut tx = state(8, 4, 10);
    let input = [Bytes::from_static(b"ab\0"), Bytes::from_static(b"z")];
    let first = tx.protect(now, &input[0], &[]).unwrap();
    tx.protect(now, &input[1], &[]).unwrap();
    assert!(!tx.has_repair(1200));
    tx.expire(now + Duration::from_millis(10));
    let p = tx.pop_repair(1200, 0).unwrap();
    assert_eq!((p.block, p.k_eff, p.index), (first.block, 2, 4));
    assert_eq!(p.data.as_ref(), &[b'a' ^ b'z', b'b', 0]);
    assert_eq!(tx.pop_repair(1200, 0).unwrap().index, 5);
    assert!(!tx.has_repair(1200));

    let mut rx = state(8, 4, 10);
    let repair = |index| RepairSymbol {
        index,
        data: codec::encode(4, index, &input, 3),
        ..p.clone()
    };
    assert!(rx.repair(now, 6, repair(7)).unwrap().is_none());
    let bytes = check_bytes(&rx);
    assert!(rx.repair(now, 6, repair(7)).unwrap().is_none());
    assert_eq!(check_bytes(&rx), bytes);
    let output = rx.repair(now, 5, repair(6)).unwrap().unwrap();
    assert_eq!(check_bytes(&rx), 0);
    rx.queue_ack(now, output.block);
    assert_eq!(rx.pop_ack(), Some(first.block));
    assert_eq!(
        output.payloads,
        [input[0].clone(), Bytes::from_static(b"z\0\0")]
    );
    rx.expire(now + Duration::from_secs(10));
    assert!(rx.source(now, 3, first, input[0].clone()).unwrap().0);
    rx.prune_recovered(5);
    assert!(rx.recovered.is_empty());
    assert!(rx.repair(now, 7, repair(7)).unwrap().is_none());
}

#[test]
fn puncturing_at_seal_preserves_pending_repairs_and_symbol_ids() {
    let now = Instant::now();
    let mut tx = state(10, 4, 10);
    let config = tx.config.tx.unwrap();
    for input in [b"a", b"b", b"c", b"d", b"e", b"f"] {
        tx.protect(now, input, &[]).unwrap();
    }
    assert_eq!(tx.pending.len(), 6);
    tx.config
        .merge(DirectionalConfig {
            tx: Some(config.with_repair_symbols(Some(3)).unwrap()),
            rx: None,
        })
        .unwrap();
    tx.expire(now + Duration::from_millis(10));

    // The full block keeps six repairs. The shortened block sends ceil(2 * 3 / 4) = 2.
    for (block, k_eff, indexes) in [(0, 4, 4..10), (1, 2, 4..6)] {
        for index in indexes {
            let repair = tx.pop_repair(1200, 0).unwrap();
            assert_eq!(
                (repair.block, repair.k_eff, repair.index),
                (block, k_eff, index)
            );
        }
    }
    assert!(!tx.has_repair(1200));
}

#[test]
fn repairs_with_different_tail_padding_recover_in_either_order() {
    let now = Instant::now();
    let input = [Bytes::from_static(b"ab\0"), Bytes::from_static(b"xyz")];
    let repair = |index, width| RepairSymbol {
        k_eff: 2,
        index,
        block: 0,
        data: codec::encode(2, index, &input, width),
    };
    let short = repair(2, 3);
    let padded = repair(3, 6);
    let mut invalid = padded.data.to_vec();
    invalid[5] = 1;
    let invalid = RepairSymbol {
        data: invalid.into(),
        ..padded.clone()
    };

    for (first, last) in [
        (short.clone(), padded.clone()),
        (padded.clone(), short.clone()),
    ] {
        let mut rx = state(4, 2, 10);
        assert!(rx.repair(now, 5, first).unwrap().is_none());
        let recovered = rx.repair(now, 6, last).unwrap().unwrap();
        assert_eq!(recovered.payloads, input);
    }

    for (first, last) in [(short.clone(), invalid.clone()), (invalid, short.clone())] {
        let mut rx = state(4, 2, 10);
        assert!(rx.repair(now, 5, first).unwrap().is_none());
        assert!(rx.repair(now, 6, last).is_err());
    }

    let mut rx = state(4, 2, 10);
    assert!(rx.repair(now, 5, repair(2, 6)).unwrap().is_none());
    let bytes = check_bytes(&rx);
    assert!(rx.repair(now, 6, short).unwrap().is_none());
    assert_eq!(check_bytes(&rx), bytes - 3);
    assert_eq!(rx.receive[&0].repair_width(), Some(3));
    let recovered = rx.repair(now, 7, padded).unwrap().unwrap();
    assert_eq!(recovered.payloads, input);
}

#[test]
fn normalized_cauchy_vectors_and_limits() {
    use hex_literal::hex;
    // Independent ShadowQUIC normalized Cauchy field arithmetic, with K=4 and row=5.
    let basis: Vec<_> = (0..4)
        .map(|i| {
            let mut s = vec![0; 4];
            s[i] = 1;
            s.into()
        })
        .collect();
    assert_eq!(codec::encode(4, 4, &basis, 4).as_ref(), &[1; 4]);
    assert_eq!(
        codec::encode(4, 5, &basis, 4).as_ref(),
        &hex!("a6 46 bb 7b")
    );
    assert!(FecConfig::new(255, 254, Duration::ZERO).is_ok());
    assert!(FecConfig::new(0, 0, Duration::ZERO).is_err());
    let now = Instant::now();
    let mut tx = state(255, 254, 10);
    for i in 0..254 {
        assert_eq!(tx.protect(now, &[1], &[]).unwrap().index, i);
    }
    assert_eq!(tx.pop_repair(1200, 0).unwrap().index, 254);
    tx.next_block = MAX_FEC_BLOCK;
    for _ in 0..254 {
        assert_eq!(tx.protect(now, &[1], &[]).unwrap().block, MAX_FEC_BLOCK);
    }
    assert_eq!(tx.pop_repair(1200, 0).unwrap().block, MAX_FEC_BLOCK);
    assert_eq!(tx.protect(now, &[1], &[]).unwrap().block, 0);
}

#[test]
fn malformed_bounds_and_eviction() {
    let now = Instant::now();
    let mut rx = state(8, 4, 10);
    let repair = |k_eff, index, block| RepairSymbol {
        k_eff,
        index,
        block,
        data: Bytes::from_static(b"a"),
    };
    assert!(rx.repair(now, 5, repair(0, 4, 0)).is_err());
    assert!(rx.repair(now, 5, repair(1, 3, 0)).is_err());
    assert!(rx.repair(now, 5, repair(1, 8, 0)).is_err());
    assert!(rx.repair(now, 5, repair(3, 4, 0)).unwrap().is_none());
    assert!(rx.repair(now, 6, repair(2, 5, 0)).is_err());
    for block in 1..(MAX_METADATA + MAX_BLOCKS + 5) as u64 {
        rx.source(
            now,
            3,
            SourceSymbolId { block, index: 0 },
            Bytes::from_static(b"a"),
        )
        .unwrap();
        check_bytes(&rx);
    }
    assert!(rx.receive.len() <= MAX_BLOCKS);
    assert!(rx.retired.len() <= MAX_METADATA);
    assert!(rx.floor > 0);
    rx.expire(now + Duration::from_secs(2));
    assert!(rx.receive.is_empty());
    assert_eq!(check_bytes(&rx), 0);
}

#[test]
fn marker_budget_skips_recovery_instead_of_risking_duplicate_delivery() {
    let now = Instant::now();
    let mut rx = state(2, 1, 10);
    let repair = |block| RepairSymbol {
        k_eff: 1,
        block,
        index: 1,
        data: Bytes::from_static(b"a"),
    };
    for block in 0..MAX_METADATA as u64 {
        assert!(rx.repair(now, block + 1, repair(block)).unwrap().is_some());
    }
    let block = MAX_METADATA as u64;
    assert!(rx.repair(now, block + 1, repair(block)).unwrap().is_none());
    assert_eq!(rx.recovered.len(), MAX_METADATA);
    assert!(
        !rx.source(
            now,
            block,
            SourceSymbolId { index: 0, block },
            Bytes::from_static(b"a")
        )
        .unwrap()
        .0
    );
    rx.prune_recovered(block + 1);
    assert!(rx.recovered.is_empty());
    // A previously skipped block stays retired even after there is room for new markers.
    assert!(rx.repair(now, block + 2, repair(block)).unwrap().is_none());
    assert!(
        rx.repair(now, block + 3, repair(block + 1))
            .unwrap()
            .is_some()
    );
}

#[test]
fn wrapped_block_feedback_ignores_earlier_generation() {
    let now = Instant::now();
    let mut tx = state(3, 1, 0);
    let mut stream = StreamMeta {
        id: StreamId::new(Side::Client, Dir::Uni, 0),
        offsets: 0..1,
        fin: false,
    };
    assert_eq!(tx.protect(now, b"a", &[stream.clone()]).unwrap().block, 0);
    tx.pop_repair(1200, 0).unwrap();

    // Skip the intervening blocks but keep the old ledger entry as a stress case.
    tx.next_block = MAX_FEC_BLOCK;
    let bytes = check_bytes(&tx);
    tx.expire(now);
    assert!(!tx.has_repair(1200));
    assert_eq!(check_bytes(&tx), bytes - 129);
    stream.offsets = 1..2;
    let last = tx.protect(now, b"b", &[stream.clone()]).unwrap();
    assert_eq!(last.block, MAX_FEC_BLOCK);
    for _ in 0..2 {
        assert_eq!(tx.pop_repair(1200, 9).unwrap().block, last.block);
    }

    stream.offsets = 2..3;
    let wrapped = tx.protect(now, b"c", &[stream]).unwrap();
    assert_eq!(wrapped.block, 0);
    assert!(tx.ack(now, 12, wrapped.block).unwrap().is_empty());
    assert_eq!(tx.pop_repair(1200, 10).unwrap().block, wrapped.block);
    for pn in [1, 10] {
        assert!(tx.ack(now, pn, wrapped.block).unwrap().is_empty());
    }
    assert_eq!(tx.ack(now, 12, wrapped.block).unwrap()[0].offsets, 2..3);
    assert_eq!(tx.ack(now, 11, last.block).unwrap()[0].offsets, 1..2);
    assert!(tx.ack(now, 13, wrapped.block).unwrap().is_empty());
}

#[test]
fn block_id_reconstruction_boundaries() {
    let mut rx = state(2, 1, 0);
    assert_eq!(rx.extend_receive_block(0), 0);
    assert_eq!(rx.extend_receive_block(HALF_BLOCK_ID_RANGE), 1 << 31);
    assert_eq!(rx.extend_receive_block(0), 1 << 32);
    assert_eq!(rx.extend_receive_block(MAX_FEC_BLOCK), (1 << 32) - 1);
    assert_eq!(rx.highest_receive_block, 1 << 32);
    assert_eq!(rx.extend_receive_block(1), (1 << 32) + 1);

    assert_eq!(reconstruct_block_id(MAX_FEC_BLOCK, 0), (1 << 32) - 1);
    assert_eq!(reconstruct_block_id(0, u64::MAX), u64::MAX - MAX_FEC_BLOCK);
}

#[test]
fn receive_blocks_and_late_originals_across_wrap() {
    let now = Instant::now();
    let mut rx = state(2, 1, 0);
    let source = |block| SourceSymbolId { index: 0, block };
    let repair = |block, data| RepairSymbol {
        k_eff: 1,
        block,
        index: 1,
        data: Bytes::from_static(data),
    };
    let old = rx.repair(now, 2, repair(0, b"old")).unwrap().unwrap();
    assert_eq!(old.block, 0);
    rx.queue_ack(now, old.block);
    for block in std::iter::once(HALF_BLOCK_ID_RANGE - 1)
        .chain(MAX_FEC_BLOCK - MAX_METADATA as u64..MAX_FEC_BLOCK)
    {
        assert!(
            !rx.source(now, block + 3, source(block), Bytes::from_static(b"x"))
                .unwrap()
                .0
        );
    }
    assert!(rx.floor > old.block);

    // Receive the wrapped repair before the final repair of the previous cycle.
    let wrapped_pn = BLOCK_ID_MODULUS + 6;
    let wrapped = rx
        .repair(now, wrapped_pn, repair(0, b"new"))
        .unwrap()
        .unwrap();
    let last = rx
        .repair(now, wrapped_pn - 2, repair(MAX_FEC_BLOCK, b"last"))
        .unwrap()
        .unwrap();
    assert_eq!(wrapped.block, old.block + BLOCK_ID_MODULUS);
    assert_eq!(last.block + 1, wrapped.block);
    assert_eq!(wrapped.payloads, [Bytes::from_static(b"new")]);
    assert_eq!(last.payloads, [Bytes::from_static(b"last")]);
    for (block, pn) in [(MAX_FEC_BLOCK, wrapped_pn - 3), (0, wrapped_pn - 1)] {
        assert!(rx.source(now, pn, source(block), Bytes::new()).unwrap().0);
    }
    rx.queue_ack(now, wrapped.block);
    rx.queue_ack(now, last.block);
    rx.expire(now);
    assert_eq!(rx.pop_ack(), Some(0));
    assert_eq!(rx.pop_ack(), Some(MAX_FEC_BLOCK));
    assert!(rx.pop_ack().is_none());
    assert!(
        rx.repair(now, wrapped_pn + 1, repair(0, b"new"))
            .unwrap()
            .is_none()
    );
}

#[test]
fn feedback_ignores_open_duplicate_unknown_and_expired_blocks() {
    let now = Instant::now();
    let mut tx = state(6, 4, 1);
    let stream = StreamMeta {
        id: StreamId::new(Side::Client, Dir::Uni, 0),
        offsets: 0..0,
        fin: true,
    };
    let source = tx
        .protect(now, b"fin", std::slice::from_ref(&stream))
        .unwrap();
    check_bytes(&tx);
    assert!(tx.ack(now, 1, source.block).unwrap().is_empty());
    tx.expire(now + Duration::from_millis(1));
    assert!(tx.ack(now, 1, source.block).unwrap().is_empty());
    tx.pop_repair(1200, 0).unwrap();
    assert!(tx.ack(now, 1, 99).unwrap().is_empty());
    let result = tx.ack(now, 1, source.block).unwrap();
    assert_eq!(result.len(), 1);
    assert!(result[0].fin);
    assert!(tx.ack(now, 1, source.block).unwrap().is_empty());
    let source = tx.protect(now, b"fin", &[stream]).unwrap();
    tx.expire(now + Duration::from_millis(1));
    tx.pop_repair(1200, 0).unwrap();
    assert!(
        tx.ack(now + Duration::from_secs(2), 1, source.block)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn stream_meta_coalescing_merges_contiguous_ranges_only() {
    let now = Instant::now();
    let mut tx = state(6, 4, 10);
    let s0 = StreamId::new(Side::Client, Dir::Uni, 0);
    let s1 = StreamId::new(Side::Client, Dir::Uni, 1);

    tx.protect(
        now,
        b"p0",
        &[StreamMeta {
            id: s0,
            offsets: 0..100,
            fin: false,
        }],
    )
    .unwrap();
    tx.protect(
        now,
        b"p1",
        &[StreamMeta {
            id: s0,
            offsets: 100..250,
            fin: true,
        }],
    )
    .unwrap();
    // After `fin: true`, or across different streams / gaps, entries must remain distinct.
    tx.protect(
        now,
        b"p2",
        &[
            StreamMeta {
                id: s1,
                offsets: 0..50,
                fin: false,
            },
            StreamMeta {
                id: s1,
                offsets: 60..80,
                fin: false,
            },
        ],
    )
    .unwrap();
    let last = tx
        .protect(
            now,
            b"p3",
            &[StreamMeta {
                id: s1,
                offsets: 80..120,
                fin: false,
            }],
        )
        .unwrap();
    check_bytes(&tx);
    tx.pop_repair(1200, 5).unwrap();
    let acked = tx.ack(now, 6, last.block).unwrap();
    assert_eq!(acked.len(), 3);
    assert_eq!(
        (acked[0].id, &acked[0].offsets, acked[0].fin),
        (s0, &(0..250), true)
    );
    assert_eq!(
        (acked[1].id, &acked[1].offsets, acked[1].fin),
        (s1, &(0..50), false)
    );
    assert_eq!(
        (acked[2].id, &acked[2].offsets, acked[2].fin),
        (s1, &(60..120), false)
    );
    check_bytes(&tx);
}

#[test]
fn out_of_order_receive_blocks_and_pooled_source_reuse() {
    let now = Instant::now();
    let mut rx = state(5, 3, 10);
    // Admit blocks out of order (2, 0, 1) and complete them in mixed order via lossless & repair paths.
    for block in [2u64, 0, 1] {
        for index in 0..2u8 {
            assert!(
                !rx.source(
                    now,
                    block * 10 + u64::from(index),
                    SourceSymbolId { block, index },
                    Bytes::from(vec![block as u8 + index; 32]),
                )
                .unwrap()
                .0
            );
        }
        check_bytes(&rx);
    }
    // Complete block 1 losslessly via final source fast-path retirement.
    assert!(
        rx.source(
            now,
            12,
            SourceSymbolId { block: 1, index: 2 },
            Bytes::from(vec![9; 32]),
        )
        .unwrap()
        .1
        .is_none()
    );
    assert!(rx.retired.contains(&1));
    assert!(!rx.receive.contains_key(&1));
    check_bytes(&rx);

    // Recover block 0 via repair row 3 (`row == k` XOR parity).
    let inputs0 = [
        Bytes::from(vec![0u8; 32]),
        Bytes::from(vec![1u8; 32]),
        Bytes::from(vec![7u8; 32]),
    ];
    let rep0 = RepairSymbol {
        k_eff: 3,
        index: 3,
        block: 0,
        data: codec::encode(3, 3, &inputs0, 32),
    };
    let rec0 = rx.repair(now, 30, rep0).unwrap().unwrap();
    assert_eq!(rec0.payloads, [inputs0[2].clone()]);
    check_bytes(&rx);

    // Complete block 2 losslessly (reuses pooled `Vec<Option<Bytes>>` cleanly on subsequent blocks).
    rx.source(
        now,
        22,
        SourceSymbolId { block: 2, index: 2 },
        Bytes::from(vec![8; 32]),
    )
    .unwrap();
    assert_eq!(check_bytes(&rx), 0);
}

#[test]
fn legacy_fec_parameters_are_ignored_and_not_emitted() {
    use crate::transport_parameters::TransportParameters;
    use hex_literal::hex;
    let encoded = hex!("80fece01 03 02 08 0b 80fecd02 02 01 0b 80fecb02 01 04");
    let params = TransportParameters::read(Side::Server, &mut &encoded[..]).unwrap();
    let mut out = Vec::new();
    params.write(&mut out);
    for id in [hex!("80fece01"), hex!("80fecd02"), hex!("80fecb02")] {
        assert!(!out.windows(id.len()).any(|w| w == id));
    }
}

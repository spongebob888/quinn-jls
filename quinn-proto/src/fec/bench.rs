//! Codec-level encode/decode throughput measurements, run one phase per process.
//!
//! ```text
//! cargo test --release -p quinn-proto --lib fec::bench -- --nocapture --test-threads=1
//! ```

use super::codec;
use bytes::Bytes;
use std::time::{Duration, Instant};

/// Typical protected packet payload on a 1452-byte path MTU.
const WIDTH: usize = 1400;

fn pattern(seed: u32, len: usize) -> Bytes {
    let mut buf = vec![0u8; len];
    let mut x = seed.wrapping_mul(2_654_435_761) | 1;
    for b in buf.iter_mut() {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        *b = x as u8;
    }
    Bytes::from(buf)
}

fn sources(k: usize, width: usize) -> Vec<Bytes> {
    (0..k).map(|i| pattern(i as u32 + 1, width)).collect()
}

fn report(label: &str, iters: usize, out_bytes: usize, gf_ops: usize, elapsed: Duration) {
    let secs = elapsed.as_secs_f64();
    let gib = 1024f64.powi(3);
    println!(
        "{label}: {:.1} us/block | {:.2} GiB/s output | {:.2} GiB/s GF-MAC | {:.1} GiB processed",
        secs / iters as f64 * 1e6,
        out_bytes as f64 * iters as f64 / secs / gib,
        gf_ops as f64 * iters as f64 / secs / gib,
        (out_bytes + gf_ops) as f64 * iters as f64 / gib,
    );
}

fn encode_case(label: &str, k: u8, count: usize, width: usize, iters: usize) {
    let srcs = sources(k as usize, width);
    for _ in 0..iters.min(64) {
        std::hint::black_box(codec::encode_block(k, count, &srcs, width));
    }
    let start = Instant::now();
    for _ in 0..iters {
        std::hint::black_box(codec::encode_block(k, count, &srcs, width));
    }
    report(
        label,
        iters,
        count * width,
        count * k as usize * width,
        start.elapsed(),
    );
}

/// Decode with recovery: drop `missing` source slots, reconstruct them from `missing`
/// repair symbols via the Cauchy-submatrix fast path.
fn decode_case(label: &str, k: u8, count: usize, missing: usize, width: usize, iters: usize) {
    let srcs = sources(k as usize, width);
    let repairs = codec::encode_block(k, count, &srcs, width);
    assert_eq!(repairs.len(), count);

    let mut slots: Vec<Option<Bytes>> = srcs.iter().cloned().map(Some).collect();
    let step = (k as usize / missing).max(1);
    let mut dropped = 0;
    for i in (0..k as usize).step_by(step) {
        if dropped == missing {
            break;
        }
        slots[i] = None;
        dropped += 1;
    }
    assert_eq!(dropped, missing);

    let repair_refs: Vec<(u8, Bytes)> = (k..k + count as u8).zip(repairs).take(missing).collect();
    let run = || {
        std::hint::black_box(codec::recover(
            k,
            &slots,
            repair_refs.iter().map(|(r, b)| (r, b)),
            width,
        ))
    };
    for _ in 0..iters.min(64) {
        run();
    }
    let start = Instant::now();
    for _ in 0..iters {
        run();
    }

    let present = k as usize - missing;
    // Fast-path cost is dominated by the m x (m + present) combined linear combination;
    // the m^3 matrix inversion is negligible at these sizes.
    report(
        label,
        iters,
        missing * width,
        missing * (missing + present) * width,
        start.elapsed(),
    );
}

#[test]
fn encode_rs64() {
    encode_case("encode RS(6,4)     w=1400", 6, 2, WIDTH, 2_000_000);
}

#[test]
fn encode_rs12780() {
    encode_case("encode RS(127,80)  w=1400", 80, 47, WIDTH, 5_000);
}

#[test]
fn decode_rs64() {
    decode_case("decode RS(6,4)     miss=2/6 ", 6, 2, 2, WIDTH, 2_000_000);
}

#[test]
fn decode_rs12780_full() {
    decode_case("decode RS(127,80)  miss=47/80", 80, 47, 47, WIDTH, 5_000);
}

#[test]
fn decode_rs12780_burst() {
    decode_case("decode RS(127,80)  miss=8/80 ", 80, 47, 8, WIDTH, 20_000);
}

//! Portable scalar fallback kernels for GF(256) Cauchy Reed-Solomon linear combinations.

use super::NIBBLE_TABLES;

fn xor_slice(dst: &mut [u8], src: &[u8]) {
    let len = dst.len().min(src.len());
    let mut i = 0;
    while i + 8 <= len {
        let d = u64::from_ne_bytes(dst[i..i + 8].try_into().unwrap());
        let s = u64::from_ne_bytes(src[i..i + 8].try_into().unwrap());
        dst[i..i + 8].copy_from_slice(&(d ^ s).to_ne_bytes());
        i += 8;
    }
    while i < len {
        dst[i] ^= src[i];
        i += 1;
    }
}

pub(super) fn add_slice(dst: &mut [u8], src: &[u8], c: u8) {
    let len = dst.len().min(src.len());
    if c == 0 || len == 0 {
        return;
    }
    if c == 1 {
        xor_slice(&mut dst[..len], &src[..len]);
        return;
    }
    let t = &NIBBLE_TABLES[c as usize];
    for (d, &s) in dst[..len].iter_mut().zip(&src[..len]) {
        *d ^= t.lo[(s & 0x0f) as usize] ^ t.hi[(s >> 4) as usize];
    }
}

pub(super) fn scale_slice(data: &mut [u8], c: u8) {
    if c == 1 || data.is_empty() {
        return;
    }
    if c == 0 {
        data.fill(0);
        return;
    }
    let t = &NIBBLE_TABLES[c as usize];
    for d in data {
        let s = *d;
        *d = t.lo[(s & 0x0f) as usize] ^ t.hi[(s >> 4) as usize];
    }
}

pub(super) fn linear_comb_prefix<const ROWS: usize>(
    dsts: &mut [&mut [u8]; ROWS],
    inputs: &[&[u8]],
    coeffs: &[[u8; ROWS]],
    len: usize,
) {
    for dst in dsts.iter_mut() {
        dst[..len].fill(0);
    }
    for (inp, c) in inputs.iter().zip(coeffs) {
        let src = &inp[..len];
        for r in 0..ROWS {
            if c[r] != 0 {
                add_slice(&mut dsts[r][..len], src, c[r]);
            }
        }
    }
}

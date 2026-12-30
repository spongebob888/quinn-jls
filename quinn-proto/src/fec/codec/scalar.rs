//! Portable scalar fallback kernels for GF(256) Cauchy Reed-Solomon linear combinations.

use super::{NIBBLE_TABLES, NibbleTable};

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

/// Multi-input pure XOR into raw `dst` starting at `offset` in each input for `len` bytes.
pub(super) unsafe fn xor_all(dst: *mut u8, inputs: &[*const u8], offset: usize, len: usize) {
    if len == 0 {
        return;
    }
    if inputs.len() == 1 {
        unsafe { std::ptr::copy_nonoverlapping(inputs[0].add(offset), dst, len) };
        return;
    }
    let mut i = 0usize;
    while i + 8 <= len {
        unsafe {
            let mut acc = inputs[0].add(offset + i).cast::<u64>().read_unaligned();
            for &inp in &inputs[1..] {
                acc ^= inp.add(offset + i).cast::<u64>().read_unaligned();
            }
            dst.add(i).cast::<u64>().write_unaligned(acc);
        }
        i += 8;
    }
    while i < len {
        unsafe {
            let mut acc = *inputs[0].add(offset + i);
            for &inp in &inputs[1..] {
                acc ^= *inp.add(offset + i);
            }
            *dst.add(i) = acc;
        }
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

/// Single-pass register-accumulated scalar linear combination over byte range `start..end`.
/// Initializes `dsts[r][start..end]` directly without reading uninitialized destination bytes.
pub(super) unsafe fn linear_comb_range<const ROWS: usize>(
    dsts: &[*mut u8; ROWS],
    inputs: &[*const u8],
    tables: &[[*const NibbleTable; ROWS]],
    start: usize,
    end: usize,
) {
    let s_count = inputs.len();
    for i in start..end {
        let mut acc = [0u8; ROWS];
        for s_idx in 0..s_count {
            let s = unsafe { *(*inputs.get_unchecked(s_idx)).add(i) };
            let lo = (s & 0x0f) as usize;
            let hi = (s >> 4) as usize;
            let tps = unsafe { tables.get_unchecked(s_idx) };
            for r in 0..ROWS {
                let t = unsafe { &*tps[r] };
                acc[r] ^= t.lo[lo] ^ t.hi[hi];
            }
        }
        for r in 0..ROWS {
            unsafe {
                *dsts[r].add(i) = acc[r];
            }
        }
    }
}

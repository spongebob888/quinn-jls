//! AArch64 NEON (`vqtbl1q_u8`) and NEON+SHA3 (`veor3q_u8` 3-way XOR) split-nibble SIMD backends
//! for GF(256) Cauchy Reed-Solomon linear combinations, tiled up to 8 rows across 32 NEON registers.

use core::arch::aarch64::*;

use super::{NIBBLE_TABLES, NibbleTable, scalar};

#[target_feature(enable = "neon")]
pub(super) unsafe fn xor_all_neon(dst: *mut u8, inputs: &[*const u8], len: usize) {
    if len == 0 {
        return;
    }
    if inputs.len() == 1 {
        unsafe { std::ptr::copy_nonoverlapping(inputs[0], dst, len) };
        return;
    }
    let mut i = 0usize;
    while i + 64 <= len {
        unsafe {
            let p0 = inputs[0].add(i);
            let mut a0 = vld1q_u8(p0);
            let mut a1 = vld1q_u8(p0.add(16));
            let mut a2 = vld1q_u8(p0.add(32));
            let mut a3 = vld1q_u8(p0.add(48));
            for &inp in &inputs[1..] {
                let p = inp.add(i);
                a0 = veorq_u8(a0, vld1q_u8(p));
                a1 = veorq_u8(a1, vld1q_u8(p.add(16)));
                a2 = veorq_u8(a2, vld1q_u8(p.add(32)));
                a3 = veorq_u8(a3, vld1q_u8(p.add(48)));
            }
            vst1q_u8(dst.add(i), a0);
            vst1q_u8(dst.add(i + 16), a1);
            vst1q_u8(dst.add(i + 32), a2);
            vst1q_u8(dst.add(i + 48), a3);
        }
        i += 64;
    }
    while len >= 16 && len - i >= 4 {
        i = i.min(len - 16);
        unsafe {
            let mut a0 = vld1q_u8(inputs[0].add(i));
            for &inp in &inputs[1..] {
                a0 = veorq_u8(a0, vld1q_u8(inp.add(i)));
            }
            vst1q_u8(dst.add(i), a0);
        }
        i += 16;
    }
    if i < len {
        unsafe { scalar::xor_all(dst.add(i), inputs, i, len - i) };
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn add_slice_neon(dst: &mut [u8], src: &[u8], c: u8) {
    let len = dst.len().min(src.len());
    if c == 0 || len == 0 {
        return;
    }
    let dst_ptr = dst.as_mut_ptr();
    let src_ptr = src.as_ptr();
    let mut i = 0usize;

    if c == 1 {
        while i + 16 <= len {
            unsafe {
                let s0 = vld1q_u8(src_ptr.add(i));
                let d0 = vld1q_u8(dst_ptr.add(i));
                vst1q_u8(dst_ptr.add(i), veorq_u8(d0, s0));
            }
            i += 16;
        }
        if i < len {
            scalar::add_slice(&mut dst[i..len], &src[i..len], 1);
        }
        return;
    }

    let t = &NIBBLE_TABLES[c as usize];
    let (tl, th, mask) = unsafe {
        (
            vld1q_u8(t.lo.as_ptr()),
            vld1q_u8(t.hi.as_ptr()),
            vdupq_n_u8(0x0f),
        )
    };
    while i + 16 <= len {
        unsafe {
            let s0 = vld1q_u8(src_ptr.add(i));
            let d0 = vld1q_u8(dst_ptr.add(i));
            let lo0 = vandq_u8(s0, mask);
            let hi0 = vshrq_n_u8::<4>(s0);
            let p0 = veorq_u8(vqtbl1q_u8(tl, lo0), vqtbl1q_u8(th, hi0));
            vst1q_u8(dst_ptr.add(i), veorq_u8(d0, p0));
        }
        i += 16;
    }
    if i < len {
        scalar::add_slice(&mut dst[i..len], &src[i..len], c);
    }
}

/// Branchless multi-row NEON kernel (`ROWS <= 8` fits comfortably in 32 NEON registers:
/// 16 accumulators + 1 mask + 4 nibbles + 4 table/temps = 25 <= 32).
#[target_feature(enable = "neon")]
pub(super) unsafe fn linear_comb_neon<const ROWS: usize>(
    dsts: &[*mut u8; ROWS],
    inputs: &[*const u8],
    tables: &[[*const NibbleTable; ROWS]],
    len: usize,
) {
    let mask = vdupq_n_u8(0x0f);
    let s_count = inputs.len();
    let mut i = 0usize;

    while i + 32 <= len {
        let mut acc_a = [vdupq_n_u8(0); ROWS];
        let mut acc_b = [vdupq_n_u8(0); ROWS];

        for s_idx in 0..s_count {
            let src_ptr = unsafe { (*inputs.get_unchecked(s_idx)).add(i) };
            let sa = unsafe { vld1q_u8(src_ptr) };
            let lo_a = vandq_u8(sa, mask);
            let hi_a = vshrq_n_u8::<4>(sa);

            let sb = unsafe { vld1q_u8(src_ptr.add(16)) };
            let lo_b = vandq_u8(sb, mask);
            let hi_b = vshrq_n_u8::<4>(sb);

            let tps = unsafe { tables.get_unchecked(s_idx) };
            for r in 0..ROWS {
                unsafe {
                    let tp = tps[r].cast::<u8>();
                    let tl = vld1q_u8(tp);
                    let th = vld1q_u8(tp.add(16));
                    let pa = veorq_u8(vqtbl1q_u8(tl, lo_a), vqtbl1q_u8(th, hi_a));
                    let pb = veorq_u8(vqtbl1q_u8(tl, lo_b), vqtbl1q_u8(th, hi_b));
                    acc_a[r] = veorq_u8(acc_a[r], pa);
                    acc_b[r] = veorq_u8(acc_b[r], pb);
                }
            }
        }

        for r in 0..ROWS {
            unsafe {
                let dp = dsts[r].add(i);
                vst1q_u8(dp, acc_a[r]);
                vst1q_u8(dp.add(16), acc_b[r]);
            }
        }
        i += 32;
    }

    while len >= 16 && len - i >= 4 {
        i = i.min(len - 16);
        let mut acc = [vdupq_n_u8(0); ROWS];
        for s_idx in 0..s_count {
            let s = unsafe { vld1q_u8((*inputs.get_unchecked(s_idx)).add(i)) };
            let lo = vandq_u8(s, mask);
            let hi = vshrq_n_u8::<4>(s);
            let tps = unsafe { tables.get_unchecked(s_idx) };
            for r in 0..ROWS {
                unsafe {
                    let tp = tps[r].cast::<u8>();
                    let tl = vld1q_u8(tp);
                    let th = vld1q_u8(tp.add(16));
                    let p = veorq_u8(vqtbl1q_u8(tl, lo), vqtbl1q_u8(th, hi));
                    acc[r] = veorq_u8(acc[r], p);
                }
            }
        }
        for r in 0..ROWS {
            unsafe {
                vst1q_u8(dsts[r].add(i), acc[r]);
            }
        }
        i += 16;
    }

    if i < len {
        unsafe { scalar::linear_comb_range(dsts, inputs, tables, i, len) };
    }
}

/// ARMv8.2+ `SHA3` (`EOR3` 3-way XOR `veor3q_u8`) accelerated multi-row NEON kernel
/// (Apple M1+, AWS Graviton 3/4, modern ARMv8.2+/ARMv9 SoCs).
#[target_feature(enable = "neon,sha3")]
pub(super) unsafe fn linear_comb_neon_sha3<const ROWS: usize>(
    dsts: &[*mut u8; ROWS],
    inputs: &[*const u8],
    tables: &[[*const NibbleTable; ROWS]],
    len: usize,
) {
    let mask = vdupq_n_u8(0x0f);
    let s_count = inputs.len();
    let mut i = 0usize;

    while i + 32 <= len {
        let mut acc_a = [vdupq_n_u8(0); ROWS];
        let mut acc_b = [vdupq_n_u8(0); ROWS];

        for s_idx in 0..s_count {
            let src_ptr = unsafe { (*inputs.get_unchecked(s_idx)).add(i) };
            let sa = unsafe { vld1q_u8(src_ptr) };
            let lo_a = vandq_u8(sa, mask);
            let hi_a = vshrq_n_u8::<4>(sa);

            let sb = unsafe { vld1q_u8(src_ptr.add(16)) };
            let lo_b = vandq_u8(sb, mask);
            let hi_b = vshrq_n_u8::<4>(sb);

            let tps = unsafe { tables.get_unchecked(s_idx) };
            for r in 0..ROWS {
                unsafe {
                    let tp = tps[r].cast::<u8>();
                    let tl = vld1q_u8(tp);
                    let th = vld1q_u8(tp.add(16));
                    acc_a[r] = veor3q_u8(acc_a[r], vqtbl1q_u8(tl, lo_a), vqtbl1q_u8(th, hi_a));
                    acc_b[r] = veor3q_u8(acc_b[r], vqtbl1q_u8(tl, lo_b), vqtbl1q_u8(th, hi_b));
                }
            }
        }

        for r in 0..ROWS {
            unsafe {
                let dp = dsts[r].add(i);
                vst1q_u8(dp, acc_a[r]);
                vst1q_u8(dp.add(16), acc_b[r]);
            }
        }
        i += 32;
    }

    while len >= 16 && len - i >= 4 {
        i = i.min(len - 16);
        let mut acc = [vdupq_n_u8(0); ROWS];
        for s_idx in 0..s_count {
            let s = unsafe { vld1q_u8((*inputs.get_unchecked(s_idx)).add(i)) };
            let lo = vandq_u8(s, mask);
            let hi = vshrq_n_u8::<4>(s);
            let tps = unsafe { tables.get_unchecked(s_idx) };
            for r in 0..ROWS {
                unsafe {
                    let tp = tps[r].cast::<u8>();
                    let tl = vld1q_u8(tp);
                    let th = vld1q_u8(tp.add(16));
                    acc[r] = veor3q_u8(acc[r], vqtbl1q_u8(tl, lo), vqtbl1q_u8(th, hi));
                }
            }
        }
        for r in 0..ROWS {
            unsafe {
                vst1q_u8(dsts[r].add(i), acc[r]);
            }
        }
        i += 16;
    }

    if i < len {
        unsafe { scalar::linear_comb_range(dsts, inputs, tables, i, len) };
    }
}

//! AArch64 NEON split-nibble SIMD backend (`vqtbl1q_u8`) for GF(256) Cauchy RS.

use core::arch::aarch64::*;

use super::{NIBBLE_TABLES, scalar};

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

#[target_feature(enable = "neon")]
pub(super) unsafe fn scale_slice_neon(data: &mut [u8], c: u8) {
    if c == 1 || data.is_empty() {
        return;
    }
    if c == 0 {
        data.fill(0);
        return;
    }
    let len = data.len();
    let ptr = data.as_mut_ptr();
    let t = &NIBBLE_TABLES[c as usize];
    let (tl, th, mask) = unsafe {
        (
            vld1q_u8(t.lo.as_ptr()),
            vld1q_u8(t.hi.as_ptr()),
            vdupq_n_u8(0x0f),
        )
    };
    let mut i = 0usize;
    while i + 16 <= len {
        unsafe {
            let s0 = vld1q_u8(ptr.add(i));
            let lo0 = vandq_u8(s0, mask);
            let hi0 = vshrq_n_u8::<4>(s0);
            let p0 = veorq_u8(vqtbl1q_u8(tl, lo0), vqtbl1q_u8(th, hi0));
            vst1q_u8(ptr.add(i), p0);
        }
        i += 16;
    }
    if i < len {
        scalar::scale_slice(&mut data[i..], c);
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn linear_comb_prefix_neon<const ROWS: usize>(
    dsts: &mut [&mut [u8]; ROWS],
    inputs: &[&[u8]],
    coeffs: &[[u8; ROWS]],
    len: usize,
) {
    for dst in dsts.iter() {
        debug_assert!(dst.len() >= len);
    }
    for inp in inputs {
        debug_assert!(inp.len() >= len);
    }

    let mask = unsafe { vdupq_n_u8(0x0f) };
    let mut i = 0usize;
    while i + 32 <= len {
        let mut acc_a = [unsafe { vdupq_n_u8(0) }; ROWS];
        let mut acc_b = [unsafe { vdupq_n_u8(0) }; ROWS];

        for (inp, c) in inputs.iter().zip(coeffs) {
            if *c == [0u8; ROWS] {
                continue;
            }
            let src_ptr = unsafe { inp.as_ptr().add(i) };
            let sa = unsafe { vld1q_u8(src_ptr) };
            let sb = unsafe { vld1q_u8(src_ptr.add(16)) };

            let mut need_nibbles = false;
            for r in 0..ROWS {
                if c[r] == 1 {
                    acc_a[r] = unsafe { veorq_u8(acc_a[r], sa) };
                    acc_b[r] = unsafe { veorq_u8(acc_b[r], sb) };
                } else if c[r] > 1 {
                    need_nibbles = true;
                }
            }
            if need_nibbles {
                let lo_a = unsafe { vandq_u8(sa, mask) };
                let hi_a = unsafe { vshrq_n_u8::<4>(sa) };
                let lo_b = unsafe { vandq_u8(sb, mask) };
                let hi_b = unsafe { vshrq_n_u8::<4>(sb) };
                for r in 0..ROWS {
                    let cr = c[r];
                    if cr > 1 {
                        let t = &NIBBLE_TABLES[cr as usize];
                        let (pa, pb) = unsafe {
                            let tl = vld1q_u8(t.lo.as_ptr());
                            let th = vld1q_u8(t.hi.as_ptr());
                            (
                                veorq_u8(vqtbl1q_u8(tl, lo_a), vqtbl1q_u8(th, hi_a)),
                                veorq_u8(vqtbl1q_u8(tl, lo_b), vqtbl1q_u8(th, hi_b)),
                            )
                        };
                        acc_a[r] = unsafe { veorq_u8(acc_a[r], pa) };
                        acc_b[r] = unsafe { veorq_u8(acc_b[r], pb) };
                    }
                }
            }
        }

        for r in 0..ROWS {
            unsafe {
                let dst_ptr = dsts[r].as_mut_ptr().add(i);
                vst1q_u8(dst_ptr, acc_a[r]);
                vst1q_u8(dst_ptr.add(16), acc_b[r]);
            }
        }
        i += 32;
    }

    if i < len {
        for dst in dsts.iter_mut() {
            dst[i..len].fill(0);
        }
        for (inp, c) in inputs.iter().zip(coeffs) {
            let tail = &inp[i..len];
            for r in 0..ROWS {
                if c[r] != 0 {
                    unsafe { add_slice_neon(&mut dsts[r][i..len], tail, c[r]) };
                }
            }
        }
    }
}

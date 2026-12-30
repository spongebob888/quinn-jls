//! WebAssembly `simd128` (`i8x16_swizzle`) split-nibble SIMD backend for GF(256) Cauchy RS.

use core::arch::wasm32::*;

use super::{NIBBLE_TABLES, NibbleTable, scalar};

#[target_feature(enable = "simd128")]
pub(super) unsafe fn xor_all_simd128(dst: *mut u8, inputs: &[*const u8], len: usize) {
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
            let mut a0 = v128_load(p0.cast());
            let mut a1 = v128_load(p0.add(16).cast());
            let mut a2 = v128_load(p0.add(32).cast());
            let mut a3 = v128_load(p0.add(48).cast());
            for &inp in &inputs[1..] {
                let p = inp.add(i);
                a0 = v128_xor(a0, v128_load(p.cast()));
                a1 = v128_xor(a1, v128_load(p.add(16).cast()));
                a2 = v128_xor(a2, v128_load(p.add(32).cast()));
                a3 = v128_xor(a3, v128_load(p.add(48).cast()));
            }
            v128_store(dst.add(i).cast(), a0);
            v128_store(dst.add(i + 16).cast(), a1);
            v128_store(dst.add(i + 32).cast(), a2);
            v128_store(dst.add(i + 48).cast(), a3);
        }
        i += 64;
    }
    while len >= 16 && len - i >= 4 {
        i = i.min(len - 16);
        unsafe {
            let mut a0 = v128_load(inputs[0].add(i).cast());
            for &inp in &inputs[1..] {
                a0 = v128_xor(a0, v128_load(inp.add(i).cast()));
            }
            v128_store(dst.add(i).cast(), a0);
        }
        i += 16;
    }
    if i < len {
        unsafe { scalar::xor_all(dst.add(i), inputs, i, len - i) };
    }
}

#[target_feature(enable = "simd128")]
pub(super) unsafe fn add_slice_simd128(dst: &mut [u8], src: &[u8], c: u8) {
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
                let s0 = v128_load(src_ptr.add(i).cast());
                let d0 = v128_load(dst_ptr.add(i).cast());
                v128_store(dst_ptr.add(i).cast(), v128_xor(d0, s0));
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
            v128_load(t.lo.as_ptr().cast()),
            v128_load(t.hi.as_ptr().cast()),
            u8x16_splat(0x0f),
        )
    };
    while i + 16 <= len {
        unsafe {
            let s0 = v128_load(src_ptr.add(i).cast());
            let d0 = v128_load(dst_ptr.add(i).cast());
            let lo0 = v128_and(s0, mask);
            let hi0 = u8x16_shr(s0, 4);
            let p0 = v128_xor(i8x16_swizzle(tl, lo0), i8x16_swizzle(th, hi0));
            v128_store(dst_ptr.add(i).cast(), v128_xor(d0, p0));
        }
        i += 16;
    }
    if i < len {
        scalar::add_slice(&mut dst[i..len], &src[i..len], c);
    }
}

#[target_feature(enable = "simd128")]
pub(super) unsafe fn linear_comb_simd128<const ROWS: usize>(
    dsts: &[*mut u8; ROWS],
    inputs: &[*const u8],
    tables: &[[*const NibbleTable; ROWS]],
    len: usize,
) {
    let mask = u8x16_splat(0x0f);
    let s_count = inputs.len();
    let mut i = 0usize;

    while i + 32 <= len {
        let mut acc_a = [u8x16_splat(0); ROWS];
        let mut acc_b = [u8x16_splat(0); ROWS];

        for s_idx in 0..s_count {
            let src_ptr = unsafe { (*inputs.get_unchecked(s_idx)).add(i) };
            let sa = unsafe { v128_load(src_ptr.cast()) };
            let lo_a = v128_and(sa, mask);
            let hi_a = u8x16_shr(sa, 4);

            let sb = unsafe { v128_load(src_ptr.add(16).cast()) };
            let lo_b = v128_and(sb, mask);
            let hi_b = u8x16_shr(sb, 4);

            let tps = unsafe { tables.get_unchecked(s_idx) };
            for r in 0..ROWS {
                unsafe {
                    let tp = tps[r].cast::<u8>();
                    let tl = v128_load(tp.cast());
                    acc_a[r] = v128_xor(acc_a[r], i8x16_swizzle(tl, lo_a));
                    acc_b[r] = v128_xor(acc_b[r], i8x16_swizzle(tl, lo_b));

                    let th = v128_load(tp.add(16).cast());
                    acc_a[r] = v128_xor(acc_a[r], i8x16_swizzle(th, hi_a));
                    acc_b[r] = v128_xor(acc_b[r], i8x16_swizzle(th, hi_b));
                }
            }
        }

        for r in 0..ROWS {
            unsafe {
                let dp = dsts[r].add(i);
                v128_store(dp.cast(), acc_a[r]);
                v128_store(dp.add(16).cast(), acc_b[r]);
            }
        }
        i += 32;
    }

    while len >= 16 && len - i >= 4 {
        i = i.min(len - 16);
        let mut acc = [u8x16_splat(0); ROWS];
        for s_idx in 0..s_count {
            let s = unsafe { v128_load((*inputs.get_unchecked(s_idx)).add(i).cast()) };
            let lo = v128_and(s, mask);
            let hi = u8x16_shr(s, 4);
            let tps = unsafe { tables.get_unchecked(s_idx) };
            for r in 0..ROWS {
                unsafe {
                    let tp = tps[r].cast::<u8>();
                    let tl = v128_load(tp.cast());
                    acc[r] = v128_xor(acc[r], i8x16_swizzle(tl, lo));
                    let th = v128_load(tp.add(16).cast());
                    acc[r] = v128_xor(acc[r], i8x16_swizzle(th, hi));
                }
            }
        }
        for r in 0..ROWS {
            unsafe {
                v128_store(dsts[r].add(i).cast(), acc[r]);
            }
        }
        i += 16;
    }

    if i < len {
        unsafe { scalar::linear_comb_range(dsts, inputs, tables, i, len) };
    }
}

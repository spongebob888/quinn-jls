//! x86 / x86_64 SIMD backends (`AVX-512+GFNI`, `AVX-512BW`, `AVX2+GFNI`, `AVX2`, and `SSSE3`)
//! for GF(256) Cauchy Reed-Solomon linear combinations.
#![cfg_attr(fec_x86_avx512, allow(clippy::incompatible_msrv))]

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[cfg(fec_x86_avx512)]
use super::{GFNI_MATRICES, NIBBLE_TABLES_512, NibbleTable512};
use super::{NIBBLE_TABLES, NibbleTable, scalar};

// ==================== Pure-XOR Multi-Input Kernels (`c == 1`) ====================

#[target_feature(enable = "ssse3")]
pub(super) unsafe fn xor_all_ssse3(dst: *mut u8, inputs: &[*const u8], len: usize) {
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
            let mut a0 = _mm_loadu_si128(p0.cast());
            let mut a1 = _mm_loadu_si128(p0.add(16).cast());
            let mut a2 = _mm_loadu_si128(p0.add(32).cast());
            let mut a3 = _mm_loadu_si128(p0.add(48).cast());
            for &inp in &inputs[1..] {
                let p = inp.add(i);
                a0 = _mm_xor_si128(a0, _mm_loadu_si128(p.cast()));
                a1 = _mm_xor_si128(a1, _mm_loadu_si128(p.add(16).cast()));
                a2 = _mm_xor_si128(a2, _mm_loadu_si128(p.add(32).cast()));
                a3 = _mm_xor_si128(a3, _mm_loadu_si128(p.add(48).cast()));
            }
            _mm_storeu_si128(dst.add(i).cast(), a0);
            _mm_storeu_si128(dst.add(i + 16).cast(), a1);
            _mm_storeu_si128(dst.add(i + 32).cast(), a2);
            _mm_storeu_si128(dst.add(i + 48).cast(), a3);
        }
        i += 64;
    }
    while len >= 16 && len - i >= 4 {
        i = i.min(len - 16);
        unsafe {
            let mut a0 = _mm_loadu_si128(inputs[0].add(i).cast());
            for &inp in &inputs[1..] {
                a0 = _mm_xor_si128(a0, _mm_loadu_si128(inp.add(i).cast()));
            }
            _mm_storeu_si128(dst.add(i).cast(), a0);
        }
        i += 16;
    }
    if i < len {
        unsafe { scalar::xor_all(dst.add(i), inputs, i, len - i) };
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn xor_all_avx2(dst: *mut u8, inputs: &[*const u8], len: usize) {
    if len == 0 {
        return;
    }
    if inputs.len() == 1 {
        unsafe { std::ptr::copy_nonoverlapping(inputs[0], dst, len) };
        return;
    }
    let mut i = 0usize;
    while i + 128 <= len {
        unsafe {
            let p0 = inputs[0].add(i);
            let mut a0 = _mm256_loadu_si256(p0.cast());
            let mut a1 = _mm256_loadu_si256(p0.add(32).cast());
            let mut a2 = _mm256_loadu_si256(p0.add(64).cast());
            let mut a3 = _mm256_loadu_si256(p0.add(96).cast());
            for &inp in &inputs[1..] {
                let p = inp.add(i);
                a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(p.cast()));
                a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(p.add(32).cast()));
                a2 = _mm256_xor_si256(a2, _mm256_loadu_si256(p.add(64).cast()));
                a3 = _mm256_xor_si256(a3, _mm256_loadu_si256(p.add(96).cast()));
            }
            _mm256_storeu_si256(dst.add(i).cast(), a0);
            _mm256_storeu_si256(dst.add(i + 32).cast(), a1);
            _mm256_storeu_si256(dst.add(i + 64).cast(), a2);
            _mm256_storeu_si256(dst.add(i + 96).cast(), a3);
        }
        i += 128;
    }
    while len >= 32 && len - i >= 4 {
        i = i.min(len - 32);
        unsafe {
            let mut a0 = _mm256_loadu_si256(inputs[0].add(i).cast());
            for &inp in &inputs[1..] {
                a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(inp.add(i).cast()));
            }
            _mm256_storeu_si256(dst.add(i).cast(), a0);
        }
        i += 32;
    }
    if i < len {
        unsafe { scalar::xor_all(dst.add(i), inputs, i, len - i) };
    }
}

#[cfg(fec_x86_avx512)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub(super) unsafe fn xor_all_avx512(dst: *mut u8, inputs: &[*const u8], len: usize) {
    if len == 0 {
        return;
    }
    if inputs.len() == 1 {
        unsafe { std::ptr::copy_nonoverlapping(inputs[0], dst, len) };
        return;
    }
    let pairs = (inputs.len() - 1) / 2;
    let has_even_extra = ((inputs.len() - 1) & 1) != 0;
    let mut i = 0usize;

    while i + 128 <= len {
        unsafe {
            let p0 = inputs[0].add(i);
            let mut a0 = _mm512_loadu_si512(p0.cast());
            let mut a1 = _mm512_loadu_si512(p0.add(64).cast());
            for pair in 0..pairs {
                let pa = inputs[1 + 2 * pair].add(i);
                let pb = inputs[2 + 2 * pair].add(i);
                a0 = _mm512_ternarylogic_epi64::<0x96>(
                    a0,
                    _mm512_loadu_si512(pa.cast()),
                    _mm512_loadu_si512(pb.cast()),
                );
                a1 = _mm512_ternarylogic_epi64::<0x96>(
                    a1,
                    _mm512_loadu_si512(pa.add(64).cast()),
                    _mm512_loadu_si512(pb.add(64).cast()),
                );
            }
            if has_even_extra {
                let plast = inputs[inputs.len() - 1].add(i);
                a0 = _mm512_xor_si512(a0, _mm512_loadu_si512(plast.cast()));
                a1 = _mm512_xor_si512(a1, _mm512_loadu_si512(plast.add(64).cast()));
            }
            _mm512_storeu_si512(dst.add(i).cast(), a0);
            _mm512_storeu_si512(dst.add(i + 64).cast(), a1);
        }
        i += 128;
    }

    while i < len {
        let rem = (len - i).min(64);
        let kmask = if rem == 64 {
            u64::MAX
        } else {
            (1u64 << rem) - 1
        };
        unsafe {
            let mut a0 = _mm512_maskz_loadu_epi8(kmask, inputs[0].add(i).cast());
            for pair in 0..pairs {
                let va = _mm512_maskz_loadu_epi8(kmask, inputs[1 + 2 * pair].add(i).cast());
                let vb = _mm512_maskz_loadu_epi8(kmask, inputs[2 + 2 * pair].add(i).cast());
                a0 = _mm512_ternarylogic_epi64::<0x96>(a0, va, vb);
            }
            if has_even_extra {
                let vlast = _mm512_maskz_loadu_epi8(kmask, inputs[inputs.len() - 1].add(i).cast());
                a0 = _mm512_xor_si512(a0, vlast);
            }
            _mm512_mask_storeu_epi8(dst.add(i).cast(), kmask, a0);
        }
        i += rem;
    }
}

// ==================== Single-Slice Multiply-Accumulate Kernels ====================

#[target_feature(enable = "avx2")]
pub(super) unsafe fn add_slice_avx2(dst: &mut [u8], src: &[u8], c: u8) {
    let len = dst.len().min(src.len());
    if c == 0 || len == 0 {
        return;
    }
    let dst_ptr = dst.as_mut_ptr();
    let src_ptr = src.as_ptr();
    let mut i = 0usize;

    if c == 1 {
        while i + 64 <= len {
            unsafe {
                let s0 = _mm256_loadu_si256(src_ptr.add(i).cast());
                let s1 = _mm256_loadu_si256(src_ptr.add(i + 32).cast());
                let d0 = _mm256_loadu_si256(dst_ptr.add(i).cast());
                let d1 = _mm256_loadu_si256(dst_ptr.add(i + 32).cast());
                _mm256_storeu_si256(dst_ptr.add(i).cast(), _mm256_xor_si256(d0, s0));
                _mm256_storeu_si256(dst_ptr.add(i + 32).cast(), _mm256_xor_si256(d1, s1));
            }
            i += 64;
        }
        while i + 32 <= len {
            unsafe {
                let s0 = _mm256_loadu_si256(src_ptr.add(i).cast());
                let d0 = _mm256_loadu_si256(dst_ptr.add(i).cast());
                _mm256_storeu_si256(dst_ptr.add(i).cast(), _mm256_xor_si256(d0, s0));
            }
            i += 32;
        }
        if i < len {
            scalar::add_slice(&mut dst[i..len], &src[i..len], 1);
        }
        return;
    }

    let t = &NIBBLE_TABLES[c as usize];
    let (tl, th, mask) = unsafe {
        (
            _mm256_broadcastsi128_si256(_mm_loadu_si128(t.lo.as_ptr().cast())),
            _mm256_broadcastsi128_si256(_mm_loadu_si128(t.hi.as_ptr().cast())),
            _mm256_set1_epi8(0x0f),
        )
    };

    while i + 64 <= len {
        unsafe {
            let s0 = _mm256_loadu_si256(src_ptr.add(i).cast());
            let s1 = _mm256_loadu_si256(src_ptr.add(i + 32).cast());
            let d0 = _mm256_loadu_si256(dst_ptr.add(i).cast());
            let d1 = _mm256_loadu_si256(dst_ptr.add(i + 32).cast());

            let lo0 = _mm256_and_si256(s0, mask);
            let hi0 = _mm256_and_si256(_mm256_srli_epi16(s0, 4), mask);
            let p0 = _mm256_xor_si256(_mm256_shuffle_epi8(tl, lo0), _mm256_shuffle_epi8(th, hi0));

            let lo1 = _mm256_and_si256(s1, mask);
            let hi1 = _mm256_and_si256(_mm256_srli_epi16(s1, 4), mask);
            let p1 = _mm256_xor_si256(_mm256_shuffle_epi8(tl, lo1), _mm256_shuffle_epi8(th, hi1));

            _mm256_storeu_si256(dst_ptr.add(i).cast(), _mm256_xor_si256(d0, p0));
            _mm256_storeu_si256(dst_ptr.add(i + 32).cast(), _mm256_xor_si256(d1, p1));
        }
        i += 64;
    }
    while i + 32 <= len {
        unsafe {
            let s0 = _mm256_loadu_si256(src_ptr.add(i).cast());
            let d0 = _mm256_loadu_si256(dst_ptr.add(i).cast());
            let lo0 = _mm256_and_si256(s0, mask);
            let hi0 = _mm256_and_si256(_mm256_srli_epi16(s0, 4), mask);
            let p0 = _mm256_xor_si256(_mm256_shuffle_epi8(tl, lo0), _mm256_shuffle_epi8(th, hi0));
            _mm256_storeu_si256(dst_ptr.add(i).cast(), _mm256_xor_si256(d0, p0));
        }
        i += 32;
    }
    if i < len {
        scalar::add_slice(&mut dst[i..len], &src[i..len], c);
    }
}

#[cfg(fec_x86_avx512)]
#[target_feature(enable = "avx2,gfni")]
pub(super) unsafe fn add_slice_avx2_gfni(dst: &mut [u8], src: &[u8], c: u8) {
    let len = dst.len().min(src.len());
    if c == 0 || len == 0 {
        return;
    }
    if c == 1 {
        unsafe { add_slice_avx2(dst, src, 1) };
        return;
    }
    let dst_ptr = dst.as_mut_ptr();
    let src_ptr = src.as_ptr();
    let mvec = _mm256_set1_epi64x(GFNI_MATRICES[c as usize]);
    let mut i = 0usize;
    while i + 64 <= len {
        unsafe {
            let s0 = _mm256_loadu_si256(src_ptr.add(i).cast());
            let s1 = _mm256_loadu_si256(src_ptr.add(i + 32).cast());
            let d0 = _mm256_loadu_si256(dst_ptr.add(i).cast());
            let d1 = _mm256_loadu_si256(dst_ptr.add(i + 32).cast());
            let p0 = _mm256_gf2p8affine_epi64_epi8::<0>(s0, mvec);
            let p1 = _mm256_gf2p8affine_epi64_epi8::<0>(s1, mvec);
            _mm256_storeu_si256(dst_ptr.add(i).cast(), _mm256_xor_si256(d0, p0));
            _mm256_storeu_si256(dst_ptr.add(i + 32).cast(), _mm256_xor_si256(d1, p1));
        }
        i += 64;
    }
    while i + 32 <= len {
        unsafe {
            let s0 = _mm256_loadu_si256(src_ptr.add(i).cast());
            let d0 = _mm256_loadu_si256(dst_ptr.add(i).cast());
            let p0 = _mm256_gf2p8affine_epi64_epi8::<0>(s0, mvec);
            _mm256_storeu_si256(dst_ptr.add(i).cast(), _mm256_xor_si256(d0, p0));
        }
        i += 32;
    }
    if i < len {
        scalar::add_slice(&mut dst[i..len], &src[i..len], c);
    }
}

#[cfg(fec_x86_avx512)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub(super) unsafe fn add_slice_avx512_bw(dst: &mut [u8], src: &[u8], c: u8) {
    let len = dst.len().min(src.len());
    if c == 0 || len == 0 {
        return;
    }
    let dst_ptr = dst.as_mut_ptr();
    let src_ptr = src.as_ptr();
    let mut i = 0usize;
    if c == 1 {
        while i < len {
            let rem = (len - i).min(64);
            let kmask = if rem == 64 {
                u64::MAX
            } else {
                (1u64 << rem) - 1
            };
            unsafe {
                let s0 = _mm512_maskz_loadu_epi8(kmask, src_ptr.add(i).cast());
                let d0 = _mm512_maskz_loadu_epi8(kmask, dst_ptr.add(i).cast());
                _mm512_mask_storeu_epi8(dst_ptr.add(i).cast(), kmask, _mm512_xor_si512(d0, s0));
            }
            i += rem;
        }
        return;
    }
    let t = &NIBBLE_TABLES_512[c as usize];
    let (tl, th, mask) = unsafe {
        (
            _mm512_load_si512(t.lo.as_ptr().cast()),
            _mm512_load_si512(t.hi.as_ptr().cast()),
            _mm512_set1_epi8(0x0f),
        )
    };
    while i < len {
        let rem = (len - i).min(64);
        let kmask = if rem == 64 {
            u64::MAX
        } else {
            (1u64 << rem) - 1
        };
        unsafe {
            let s0 = _mm512_maskz_loadu_epi8(kmask, src_ptr.add(i).cast());
            let d0 = _mm512_maskz_loadu_epi8(kmask, dst_ptr.add(i).cast());
            let lo = _mm512_and_si512(s0, mask);
            let hi = _mm512_and_si512(_mm512_srli_epi16(s0, 4), mask);
            let out = _mm512_ternarylogic_epi64::<0x96>(
                d0,
                _mm512_shuffle_epi8(tl, lo),
                _mm512_shuffle_epi8(th, hi),
            );
            _mm512_mask_storeu_epi8(dst_ptr.add(i).cast(), kmask, out);
        }
        i += rem;
    }
}

#[cfg(fec_x86_avx512)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni")]
pub(super) unsafe fn add_slice_avx512_gfni(dst: &mut [u8], src: &[u8], c: u8) {
    let len = dst.len().min(src.len());
    if c == 0 || len == 0 {
        return;
    }
    if c == 1 {
        unsafe { add_slice_avx512_bw(dst, src, 1) };
        return;
    }
    let dst_ptr = dst.as_mut_ptr();
    let src_ptr = src.as_ptr();
    let mvec = _mm512_set1_epi64(GFNI_MATRICES[c as usize]);
    let mut i = 0usize;
    while i < len {
        let rem = (len - i).min(64);
        let kmask = if rem == 64 {
            u64::MAX
        } else {
            (1u64 << rem) - 1
        };
        unsafe {
            let s0 = _mm512_maskz_loadu_epi8(kmask, src_ptr.add(i).cast());
            let d0 = _mm512_maskz_loadu_epi8(kmask, dst_ptr.add(i).cast());
            let p0 = _mm512_gf2p8affine_epi64_epi8::<0>(s0, mvec);
            _mm512_mask_storeu_epi8(dst_ptr.add(i).cast(), kmask, _mm512_xor_si512(d0, p0));
        }
        i += rem;
    }
}

#[target_feature(enable = "ssse3")]
pub(super) unsafe fn add_slice_ssse3(dst: &mut [u8], src: &[u8], c: u8) {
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
                let s0 = _mm_loadu_si128(src_ptr.add(i).cast());
                let d0 = _mm_loadu_si128(dst_ptr.add(i).cast());
                _mm_storeu_si128(dst_ptr.add(i).cast(), _mm_xor_si128(d0, s0));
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
            _mm_loadu_si128(t.lo.as_ptr().cast()),
            _mm_loadu_si128(t.hi.as_ptr().cast()),
            _mm_set1_epi8(0x0f),
        )
    };
    while i + 16 <= len {
        unsafe {
            let s0 = _mm_loadu_si128(src_ptr.add(i).cast());
            let d0 = _mm_loadu_si128(dst_ptr.add(i).cast());
            let lo0 = _mm_and_si128(s0, mask);
            let hi0 = _mm_and_si128(_mm_srli_epi16(s0, 4), mask);
            let p0 = _mm_xor_si128(_mm_shuffle_epi8(tl, lo0), _mm_shuffle_epi8(th, hi0));
            _mm_storeu_si128(dst_ptr.add(i).cast(), _mm_xor_si128(d0, p0));
        }
        i += 16;
    }
    if i < len {
        scalar::add_slice(&mut dst[i..len], &src[i..len], c);
    }
}

// ==================== Multi-Row Register-Tiled Linear Combination Kernels ====================

/// Branchless, zero-spill AVX2 multi-row kernel (`15 <= 16` YMMs for `ROWS = 4`).
#[target_feature(enable = "avx2")]
pub(super) unsafe fn linear_comb_avx2<const ROWS: usize>(
    dsts: &[*mut u8; ROWS],
    inputs: &[*const u8],
    tables: &[[*const NibbleTable; ROWS]],
    len: usize,
) {
    let mask = _mm256_set1_epi8(0x0f);
    let s_count = inputs.len();
    let mut i = 0usize;

    while i + 64 <= len {
        let mut acc_a = [_mm256_setzero_si256(); ROWS];
        let mut acc_b = [_mm256_setzero_si256(); ROWS];

        for s_idx in 0..s_count {
            let src_ptr = unsafe { (*inputs.get_unchecked(s_idx)).add(i) };
            let sa = unsafe { _mm256_loadu_si256(src_ptr.cast()) };
            let lo_a = _mm256_and_si256(sa, mask);
            let hi_a = _mm256_and_si256(_mm256_srli_epi16(sa, 4), mask);

            let sb = unsafe { _mm256_loadu_si256(src_ptr.add(32).cast()) };
            let lo_b = _mm256_and_si256(sb, mask);
            let hi_b = _mm256_and_si256(_mm256_srli_epi16(sb, 4), mask);

            let tps = unsafe { tables.get_unchecked(s_idx) };
            for r in 0..ROWS {
                unsafe {
                    let tp = tps[r].cast::<u8>();
                    // Accumulate `tl` across both 32B halves before loading `th` so `tl` dies first,
                    // keeping peak register pressure at 8 + 1 + 4 + 2 = 15 <= 16 YMM registers.
                    let tl = _mm256_broadcastsi128_si256(_mm_loadu_si128(tp.cast()));
                    acc_a[r] = _mm256_xor_si256(acc_a[r], _mm256_shuffle_epi8(tl, lo_a));
                    acc_b[r] = _mm256_xor_si256(acc_b[r], _mm256_shuffle_epi8(tl, lo_b));

                    let th = _mm256_broadcastsi128_si256(_mm_loadu_si128(tp.add(16).cast()));
                    acc_a[r] = _mm256_xor_si256(acc_a[r], _mm256_shuffle_epi8(th, hi_a));
                    acc_b[r] = _mm256_xor_si256(acc_b[r], _mm256_shuffle_epi8(th, hi_b));
                }
            }
        }

        for r in 0..ROWS {
            unsafe {
                let dp = dsts[r].add(i);
                _mm256_storeu_si256(dp.cast(), acc_a[r]);
                _mm256_storeu_si256(dp.add(32).cast(), acc_b[r]);
            }
        }
        i += 64;
    }

    // Recompute an overlapping final 32-byte vector when at least 4 tail bytes remain.
    while len >= 32 && len - i >= 4 {
        i = i.min(len - 32);
        let mut acc = [_mm256_setzero_si256(); ROWS];
        for s_idx in 0..s_count {
            let s = unsafe { _mm256_loadu_si256((*inputs.get_unchecked(s_idx)).add(i).cast()) };
            let lo = _mm256_and_si256(s, mask);
            let hi = _mm256_and_si256(_mm256_srli_epi16(s, 4), mask);
            let tps = unsafe { tables.get_unchecked(s_idx) };
            for r in 0..ROWS {
                unsafe {
                    let tp = tps[r].cast::<u8>();
                    let tl = _mm256_broadcastsi128_si256(_mm_loadu_si128(tp.cast()));
                    acc[r] = _mm256_xor_si256(acc[r], _mm256_shuffle_epi8(tl, lo));
                    let th = _mm256_broadcastsi128_si256(_mm_loadu_si128(tp.add(16).cast()));
                    acc[r] = _mm256_xor_si256(acc[r], _mm256_shuffle_epi8(th, hi));
                }
            }
        }
        for r in 0..ROWS {
            unsafe {
                _mm256_storeu_si256(dsts[r].add(i).cast(), acc[r]);
            }
        }
        i += 32;
    }

    if i < len {
        unsafe { scalar::linear_comb_range(dsts, inputs, tables, i, len) };
    }
}

/// 256-bit `AVX2 + GFNI` (`vgf2p8affineqb ymm`) kernel for CPUs with GFNI without AVX-512
/// (e.g., Intel Alder Lake / Raptor Lake / Arrow Lake). Tiled up to `ROWS = 6` on `x86_64`.
#[cfg(fec_x86_avx512)]
#[target_feature(enable = "avx2,gfni")]
pub(super) unsafe fn linear_comb_avx2_gfni<const ROWS: usize>(
    dsts: &[*mut u8; ROWS],
    inputs: &[*const u8],
    mats: &[[i64; ROWS]],
    tables: &[[*const NibbleTable; ROWS]],
    len: usize,
) {
    let s_count = inputs.len();
    let mut i = 0usize;

    while i + 64 <= len {
        let mut acc_a = [_mm256_setzero_si256(); ROWS];
        let mut acc_b = [_mm256_setzero_si256(); ROWS];

        for s_idx in 0..s_count {
            let src_ptr = unsafe { (*inputs.get_unchecked(s_idx)).add(i) };
            let sa = unsafe { _mm256_loadu_si256(src_ptr.cast()) };
            let sb = unsafe { _mm256_loadu_si256(src_ptr.add(32).cast()) };
            let ms = unsafe { mats.get_unchecked(s_idx) };

            for r in 0..ROWS {
                let mvec = _mm256_set1_epi64x(ms[r]);
                acc_a[r] = _mm256_xor_si256(acc_a[r], _mm256_gf2p8affine_epi64_epi8::<0>(sa, mvec));
                acc_b[r] = _mm256_xor_si256(acc_b[r], _mm256_gf2p8affine_epi64_epi8::<0>(sb, mvec));
            }
        }

        for r in 0..ROWS {
            unsafe {
                let dp = dsts[r].add(i);
                _mm256_storeu_si256(dp.cast(), acc_a[r]);
                _mm256_storeu_si256(dp.add(32).cast(), acc_b[r]);
            }
        }
        i += 64;
    }

    while len >= 32 && len - i >= 4 {
        i = i.min(len - 32);
        let mut acc = [_mm256_setzero_si256(); ROWS];
        for s_idx in 0..s_count {
            let s = unsafe { _mm256_loadu_si256((*inputs.get_unchecked(s_idx)).add(i).cast()) };
            let ms = unsafe { mats.get_unchecked(s_idx) };
            for r in 0..ROWS {
                let mvec = _mm256_set1_epi64x(ms[r]);
                acc[r] = _mm256_xor_si256(acc[r], _mm256_gf2p8affine_epi64_epi8::<0>(s, mvec));
            }
        }
        for r in 0..ROWS {
            unsafe {
                _mm256_storeu_si256(dsts[r].add(i).cast(), acc[r]);
            }
        }
        i += 32;
    }

    if i < len {
        unsafe { scalar::linear_comb_range(dsts, inputs, tables, i, len) };
    }
}

/// 512-bit `AVX-512BW` (`vpshufb zmm` + `vpternlogd` 3-way XOR) kernel for AVX-512 CPUs without GFNI.
/// Tiles up to `ROWS = 12` on `x86_64` using 32 ZMM registers and masked tail load/store.
#[cfg(fec_x86_avx512)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub(super) unsafe fn linear_comb_avx512_bw<const ROWS: usize>(
    dsts: &[*mut u8; ROWS],
    inputs: &[*const u8],
    tables: &[[*const NibbleTable512; ROWS]],
    len: usize,
) {
    let mask = _mm512_set1_epi8(0x0f);
    let s_count = inputs.len();
    let mut i = 0usize;

    while i + 64 <= len {
        let mut acc = [_mm512_setzero_si512(); ROWS];
        for s_idx in 0..s_count {
            let s = unsafe { _mm512_loadu_si512((*inputs.get_unchecked(s_idx)).add(i).cast()) };
            let lo = _mm512_and_si512(s, mask);
            let hi = _mm512_and_si512(_mm512_srli_epi16(s, 4), mask);
            let tps = unsafe { tables.get_unchecked(s_idx) };
            for r in 0..ROWS {
                unsafe {
                    let tp = tps[r];
                    let tl = _mm512_load_si512((*tp).lo.as_ptr().cast());
                    let th = _mm512_load_si512((*tp).hi.as_ptr().cast());
                    acc[r] = _mm512_ternarylogic_epi64::<0x96>(
                        acc[r],
                        _mm512_shuffle_epi8(tl, lo),
                        _mm512_shuffle_epi8(th, hi),
                    );
                }
            }
        }
        for r in 0..ROWS {
            unsafe {
                _mm512_storeu_si512(dsts[r].add(i).cast(), acc[r]);
            }
        }
        i += 64;
    }

    let rem = len - i;
    if rem > 0 {
        let kmask = (1u64 << rem) - 1;
        let mut acc = [_mm512_setzero_si512(); ROWS];
        for s_idx in 0..s_count {
            let s = unsafe {
                _mm512_maskz_loadu_epi8(kmask, (*inputs.get_unchecked(s_idx)).add(i).cast())
            };
            let lo = _mm512_and_si512(s, mask);
            let hi = _mm512_and_si512(_mm512_srli_epi16(s, 4), mask);
            let tps = unsafe { tables.get_unchecked(s_idx) };
            for r in 0..ROWS {
                unsafe {
                    let tp = tps[r];
                    let tl = _mm512_load_si512((*tp).lo.as_ptr().cast());
                    let th = _mm512_load_si512((*tp).hi.as_ptr().cast());
                    acc[r] = _mm512_ternarylogic_epi64::<0x96>(
                        acc[r],
                        _mm512_shuffle_epi8(tl, lo),
                        _mm512_shuffle_epi8(th, hi),
                    );
                }
            }
        }
        for r in 0..ROWS {
            unsafe {
                _mm512_mask_storeu_epi8(dsts[r].add(i).cast(), kmask, acc[r]);
            }
        }
    }
}

/// 512-bit `AVX-512 + GFNI` (`vgf2p8affineqb zmm` + `vpternlogq` 2-input XOR fusion) kernel.
/// Tiles up to `ROWS = 12` on `x86_64` (24 accumulators + 4 temps <= 32 ZMMs).
#[cfg(fec_x86_avx512)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,gfni")]
pub(super) unsafe fn linear_comb_avx512_gfni<const ROWS: usize>(
    dsts: &[*mut u8; ROWS],
    inputs: &[*const u8],
    mats: &[[i64; ROWS]],
    len: usize,
) {
    let s_count = inputs.len();
    let pairs = s_count / 2;
    let has_odd = (s_count & 1) != 0;
    let mut i = 0usize;

    while i + 128 <= len {
        let mut acc_a = [_mm512_setzero_si512(); ROWS];
        let mut acc_b = [_mm512_setzero_si512(); ROWS];

        for p_idx in 0..pairs {
            let s0_ptr = unsafe { (*inputs.get_unchecked(2 * p_idx)).add(i) };
            let s1_ptr = unsafe { (*inputs.get_unchecked(2 * p_idx + 1)).add(i) };
            let s0a = unsafe { _mm512_loadu_si512(s0_ptr.cast()) };
            let s0b = unsafe { _mm512_loadu_si512(s0_ptr.add(64).cast()) };
            let s1a = unsafe { _mm512_loadu_si512(s1_ptr.cast()) };
            let s1b = unsafe { _mm512_loadu_si512(s1_ptr.add(64).cast()) };

            let m0 = unsafe { mats.get_unchecked(2 * p_idx) };
            let m1 = unsafe { mats.get_unchecked(2 * p_idx + 1) };

            for r in 0..ROWS {
                let mv0 = _mm512_set1_epi64(m0[r]);
                let mv1 = _mm512_set1_epi64(m1[r]);
                let p0a = _mm512_gf2p8affine_epi64_epi8::<0>(s0a, mv0);
                let p1a = _mm512_gf2p8affine_epi64_epi8::<0>(s1a, mv1);
                acc_a[r] = _mm512_ternarylogic_epi64::<0x96>(acc_a[r], p0a, p1a);

                let p0b = _mm512_gf2p8affine_epi64_epi8::<0>(s0b, mv0);
                let p1b = _mm512_gf2p8affine_epi64_epi8::<0>(s1b, mv1);
                acc_b[r] = _mm512_ternarylogic_epi64::<0x96>(acc_b[r], p0b, p1b);
            }
        }

        if has_odd {
            let last = s_count - 1;
            let sp = unsafe { (*inputs.get_unchecked(last)).add(i) };
            let sa = unsafe { _mm512_loadu_si512(sp.cast()) };
            let sb = unsafe { _mm512_loadu_si512(sp.add(64).cast()) };
            let ms = unsafe { mats.get_unchecked(last) };
            for r in 0..ROWS {
                let mv = _mm512_set1_epi64(ms[r]);
                acc_a[r] = _mm512_xor_si512(acc_a[r], _mm512_gf2p8affine_epi64_epi8::<0>(sa, mv));
                acc_b[r] = _mm512_xor_si512(acc_b[r], _mm512_gf2p8affine_epi64_epi8::<0>(sb, mv));
            }
        }

        for r in 0..ROWS {
            unsafe {
                let dp = dsts[r].add(i);
                _mm512_storeu_si512(dp.cast(), acc_a[r]);
                _mm512_storeu_si512(dp.add(64).cast(), acc_b[r]);
            }
        }
        i += 128;
    }

    while i < len {
        let rem = (len - i).min(64);
        let kmask = if rem == 64 {
            u64::MAX
        } else {
            (1u64 << rem) - 1
        };
        let mut acc = [_mm512_setzero_si512(); ROWS];
        for p_idx in 0..pairs {
            let s0 = unsafe {
                _mm512_maskz_loadu_epi8(kmask, (*inputs.get_unchecked(2 * p_idx)).add(i).cast())
            };
            let s1 = unsafe {
                _mm512_maskz_loadu_epi8(kmask, (*inputs.get_unchecked(2 * p_idx + 1)).add(i).cast())
            };
            let m0 = unsafe { mats.get_unchecked(2 * p_idx) };
            let m1 = unsafe { mats.get_unchecked(2 * p_idx + 1) };
            for r in 0..ROWS {
                let p0 = _mm512_gf2p8affine_epi64_epi8::<0>(s0, _mm512_set1_epi64(m0[r]));
                let p1 = _mm512_gf2p8affine_epi64_epi8::<0>(s1, _mm512_set1_epi64(m1[r]));
                acc[r] = _mm512_ternarylogic_epi64::<0x96>(acc[r], p0, p1);
            }
        }
        if has_odd {
            let last = s_count - 1;
            let s = unsafe {
                _mm512_maskz_loadu_epi8(kmask, (*inputs.get_unchecked(last)).add(i).cast())
            };
            let ms = unsafe { mats.get_unchecked(last) };
            for r in 0..ROWS {
                acc[r] = _mm512_xor_si512(
                    acc[r],
                    _mm512_gf2p8affine_epi64_epi8::<0>(s, _mm512_set1_epi64(ms[r])),
                );
            }
        }
        for r in 0..ROWS {
            unsafe {
                _mm512_mask_storeu_epi8(dsts[r].add(i).cast(), kmask, acc[r]);
            }
        }
        i += rem;
    }
}

/// Branchless, zero-spill SSSE3 multi-row kernel (`15 <= 16` XMMs for `ROWS = 4`).
#[target_feature(enable = "ssse3")]
pub(super) unsafe fn linear_comb_ssse3<const ROWS: usize>(
    dsts: &[*mut u8; ROWS],
    inputs: &[*const u8],
    tables: &[[*const NibbleTable; ROWS]],
    len: usize,
) {
    let mask = _mm_set1_epi8(0x0f);
    let s_count = inputs.len();
    let mut i = 0usize;

    while i + 32 <= len {
        let mut acc_a = [_mm_setzero_si128(); ROWS];
        let mut acc_b = [_mm_setzero_si128(); ROWS];

        for s_idx in 0..s_count {
            let src_ptr = unsafe { (*inputs.get_unchecked(s_idx)).add(i) };
            let sa = unsafe { _mm_loadu_si128(src_ptr.cast()) };
            let lo_a = _mm_and_si128(sa, mask);
            let hi_a = _mm_and_si128(_mm_srli_epi16(sa, 4), mask);

            let sb = unsafe { _mm_loadu_si128(src_ptr.add(16).cast()) };
            let lo_b = _mm_and_si128(sb, mask);
            let hi_b = _mm_and_si128(_mm_srli_epi16(sb, 4), mask);

            let tps = unsafe { tables.get_unchecked(s_idx) };
            for r in 0..ROWS {
                unsafe {
                    let tp = tps[r].cast::<u8>();
                    let tl = _mm_loadu_si128(tp.cast());
                    acc_a[r] = _mm_xor_si128(acc_a[r], _mm_shuffle_epi8(tl, lo_a));
                    acc_b[r] = _mm_xor_si128(acc_b[r], _mm_shuffle_epi8(tl, lo_b));

                    let th = _mm_loadu_si128(tp.add(16).cast());
                    acc_a[r] = _mm_xor_si128(acc_a[r], _mm_shuffle_epi8(th, hi_a));
                    acc_b[r] = _mm_xor_si128(acc_b[r], _mm_shuffle_epi8(th, hi_b));
                }
            }
        }

        for r in 0..ROWS {
            unsafe {
                let dp = dsts[r].add(i);
                _mm_storeu_si128(dp.cast(), acc_a[r]);
                _mm_storeu_si128(dp.add(16).cast(), acc_b[r]);
            }
        }
        i += 32;
    }

    while len >= 16 && len - i >= 4 {
        i = i.min(len - 16);
        let mut acc = [_mm_setzero_si128(); ROWS];
        for s_idx in 0..s_count {
            let s = unsafe { _mm_loadu_si128((*inputs.get_unchecked(s_idx)).add(i).cast()) };
            let lo = _mm_and_si128(s, mask);
            let hi = _mm_and_si128(_mm_srli_epi16(s, 4), mask);
            let tps = unsafe { tables.get_unchecked(s_idx) };
            for r in 0..ROWS {
                unsafe {
                    let tp = tps[r].cast::<u8>();
                    let tl = _mm_loadu_si128(tp.cast());
                    acc[r] = _mm_xor_si128(acc[r], _mm_shuffle_epi8(tl, lo));
                    let th = _mm_loadu_si128(tp.add(16).cast());
                    acc[r] = _mm_xor_si128(acc[r], _mm_shuffle_epi8(th, hi));
                }
            }
        }
        for r in 0..ROWS {
            unsafe {
                _mm_storeu_si128(dsts[r].add(i).cast(), acc[r]);
            }
        }
        i += 16;
    }

    if i < len {
        unsafe { scalar::linear_comb_range(dsts, inputs, tables, i, len) };
    }
}

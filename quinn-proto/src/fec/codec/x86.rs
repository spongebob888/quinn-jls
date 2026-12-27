//! x86 / x86_64 split-nibble SIMD backends (`AVX2` and `SSSE3`) for GF(256) Cauchy RS.

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use super::{NIBBLE_TABLES, scalar};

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

#[target_feature(enable = "avx2")]
pub(super) unsafe fn scale_slice_avx2(data: &mut [u8], c: u8) {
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
            _mm256_broadcastsi128_si256(_mm_loadu_si128(t.lo.as_ptr().cast())),
            _mm256_broadcastsi128_si256(_mm_loadu_si128(t.hi.as_ptr().cast())),
            _mm256_set1_epi8(0x0f),
        )
    };
    let mut i = 0usize;
    while i + 64 <= len {
        unsafe {
            let s0 = _mm256_loadu_si256(ptr.add(i).cast());
            let s1 = _mm256_loadu_si256(ptr.add(i + 32).cast());
            let lo0 = _mm256_and_si256(s0, mask);
            let hi0 = _mm256_and_si256(_mm256_srli_epi16(s0, 4), mask);
            let p0 = _mm256_xor_si256(_mm256_shuffle_epi8(tl, lo0), _mm256_shuffle_epi8(th, hi0));
            let lo1 = _mm256_and_si256(s1, mask);
            let hi1 = _mm256_and_si256(_mm256_srli_epi16(s1, 4), mask);
            let p1 = _mm256_xor_si256(_mm256_shuffle_epi8(tl, lo1), _mm256_shuffle_epi8(th, hi1));
            _mm256_storeu_si256(ptr.add(i).cast(), p0);
            _mm256_storeu_si256(ptr.add(i + 32).cast(), p1);
        }
        i += 64;
    }
    while i + 32 <= len {
        unsafe {
            let s0 = _mm256_loadu_si256(ptr.add(i).cast());
            let lo0 = _mm256_and_si256(s0, mask);
            let hi0 = _mm256_and_si256(_mm256_srli_epi16(s0, 4), mask);
            let p0 = _mm256_xor_si256(_mm256_shuffle_epi8(tl, lo0), _mm256_shuffle_epi8(th, hi0));
            _mm256_storeu_si256(ptr.add(i).cast(), p0);
        }
        i += 32;
    }
    if i < len {
        scalar::scale_slice(&mut data[i..], c);
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn linear_comb_prefix_avx2<const ROWS: usize>(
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

    let mask = _mm256_set1_epi8(0x0f);
    let mut i = 0usize;

    while i + 64 <= len {
        let mut acc_a = [_mm256_setzero_si256(); ROWS];
        let mut acc_b = [_mm256_setzero_si256(); ROWS];

        for (inp, c) in inputs.iter().zip(coeffs) {
            if *c == [0u8; ROWS] {
                continue;
            }
            let src_ptr = unsafe { inp.as_ptr().add(i) };
            let sa = unsafe { _mm256_loadu_si256(src_ptr.cast()) };
            let sb = unsafe { _mm256_loadu_si256(src_ptr.add(32).cast()) };

            let mut need_nibbles = false;
            for r in 0..ROWS {
                if c[r] == 1 {
                    acc_a[r] = _mm256_xor_si256(acc_a[r], sa);
                    acc_b[r] = _mm256_xor_si256(acc_b[r], sb);
                } else if c[r] > 1 {
                    need_nibbles = true;
                }
            }

            if need_nibbles {
                let lo_a = _mm256_and_si256(sa, mask);
                let hi_a = _mm256_and_si256(_mm256_srli_epi16(sa, 4), mask);
                let lo_b = _mm256_and_si256(sb, mask);
                let hi_b = _mm256_and_si256(_mm256_srli_epi16(sb, 4), mask);

                for r in 0..ROWS {
                    let cr = c[r];
                    if cr > 1 {
                        let t = &NIBBLE_TABLES[cr as usize];
                        let (pa, pb) = unsafe {
                            let tl =
                                _mm256_broadcastsi128_si256(_mm_loadu_si128(t.lo.as_ptr().cast()));
                            let th =
                                _mm256_broadcastsi128_si256(_mm_loadu_si128(t.hi.as_ptr().cast()));
                            (
                                _mm256_xor_si256(
                                    _mm256_shuffle_epi8(tl, lo_a),
                                    _mm256_shuffle_epi8(th, hi_a),
                                ),
                                _mm256_xor_si256(
                                    _mm256_shuffle_epi8(tl, lo_b),
                                    _mm256_shuffle_epi8(th, hi_b),
                                ),
                            )
                        };
                        acc_a[r] = _mm256_xor_si256(acc_a[r], pa);
                        acc_b[r] = _mm256_xor_si256(acc_b[r], pb);
                    }
                }
            }
        }

        for r in 0..ROWS {
            unsafe {
                let dst_ptr = dsts[r].as_mut_ptr().add(i);
                _mm256_storeu_si256(dst_ptr.cast(), acc_a[r]);
                _mm256_storeu_si256(dst_ptr.add(32).cast(), acc_b[r]);
            }
        }
        i += 64;
    }

    // Recompute the last vector from scratch if it overlaps bytes already written.
    // Unlike multiply-XOR into an existing destination, this can overwrite them.
    // Leave tails of at most three bytes (and prefixes shorter than 32) scalar.
    while len >= 32 && len - i >= 4 {
        i = i.min(len - 32);
        let mut acc = [_mm256_setzero_si256(); ROWS];
        for (inp, c) in inputs.iter().zip(coeffs) {
            if *c == [0u8; ROWS] {
                continue;
            }
            let s = unsafe { _mm256_loadu_si256(inp.as_ptr().add(i).cast()) };
            let mut need_nibbles = false;
            for r in 0..ROWS {
                if c[r] == 1 {
                    acc[r] = _mm256_xor_si256(acc[r], s);
                } else if c[r] > 1 {
                    need_nibbles = true;
                }
            }
            if need_nibbles {
                let lo = _mm256_and_si256(s, mask);
                let hi = _mm256_and_si256(_mm256_srli_epi16(s, 4), mask);
                for r in 0..ROWS {
                    let cr = c[r];
                    if cr > 1 {
                        let t = &NIBBLE_TABLES[cr as usize];
                        let p = unsafe {
                            let tl =
                                _mm256_broadcastsi128_si256(_mm_loadu_si128(t.lo.as_ptr().cast()));
                            let th =
                                _mm256_broadcastsi128_si256(_mm_loadu_si128(t.hi.as_ptr().cast()));
                            _mm256_xor_si256(
                                _mm256_shuffle_epi8(tl, lo),
                                _mm256_shuffle_epi8(th, hi),
                            )
                        };
                        acc[r] = _mm256_xor_si256(acc[r], p);
                    }
                }
            }
        }
        for r in 0..ROWS {
            unsafe {
                _mm256_storeu_si256(dsts[r].as_mut_ptr().add(i).cast(), acc[r]);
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
                    scalar::add_slice(&mut dsts[r][i..len], tail, c[r]);
                }
            }
        }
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

#[target_feature(enable = "ssse3")]
pub(super) unsafe fn scale_slice_ssse3(data: &mut [u8], c: u8) {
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
            _mm_loadu_si128(t.lo.as_ptr().cast()),
            _mm_loadu_si128(t.hi.as_ptr().cast()),
            _mm_set1_epi8(0x0f),
        )
    };
    let mut i = 0usize;
    while i + 16 <= len {
        unsafe {
            let s0 = _mm_loadu_si128(ptr.add(i).cast());
            let lo0 = _mm_and_si128(s0, mask);
            let hi0 = _mm_and_si128(_mm_srli_epi16(s0, 4), mask);
            let p0 = _mm_xor_si128(_mm_shuffle_epi8(tl, lo0), _mm_shuffle_epi8(th, hi0));
            _mm_storeu_si128(ptr.add(i).cast(), p0);
        }
        i += 16;
    }
    if i < len {
        scalar::scale_slice(&mut data[i..], c);
    }
}

#[target_feature(enable = "ssse3")]
pub(super) unsafe fn linear_comb_prefix_ssse3<const ROWS: usize>(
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

    let mask = _mm_set1_epi8(0x0f);
    let mut i = 0usize;
    while i + 32 <= len {
        let mut acc_a = [_mm_setzero_si128(); ROWS];
        let mut acc_b = [_mm_setzero_si128(); ROWS];

        for (inp, c) in inputs.iter().zip(coeffs) {
            if *c == [0u8; ROWS] {
                continue;
            }
            let src_ptr = unsafe { inp.as_ptr().add(i) };
            let sa = unsafe { _mm_loadu_si128(src_ptr.cast()) };
            let sb = unsafe { _mm_loadu_si128(src_ptr.add(16).cast()) };

            let mut need_nibbles = false;
            for r in 0..ROWS {
                if c[r] == 1 {
                    acc_a[r] = _mm_xor_si128(acc_a[r], sa);
                    acc_b[r] = _mm_xor_si128(acc_b[r], sb);
                } else if c[r] > 1 {
                    need_nibbles = true;
                }
            }
            if need_nibbles {
                let lo_a = _mm_and_si128(sa, mask);
                let hi_a = _mm_and_si128(_mm_srli_epi16(sa, 4), mask);
                let lo_b = _mm_and_si128(sb, mask);
                let hi_b = _mm_and_si128(_mm_srli_epi16(sb, 4), mask);
                for r in 0..ROWS {
                    let cr = c[r];
                    if cr > 1 {
                        let t = &NIBBLE_TABLES[cr as usize];
                        let (pa, pb) = unsafe {
                            let tl = _mm_loadu_si128(t.lo.as_ptr().cast());
                            let th = _mm_loadu_si128(t.hi.as_ptr().cast());
                            (
                                _mm_xor_si128(
                                    _mm_shuffle_epi8(tl, lo_a),
                                    _mm_shuffle_epi8(th, hi_a),
                                ),
                                _mm_xor_si128(
                                    _mm_shuffle_epi8(tl, lo_b),
                                    _mm_shuffle_epi8(th, hi_b),
                                ),
                            )
                        };
                        acc_a[r] = _mm_xor_si128(acc_a[r], pa);
                        acc_b[r] = _mm_xor_si128(acc_b[r], pb);
                    }
                }
            }
        }

        for r in 0..ROWS {
            unsafe {
                let dst_ptr = dsts[r].as_mut_ptr().add(i);
                _mm_storeu_si128(dst_ptr.cast(), acc_a[r]);
                _mm_storeu_si128(dst_ptr.add(16).cast(), acc_b[r]);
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
                    unsafe { add_slice_ssse3(&mut dsts[r][i..len], tail, c[r]) };
                }
            }
        }
    }
}

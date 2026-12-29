//! ShadowQUIC's systematic, normalized Cauchy code over GF(256), accelerated with:
//! - Hardware Galois Field Affine instructions (`GFNI` `vgf2p8affineqb` on 512-bit AVX-512 and 256-bit AVX2)
//! - Split-nibble SIMD (`vpshufb` on AVX-512BW/AVX2/SSSE3, `vqtbl1q_u8`/`veor3q_u8` on AArch64 NEON,
//!   `i8x16_swizzle` on WebAssembly `simd128`) with multi-row register tiling (up to 12 rows)
//! - Closed-form $O(m \cdot k)$ Cauchy–Lagrange recovery setup in log/exp space.

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod aarch64;
mod scalar;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod x86;

use std::{
    mem::MaybeUninit,
    sync::atomic::{AtomicU8, Ordering},
};

use bytes::{Bytes, BytesMut};

const fn gf_mul_const(a: u8, b: u8) -> u8 {
    let mut acc = 0u8;
    let mut x = a;
    let mut y = b;
    let mut i = 0;
    while i < 8 {
        if (y & 1) != 0 {
            acc ^= x;
        }
        let hi = x & 0x80;
        x <<= 1;
        if hi != 0 {
            x ^= 0x1d;
        }
        y >>= 1;
        i += 1;
    }
    acc
}

/// Split-nibble lookup tables for `GF(2^8)` (`x^8 + x^4 + x^3 + x^2 + 1`, `0x11d`).
///
/// For any `c, s in GF(256)`:
/// `c * s == LOW[c][s & 0x0f] ^ HIGH[c][s >> 4]`.
/// Total size is 8 KiB (fits in L1D cache and in two 128-bit/256-bit SIMD registers per `c`).
#[repr(align(32))]
#[derive(Clone, Copy)]
struct NibbleTable {
    lo: [u8; 16],
    hi: [u8; 16],
}

const fn build_nibble_tables() -> [NibbleTable; 256] {
    let mut tables = [NibbleTable {
        lo: [0; 16],
        hi: [0; 16],
    }; 256];
    let mut c = 0usize;
    while c < 256 {
        let mut nib = 0usize;
        while nib < 16 {
            tables[c].lo[nib] = gf_mul_const(c as u8, nib as u8);
            tables[c].hi[nib] = gf_mul_const(c as u8, (nib as u8) << 4);
            nib += 1;
        }
        c += 1;
    }
    tables
}

/// Pre-replicated 512-bit split-nibble lookup tables for `AVX-512BW` (`vpshufb zmm`).
#[cfg(all(fec_x86_avx512, any(target_arch = "x86", target_arch = "x86_64")))]
#[repr(align(64))]
#[derive(Clone, Copy)]
struct NibbleTable512 {
    lo: [u8; 64],
    hi: [u8; 64],
}

#[cfg(all(fec_x86_avx512, any(target_arch = "x86", target_arch = "x86_64")))]
const fn build_nibble_tables_512() -> [NibbleTable512; 256] {
    let mut tables = [NibbleTable512 {
        lo: [0; 64],
        hi: [0; 64],
    }; 256];
    let mut c = 0usize;
    while c < 256 {
        let mut nib = 0usize;
        while nib < 16 {
            let l = gf_mul_const(c as u8, nib as u8);
            let h = gf_mul_const(c as u8, (nib as u8) << 4);
            let mut lane = 0usize;
            while lane < 4 {
                tables[c].lo[lane * 16 + nib] = l;
                tables[c].hi[lane * 16 + nib] = h;
                lane += 1;
            }
            nib += 1;
        }
        c += 1;
    }
    tables
}

/// 8x8 GF(2) bit-matrices for x86 `GF2P8AFFINEQB` implementing multiplication by `c`
/// in `GF(2^8)` modulo `0x11d` (`x^8 + x^4 + x^3 + x^2 + 1`).
///
/// `GF2P8AFFINEQB(x, A, 0)` sets output bit `7 - i` to the parity of `x & A.byte[i]`.
#[cfg(all(fec_x86_avx512, any(target_arch = "x86", target_arch = "x86_64")))]
const fn build_gfni_matrices() -> [i64; 256] {
    let mut mats = [0i64; 256];
    let mut c = 0usize;
    while c < 256 {
        let mut mat = 0u64;
        let mut in_bit = 0usize;
        while in_bit < 8 {
            let prod = gf_mul_const(c as u8, 1u8 << in_bit);
            let mut out_bit = 0usize;
            while out_bit < 8 {
                if ((prod >> out_bit) & 1) != 0 {
                    let row_byte = 7 - out_bit;
                    mat |= 1u64 << (row_byte * 8 + in_bit);
                }
                out_bit += 1;
            }
            in_bit += 1;
        }
        mats[c] = mat as i64;
        c += 1;
    }
    mats
}

#[cfg(test)]
const fn build_inverses() -> [u8; 256] {
    let mut inv = [0u8; 256];
    let mut x = 1usize;
    while x < 256 {
        // x^254 in GF(256)
        let mut cur = x as u8;
        let mut res = 1u8;
        let mut i = 0;
        while i < 7 {
            cur = gf_mul_const(cur, cur);
            res = gf_mul_const(res, cur);
            i += 1;
        }
        inv[x] = res;
        x += 1;
    }
    inv
}

/// Discrete log / exp tables for `GF(2^8)` (`0x11d`) with primitive generator `g = 2`.
/// `exp` repeats 4 periods (`4 * 255 = 1020 <= 1024`) to elide modulo reductions on lookup.
struct LogExpTables {
    log: [u16; 256],
    exp: [u8; 1024],
}

const fn build_log_exp() -> LogExpTables {
    let mut log = [0u16; 256];
    let mut exp = [0u8; 1024];
    let mut x = 1u8;
    let mut i = 0usize;
    while i < 255 {
        exp[i] = x;
        exp[i + 255] = x;
        exp[i + 510] = x;
        exp[i + 765] = x;
        log[x as usize] = i as u16;
        x = gf_mul_const(x, 2);
        i += 1;
    }
    LogExpTables { log, exp }
}

static NIBBLE_TABLES: [NibbleTable; 256] = build_nibble_tables();
#[cfg(all(fec_x86_avx512, any(target_arch = "x86", target_arch = "x86_64")))]
static NIBBLE_TABLES_512: [NibbleTable512; 256] = build_nibble_tables_512();
#[cfg(all(fec_x86_avx512, any(target_arch = "x86", target_arch = "x86_64")))]
static GFNI_MATRICES: [i64; 256] = build_gfni_matrices();
#[cfg(test)]
static INVERSES: [u8; 256] = build_inverses();
static LOG_EXP: LogExpTables = build_log_exp();

#[cfg(test)]
#[inline(always)]
fn mul(a: u8, b: u8) -> u8 {
    let t = &NIBBLE_TABLES[a as usize];
    t.lo[(b & 0x0f) as usize] ^ t.hi[(b >> 4) as usize]
}

#[cfg(test)]
#[inline(always)]
fn inverse(x: u8) -> u8 {
    debug_assert_ne!(x, 0);
    INVERSES[x as usize]
}

#[cfg(test)]
#[inline(always)]
fn coeff(k: u8, row: u8, col: usize) -> u8 {
    mul(k ^ col as u8, inverse(row ^ col as u8))
}

/// Fast modulo 255 for `x < 65535` via Mersenne `2^8 - 1` folding (zero hardware divisions).
#[inline(always)]
fn mod255(mut x: u32) -> u16 {
    x = (x & 0xff) + (x >> 8);
    x = (x & 0xff) + (x >> 8);
    if x >= 255 {
        x -= 255;
    }
    x as u16
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Backend {
    Scalar = 1,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Ssse3 = 2,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx2 = 3,
    #[cfg(all(fec_x86_avx512, any(target_arch = "x86", target_arch = "x86_64")))]
    Avx2Gfni = 4,
    #[cfg(all(fec_x86_avx512, any(target_arch = "x86", target_arch = "x86_64")))]
    Avx512Bw = 5,
    #[cfg(all(fec_x86_avx512, any(target_arch = "x86", target_arch = "x86_64")))]
    Avx512Gfni = 6,
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    Neon = 7,
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    NeonSha3 = 8,
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    WasmSimd128 = 9,
}

impl Backend {
    #[inline(always)]
    fn from_cached(tag: u8) -> Option<Self> {
        match tag {
            1 => Some(Self::Scalar),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            2 => Some(Self::Ssse3),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            3 => Some(Self::Avx2),
            #[cfg(all(fec_x86_avx512, any(target_arch = "x86", target_arch = "x86_64")))]
            4 => Some(Self::Avx2Gfni),
            #[cfg(all(fec_x86_avx512, any(target_arch = "x86", target_arch = "x86_64")))]
            5 => Some(Self::Avx512Bw),
            #[cfg(all(fec_x86_avx512, any(target_arch = "x86", target_arch = "x86_64")))]
            6 => Some(Self::Avx512Gfni),
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            7 => Some(Self::Neon),
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            8 => Some(Self::NeonSha3),
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            9 => Some(Self::WasmSimd128),
            _ => None,
        }
    }
}

static CACHED_BACKEND: AtomicU8 = AtomicU8::new(0);

#[inline(always)]
fn detect_backend() -> Backend {
    if let Some(b) = Backend::from_cached(CACHED_BACKEND.load(Ordering::Relaxed)) {
        return b;
    }
    let detected = detect_backend_cold();
    CACHED_BACKEND.store(detected as u8, Ordering::Relaxed);
    detected
}

#[cold]
fn detect_backend_cold() -> Backend {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        #[cfg(fec_x86_avx512)]
        {
            let has_avx512 = std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vl");
            let has_gfni = std::arch::is_x86_feature_detected!("gfni");
            if has_avx512 && has_gfni {
                return Backend::Avx512Gfni;
            }
            if has_avx512 {
                return Backend::Avx512Bw;
            }
            if std::arch::is_x86_feature_detected!("avx2") && has_gfni {
                return Backend::Avx2Gfni;
            }
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return Backend::Avx2;
        }
        if std::arch::is_x86_feature_detected!("ssse3") {
            return Backend::Ssse3;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        if std::arch::is_aarch64_feature_detected!("sha3") {
            return Backend::NeonSha3;
        }
        return Backend::Neon;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        return Backend::WasmSimd128;
    }
    #[allow(unreachable_code)]
    Backend::Scalar
}

#[inline]
fn add_with_backend(backend: Backend, dst: &mut [u8], src: &[u8], c: u8) {
    match backend {
        Backend::Scalar => scalar::add_slice(dst, src, c),
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        Backend::Ssse3 => unsafe { x86::add_slice_ssse3(dst, src, c) },
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        Backend::Avx2 => unsafe { x86::add_slice_avx2(dst, src, c) },
        #[cfg(all(fec_x86_avx512, any(target_arch = "x86", target_arch = "x86_64")))]
        Backend::Avx2Gfni => unsafe { x86::add_slice_avx2_gfni(dst, src, c) },
        #[cfg(all(fec_x86_avx512, any(target_arch = "x86", target_arch = "x86_64")))]
        Backend::Avx512Bw => unsafe { x86::add_slice_avx512_bw(dst, src, c) },
        #[cfg(all(fec_x86_avx512, any(target_arch = "x86", target_arch = "x86_64")))]
        Backend::Avx512Gfni => unsafe { x86::add_slice_avx512_gfni(dst, src, c) },
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        Backend::Neon | Backend::NeonSha3 => unsafe { aarch64::add_slice_neon(dst, src, c) },
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Backend::WasmSimd128 => unsafe { wasm::add_slice_simd128(dst, src, c) },
    }
}

#[inline]
unsafe fn xor_all_with_backend(backend: Backend, dst: *mut u8, inputs: &[*const u8], len: usize) {
    match backend {
        Backend::Scalar => unsafe { scalar::xor_all(dst, inputs, 0, len) },
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        Backend::Ssse3 => unsafe { x86::xor_all_ssse3(dst, inputs, len) },
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        Backend::Avx2 => unsafe { x86::xor_all_avx2(dst, inputs, len) },
        #[cfg(all(fec_x86_avx512, any(target_arch = "x86", target_arch = "x86_64")))]
        Backend::Avx2Gfni => unsafe { x86::xor_all_avx2(dst, inputs, len) },
        #[cfg(all(fec_x86_avx512, any(target_arch = "x86", target_arch = "x86_64")))]
        Backend::Avx512Bw | Backend::Avx512Gfni => unsafe { x86::xor_all_avx512(dst, inputs, len) },
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        Backend::Neon | Backend::NeonSha3 => unsafe { aarch64::xor_all_neon(dst, inputs, len) },
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Backend::WasmSimd128 => unsafe { wasm::xor_all_simd128(dst, inputs, len) },
    }
}

/// Dispatch a single multi-row tile writing `ROWS` output rows (`0..len`) into raw `dsts`.
unsafe fn run_full_tile<const ROWS: usize>(
    backend: Backend,
    dsts: &[*mut u8; ROWS],
    inputs: &[*const u8],
    row_major_coeffs: &[u8],
    coeff_stride: usize,
    row_base: usize,
    len: usize,
) {
    let s_count = inputs.len();
    debug_assert!(s_count <= 256);

    #[cfg(all(fec_x86_avx512, any(target_arch = "x86", target_arch = "x86_64")))]
    match backend {
        Backend::Avx512Gfni => {
            let mut mats = [MaybeUninit::<[i64; ROWS]>::uninit(); 256];
            for (j, slot) in mats.iter_mut().take(s_count).enumerate() {
                slot.write(std::array::from_fn(|r| {
                    let c = row_major_coeffs[(row_base + r) * coeff_stride + j];
                    GFNI_MATRICES[c as usize]
                }));
            }
            let mats_init =
                unsafe { std::slice::from_raw_parts(mats.as_ptr().cast::<[i64; ROWS]>(), s_count) };
            unsafe { x86::linear_comb_avx512_gfni(dsts, inputs, mats_init, len) };
            return;
        }
        Backend::Avx512Bw => {
            let mut tps = [MaybeUninit::<[*const NibbleTable512; ROWS]>::uninit(); 256];
            for (j, slot) in tps.iter_mut().take(s_count).enumerate() {
                slot.write(std::array::from_fn(|r| {
                    let c = row_major_coeffs[(row_base + r) * coeff_stride + j];
                    std::ptr::from_ref(&NIBBLE_TABLES_512[c as usize])
                }));
            }
            let tps_init = unsafe {
                std::slice::from_raw_parts(
                    tps.as_ptr().cast::<[*const NibbleTable512; ROWS]>(),
                    s_count,
                )
            };
            unsafe { x86::linear_comb_avx512_bw(dsts, inputs, tps_init, len) };
            return;
        }
        Backend::Avx2Gfni => {
            let mut mats = [MaybeUninit::<[i64; ROWS]>::uninit(); 256];
            let mut tps = [MaybeUninit::<[*const NibbleTable; ROWS]>::uninit(); 256];
            for j in 0..s_count {
                let mut m_arr = [0i64; ROWS];
                let mut t_arr = [std::ptr::null::<NibbleTable>(); ROWS];
                for r in 0..ROWS {
                    let c = row_major_coeffs[(row_base + r) * coeff_stride + j];
                    m_arr[r] = GFNI_MATRICES[c as usize];
                    t_arr[r] = std::ptr::from_ref(&NIBBLE_TABLES[c as usize]);
                }
                mats[j].write(m_arr);
                tps[j].write(t_arr);
            }
            let mats_init =
                unsafe { std::slice::from_raw_parts(mats.as_ptr().cast::<[i64; ROWS]>(), s_count) };
            let tps_init = unsafe {
                std::slice::from_raw_parts(
                    tps.as_ptr().cast::<[*const NibbleTable; ROWS]>(),
                    s_count,
                )
            };
            unsafe { x86::linear_comb_avx2_gfni(dsts, inputs, mats_init, tps_init, len) };
            return;
        }
        _ => {}
    }

    let mut tps = [MaybeUninit::<[*const NibbleTable; ROWS]>::uninit(); 256];
    for (j, slot) in tps.iter_mut().take(s_count).enumerate() {
        slot.write(std::array::from_fn(|r| {
            let c = row_major_coeffs[(row_base + r) * coeff_stride + j];
            std::ptr::from_ref(&NIBBLE_TABLES[c as usize])
        }));
    }
    let tps_init = unsafe {
        std::slice::from_raw_parts(tps.as_ptr().cast::<[*const NibbleTable; ROWS]>(), s_count)
    };

    match backend {
        Backend::Scalar => unsafe { scalar::linear_comb_range(dsts, inputs, tps_init, 0, len) },
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        Backend::Ssse3 => unsafe { x86::linear_comb_ssse3(dsts, inputs, tps_init, len) },
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        Backend::Avx2 => unsafe { x86::linear_comb_avx2(dsts, inputs, tps_init, len) },
        #[cfg(all(fec_x86_avx512, any(target_arch = "x86", target_arch = "x86_64")))]
        Backend::Avx2Gfni | Backend::Avx512Bw | Backend::Avx512Gfni => unreachable!(),
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        Backend::Neon => unsafe { aarch64::linear_comb_neon(dsts, inputs, tps_init, len) },
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        Backend::NeonSha3 => unsafe { aarch64::linear_comb_neon_sha3(dsts, inputs, tps_init, len) },
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Backend::WasmSimd128 => unsafe { wasm::linear_comb_simd128(dsts, inputs, tps_init, len) },
    }
}

/// Compute `out_rows` output symbols of length `width` as linear combinations of `inputs`
/// into a single contiguous `BytesMut` allocation sliced into `out_rows` zero-copy `Bytes`.
fn linear_combination_with_backend(
    backend: Backend,
    out_rows: usize,
    width: usize,
    inputs: &[&[u8]],
    row_major_coeffs: &[u8],
    coeff_stride: usize,
) -> Vec<Bytes> {
    if out_rows == 0 {
        return Vec::new();
    }
    if width == 0 || inputs.is_empty() {
        let zero = Bytes::from(vec![0u8; width]);
        return vec![zero; out_rows];
    }

    let s_count = inputs.len();
    debug_assert!(s_count <= 256);
    debug_assert!(s_count <= coeff_stride);
    debug_assert!(row_major_coeffs.len() >= (out_rows - 1) * coeff_stride + s_count);

    let total_out = out_rows * width;
    let mut slab = BytesMut::with_capacity(total_out);
    let base_dst = slab.as_mut_ptr();

    let mut short_count = 0usize;
    let mut min_len = width;
    for s in inputs {
        let l = s.len().min(width);
        if l < width {
            short_count += 1;
            min_len = min_len.min(l);
        }
    }

    // For single-row output with large short-packet footprint, avoid allocating a temporary
    // padding buffer and instead split into `0..min_len` + zeroed tail accumulation.
    if out_rows == 1 && short_count * width > 4096 {
        let mut ptrs = [std::ptr::null::<u8>(); 256];
        for (j, s) in inputs.iter().enumerate() {
            ptrs[j] = s.as_ptr();
        }
        let ptrs_slice = &ptrs[..s_count];
        if min_len > 0 {
            let all_ones = (0..s_count).all(|j| row_major_coeffs[j] == 1);
            if all_ones {
                unsafe { xor_all_with_backend(backend, base_dst, ptrs_slice, min_len) };
            } else {
                let dsts = [base_dst];
                unsafe {
                    run_full_tile(
                        backend,
                        &dsts,
                        ptrs_slice,
                        row_major_coeffs,
                        coeff_stride,
                        0,
                        min_len,
                    );
                }
            }
        }
        unsafe {
            std::ptr::write_bytes(base_dst.add(min_len), 0, width - min_len);
            slab.set_len(width);
        }
        let tail_dst = &mut slab[min_len..width];
        for (j, s) in inputs.iter().enumerate() {
            let end = s.len().min(width);
            if end > min_len {
                let c = row_major_coeffs[j];
                if c != 0 {
                    add_with_backend(backend, &mut tail_dst[..end - min_len], &s[min_len..end], c);
                }
            }
        }
        return vec![slab.freeze()];
    }

    // Zero-pad only the `short_count` shortened inputs (stack buffer up to 4 KiB, heap above)
    // so 100% of `0..width` executes in the multi-row register-tiled SIMD kernel.
    let mut stack_pad = [0u8; 4096];
    let mut heap_pad = Vec::new();
    let mut ptrs = [std::ptr::null::<u8>(); 256];

    if short_count == 0 {
        for (j, s) in inputs.iter().enumerate() {
            ptrs[j] = s.as_ptr();
        }
    } else {
        let pad_bytes = short_count * width;
        let pad_buf: &mut [u8] = if pad_bytes <= stack_pad.len() {
            &mut stack_pad[..pad_bytes]
        } else {
            heap_pad.resize(pad_bytes, 0u8);
            heap_pad.as_mut_slice()
        };
        let mut slot = 0usize;
        for (j, s) in inputs.iter().enumerate() {
            let clamped_len = s.len().min(width);
            if clamped_len < width {
                let start = slot * width;
                pad_buf[start..start + clamped_len].copy_from_slice(&s[..clamped_len]);
                ptrs[j] = unsafe { pad_buf.as_ptr().add(start) };
                slot += 1;
            } else {
                ptrs[j] = s.as_ptr();
            }
        }
    }
    let ptrs_slice = &ptrs[..s_count];

    let mut row_base = 0usize;
    if (0..s_count).all(|j| row_major_coeffs[j] == 1) {
        unsafe { xor_all_with_backend(backend, base_dst, ptrs_slice, width) };
        row_base = 1;
    }

    macro_rules! tile {
        ($rows:expr) => {{
            let dsts: [*mut u8; $rows] =
                std::array::from_fn(|r| unsafe { base_dst.add((row_base + r) * width) });
            unsafe {
                run_full_tile(
                    backend,
                    &dsts,
                    ptrs_slice,
                    row_major_coeffs,
                    coeff_stride,
                    row_base,
                    width,
                );
            }
            row_base += $rows;
        }};
    }

    #[cfg(all(fec_x86_avx512, target_arch = "x86_64"))]
    let max_tile = match backend {
        Backend::Avx512Gfni | Backend::Avx512Bw => 12usize,
        Backend::Avx2Gfni => 6usize,
        _ => 4usize,
    };
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    let max_tile = 8usize;
    #[cfg(target_arch = "x86")]
    let max_tile = 2usize;
    #[cfg(not(any(
        all(fec_x86_avx512, target_arch = "x86_64"),
        all(target_arch = "aarch64", target_feature = "neon"),
        target_arch = "x86",
    )))]
    let max_tile = 4usize;

    while row_base < out_rows {
        let rem = out_rows - row_base;
        if max_tile >= 12 && rem >= 12 {
            tile!(12);
        } else if max_tile >= 8 && rem >= 8 {
            tile!(8);
        } else if max_tile >= 6 && rem >= 6 {
            tile!(6);
        } else if max_tile >= 4 && rem >= 4 {
            tile!(4);
        } else if max_tile >= 4 && rem == 3 {
            tile!(3);
        } else if rem >= 2 {
            tile!(2);
        } else {
            tile!(1);
        }
    }

    unsafe { slab.set_len(total_out) };
    let mut frozen = slab.freeze();
    let mut outputs = Vec::with_capacity(out_rows);
    for _ in 0..out_rows - 1 {
        outputs.push(frozen.split_to(width));
    }
    outputs.push(frozen);
    outputs
}

/// Precomputed Cauchy generator schedule for a connection's `(k, max_repairs)` configuration.
///
/// Works for both full blocks (`sources.len() == k`) and shortened blocks (`sources.len() < k`)
/// without recomputing or copying generator coefficients.
pub(super) struct EncoderPlan {
    k: u8,
    max_repairs: usize,
    backend: Backend,
    coeffs: Vec<u8>,
}

impl EncoderPlan {
    pub(super) fn new(k: u8, max_repairs: usize) -> Self {
        let stride = usize::from(k);
        let mut coeffs = Vec::with_capacity(max_repairs * stride);
        let log = &LOG_EXP.log;
        let exp = &LOG_EXP.exp;
        let mut num_log = [0usize; 256];
        for (col, slot) in num_log.iter_mut().take(stride).enumerate() {
            *slot = usize::from(log[usize::from(k ^ col as u8)]) + 255;
        }
        for r in 0..max_repairs {
            let row = k + r as u8;
            if row == k {
                coeffs.resize(coeffs.len() + stride, 1);
            } else {
                for (col, &nl) in num_log.iter().take(stride).enumerate() {
                    let den = usize::from(log[usize::from(row ^ col as u8)]);
                    coeffs.push(exp[nl - den]);
                }
            }
        }
        Self {
            k,
            max_repairs,
            backend: detect_backend(),
            coeffs,
        }
    }

    #[inline]
    pub(super) fn matches(&self, k: u8, count: usize) -> bool {
        self.k == k && count <= self.max_repairs
    }

    pub(super) fn encode(&self, count: usize, sources: &[Bytes], width: usize) -> Vec<Bytes> {
        debug_assert!(count <= self.max_repairs);
        debug_assert!(sources.len() <= usize::from(self.k));
        if count == 0 {
            return Vec::new();
        }
        let s_count = sources.len();
        let mut inputs = [&[][..]; 256];
        for (i, b) in sources.iter().enumerate() {
            inputs[i] = &b.as_ref()[..b.len().min(width)];
        }
        linear_combination_with_backend(
            self.backend,
            count,
            width,
            &inputs[..s_count],
            &self.coeffs,
            usize::from(self.k),
        )
    }
}

#[cfg(test)]
pub(super) fn encode(k: u8, row: u8, sources: &[Bytes], width: usize) -> Bytes {
    encode_rows_with_backend(detect_backend(), k, &[row], sources, width)
        .pop()
        .unwrap_or_default()
}

/// Encode `count` consecutive repair symbols (`index = k .. k + count`) in tiled passes.
#[cfg(test)]
pub(super) fn encode_block(k: u8, count: usize, sources: &[Bytes], width: usize) -> Vec<Bytes> {
    let mut rows = [0u8; 256];
    for (i, slot) in rows.iter_mut().take(count).enumerate() {
        *slot = k + i as u8;
    }
    encode_rows_with_backend(detect_backend(), k, &rows[..count], sources, width)
}

#[cfg(test)]
fn encode_rows_with_backend(
    backend: Backend,
    k: u8,
    rows: &[u8],
    sources: &[Bytes],
    width: usize,
) -> Vec<Bytes> {
    if rows.is_empty() {
        return Vec::new();
    }
    let s_count = sources.len();
    if width == 0 || s_count == 0 {
        let zero = Bytes::from(vec![0u8; width]);
        return vec![zero; rows.len()];
    }
    let mut inputs = [&[][..]; 256];
    for (i, b) in sources.iter().enumerate() {
        inputs[i] = &b.as_ref()[..b.len().min(width)];
    }

    let total_coeffs = rows.len() * s_count;
    let mut stack_coeffs = [MaybeUninit::<u8>::uninit(); 4096];
    let mut heap_coeffs = Vec::new();
    let log = &LOG_EXP.log;
    let exp = &LOG_EXP.exp;
    let mut num_log = [0usize; 256];
    let fast_log = s_count <= usize::from(k) && rows.iter().all(|&r| r >= k);
    if fast_log {
        for (col, slot) in num_log.iter_mut().take(s_count).enumerate() {
            *slot = usize::from(log[usize::from(k ^ col as u8)]) + 255;
        }
    }

    let coeffs_slice: &[u8] = if total_coeffs <= stack_coeffs.len() {
        let mut idx = 0usize;
        if fast_log {
            for &row in rows {
                if row == k {
                    for slot in &mut stack_coeffs[idx..idx + s_count] {
                        slot.write(1);
                    }
                } else {
                    for (col, &nl) in num_log.iter().take(s_count).enumerate() {
                        let den = usize::from(log[usize::from(row ^ col as u8)]);
                        stack_coeffs[idx + col].write(exp[nl - den]);
                    }
                }
                idx += s_count;
            }
        } else {
            for &row in rows {
                for col in 0..s_count {
                    stack_coeffs[idx].write(coeff(k, row, col));
                    idx += 1;
                }
            }
        }
        unsafe { std::slice::from_raw_parts(stack_coeffs.as_ptr().cast::<u8>(), total_coeffs) }
    } else {
        heap_coeffs.reserve_exact(total_coeffs);
        for &row in rows {
            for col in 0..s_count {
                heap_coeffs.push(coeff(k, row, col));
            }
        }
        heap_coeffs.as_slice()
    };

    linear_combination_with_backend(
        backend,
        rows.len(),
        width,
        &inputs[..s_count],
        coeffs_slice,
        s_count,
    )
}

/// Closed-form $O(m \cdot k)$ Cauchy–Lagrange recovery matrix construction over `GF(256)`.
///
/// For missing columns `Y = {y_0..y_{m-1}}`, present columns `Z = {z_0..z_{p-1}}`, and
/// distinct received repair rows `X = {x_0..x_{m-1}}` (with `X, Y, Z, {k}` pairwise disjoint):
///
/// - `(M^-1)[b, a]        = u_b * v_a / (x_a ^ y_b)`
/// - `(M^-1 * A_pres)[b,l] = u_b * w_l / (y_b ^ z_l)`
///
/// where `P(t) = prod_i (t ^ x_i)` and `Q(t) = prod_j (t ^ y_j)`,
/// `u_b = P(y_b) / ((k ^ y_b) * Q'(y_b))`, `v_a = Q(x_a) / P'(x_a)`, and
/// `w_l = (k ^ z_l) * Q(z_l) / P(z_l)`.
fn cauchy_recover_coeffs(
    k: u8,
    missing: &[u8],
    present: &[u8],
    repair_rows: &[u8],
    out: &mut [MaybeUninit<u8>],
) {
    let m = missing.len();
    let p = present.len();
    let total = m + p;
    debug_assert_eq!(repair_rows.len(), m);
    debug_assert_eq!(out.len(), m * total);

    let log = &LOG_EXP.log;
    let exp = &LOG_EXP.exp;

    if m == 1 {
        let x0 = repair_rows[0];
        if x0 == k {
            for slot in &mut out[..total] {
                slot.write(1);
            }
            return;
        }
        let y0 = missing[0];
        let inv_log = log[(x0 ^ y0) as usize] as usize + 255 - log[(k ^ y0) as usize] as usize;
        out[0].write(exp[inv_log]);
        for (l, &zl) in present.iter().enumerate() {
            let a_log = log[(k ^ zl) as usize] as usize + 255 - log[(x0 ^ zl) as usize] as usize;
            out[1 + l].write(exp[inv_log + a_log]);
        }
        return;
    }

    let mut num_v = [0u32; 256];
    let mut den_v = [0u32; 256];
    let mut num_u = [0u32; 256];
    let mut den_u = [0u32; 256];
    for idx in 0..m {
        den_u[idx] = log[(k ^ missing[idx]) as usize] as u32;
    }

    // Shared cross-terms `x_a ^ y_b` populate both `Q(x_a)` and `P(y_b)` in a single m^2 pass.
    for (a, &xa) in repair_rows.iter().enumerate() {
        let mut nv = 0u32;
        for (b, &yb) in missing.iter().enumerate() {
            let lg = log[(xa ^ yb) as usize] as u32;
            nv += lg;
            num_u[b] += lg;
        }
        num_v[a] = nv;
    }

    // Exploit `(a, i)` symmetry for `P'(x_a)` and `Q'(y_b)` across the upper triangle.
    for a in 0..m {
        let xa = repair_rows[a];
        let ya = missing[a];
        for i in (a + 1)..m {
            let lg_x = log[(xa ^ repair_rows[i]) as usize] as u32;
            den_v[a] += lg_x;
            den_v[i] += lg_x;

            let lg_y = log[(ya ^ missing[i]) as usize] as u32;
            den_u[a] += lg_y;
            den_u[i] += lg_y;
        }
    }

    let mut log_u = [MaybeUninit::<u16>::uninit(); 256];
    let mut log_v = [MaybeUninit::<u16>::uninit(); 256];
    let mut log_w = [MaybeUninit::<u16>::uninit(); 256];

    for idx in 0..m {
        log_v[idx].write(mod255(num_v[idx] + 255 - u32::from(mod255(den_v[idx]))));
        log_u[idx].write(mod255(num_u[idx] + 255 - u32::from(mod255(den_u[idx]))));
    }

    for (l, &zl) in present.iter().enumerate() {
        let mut num = log[(k ^ zl) as usize] as u32;
        for &yj in missing {
            num += log[(zl ^ yj) as usize] as u32;
        }
        let mut den = 0u32;
        for &xi in repair_rows {
            den += log[(zl ^ xi) as usize] as u32;
        }
        log_w[l].write(mod255(num + 255 - u32::from(mod255(den))));
    }

    for (b, &yb) in missing.iter().enumerate() {
        let ub = unsafe { log_u[b].assume_init() } as usize;
        let row_out = &mut out[b * total..(b + 1) * total];
        for (a, &xa) in repair_rows.iter().enumerate() {
            let va = unsafe { log_v[a].assume_init() } as usize;
            let inv_log = 255 - log[(xa ^ yb) as usize] as usize;
            row_out[a].write(exp[ub + va + inv_log]);
        }
        for (l, &zl) in present.iter().enumerate() {
            let wl = unsafe { log_w[l].assume_init() } as usize;
            let inv_log = 255 - log[(zl ^ yb) as usize] as usize;
            row_out[m + l].write(exp[ub + wl + inv_log]);
        }
    }
}

/// Solve only for the missing columns. Source slots beyond this slice are virtual zeros.
pub(super) fn recover<'a>(
    k: u8,
    sources: &[Option<Bytes>],
    repairs: impl Iterator<Item = (&'a u8, &'a Bytes)>,
    width: usize,
) -> Option<Vec<(usize, Bytes)>> {
    recover_with_backend(detect_backend(), k, sources, repairs, width)
}

fn recover_with_backend<'a>(
    backend: Backend,
    k: u8,
    sources: &[Option<Bytes>],
    repairs: impl Iterator<Item = (&'a u8, &'a Bytes)>,
    width: usize,
) -> Option<Vec<(usize, Bytes)>> {
    if sources.len() > usize::from(k) {
        return None;
    }

    let mut missing = [0u8; 256];
    let mut present = [0u8; 256];
    let mut present_slices = [&[][..]; 256];
    let mut m = 0usize;
    let mut p = 0usize;

    for (i, slot) in sources.iter().enumerate() {
        match slot {
            Some(bytes) => {
                let s = bytes.as_ref();
                present[p] = i as u8;
                present_slices[p] = &s[..s.len().min(width)];
                p += 1;
            }
            None => {
                missing[m] = i as u8;
                m += 1;
            }
        }
    }
    if m == 0 {
        return Some(Vec::new());
    }

    let mut repair_rows = [0u8; 256];
    let mut inputs = [&[][..]; 256];
    let mut seen_rows = [0u64; 4];
    let mut r_count = 0usize;

    for (&row, bytes) in repairs.take(m) {
        if row < k || bytes.len() < width {
            return None;
        }
        let word = &mut seen_rows[(row >> 6) as usize];
        let bit = 1u64 << (row & 63);
        if (*word & bit) != 0 {
            return None;
        }
        *word |= bit;
        repair_rows[r_count] = row;
        // Ignore any validated wire padding beyond the block's repair width.
        inputs[r_count] = &bytes.as_ref()[..width];
        r_count += 1;
    }
    if r_count != m {
        return None;
    }

    let total_inputs = m + p;
    inputs[m..total_inputs].copy_from_slice(&present_slices[..p]);

    let total_coeffs = m * total_inputs;
    let mut stack_coeffs = [MaybeUninit::<u8>::uninit(); 4096];
    let mut heap_coeffs: Vec<u8> = Vec::new();

    let coeffs_slice: &[u8] = if total_coeffs <= stack_coeffs.len() {
        cauchy_recover_coeffs(
            k,
            &missing[..m],
            &present[..p],
            &repair_rows[..m],
            &mut stack_coeffs[..total_coeffs],
        );
        unsafe { std::slice::from_raw_parts(stack_coeffs.as_ptr().cast::<u8>(), total_coeffs) }
    } else {
        heap_coeffs.reserve_exact(total_coeffs);
        let uninit = &mut heap_coeffs.spare_capacity_mut()[..total_coeffs];
        cauchy_recover_coeffs(k, &missing[..m], &present[..p], &repair_rows[..m], uninit);
        unsafe { std::slice::from_raw_parts(uninit.as_ptr().cast::<u8>(), total_coeffs) }
    };

    let payloads = linear_combination_with_backend(
        backend,
        m,
        width,
        &inputs[..total_inputs],
        coeffs_slice,
        total_inputs,
    );
    Some(
        missing[..m]
            .iter()
            .map(|&idx| usize::from(idx))
            .zip(payloads)
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn ref_encode(k: u8, row: u8, sources: &[Bytes], width: usize) -> Bytes {
        let mut dst = vec![0u8; width];
        for (i, src) in sources.iter().enumerate() {
            let c = gf_mul_const(k ^ i as u8, INVERSES[(row ^ i as u8) as usize]);
            for (d, &s) in dst.iter_mut().zip(src.as_ref()) {
                *d ^= gf_mul_const(c, s);
            }
        }
        dst.into()
    }

    fn available_backends() -> Vec<Backend> {
        #[allow(unused_mut)]
        let mut list = vec![Backend::Scalar];
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::arch::is_x86_feature_detected!("ssse3") {
                list.push(Backend::Ssse3);
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                list.push(Backend::Avx2);
            }
            #[cfg(fec_x86_avx512)]
            {
                let has_gfni = std::arch::is_x86_feature_detected!("gfni");
                let has_avx512 = std::arch::is_x86_feature_detected!("avx512f")
                    && std::arch::is_x86_feature_detected!("avx512bw")
                    && std::arch::is_x86_feature_detected!("avx512vl");
                if std::arch::is_x86_feature_detected!("avx2") && has_gfni {
                    list.push(Backend::Avx2Gfni);
                }
                if has_avx512 {
                    list.push(Backend::Avx512Bw);
                }
                if has_avx512 && has_gfni {
                    list.push(Backend::Avx512Gfni);
                }
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            list.push(Backend::Neon);
            if std::arch::is_aarch64_feature_detected!("sha3") {
                list.push(Backend::NeonSha3);
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            list.push(Backend::WasmSimd128);
        }
        list
    }

    #[test]
    fn gf256_tables_and_log_exp_match_polynomial_definition() {
        assert_eq!(INVERSES[0], 0);
        for a in 0..=255u8 {
            if a != 0 {
                assert_eq!(mul(a, inverse(a)), 1);
                assert_eq!(LOG_EXP.exp[LOG_EXP.log[a as usize] as usize], a);
            }
            for b in 0..=255u8 {
                let prod = gf_mul_const(a, b);
                assert_eq!(mul(a, b), prod);
                if a != 0 && b != 0 {
                    let lg = LOG_EXP.log[a as usize] as usize + LOG_EXP.log[b as usize] as usize;
                    assert_eq!(LOG_EXP.exp[lg], prod);
                }
            }
        }
        for x in 0..=65025u32 {
            assert_eq!(mod255(x), (x % 255) as u16);
        }
    }

    #[test]
    fn simd_backends_match_reference_across_alignments_and_tiles() {
        let lengths: [usize; 21] = [
            0, 1, 2, 3, 4, 7, 15, 16, 17, 31, 32, 33, 47, 63, 64, 65, 97, 127, 128, 129, 1380,
        ];
        let backends = available_backends();

        for &width in &lengths {
            let k = 8u8;
            let sources: Vec<Bytes> = (0..k as usize)
                .map(|i| {
                    // Mix full-width and shortened packets to test short-input padding & tails.
                    let len = if i == 3 {
                        width.saturating_sub(19)
                    } else if i == 6 {
                        width / 2
                    } else {
                        width
                    };
                    let raw: Vec<u8> = (0..len)
                        .map(|idx| ((idx * 37 + i * 73 + 0x5a) & 0xff) as u8)
                        .collect();
                    // Slice at a non-zero offset to test unaligned pointers.
                    let mut padded = vec![0xee; i % 7];
                    padded.extend_from_slice(&raw);
                    Bytes::from(padded).slice((i % 7)..)
                })
                .collect();

            // 15 rows exercises XOR0 + 12-tile + 2-tile (AVX-512), 8-tile + 6-tile (NEON/GFNI256), and 4-tile + 3-tile (AVX2).
            let rows: Vec<u8> = (k..k + 15).collect();
            let expected: Vec<Bytes> = rows
                .iter()
                .map(|&r| ref_encode(k, r, &sources, width))
                .collect();

            let plan = EncoderPlan::new(k, rows.len());
            assert_eq!(plan.encode(rows.len(), &sources, width), expected);
            assert_eq!(
                plan.encode(5, &sources[..5], width),
                (k..k + 5)
                    .map(|r| ref_encode(k, r, &sources[..5], width))
                    .collect::<Vec<_>>()
            );

            for &backend in &backends {
                let got = encode_rows_with_backend(backend, k, &rows, &sources, width);
                assert_eq!(
                    got, expected,
                    "encode mismatch for backend={backend:?}, width={width}"
                );

                // Test 1 (row=k and row>k), 2, 4, and 7 missing symbols using non-contiguous repair rows.
                for lost_indices in [
                    &[2usize][..],
                    &[0, 5][..],
                    &[1, 3, 4, 7][..],
                    &[0, 1, 2, 3, 4, 5, 7][..],
                ] {
                    let mut partial: Vec<Option<Bytes>> =
                        sources.iter().cloned().map(Some).collect();
                    for &idx in lost_indices {
                        partial[idx] = None;
                    }
                    let mut repair_map = BTreeMap::new();
                    for (offset, &r) in rows.iter().enumerate().rev().take(lost_indices.len()) {
                        repair_map.insert(r, expected[offset].clone());
                    }
                    let recovered =
                        recover_with_backend(backend, k, &partial, repair_map.iter(), width)
                            .unwrap();
                    assert_eq!(recovered.len(), lost_indices.len());
                    for (idx, payload) in recovered {
                        let mut orig = sources[idx].to_vec();
                        orig.resize(width, 0);
                        assert_eq!(
                            payload.as_ref(),
                            orig.as_slice(),
                            "recover mismatch for backend={backend:?}, width={width}, col={idx}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn tiled_kernels_match_polynomial_at_vector_boundaries() {
        let backends = available_backends();
        for &backend in &backends {
            for len in [
                0usize, 1, 2, 3, 4, 15, 16, 17, 31, 32, 33, 35, 36, 47, 63, 64, 65, 67, 68, 95, 96,
                97, 127, 128, 129, 255, 1400,
            ] {
                for out_rows in [1usize, 2, 3, 4, 6, 8, 12, 15] {
                    let lengths = [len, len.saturating_sub(3), len, len / 2, len];
                    let backing: Vec<Vec<u8>> = lengths
                        .iter()
                        .enumerate()
                        .map(|(j, &l)| {
                            let mut data = vec![0xee; l + 3];
                            for (i, byte) in data[1..1 + l].iter_mut().enumerate() {
                                *byte = (i * 37 + j * 53 + l * 73 + 0x5a) as u8;
                            }
                            data
                        })
                        .collect();
                    let inputs: Vec<&[u8]> = backing
                        .iter()
                        .zip(&lengths)
                        .map(|(b, &l)| &b[1..1 + l])
                        .collect();
                    let coeffs: Vec<u8> = (0..out_rows)
                        .flat_map(|r| {
                            (0..inputs.len()).map(move |c| {
                                if r == 0 && out_rows > 1 {
                                    1
                                } else {
                                    ((r * 29 + c * 97 + 2) % 256) as u8
                                }
                            })
                        })
                        .collect();

                    let got = linear_combination_with_backend(
                        backend,
                        out_rows,
                        len,
                        &inputs,
                        &coeffs,
                        inputs.len(),
                    );
                    for (r, output) in got.iter().enumerate() {
                        let mut expected = vec![0u8; len];
                        for (j, inp) in inputs.iter().enumerate() {
                            let c = coeffs[r * inputs.len() + j];
                            for (d, &s) in expected.iter_mut().zip(*inp) {
                                *d ^= gf_mul_const(c, s);
                            }
                        }
                        assert_eq!(
                            output.as_ref(),
                            expected.as_slice(),
                            "backend={backend:?}, rows={out_rows}, len={len}, row={r}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn cauchy_lagrange_closed_form_identities_and_malformed_rejection() {
        for &(k, k_eff, m) in &[
            (6u8, 6usize, 1usize),
            (6, 4, 2),
            (32, 32, 31),
            (65, 60, 47),
            (200, 180, 55),
        ] {
            let mut missing = Vec::new();
            let mut present = Vec::new();
            let step = (k_eff / m).max(1);
            for i in 0..k_eff {
                if missing.len() < m && i % step == 0 {
                    missing.push(i as u8);
                } else {
                    present.push(i as u8);
                }
            }
            let p = present.len();
            let total = m + p;
            let repair_rows: Vec<u8> = (0..m)
                .map(|r| k + ((r * 2 + 1) % (255 - usize::from(k))) as u8)
                .collect();

            let mut raw = vec![MaybeUninit::<u8>::uninit(); m * total];
            cauchy_recover_coeffs(k, &missing, &present, &repair_rows, &mut raw);
            let combined: Vec<u8> = raw
                .into_iter()
                .map(|x| unsafe { x.assume_init() })
                .collect();

            // Verify M * M^-1 == I and M * (M^-1 * A_present) == A_present
            for (a, &xa) in repair_rows.iter().enumerate() {
                for c in 0..m {
                    let prod = (0..m).fold(0u8, |acc, b| {
                        let m_ab = coeff(k, xa, usize::from(missing[b]));
                        let inv_bc = combined[b * total + c];
                        acc ^ gf_mul_const(m_ab, inv_bc)
                    });
                    assert_eq!(prod, u8::from(a == c), "k={k}, m={m}, a={a}, c={c}");
                }
                for (l, &zl) in present.iter().enumerate() {
                    let prod = (0..m).fold(0u8, |acc, b| {
                        let m_ab = coeff(k, xa, usize::from(missing[b]));
                        let comb_bl = combined[b * total + m + l];
                        acc ^ gf_mul_const(m_ab, comb_bl)
                    });
                    assert_eq!(
                        prod,
                        coeff(k, xa, usize::from(zl)),
                        "k={k}, m={m}, a={a}, l={l}"
                    );
                }
            }
        }

        // Duplicate or out-of-range repair rows must be rejected cleanly with `None`.
        let partial = vec![None, None, Some(Bytes::from_static(b"ok"))];
        let rep = Bytes::from_static(b"ab");
        let dup = [(4u8, rep.clone()), (4u8, rep.clone())];
        assert!(recover(4, &partial, dup.iter().map(|(r, b)| (r, b)), 2).is_none());
        let bad_row = [(3u8, rep.clone()), (4u8, rep)];
        assert!(recover(4, &partial, bad_row.iter().map(|(r, b)| (r, b)), 2).is_none());
    }

    #[test]
    fn recovers_47_losses_from_exact_width_repairs() {
        let k = 50u8;
        let width = 1400;
        let sources: Vec<Bytes> = (0..k as usize)
            .map(|i| {
                let len = if i % 11 == 0 { width - 17 } else { width };
                (0..len)
                    .map(|j| (j * (i + 17) + i * 73 + 1) as u8)
                    .collect::<Vec<_>>()
                    .into()
            })
            .collect();
        let partial: Vec<_> = sources
            .iter()
            .enumerate()
            .map(|(i, data)| [0, 19, 49].contains(&i).then(|| data.clone()))
            .collect();
        let repairs: Vec<_> = (k..k + 2 * 47)
            .step_by(2)
            .rev()
            .map(|r| (r, ref_encode(k, r, &sources, width)))
            .collect();
        let expected: Vec<_> = sources
            .iter()
            .enumerate()
            .filter(|(i, _)| partial[*i].is_none())
            .map(|(i, source)| {
                let mut payload = source.to_vec();
                payload.resize(width, 0);
                (i, Bytes::from(payload))
            })
            .collect();
        for backend in available_backends() {
            let result = recover_with_backend(
                backend,
                k,
                &partial,
                repairs.iter().map(|(r, b)| (r, b)),
                width,
            );
            assert_eq!(result.as_ref(), Some(&expected), "backend={backend:?}");
        }
    }

    #[test]
    fn edge_cases_and_padded_repair_paths() {
        let backends = available_backends();
        let sources = vec![
            Bytes::from_static(b"hello world"),
            Bytes::from_static(b"short"),
            Bytes::from_static(b"third packet payload"),
            Bytes::from_static(b"x"),
        ];
        let width = 20;

        for &backend in &backends {
            for count in [0, 1, 2, 5, 13] {
                let rows: Vec<u8> = (4..4 + count as u8).collect();
                let got = encode_rows_with_backend(backend, 4, &rows, &sources, width);
                let expected: Vec<Bytes> = rows
                    .iter()
                    .map(|&r| ref_encode(4, r, &sources, width))
                    .collect();
                assert_eq!(got, expected, "backend={backend:?}, count={count}");
            }

            // m == 0 returns empty recovery
            let all_present: Vec<Option<Bytes>> = sources.iter().cloned().map(Some).collect();
            let empty_repairs: BTreeMap<u8, Bytes> = BTreeMap::new();
            assert_eq!(
                recover_with_backend(backend, 4, &all_present, empty_repairs.iter(), width),
                Some(Vec::new())
            );

            // Insufficient repairs returns None
            let mut one_missing = all_present.clone();
            one_missing[1] = None;
            assert!(
                recover_with_backend(backend, 4, &one_missing, empty_repairs.iter(), width)
                    .is_none()
            );

            // Single-loss m == 1 from row == k (pure XOR parity fast path) and row > k
            for repair_row in [4u8, 5u8] {
                let mut map = BTreeMap::new();
                map.insert(repair_row, ref_encode(4, repair_row, &sources, width));
                let rec =
                    recover_with_backend(backend, 4, &one_missing, map.iter(), width).unwrap();
                let mut expected_one = sources[1].to_vec();
                expected_one.resize(width, 0);
                assert_eq!(rec, vec![(1, Bytes::from(expected_one))]);
            }

            // Unequal (wire-padded) repair widths use the unified Cauchy-Lagrange fast path
            let r4 = ref_encode(4, 4, &sources, width);
            let mut r5_padded = ref_encode(4, 5, &sources, width).to_vec();
            r5_padded.extend_from_slice(&[0, 0, 0]);
            let mut jagged_repairs = BTreeMap::new();
            jagged_repairs.insert(4u8, r4);
            jagged_repairs.insert(5u8, Bytes::from(r5_padded));
            let mut two_missing = all_present;
            two_missing[0] = None;
            two_missing[2] = None;
            let rec = recover_with_backend(backend, 4, &two_missing, jagged_repairs.iter(), width)
                .unwrap();
            let expected: Vec<_> = [0, 2]
                .into_iter()
                .map(|i| {
                    let mut payload = sources[i].to_vec();
                    payload.resize(width, 0);
                    (i, Bytes::from(payload))
                })
                .collect();
            assert_eq!(rec, expected);
            assert!(
                recover_with_backend(backend, 4, &two_missing, jagged_repairs.iter(), width + 1)
                    .is_none()
            );
        }
    }
}

//! ShadowQUIC's systematic, normalized Cauchy code over GF(256), accelerated with
//! split-nibble SIMD (`vpshufb` on AVX2/SSSE3, `vqtbl1q_u8` on AArch64 NEON) and
//! multi-row register tiling.

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod aarch64;
mod scalar;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod x86;

use bytes::Bytes;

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

static NIBBLE_TABLES: [NibbleTable; 256] = build_nibble_tables();
static INVERSES: [u8; 256] = build_inverses();

#[inline(always)]
fn mul(a: u8, b: u8) -> u8 {
    let t = &NIBBLE_TABLES[a as usize];
    t.lo[(b & 0x0f) as usize] ^ t.hi[(b >> 4) as usize]
}

#[inline(always)]
fn inverse(x: u8) -> u8 {
    debug_assert_ne!(x, 0);
    INVERSES[x as usize]
}

#[inline(always)]
fn coeff(k: u8, row: u8, col: usize) -> u8 {
    mul(k ^ col as u8, inverse(row ^ col as u8))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Backend {
    Scalar,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Ssse3,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx2,
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    Neon,
}

#[inline(always)]
fn detect_backend() -> Backend {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            return Backend::Avx2;
        }
        if std::arch::is_x86_feature_detected!("ssse3") {
            return Backend::Ssse3;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        return Backend::Neon;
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
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        Backend::Neon => unsafe { aarch64::add_slice_neon(dst, src, c) },
    }
}

#[inline]
fn scale_with_backend(backend: Backend, data: &mut [u8], c: u8) {
    match backend {
        Backend::Scalar => scalar::scale_slice(data, c),
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        Backend::Ssse3 => unsafe { x86::scale_slice_ssse3(data, c) },
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        Backend::Avx2 => unsafe { x86::scale_slice_avx2(data, c) },
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        Backend::Neon => unsafe { aarch64::scale_slice_neon(data, c) },
    }
}

fn dispatch_tile<const ROWS: usize>(
    backend: Backend,
    mut dsts: [&mut [u8]; ROWS],
    inputs: &[&[u8]],
    coeffs: &[[u8; ROWS]],
    common_len: usize,
    width: usize,
) {
    if common_len > 0 {
        match backend {
            Backend::Scalar => scalar::linear_comb_prefix(&mut dsts, inputs, coeffs, common_len),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Backend::Ssse3 => unsafe {
                x86::linear_comb_prefix_ssse3(&mut dsts, inputs, coeffs, common_len);
            },
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Backend::Avx2 => unsafe {
                x86::linear_comb_prefix_avx2(&mut dsts, inputs, coeffs, common_len);
            },
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            Backend::Neon => unsafe {
                aarch64::linear_comb_prefix_neon(&mut dsts, inputs, coeffs, common_len);
            },
        }
    }

    if common_len < width {
        for (inp, c) in inputs.iter().zip(coeffs) {
            if inp.len() > common_len {
                let end = inp.len().min(width);
                let tail = &inp[common_len..end];
                for r in 0..ROWS {
                    if c[r] != 0 {
                        add_with_backend(backend, &mut dsts[r][common_len..end], tail, c[r]);
                    }
                }
            }
        }
    }
}

/// Compute `out_rows` output symbols of length `width` as linear combinations of `inputs`.
/// `row_major_coeffs` has shape `out_rows * inputs.len()`.
fn linear_combination_with_backend(
    backend: Backend,
    out_rows: usize,
    width: usize,
    inputs: &[&[u8]],
    row_major_coeffs: &[u8],
) -> Vec<Bytes> {
    if out_rows == 0 {
        return Vec::new();
    }
    if width == 0 || inputs.is_empty() {
        return (0..out_rows)
            .map(|_| Bytes::from(vec![0u8; width]))
            .collect();
    }

    let s_count = inputs.len();
    debug_assert_eq!(row_major_coeffs.len(), out_rows * s_count);
    let common_len = inputs.iter().map(|s| s.len().min(width)).min().unwrap_or(0);

    let mut outputs: Vec<Vec<u8>> = (0..out_rows).map(|_| vec![0u8; width]).collect();
    let mut row_base = 0usize;
    let mut rem_slices = outputs.as_mut_slice();

    while row_base < out_rows {
        let rem = out_rows - row_base;
        if rem >= 4 {
            let (head, rest) = rem_slices.split_at_mut(4);
            rem_slices = rest;
            let coeffs: Vec<[u8; 4]> = (0..s_count)
                .map(|j| {
                    [
                        row_major_coeffs[row_base * s_count + j],
                        row_major_coeffs[(row_base + 1) * s_count + j],
                        row_major_coeffs[(row_base + 2) * s_count + j],
                        row_major_coeffs[(row_base + 3) * s_count + j],
                    ]
                })
                .collect();
            let [d0, d1, d2, d3] = head else {
                unreachable!()
            };
            dispatch_tile(
                backend,
                [
                    d0.as_mut_slice(),
                    d1.as_mut_slice(),
                    d2.as_mut_slice(),
                    d3.as_mut_slice(),
                ],
                inputs,
                &coeffs,
                common_len,
                width,
            );
            row_base += 4;
        } else if rem == 3 {
            let coeffs: Vec<[u8; 3]> = (0..s_count)
                .map(|j| {
                    [
                        row_major_coeffs[row_base * s_count + j],
                        row_major_coeffs[(row_base + 1) * s_count + j],
                        row_major_coeffs[(row_base + 2) * s_count + j],
                    ]
                })
                .collect();
            let [d0, d1, d2] = rem_slices else {
                unreachable!()
            };
            dispatch_tile(
                backend,
                [d0.as_mut_slice(), d1.as_mut_slice(), d2.as_mut_slice()],
                inputs,
                &coeffs,
                common_len,
                width,
            );
            break;
        } else if rem == 2 {
            let coeffs: Vec<[u8; 2]> = (0..s_count)
                .map(|j| {
                    [
                        row_major_coeffs[row_base * s_count + j],
                        row_major_coeffs[(row_base + 1) * s_count + j],
                    ]
                })
                .collect();
            let [d0, d1] = rem_slices else { unreachable!() };
            dispatch_tile(
                backend,
                [d0.as_mut_slice(), d1.as_mut_slice()],
                inputs,
                &coeffs,
                common_len,
                width,
            );
            break;
        } else {
            let coeffs: Vec<[u8; 1]> = (0..s_count)
                .map(|j| [row_major_coeffs[row_base * s_count + j]])
                .collect();
            let [d0] = rem_slices else { unreachable!() };
            dispatch_tile(
                backend,
                [d0.as_mut_slice()],
                inputs,
                &coeffs,
                common_len,
                width,
            );
            break;
        }
    }

    outputs.into_iter().map(Bytes::from).collect()
}

#[cfg(test)]
pub(super) fn encode(k: u8, row: u8, sources: &[Bytes], width: usize) -> Bytes {
    encode_rows_with_backend(detect_backend(), k, &[row], sources, width)
        .pop()
        .unwrap_or_default()
}

/// Encode `count` consecutive repair symbols (`index = k .. k + count`) in tiled passes.
pub(super) fn encode_block(k: u8, count: usize, sources: &[Bytes], width: usize) -> Vec<Bytes> {
    let rows: Vec<u8> = (0..count).map(|i| k + i as u8).collect();
    encode_rows_with_backend(detect_backend(), k, &rows, sources, width)
}

fn encode_rows_with_backend(
    backend: Backend,
    k: u8,
    rows: &[u8],
    sources: &[Bytes],
    width: usize,
) -> Vec<Bytes> {
    let inputs: Vec<&[u8]> = sources
        .iter()
        .map(|b| &b.as_ref()[..b.len().min(width)])
        .collect();
    let mut coeffs = Vec::with_capacity(rows.len() * inputs.len());
    for &row in rows {
        for i in 0..inputs.len() {
            coeffs.push(coeff(k, row, i));
        }
    }
    linear_combination_with_backend(backend, rows.len(), width, &inputs, &coeffs)
}

/// Invert an `m x m` matrix over `GF(256)` in row-major order.
fn invert_matrix(backend: Backend, m: usize, mat: &mut [u8]) -> Option<Vec<u8>> {
    let mut inv = vec![0u8; m * m];
    let mat = &mut mat[..inv.len()];
    for i in 0..m {
        inv[i * m + i] = 1;
    }
    let inv_backend = match backend {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        Backend::Avx2 if m >= 32 => Backend::Avx2,
        _ => Backend::Scalar,
    };

    for col in 0..m {
        let pivot = (col..m).find(|&r| mat[r * m + col] != 0)?;
        if pivot != col {
            for c in 0..m {
                mat.swap(col * m + c, pivot * m + c);
                inv.swap(col * m + c, pivot * m + c);
            }
        }
        let (mat_before, mat_from) = mat.split_at_mut(col * m);
        let (pivot_row, mat_after) = mat_from.split_at_mut(m);
        let (inv_before, inv_from) = inv.split_at_mut(col * m);
        let (pivot_inv, inv_after) = inv_from.split_at_mut(m);

        let pivot_row = &mut pivot_row[col..];
        let mat_backend = if pivot_row.len() >= 32 {
            inv_backend
        } else {
            Backend::Scalar
        };
        let scale = inverse(pivot_row[0]);
        if scale != 1 {
            scale_with_backend(mat_backend, pivot_row, scale);
            scale_with_backend(inv_backend, pivot_inv, scale);
        }
        let mat_rows = mat_before
            .chunks_exact_mut(m)
            .chain(mat_after.chunks_exact_mut(m));
        let inv_rows = inv_before
            .chunks_exact_mut(m)
            .chain(inv_after.chunks_exact_mut(m));
        for (row, inv_row) in mat_rows.zip(inv_rows) {
            let factor = row[col];
            if factor != 0 {
                add_with_backend(mat_backend, &mut row[col..], pivot_row, factor);
                add_with_backend(inv_backend, inv_row, pivot_inv, factor);
            }
        }
    }
    Some(inv)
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
    let mut missing = Vec::new();
    let mut present: Vec<(usize, &[u8])> = Vec::new();
    for (i, slot) in sources.iter().enumerate() {
        match slot {
            Some(bytes) => present.push((i, bytes.as_ref())),
            None => missing.push(i),
        }
    }
    let m = missing.len();
    if m == 0 {
        return Some(Vec::new());
    }

    let used_repairs: Vec<(u8, &Bytes)> = repairs.take(m).map(|(&r, b)| (r, b)).collect();
    if used_repairs.len() != m {
        return None;
    }

    let unpadded_repairs = used_repairs.iter().all(|(_, b)| b.len() == width);

    if unpadded_repairs {
        // Fast path: invert the small m x m Cauchy submatrix
        // first, fold the (k - m) present-source projections into the m x (m + present) matrix,
        // and reconstruct all missing symbols in one tiled SIMD pass without intermediate buffers.
        let mut mat = Vec::with_capacity(m * m);
        for &(row, _) in &used_repairs {
            for &col_idx in &missing {
                mat.push(coeff(k, row, col_idx));
            }
        }
        let inv = invert_matrix(backend, m, &mut mat)?;

        let p = present.len();
        let total_inputs = m + p;
        let mut inputs: Vec<&[u8]> = Vec::with_capacity(total_inputs);
        for &(_, rep_bytes) in &used_repairs {
            inputs.push(rep_bytes.as_ref());
        }
        for &(_, src_slice) in &present {
            inputs.push(&src_slice[..src_slice.len().min(width)]);
        }

        // Precompute A[c, idx] = coeff(k, row_c, present_col[idx])
        let mut present_a = Vec::with_capacity(m * p);
        for &(row, _) in &used_repairs {
            for &(col_idx, _) in &present {
                present_a.push(coeff(k, row, col_idx));
            }
        }

        let mut combined_coeffs = vec![0u8; m * total_inputs];
        for r in 0..m {
            let out_row = &mut combined_coeffs[r * total_inputs..(r + 1) * total_inputs];
            out_row[..m].copy_from_slice(&inv[r * m..(r + 1) * m]);
            for idx in 0..p {
                let mut acc = 0u8;
                for c in 0..m {
                    let g = inv[r * m + c];
                    if g != 0 {
                        acc ^= mul(g, present_a[c * p + idx]);
                    }
                }
                out_row[m + idx] = acc;
            }
        }

        let payloads =
            linear_combination_with_backend(backend, m, width, &inputs, &combined_coeffs);
        return Some(missing.into_iter().zip(payloads).collect());
    }

    // Ignore any validated wire padding beyond the block's repair width.
    let mut matrix = Vec::with_capacity(m);
    let mut data = Vec::with_capacity(m);
    for (row, symbol) in used_repairs {
        let mut rhs = symbol.get(..width)?.to_vec();
        for &(i, src) in &present {
            add_with_backend(backend, &mut rhs, src, coeff(k, row, i));
        }
        matrix.push(
            missing
                .iter()
                .map(|&i| coeff(k, row, i))
                .collect::<Vec<_>>(),
        );
        data.push(rhs);
    }

    for col in 0..m {
        let pivot = (col..m).find(|&i| matrix[i][col] != 0)?;
        matrix.swap(col, pivot);
        data.swap(col, pivot);
        let scale = inverse(matrix[col][col]);
        scale_with_backend(backend, &mut matrix[col][col..], scale);
        scale_with_backend(backend, &mut data[col], scale);

        let (mat_before, mat_from) = matrix.split_at_mut(col);
        let (pivot_row, mat_after) = mat_from.split_first_mut().unwrap();
        let (dat_before, dat_from) = data.split_at_mut(col);
        let (pivot_rhs, dat_after) = dat_from.split_first_mut().unwrap();

        for (m_row, d_row) in mat_before
            .iter_mut()
            .zip(dat_before.iter_mut())
            .chain(mat_after.iter_mut().zip(dat_after.iter_mut()))
        {
            let factor = m_row[col];
            if factor != 0 {
                add_with_backend(backend, &mut m_row[col..], &pivot_row[col..], factor);
                add_with_backend(backend, d_row, pivot_rhs, factor);
            }
        }
    }

    Some(
        missing
            .into_iter()
            .zip(data.into_iter().map(Bytes::from))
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
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            list.push(Backend::Neon);
        }
        list
    }

    #[test]
    fn gf256_tables_match_polynomial_definition() {
        assert_eq!(INVERSES[0], 0);
        for a in 0..=255u8 {
            if a != 0 {
                assert_eq!(mul(a, inverse(a)), 1);
            }
            for b in 0..=255u8 {
                assert_eq!(mul(a, b), gf_mul_const(a, b));
            }
        }
    }

    #[test]
    fn simd_backends_match_reference_across_alignments_and_tiles() {
        let lengths: [usize; 19] = [
            0, 1, 2, 7, 15, 16, 17, 31, 32, 33, 47, 63, 64, 65, 97, 127, 128, 129, 1380,
        ];
        let backends = available_backends();

        for &width in &lengths {
            let k = 8u8;
            let sources: Vec<Bytes> = (0..k as usize)
                .map(|i| {
                    // Mix full-width and shortened packets to test prefix + tail splitting.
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

            let rows: Vec<u8> = (k..k + 7).collect(); // 7 rows exercises 4-tile + 3-tile
            let expected: Vec<Bytes> = rows
                .iter()
                .map(|&r| ref_encode(k, r, &sources, width))
                .collect();

            for &backend in &backends {
                let got = encode_rows_with_backend(backend, k, &rows, &sources, width);
                assert_eq!(got, expected, "encode mismatch for width={width}");

                // Test 1, 2, 4, and 7 missing symbols using arbitrary non-contiguous repair rows.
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
                            "recover mismatch for width={width}, col={idx}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn tiled_prefix_matches_polynomial_at_vector_boundaries() {
        fn check_tile<const ROWS: usize>(backend: Backend, common_len: usize, width: usize) {
            let lengths = if width == common_len {
                [width; 4]
            } else {
                [common_len, width - 3, width, width]
            };
            let backing = lengths.map(|len| {
                let mut data = vec![0xee; width + 2];
                for (i, byte) in data[1..1 + len].iter_mut().enumerate() {
                    *byte = (i * 37 + len * 73 + 0x5a) as u8;
                }
                data
            });
            let inputs = std::array::from_fn::<_, 4, _>(|i| &backing[i][1..1 + lengths[i]]);
            let coeffs = [
                std::array::from_fn(|r| [2, 0, 0x80, 0xff][r]),
                [1; ROWS],
                std::array::from_fn(|r| [0xff, 3, 1, 0][r]),
                [0; ROWS],
            ];
            let mut outputs: [Vec<u8>; ROWS] = std::array::from_fn(|_| {
                let mut data = vec![0xa5; width + 2];
                data[1 + common_len..1 + width].fill(0);
                data
            });
            dispatch_tile(
                backend,
                outputs.each_mut().map(|data| &mut data[1..1 + width]),
                &inputs,
                &coeffs,
                common_len,
                width,
            );

            for (r, output) in outputs.iter().enumerate() {
                let mut expected = vec![0xa5; width + 2];
                expected[1..1 + width].fill(0);
                for (input, c) in inputs.iter().zip(&coeffs) {
                    for (d, &s) in expected[1..1 + width].iter_mut().zip(*input) {
                        *d ^= gf_mul_const(c[r], s);
                    }
                }
                assert_eq!(
                    output, &expected,
                    "tile={ROWS}, prefix={common_len}, width={width}"
                );
            }
        }

        for backend in available_backends() {
            for len in [
                0, 1, 3, 4, 15, 31, 32, 33, 35, 36, 47, 63, 64, 65, 67, 68, 95, 96, 97, 99, 100,
                127, 128, 129, 1400,
            ] {
                for width in [len, len + 23] {
                    check_tile::<1>(backend, len, width);
                    check_tile::<2>(backend, len, width);
                    check_tile::<3>(backend, len, width);
                    check_tile::<4>(backend, len, width);
                }
            }
        }
    }

    #[test]
    fn matrix_inversion_with_pivot_swap_and_singular_rows() {
        for m in [31usize, 32, 33, 47, 65] {
            let k = m as u8;
            let mut original: Vec<_> = (0..m)
                .flat_map(|r| {
                    let row = k + if r < 2 { 1 - r } else { r } as u8;
                    (0..m).map(move |c| coeff(k, row, c))
                })
                .collect();
            // Row 1 is the all-ones repair row. Eliminate column 0 in row 0 to force a swap.
            let (first, rest) = original.split_at_mut(m);
            let factor = first[0];
            for (d, &s) in first.iter_mut().zip(&rest[..m]) {
                *d ^= gf_mul_const(factor, s);
            }
            assert_eq!(original[0], 0);
            assert_ne!(original[m], 0);

            for backend in available_backends() {
                let mut mat = original.clone();
                mat.push(0xa5);
                let inv = invert_matrix(backend, m, &mut mat).unwrap();
                for r in 0..m {
                    for c in 0..m {
                        let product = (0..m).fold(0, |acc, i| {
                            acc ^ gf_mul_const(original[r * m + i], inv[i * m + c])
                        });
                        assert_eq!(product, u8::from(r == c), "m={m}, row={r}, col={c}");
                        assert_eq!(mat[r * m + c], u8::from(r == c));
                    }
                }
                assert_eq!(mat[m * m], 0xa5);

                mat[..m * m].copy_from_slice(&original);
                mat.copy_within(..m, (m - 1) * m);
                assert!(invert_matrix(backend, m, &mut mat).is_none(), "m={m}");
                assert_eq!(mat[m * m], 0xa5);
            }
        }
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
            assert_eq!(result.as_ref(), Some(&expected));
        }
    }

    #[test]
    fn edge_cases_and_fallback_paths() {
        let backends = available_backends();
        let sources = vec![
            Bytes::from_static(b"hello world"),
            Bytes::from_static(b"short"),
            Bytes::from_static(b"third packet payload"),
            Bytes::from_static(b"x"),
        ];
        let width = 20;

        for &backend in &backends {
            // Test 1-row, 2-row, and 5-row (4 + 1) tile remainders
            for count in [0, 1, 2, 5] {
                let rows: Vec<u8> = (4..4 + count as u8).collect();
                let got = encode_rows_with_backend(backend, 4, &rows, &sources, width);
                let expected: Vec<Bytes> = rows
                    .iter()
                    .map(|&r| ref_encode(4, r, &sources, width))
                    .collect();
                assert_eq!(got, expected);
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

            // Unequal repair widths exercises fallback Gauss-Jordan path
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

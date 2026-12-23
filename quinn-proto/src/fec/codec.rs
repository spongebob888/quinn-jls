//! xquic-compatible systematic block codes. No packet headers are coded.
use super::FecScheme;
use bytes::Bytes;

pub(crate) fn multiply(mut a: u8, mut b: u8) -> u8 {
    let mut result = 0;
    for _ in 0..8 {
        if b & 1 != 0 {
            result ^= a;
        }
        let high = a & 0x80 != 0;
        a <<= 1;
        if high {
            a ^= 0x1d;
        }
        b >>= 1;
    }
    result
}
fn power(mut a: u8, mut n: usize) -> u8 {
    let mut result = 1;
    while n != 0 {
        if n & 1 != 0 {
            result = multiply(result, a);
        }
        a = multiply(a, a);
        n >>= 1;
    }
    result
}

fn invert(mut matrix: Vec<Vec<u8>>) -> Option<Vec<Vec<u8>>> {
    let k = matrix.len();
    let mut inverse = vec![vec![0; k]; k];
    for (i, row) in inverse.iter_mut().enumerate() {
        row[i] = 1;
    }
    for column in 0..k {
        let pivot = (column..k).find(|&row| matrix[row][column] != 0)?;
        matrix.swap(column, pivot);
        inverse.swap(column, pivot);
        let scale = power(matrix[column][column], 254);
        for j in 0..k {
            matrix[column][j] = multiply(matrix[column][j], scale);
            inverse[column][j] = multiply(inverse[column][j], scale);
        }
        for row in 0..k {
            if row == column {
                continue;
            }
            let factor = matrix[row][column];
            if factor == 0 {
                continue;
            }
            for j in 0..k {
                matrix[row][j] ^= multiply(factor, matrix[column][j]);
                inverse[row][j] ^= multiply(factor, inverse[column][j]);
            }
        }
    }
    Some(inverse)
}

pub(crate) fn repair_rows(k: usize, r: usize, scheme: FecScheme) -> Vec<Vec<u8>> {
    if scheme == FecScheme::Xor {
        return vec![vec![1; k]];
    }
    // Lagrange evaluation is exactly V × inverse(V[0..k]), without a cubic
    // handshake-time matrix inversion or its temporary matrices.
    let weights: Vec<_> = (0..k)
        .map(|j| {
            let denominator = (0..k)
                .filter(|&l| l != j)
                .fold(1, |value, l| multiply(value, (j ^ l) as u8));
            power(denominator, 254)
        })
        .collect();
    (k..k + r)
        .map(|i| {
            let product = (0..k).fold(1, |value, j| multiply(value, (i ^ j) as u8));
            (0..k)
                .map(|j| multiply(multiply(product, power((i ^ j) as u8, 254)), weights[j]))
                .collect()
        })
        .collect()
}

pub(crate) fn encode(inputs: &[Bytes], rows: &[Vec<u8>]) -> Vec<Bytes> {
    let len = inputs.iter().map(Bytes::len).max().unwrap_or(0);
    rows.iter()
        .map(|row| {
            let mut output = vec![0; len];
            for (input, &coefficient) in inputs.iter().zip(row) {
                if coefficient == 0 {
                    continue;
                }
                for (out, &byte) in output.iter_mut().zip(input.iter()) {
                    *out ^= multiply(coefficient, byte);
                }
            }
            Bytes::from(output)
        })
        .collect()
}

/// Recover one XOR erasure in linear work, without a decoding matrix.
pub(crate) fn recover_xor(
    sources: &[Option<Bytes>],
    repair: Option<&Bytes>,
) -> Option<Vec<(usize, Bytes)>> {
    let mut missing = sources
        .iter()
        .enumerate()
        .filter(|(_, data)| data.is_none());
    let (index, _) = missing.next()?;
    if missing.next().is_some() {
        return None;
    }
    let mut data = repair?.to_vec();
    for source in sources.iter().flatten() {
        for (out, &byte) in data.iter_mut().zip(source) {
            *out ^= byte;
        }
    }
    Some(vec![(index, Bytes::from(data))])
}

/// Return missing source indices with zero-padded reconstructed payloads.
/// Select only linearly independent rows, including when a peer supplies extra
/// duplicate/dependent repairs. Never assume every set of k received rows has rank k.
pub(crate) fn recover<'a>(
    sources: &[Option<Bytes>],
    repairs: impl IntoIterator<Item = (&'a [u8], &'a Bytes)>,
) -> Option<Vec<(usize, Bytes)>> {
    let k = sources.len();
    let mut basis: Vec<Option<Vec<u8>>> = vec![None; k];
    let mut rows = Vec::new();
    let mut symbols = Vec::new();
    let candidates = sources
        .iter()
        .enumerate()
        .filter_map(|(index, data)| {
            let data = data.as_ref()?;
            let mut row = vec![0; k];
            row[index] = 1;
            Some((row, data.clone()))
        })
        .chain(
            repairs
                .into_iter()
                .map(|(row, data)| (row.to_vec(), data.clone())),
        );
    for (row, data) in candidates {
        let mut reduced = row.clone();
        let mut independent = false;
        for pivot in 0..k {
            if reduced[pivot] == 0 {
                continue;
            }
            if let Some(existing) = &basis[pivot] {
                let factor = reduced[pivot];
                for j in pivot..k {
                    reduced[j] ^= multiply(factor, existing[j]);
                }
            } else {
                let factor = power(reduced[pivot], 254);
                for value in &mut reduced[pivot..] {
                    *value = multiply(*value, factor);
                }
                basis[pivot] = Some(reduced);
                independent = true;
                break;
            }
        }
        if independent {
            rows.push(row);
            symbols.push(data);
        }
        if rows.len() == k {
            break;
        }
    }
    if rows.len() != k {
        return None;
    }
    let inverse = invert(rows)?;
    let outputs = encode(&symbols, &inverse);
    Some(
        outputs
            .into_iter()
            .enumerate()
            .filter(|(i, _)| sources[*i].is_none())
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn field_and_xquic_generator_vectors() {
        assert_eq!(multiply(128, 2), 29);
        assert_eq!(
            repair_rows(4, 2, FecScheme::ReedSolomon),
            vec![vec![27, 28, 18, 20], vec![28, 27, 20, 18]]
        );
        // Generated independently by pinned xquic's C generator/code_symbols.
        let input = vec![
            Bytes::from_static(b"hello"),
            Bytes::from_static(b"bye"),
            Bytes::from_static(b"world"),
            Bytes::from_static(b"\0"),
        ];
        assert_eq!(
            encode(&input, &repair_rows(4, 2, FecScheme::ReedSolomon)),
            vec![
                Bytes::from_static(&[0x10, 0x0b, 0x72, 0x2b, 0x96]),
                Bytes::from_static(&[0x09, 0x20, 0x7c, 0x47, 0xc3])
            ]
        );
        assert_eq!(
            encode(&input, &repair_rows(4, 1, FecScheme::Xor)),
            vec![Bytes::from_static(&[0x7d, 0x73, 0x7b, 0x00, 0x0b])]
        );
        for a in 1..=255 {
            assert_eq!(multiply(a, power(a, 254)), 1);
        }
    }
    #[test]
    fn lagrange_matches_systematic_vandermonde() {
        for (k, r) in [(1, 4), (2, 3), (4, 2), (8, 4), (32, 2)] {
            let vandermonde: Vec<Vec<_>> = (0..k + r)
                .map(|i| (0..k).map(|j| power(i as u8, j)).collect())
                .collect();
            let inverse = invert(vandermonde[..k].to_vec()).unwrap();
            let reference: Vec<Vec<_>> = vandermonde[k..]
                .iter()
                .map(|row| {
                    (0..k)
                        .map(|column| {
                            (0..k).fold(0, |sum, j| sum ^ multiply(row[j], inverse[j][column]))
                        })
                        .collect()
                })
                .collect();
            assert_eq!(repair_rows(k, r, FecScheme::ReedSolomon), reference);
        }
        let rows = repair_rows(254, 1, FecScheme::ReedSolomon);
        assert_eq!(rows[0].len(), 254);
        assert!(rows[0].iter().all(|&x| x != 0));
    }

    #[test]
    fn recover_unequal_lengths_and_two_erasures() {
        let input = vec![
            Bytes::from_static(b"hello"),
            Bytes::from_static(b"bye"),
            Bytes::from_static(b"world"),
            Bytes::from_static(b"\0"),
        ];
        for scheme in [FecScheme::Xor, FecScheme::ReedSolomon] {
            let rows = repair_rows(4, 2, scheme);
            let repairs: Vec<_> = rows.iter().cloned().zip(encode(&input, &rows)).collect();
            let mut sources: Vec<_> = input.iter().cloned().map(Some).collect();
            sources[1] = None;
            if scheme == FecScheme::ReedSolomon {
                sources[3] = None;
            }
            let recovered = if scheme == FecScheme::Xor {
                recover_xor(&sources, repairs.first().map(|(_, data)| data))
            } else {
                recover(
                    &sources,
                    repairs.iter().map(|(row, data)| (row.as_slice(), data)),
                )
            }
            .unwrap();
            for (i, data) in recovered {
                assert_eq!(&data[..input[i].len()], &input[i]);
                assert!(data[input[i].len()..].iter().all(|&b| b == 0));
            }
            assert!(recover(&sources, std::iter::empty()).is_none());
            assert!(recover_xor(&sources, None).is_none());
            sources[0] = None;
            assert!(recover_xor(&sources, repairs.first().map(|(_, data)| data)).is_none());
        }
    }
}

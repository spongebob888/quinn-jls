//! ShadowQUIC's systematic, normalized Cauchy code over GF(256).
use bytes::Bytes;

const fn products() -> [[u8; 256]; 256] {
    let mut table = [[0; 256]; 256];
    let mut a = 1;
    while a < 256 {
        let mut b = 1;
        while b < 256 {
            let x = table[a][b >> 1];
            let doubled = (x << 1) ^ if x & 0x80 != 0 { 0x1d } else { 0 };
            table[a][b] = doubled ^ if b & 1 != 0 { a as u8 } else { 0 };
            b += 1;
        }
        a += 1;
    }
    table
}
static PRODUCTS: [[u8; 256]; 256] = products();

fn mul(a: u8, b: u8) -> u8 {
    PRODUCTS[a as usize][b as usize]
}

fn inverse(mut x: u8) -> u8 {
    debug_assert_ne!(x, 0);
    let mut result = 1;
    for _ in 0..7 {
        x = mul(x, x);
        result = mul(result, x);
    }
    result
}

fn coeff(k: u8, row: u8, col: usize) -> u8 {
    mul(k ^ col as u8, inverse(row ^ col as u8))
}

fn add(dst: &mut [u8], src: &[u8], coeff: u8) {
    let products = &PRODUCTS[coeff as usize];
    for (d, &s) in dst.iter_mut().zip(src) {
        *d ^= products[s as usize];
    }
}

pub(super) fn encode(k: u8, row: u8, sources: &[Bytes], width: usize) -> Bytes {
    let mut dst = vec![0; width];
    for (i, src) in sources.iter().enumerate() {
        add(&mut dst, src, coeff(k, row, i));
    }
    dst.into()
}

/// Solve only for the missing columns. Source slots beyond this slice are virtual zeros.
pub(super) fn recover<'a>(
    k: u8,
    sources: &[Option<Bytes>],
    repairs: impl Iterator<Item = (&'a u8, &'a Bytes)>,
    width: usize,
) -> Option<Vec<(usize, Bytes)>> {
    let missing: Vec<_> = sources
        .iter()
        .enumerate()
        .filter_map(|(i, s)| s.is_none().then_some(i))
        .collect();
    let m = missing.len();
    let mut matrix = Vec::with_capacity(m);
    let mut data = Vec::with_capacity(m);
    for (&row, symbol) in repairs.take(m) {
        let mut rhs = symbol[..width].to_vec();
        for (i, src) in sources.iter().enumerate() {
            if let Some(src) = src {
                add(&mut rhs, src, coeff(k, row, i));
            }
        }
        matrix.push(
            missing
                .iter()
                .map(|&i| coeff(k, row, i))
                .collect::<Vec<_>>(),
        );
        data.push(rhs);
    }
    if matrix.len() != m {
        return None;
    }
    for col in 0..m {
        let pivot = (col..m).find(|&i| matrix[i][col] != 0)?;
        matrix.swap(col, pivot);
        data.swap(col, pivot);
        let scale = inverse(matrix[col][col]);
        for x in &mut matrix[col][col..] {
            *x = mul(scale, *x);
        }
        for x in &mut data[col] {
            *x = mul(scale, *x);
        }
        let row = matrix[col].clone();
        let rhs = data[col].clone();
        for i in 0..m {
            let factor = matrix[i][col];
            if i != col && factor != 0 {
                add(&mut matrix[i][col..], &row[col..], factor);
                add(&mut data[i], &rhs, factor);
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

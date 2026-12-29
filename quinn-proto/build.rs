use std::{env, process::Command};

fn main() {
    println!("cargo::rustc-check-cfg=cfg(fec_x86_avx512)");
    println!("cargo::rerun-if-changed=build.rs");

    // AVX-512 and GFNI intrinsics (`_mm512_gf2p8affine_epi64_epi8`, `_mm256_gf2p8affine_epi64_epi8`,
    // `_mm512_shuffle_epi8`, `_mm512_ternarylogic_epi64`) were stabilized in Rust 1.89.0, while the
    // workspace MSRV is 1.88.0. Enable them automatically on Rust >= 1.89.
    if rustc_minor_at_least(89) {
        println!("cargo::rustc-cfg=fec_x86_avx512");
    }
}

fn rustc_minor_at_least(min_minor: u32) -> bool {
    let Some(rustc) = env::var_os("RUSTC") else {
        return false;
    };
    let Ok(output) = Command::new(rustc).arg("--version").output() else {
        return false;
    };
    let Ok(text) = std::str::from_utf8(&output.stdout) else {
        return false;
    };
    let Some(version) = text.split_whitespace().nth(1) else {
        return false;
    };
    let mut parts = version.split(['.', '-']);
    let (Some(Ok(major)), Some(Ok(minor))) = (
        parts.next().map(str::parse::<u32>),
        parts.next().map(str::parse::<u32>),
    ) else {
        return false;
    };
    major > 1 || (major == 1 && minor >= min_minor)
}

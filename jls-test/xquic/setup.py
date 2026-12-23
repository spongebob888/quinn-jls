#!/usr/bin/env python3
"""Opt-in pinned native build. Fail explicitly on unavailable tools or dependencies."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PINS = json.loads((HERE / "pins.json").read_text())
CACHE = ROOT / "target" / "fec-native"


def run(*args, cwd=None):
    print("+", " ".join(map(str, args)), flush=True)
    subprocess.run(list(map(str, args)), cwd=cwd, check=True, timeout=1200)


def source(name, repository):
    revision = PINS[name]
    destination = CACHE / f"{name}-{revision}"
    archive = CACHE / f"{name}-{revision}.tar.gz"
    url = f"https://codeload.github.com/{repository}/tar.gz/{revision}"
    if not archive.exists():
        print(f"Downloading {url}", flush=True)
        # Use a temporary file; interrupted fetches never masquerade as a valid cache.
        with urllib.request.urlopen(url, timeout=90) as response, tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as output:
            shutil.copyfileobj(response, output)
            temporary = Path(output.name)
        temporary.replace(archive)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != PINS["sha256"][name]:
        raise RuntimeError(f"{name} archive checksum mismatch: {digest}")
    print(f"{name} archive sha256: {digest}", flush=True)
    if destination.exists():
        if not (destination / "CMakeLists.txt").is_file():
            raise RuntimeError(f"incomplete source cache: {destination}")
        return destination
    with tempfile.TemporaryDirectory(dir=CACHE) as directory:
        with tarfile.open(archive) as bundle:
            members = bundle.getmembers()
            for member in members:
                path = Path(member.name)
                if path.is_absolute() or ".." in path.parts or not (member.isdir() or member.isfile()):
                    raise RuntimeError(f"unsafe archive member: {member.name}")
            bundle.extractall(directory, members=members)
        entries = list(Path(directory).iterdir())
        if len(entries) != 1 or not entries[0].is_dir():
            raise RuntimeError("unexpected source archive structure")
        entries[0].rename(destination)
    return destination


def configure(source, build, *options):
    run("cmake", "-S", source, "-B", build, "-DCMAKE_POLICY_VERSION_MINIMUM=3.5", "-DCMAKE_BUILD_TYPE=Release", *options)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources-only", action="store_true")
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    for program in ["cmake", os.environ.get("CC", "cc")]:
        if shutil.which(program) is None:
            raise RuntimeError(f"native setup requires {program}")
    xquic = source("xquic", "alibaba/xquic")
    if args.sources_only:
        print(xquic)
        return
    boring = source("boringssl", "google/boringssl")
    event = source("libevent", "libevent/libevent")
    configure(boring, boring / "build", "-DBUILD_SHARED_LIBS=OFF", "-DCMAKE_POSITION_INDEPENDENT_CODE=ON")
    run("cmake", "--build", boring / "build", "--target", "ssl", "crypto", "-j", "4")
    configure(event, event / "build", "-DEVENT__LIBRARY_TYPE=STATIC", "-DEVENT__DISABLE_OPENSSL=ON", "-DEVENT__DISABLE_TESTS=ON", "-DEVENT__DISABLE_SAMPLES=ON", "-DEVENT__DISABLE_BENCHMARK=ON")
    run("cmake", "--build", event / "build", "-j", "4")
    ssl = next((boring / "build").rglob("libssl.a"))
    crypto = next((boring / "build").rglob("libcrypto.a"))
    for profile in ["stock", "patched"]:
        peer_source = CACHE / f"xquic-{profile}"
        # Refresh pinned sources before applying this version of the patch;
        # retain incremental native build artifacts, never accumulate old patches.
        shutil.copytree(xquic, peer_source, dirs_exist_ok=True)
        run("python3", HERE / "compat.py", peer_source, *(["--instrument-only"] if profile == "stock" else []))
        build = peer_source / "build"
        configure(peer_source, build, "-DSSL_TYPE=boringssl", f"-DSSL_PATH={boring}", f"-DSSL_INC_PATH={boring / 'include'}", f"-DSSL_LIB_PATH={ssl};{crypto}", "-DXQC_ENABLE_FEC=ON", "-DXQC_ENABLE_XOR=ON", "-DXQC_ENABLE_RSC=ON", "-DXQC_ENABLE_PKM=OFF", "-DXQC_ENABLE_TESTING=OFF", "-DCMAKE_C_FLAGS=-Wno-error")
        run("cmake", "--build", build, "--target", "xquic-static", "-j", "4")
        library = next(build.rglob("libxquic-static.a"))
        event_library = next((event / "build").rglob("libevent_core.a"))
        run(os.environ.get("CC", "cc"), "-O2", "-DXQC_ENABLE_FEC", "-DXQC_ENABLE_XOR", "-DXQC_ENABLE_RSC", "-I", peer_source / "include", "-I", peer_source, "-I", event / "include", "-I", event / "build/include", "-I", boring / "include", HERE / "peer.c", library, ssl, crypto, event_library, "-lstdc++", "-lpthread", "-lm", "-o", CACHE / f"peer-{profile}")
    print(f"Native peers ready in {CACHE}")


if __name__ == "__main__":
    main()

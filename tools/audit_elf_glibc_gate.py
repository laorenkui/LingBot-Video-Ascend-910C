#!/usr/bin/env python3
"""P0 Hard Release Gate (`audit_elf_glibc_gate.py`): Strict ELF64 ABI/GLIBC/GLIBCXX/RPATH Verifier.

Prevents the `v25_champ_r2` catastrophe where Ubuntu 24.04 (`GLIBC 2.39`, GCC 13) silently emitted
`__isoc23_strtol@GLIBC_2.38` into 25/39 (26/37 in v27) native `.so` files, causing silent `dlopen`
fallback on official `quay.io/ascend/vllm-omni:v0.34.0-a3` (`Ubuntu 22.04` GLIBC 2.35 / `openEuler` 2.34)!

Pure Python (zero `readelf` dependency; works identically on Linux aarch64 and Windows).
Usage:
    python3 audit_elf_glibc_gate.py /path/to/src/native [--max-glibc 2.34] [--max-glibcxx 3.4.29]
"""
from __future__ import annotations

import argparse
import pathlib
import struct
import sys
from typing import Any

PROVEN_DT_NEEDED_PREFIXES = (
    "ld-linux",
    "libc.so",
    "libm.so",
    "libdl.so",
    "librt.so",
    "libpthread.so",
    "libstdc++.so",
    "libgcc_s.so",
    "libtorch.so",
    "libtorch_cpu.so",
    "libtorch_npu.so",
    "libc10.so",
    "libascendcl.so",
    "libascend_dump.so",
    "libruntime.so",
    "libprofapi.so",
    "liberror_manager.so",
    "libmmpa.so",
    "libc_sec.so",
    "libunified_dlog.so",
)


def _ver_tuple(ver_str: str, prefix: str) -> tuple[int, ...] | None:
    if not ver_str.startswith(prefix):
        return None
    tail = ver_str[len(prefix) :]
    parts = tail.split(".")
    if not parts or not all(p.isdigit() for p in parts):
        return None
    return tuple(int(p) for p in parts)


def inspect_elf64_so(path: pathlib.Path) -> dict[str, Any]:
    b = path.read_bytes()
    if len(b) < 64 or b[:4] != b"\x7fELF" or b[4] != 2 or b[5] != 1:
        raise ValueError(f"{path}: not a 64-bit little-endian ELF binary")

    e_type, e_machine = struct.unpack_from("<HH", b, 16)
    e_shoff = struct.unpack_from("<Q", b, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", b, 58)
    shdrs = [struct.unpack_from("<IIQQQQIIQQ", b, e_shoff + i * e_shentsize) for i in range(e_shnum)]
    shstr_off = shdrs[e_shstrndx][4]

    def get_str(tab_off: int, idx: int) -> str:
        end = b.find(b"\x00", tab_off + idx)
        if end < 0:
            return ""
        return b[tab_off + idx : end].decode("latin1", "replace")

    sec = {get_str(shstr_off, s[0]): s for s in shdrs}
    needed: list[str] = []
    rpath: list[str] = []
    runpath: list[str] = []
    for s in shdrs:
        if s[1] == 6:  # SHT_DYNAMIC
            str_off = shdrs[s[6]][4]
            entsz = s[9] or 16
            for pos in range(s[4], s[4] + s[5], entsz):
                tag, val = struct.unpack_from("<qQ", b, pos)
                if tag == 0:
                    break
                if tag == 1:
                    needed.append(get_str(str_off, val))
                elif tag == 15:
                    rpath.append(get_str(str_off, val))
                elif tag == 29:
                    runpath.append(get_str(str_off, val))

    ver_map: dict[int, tuple[str, str]] = {}
    if ".gnu.version_r" in sec and ".dynstr" in sec:
        dynstr = sec[".dynstr"][4]
        vr = sec[".gnu.version_r"]
        pos, end = vr[4], vr[4] + vr[5]
        while pos < end:
            _, cnt, fn_off, aux, nxt = struct.unpack_from("<HHIII", b, pos)
            fn = get_str(dynstr, fn_off)
            apos = pos + aux
            for _ in range(cnt):
                _, _, vna_other, vna_name, anxt = struct.unpack_from("<IHHII", b, apos)
                ver_map[vna_other & 0x7FFF] = (fn, get_str(dynstr, vna_name))
                if anxt == 0:
                    break
                apos += anxt
            if nxt == 0:
                break
            pos += nxt

    syms_by_ver: dict[tuple[str, str], list[str]] = {}
    undef_global: set[str] = set()
    defined_exports: set[str] = set()
    dynsym_names: list[str] = []
    reloc_syms: set[str] = set()
    if ".dynsym" in sec and ".dynstr" in sec:
        ds = sec[".dynsym"]
        gv = sec.get(".gnu.version")
        dynstr = sec[".dynstr"][4]
        entsz = ds[9] or 24
        n_syms = ds[5] // entsz
        for i in range(n_syms):
            st_name, st_info, st_other, st_shndx = struct.unpack_from("<IBBH", b, ds[4] + i * entsz)
            sname = get_str(dynstr, st_name) if st_name != 0 else ""
            dynsym_names.append(sname)
            if not sname:
                continue
            bind = st_info >> 4
            vis = st_other & 0x3  # 0=STV_DEFAULT, 3=STV_PROTECTED
            if st_shndx == 0:
                if bind == 1:  # STB_GLOBAL
                    undef_global.add(sname)
            elif bind in (1, 2) and vis in (0, 3):  # exported default/protected symbol
                defined_exports.add(sname)
            if gv is not None:
                vs = struct.unpack_from("<H", b, gv[4] + i * 2)[0] & 0x7FFF
                if vs in ver_map:
                    syms_by_ver.setdefault(ver_map[vs], []).append(sname)

    # Check actual ELF64 RELA relocations (.rela.dyn / .rela.plt) to detect live vs zero-reloc symbols
    for s in shdrs:
        if s[1] == 4:  # SHT_RELA
            rents = s[9] or 24
            for pos in range(s[4], s[4] + s[5], rents):
                _r_off, r_info = struct.unpack_from("<QQ", b, pos)
                sym_idx = r_info >> 32
                if 0 < sym_idx < len(dynsym_names) and dynsym_names[sym_idx]:
                    reloc_syms.add(dynsym_names[sym_idx])

    return {
        "name": path.name,
        "size": len(b),
        "e_type": e_type,
        "e_machine": e_machine,
        "needed": sorted(set(needed)),
        "rpath": rpath,
        "runpath": runpath,
        "ver_reqs": sorted(set(ver_map.values())),
        "syms_by_ver": syms_by_ver,
        "undef_global": undef_global,
        "defined_exports": defined_exports,
        "reloc_syms": reloc_syms,
    }


def collect_exports_from_libs(lib_paths: list[pathlib.Path]) -> set[str]:
    """Collect all defined dynamic symbols from a list of `.so` files or directories."""
    exports: set[str] = set()
    seen: set[pathlib.Path] = set()
    for lp in lib_paths:
        files = [lp] if lp.is_file() else (sorted(lp.glob("*.so*")) if lp.is_dir() else [])
        for f in files:
            try:
                rf = f.resolve()
                if rf in seen or not rf.is_file():
                    continue
                seen.add(rf)
                hdr = rf.read_bytes()[:6]
                if len(hdr) < 6 or hdr[:4] != b"\x7fELF" or hdr[4] != 2 or hdr[5] != 1:
                    continue
                exports.update(inspect_elf64_so(rf)["defined_exports"])
            except Exception:
                continue
    return exports


def audit_directory(
    native_dir: pathlib.Path,
    *,
    max_glibc: tuple[int, ...] = (2, 34),
    max_glibcxx: tuple[int, ...] = (3, 4, 29),
    max_cxxabi: tuple[int, ...] = (1, 3, 13),
    max_gcc: tuple[int, ...] = (12, 0, 0),
    verify_lib_paths: list[pathlib.Path] | None = None,
    expect_count: int | None = None,
) -> tuple[bool, list[str]]:
    sos = sorted(native_dir.glob("*.so"))
    if not sos:
        return False, [f"No .so files found in {native_dir}"]
    if expect_count is not None and len(sos) != int(expect_count):
        return False, [f"Expected exactly {expect_count} .so files in {native_dir}, found {len(sos)}"]

    target_exports: set[str] | None = None
    if verify_lib_paths:
        target_exports = collect_exports_from_libs(verify_lib_paths)
        if not target_exports:
            return False, [f"No exported ELF64 symbols found in --verify-libs: {verify_lib_paths}"]

    failures: list[str] = []
    for so in sos:
        info = inspect_elf64_so(so)
        so_errs: list[str] = []
        if info["e_machine"] != 183 or info["e_type"] != 3:
            so_errs.append(f"ELF header mismatch (e_type={info['e_type']}!=3, e_machine={info['e_machine']}!=183/AARCH64)")
        if info["rpath"] or info["runpath"]:
            so_errs.append(f"RPATH/RUNPATH={info['rpath'] + info['runpath']}")
        bad_need = [n for n in info["needed"] if not any(n.startswith(p) for p in PROVEN_DT_NEEDED_PREFIXES)]
        if bad_need:
            so_errs.append(f"unexpected DT_NEEDED={bad_need}")
        versioned_libc_cxx: set[str] = set()
        for (lib_fn, _vname), syms in info["syms_by_ver"].items():
            if lib_fn.startswith(("libc.so", "libm.so", "libdl.so", "librt.so", "libpthread.so", "libstdc++.so", "libgcc_s.so", "ld-linux")):
                versioned_libc_cxx.update(syms)
        # Guard GCC 13 `_ZSt21ios_base_library_initv` (absent in Ubuntu 22.04 libstdc++.so.6.0.30):
        # safe ONLY when zero actual dynamic relocations (.rela.dyn / .rela.plt) reference it!
        if "_ZSt21ios_base_library_initv" in info["reloc_syms"]:
            so_errs.append("LIVE RELOC to _ZSt21ios_base_library_initv (absent on Ubuntu 22.04 libstdc++.so.6.0.30!)")
        for lib_fn, vname in info["ver_reqs"]:
            g = _ver_tuple(vname, "GLIBC_")
            gx = _ver_tuple(vname, "GLIBCXX_")
            cx = _ver_tuple(vname, "CXXABI_")
            gc = _ver_tuple(vname, "GCC_")
            if g is not None:
                if g > max_glibc:
                    syms = info["syms_by_ver"].get((lib_fn, vname), [])
                    so_errs.append(f"{lib_fn}:{vname} > GLIBC_{'.'.join(map(str, max_glibc))} syms={syms}")
            elif gx is not None:
                if gx > max_glibcxx:
                    syms = info["syms_by_ver"].get((lib_fn, vname), [])
                    so_errs.append(f"{lib_fn}:{vname} > GLIBCXX_{'.'.join(map(str, max_glibcxx))} syms={syms}")
            elif cx is not None:
                if cx > max_cxxabi:
                    syms = info["syms_by_ver"].get((lib_fn, vname), [])
                    so_errs.append(f"{lib_fn}:{vname} > CXXABI_{'.'.join(map(str, max_cxxabi))} syms={syms}")
            elif gc is not None:
                if gc > max_gcc:
                    syms = info["syms_by_ver"].get((lib_fn, vname), [])
                    so_errs.append(f"{lib_fn}:{vname} > GCC_{'.'.join(map(str, max_gcc))} syms={syms}")
            else:
                syms = info["syms_by_ver"].get((lib_fn, vname), [])
                so_errs.append(f"UNKNOWN_VER_REQ {lib_fn}:{vname} syms={syms}")
        if target_exports is not None:
            # Exclude versioned system syms and zero-reloc GCC 13 sentinel `_ZSt21ios_base_library_initv`
            unresolved = sorted(
                s for s in info["undef_global"]
                if s not in versioned_libc_cxx
                and s not in target_exports
                and not (s == "_ZSt21ios_base_library_initv" and s not in info["reloc_syms"])
            )
            if unresolved:
                so_errs.append(f"UNRESOLVED_IN_TARGET_LIBS({len(unresolved)})={unresolved[:6]}")
        if so_errs:
            failures.append(f"FAIL {so.name}: " + " | ".join(so_errs))

    return (len(failures) == 0), failures


def main() -> int:
    ap = argparse.ArgumentParser(description="Hard ELF64 GLIBC<=2.34 / GLIBCXX<=3.4.29 / AARCH64 / RELA / Export-ABI release gate.")
    ap.add_argument("native_dir", type=pathlib.Path)
    ap.add_argument("--max-glibc", default="2.34")
    ap.add_argument("--max-glibcxx", default="3.4.29")
    ap.add_argument("--max-cxxabi", default="1.3.13")
    ap.add_argument("--max-gcc", default="12.0.0")
    ap.add_argument("--expect-count", type=int, default=None, help="Optional exact expected number of .so files.")
    ap.add_argument(
        "--verify-libs",
        nargs="*",
        type=pathlib.Path,
        default=None,
        help="Optional target container lib dirs/files (e.g. torch/lib torch_npu/lib cann/lib64) to verify 100%% symbol resolution.",
    )
    args = ap.parse_args()

    mg = tuple(int(x) for x in args.max_glibc.split("."))
    mgx = tuple(int(x) for x in args.max_glibcxx.split("."))
    mcx = tuple(int(x) for x in args.max_cxxabi.split("."))
    mgc = tuple(int(x) for x in args.max_gcc.split("."))
    ok, failures = audit_directory(
        args.native_dir,
        max_glibc=mg,
        max_glibcxx=mgx,
        max_cxxabi=mcx,
        max_gcc=mgc,
        verify_lib_paths=args.verify_libs,
        expect_count=args.expect_count,
    )
    n_so = len(list(args.native_dir.glob("*.so")))
    if ok:
        extra = f", EXPORTS_VERIFIED({len(args.verify_libs)} paths)" if args.verify_libs else ""
        print(
            f"ELF_GLIBC_GATE_PASS: {n_so}/{n_so} .so in {args.native_dir} "
            f"(AARCH64/ET_DYN, MAX_GLIBC<={args.max_glibc}, MAX_GLIBCXX<={args.max_glibcxx}, "
            f"MAX_CXXABI<={args.max_cxxabi}, MAX_GCC<={args.max_gcc}, ZERO_RPATH, ZERO_IOS_BASE_RELOC{extra})"
        )
        return 0
    print(f"ELF_GLIBC_GATE_FAIL: {len(failures)}/{n_so} .so FAILED in {args.native_dir}:")
    for line in failures:
        print(" ", line)
    return 1


if __name__ == "__main__":
    sys.exit(main())

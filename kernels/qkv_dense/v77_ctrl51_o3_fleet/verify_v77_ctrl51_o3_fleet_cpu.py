"""Static & Real-g++ 3-Thread MIX Verifier for Weapon #77 (`v77_ctrl51_o3_fleet`).

Verifies across ALL 5 CATLASS fleet engines (`gmm1`, `gmm2`, `dense45`, `qkv65`, `shgu20`):
  1. `py_compile` clean + `-DCATLASS_ARCH=2201` + RPATH-only `check_elf` in builder.
  2. ZERO C++ lambdas in ALL device `.h`/`.hpp`/`.cpp` files.
  3. ZERO `[=]` `at::Tensor` capture in ALL 5 `host.cpp` files (`P0-03` fleet-wide clean!).
  4. Strict balanced `SetMMLayoutTransform(true)` -> `SetMMLayoutTransform(false)` in all 7 device files
     with ZERO `return` statements between ON and OFF (guaranteed zero CTRL51 state leak on any core!).
  5. Real `g++ -O2 -Wall -Wextra -Werror -pthread` 3-Thread MIX simulation of `gmm1` (`#60` CTRL51)
     proving `0.000000 RAW-INT16 EXACT (A+B)` + strict CTRL51 ON/OFF lifecycle across active & idle cores!
"""
from __future__ import annotations

import importlib.util
import os
import py_compile
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
V49A_VERIFIER = HERE.parent / "v49a_moe_gmm1_palindrome" / "verify_v49a_moe_gmm1_palindrome_cpu.py"

DEV_FILES = (
    "gmm1/v60_catlass_gmm1_dualsrc.cpp",
    "gmm2/v48_catlass_gmm2_fullA_palindrome.cpp",
    "dense45/v45_outproj_local_dev.cpp",
    "dense45/v45_outp_post1_dev.cpp",
    "dense45/v45_shdn_post2_dev.cpp",
    "qkv65/v65_qkv_dualhead_dev.cpp",
    "shgu20/v20_fused_sh_gu_swiglu_dev.cpp",
    "rtr58/v58_fp32_router_v2_dev.cpp",
)
VAE_DEV_FILES = (
    "vae_c192/v51d_conv3d_c192_mix_dev.cpp",
    "vae_c96/v51d_conv3d_c96_mix_dev.cpp",
    "vae_51e/v51e_conv_out_rgb8_dev.cpp",
)
HOST_FILES = (
    "gmm1/v60_moe_gmm1_dualsrc_host.cpp",
    "gmm2/v48_moe_gmm2_host.cpp",
    "dense45/v45_dense_mix_mtail_host.cpp",
    "qkv65/v65_qkv_dualhead_host.cpp",
    "shgu20/v20_fused_sh_gu_swiglu_host.cpp",
    "rtr58/v58_fp32_router_v2_host.cpp",
    "vae_c192/v51d_conv3d_c192_mix_host.cpp",
    "vae_c96/v51d_conv3d_c96_mix_host.cpp",
    "vae_51e/v51e_conv_out_rgb8_host.cpp",
)

CTRL51_STUB = r"""
namespace AscendC {
static thread_local bool tl_ctrl51 = false;
static thread_local uint32_t tl_ctrl51_on = 0u;
inline void SetMMLayoutTransform(bool en) {
    tl_ctrl51 = en;
    if (en) { ++tl_ctrl51_on; }
}
inline void reset_ctrl51() { tl_ctrl51 = false; tl_ctrl51_on = 0u; }
inline void assert_ctrl51(bool is_active) {
    if (tl_ctrl51) { std::fprintf(stderr, "FATAL: CTRL51 leaked ON!\n"); std::abort(); }
    if (is_active && tl_ctrl51_on != 1u) { std::fprintf(stderr, "FATAL: CTRL51 expected 1 ON on active core!\n"); std::abort(); }
    if (!is_active && tl_ctrl51_on != 0u) { std::fprintf(stderr, "FATAL: CTRL51 fired on idle core!\n"); std::abort(); }
}
}
"""

GMM1_HARNESS = r"""
#define V60_CPU_VERIFY_STUB 1
#define V77_USE_CTRL51 1
#define __DAV_C220_CUBE__ 1
#define __DAV_C220_VEC__ 1
#include "sim_stub.hpp"
#include "ctrl51_stub.hpp"
#include "v60_catlass_gmm1_dualsrc.cpp"
#include <random>

static uint16_t rbf16(std::mt19937& rng, float lo, float hi) {
    return sim_f32_to_bf16_rint(std::uniform_real_distribution<float>(lo, hi)(rng));
}

int main() {
    const int64_t ca[8] = {0, 23, 7, 64, 65, 135, 1, 48};
    const int64_t cb[8] = {0,  0, 15, 65, 17, 141, 129, 33};
    const uint32_t ne = 8u;
    uint32_t ma = 0u, mb = 0u;
    for (uint32_t e = 0; e < ne; ++e) { ma += uint32_t(ca[e]); mb += uint32_t(cb[e]); }
    const uint32_t nta = (ma + 7u) / 8u + 7u, ntb = (mb + 7u) / 8u + 11u;
    const uint32_t mca = nta * 8u, mcb = ntb * 8u;
    std::mt19937 rng(777777u);
    std::vector<uint16_t> xa(size_t(nta)*2048u), xb(size_t(ntb)*2048u), w(size_t(ne)*2048u*1536u);
    std::vector<int32_t> sa(size_t(mca)+72u), sb(size_t(mcb)+72u);
    for (auto& v : xa) v = rbf16(rng, -0.4f, 0.4f);
    for (auto& v : xb) v = rbf16(rng, -0.4f, 0.4f);
    for (auto& v : sa) v = int32_t(rng() % nta);
    for (auto& v : sb) v = int32_t(rng() % ntb);
    for (auto& v : w) v = rbf16(rng, -0.15f, 0.15f);

    auto ref_fn = [&](const int64_t* cnts, const std::vector<uint16_t>& xt, const std::vector<int32_t>& st, uint32_t cap) {
        std::vector<uint16_t> out(size_t(cap)*768u, 0u);
        uint32_t off = 0u;
        for (uint32_t e = 0; e < ne; ++e) {
            const uint32_t cnt = uint32_t(cnts[e]);
            const uint16_t* we = w.data() + size_t(e)*2048u*1536u;
            for (uint32_t r = 0; r < cnt; ++r) {
                const uint16_t* xr = xt.data() + size_t(st[off+r])*2048u;
                for (uint32_t c = 0; c < 768u; ++c) {
                    float g = 0.f, u = 0.f;
                    const uint16_t* wg = we + size_t(c)*2048u, *wu = we + size_t(768u+c)*2048u;
                    for (uint32_t k = 0; k < 2048u; ++k) {
                        float xv = sim_bf16_to_f32(xr[k]);
                        g += xv * sim_bf16_to_f32(wg[k]);
                        u += xv * sim_bf16_to_f32(wu[k]);
                    }
                    out[size_t(off+r)*768u + c] = sim_f32_to_bf16_rint((g / (1.f + std::exp(-g))) * u);
                }
            }
            off += cnt;
        }
        return out;
    };
    auto ra = ref_fn(ca, xa, sa, mca), rb = ref_fn(cb, xb, sb, mcb);
    for (uint32_t cores : {20u, 24u, 3u}) {
        v60_g1::MoeG1DualSrcSchedule sc;
        sc.BuildFromCounts(ca, cb, 0u, ne, mca, mcb, 0u, 0u, 0u);
        std::vector<uint16_t> ga(size_t(mca)*768u, 0x7fc1u), gb(size_t(mcb)*768u, 0x7fc1u);
        std::vector<uint8_t> ws(size_t(cores) * v60_g1::kTotalWsBytesPerCore, 0);
        for (uint32_t c = 0; c < cores; ++c) {
            AscendC::g_cc.reset();
            bool active = (c < sc.total_tiles);
            std::thread tc([&](){
                AscendC::reset_thread(c, 0u, true); AscendC::reset_ctrl51();
                ProduceIdxGmm1DualSrc(reinterpret_cast<GM_ADDR>(w.data()),
                    reinterpret_cast<GM_ADDR>(const_cast<int64_t*>(ca)),
                    reinterpret_cast<GM_ADDR>(const_cast<int64_t*>(cb)),
                    ws.data(), mca, mcb, ne, 0u, ne, cores, 0u, 0u, 0u);
                AscendC::check_thread_clean(); AscendC::assert_ctrl51(active);
            });
            auto rv = [&](uint32_t lane){
                AscendC::reset_thread(c*2u+lane, lane, false);
                SwiGluGatherDualSrcEpilogue ep;
                ep.Run(reinterpret_cast<GM_ADDR>(xa.data()), reinterpret_cast<GM_ADDR>(sa.data()),
                       reinterpret_cast<GM_ADDR>(const_cast<int64_t*>(ca)),
                       reinterpret_cast<GM_ADDR>(xb.data()), reinterpret_cast<GM_ADDR>(sb.data()),
                       reinterpret_cast<GM_ADDR>(const_cast<int64_t*>(cb)),
                       ws.data(), reinterpret_cast<GM_ADDR>(ga.data()), reinterpret_cast<GM_ADDR>(gb.data()),
                       nta, mca, mca, ntb, mcb, mcb, ne, 0u, ne, cores, 0u, 0u, 0u);
                AscendC::check_thread_clean();
            };
            std::thread tv0(rv, 0u), tv1(rv, 1u);
            tc.join(); tv0.join(); tv1.join();
            AscendC::g_cc.check_clean();
        }
        for (uint32_t r = 0; r < ma; ++r)
            for (uint32_t col = 0; col < 768u; ++col)
                if (ga[size_t(r)*768u+col] != ra[size_t(r)*768u+col]) return 1;
        for (uint32_t r = 0; r < mb; ++r)
            for (uint32_t col = 0; col < 768u; ++col)
                if (gb[size_t(r)*768u+col] != rb[size_t(r)*768u+col]) return 2;
        std::printf("[PASS] V77 Fleet pure #60 GMM1 CTRL51 0.0 RAW-INT16 EXACT + CTRL51 clean | cores=%u (tiles=%u)\n", cores, sc.total_tiles);
    }
    return 0;
}
"""


def main() -> None:
    for pyf in sorted(HERE.glob("*.py")):
        py_compile.compile(str(pyf), doraise=True)
    bsrc = (HERE / "build_v77_ctrl51_o3_fleet.py").read_text(encoding="utf-8")
    assert 'if "RPATH" in out or "RUNPATH" in out:' in bsrc and "-DCATLASS_ARCH=2201" in bsrc

    for rel in DEV_FILES:
        txt = (HERE / rel).read_text(encoding="utf-8")
        assert "](" not in txt, f"Forbidden C++ lambda in {rel}!"
        c_on = txt.count("AscendC::SetMMLayoutTransform(true);")
        c_off = txt.count("AscendC::SetMMLayoutTransform(false);")
        assert c_on == 1 and c_off == 1, f"Unbalanced CTRL51 in {rel}: on={c_on} off={c_off}"
        between = txt.split("AscendC::SetMMLayoutTransform(true);", 1)[1].split("AscendC::SetMMLayoutTransform(false);", 1)[0]
        assert not re.search(r"\breturn\b", between), f"Early return inside CTRL51 region in {rel}!"

    for rel in VAE_DEV_FILES:
        txt = (HERE / rel).read_text(encoding="utf-8")
        assert "](" not in txt, f"Forbidden C++ lambda in {rel}!"
        assert "SetMMLayoutTransform" not in txt, f"CFG_NZ VAE kernel {rel} must NOT use CTRL51!"

    for rel in HOST_FILES:
        txt = (HERE / rel).read_text(encoding="utf-8")
        assert "[=](" not in txt, f"Forbidden [=] Tensor capture in {rel}!"
        assert "CatchAll" in txt, f"Missing CatchAll scalar op impl in {rel}!"
    v51e_h = (HERE / "vae_51e/v51e_conv_out_rgb8_host.cpp").read_text(encoding="utf-8")
    assert "x_fmt == kFmtNdc1Hwc0 &&" in v51e_h, "Missing P0-10 && fix in v51e host!"

    print("[PASS] ALL 9 fleet engines: py_compile + zero-lambda + ZERO P0-03 [=] capture + 8/8 balanced CTRL51 + 3/3 clean CFG_NZ VAE + P0-10 && + CatchAll OK!", flush=True)

    spec = importlib.util.spec_from_file_location("v49a_ver", str(V49A_VERIFIER))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    gxx = shutil.which("g++")
    assert gxx is not None
    with tempfile.TemporaryDirectory(prefix="v77-fleet-sim-") as tmp:
        d = Path(tmp)
        (d / "sim_stub.hpp").write_text(mod.SIM_STUB_H, encoding="utf-8")
        (d / "ctrl51_stub.hpp").write_text(CTRL51_STUB, encoding="utf-8")
        (d / "harness.cpp").write_text(GMM1_HARNESS, encoding="utf-8")
        exe = d / ("harness.exe" if os.name == "nt" else "harness")
        cmd = [
            gxx, "-O2", "-std=c++17", "-pthread", "-Wall", "-Wextra", "-Werror",
            f"-I{d}", f"-I{HERE / 'gmm1'}", str(d / "harness.cpp"), "-o", str(exe),
        ]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f"g++ failed:\n{p.stdout}\n{p.stderr}")
        rp = subprocess.run([str(exe)], capture_output=True, text=True)
        print(rp.stdout, end="", flush=True)
        if rp.returncode != 0:
            raise RuntimeError(f"3-thread sim failed rc={rp.returncode}:\n{rp.stderr}")

    print("ALL_V77_CTRL51_O3_FLEET_VERIFICATIONS_PASSED", flush=True)


if __name__ == "__main__":
    main()

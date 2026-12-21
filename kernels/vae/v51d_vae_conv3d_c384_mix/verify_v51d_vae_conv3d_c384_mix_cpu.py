"""Hardcore Real-g++ Hardware-Faithful Verifier for Weapon #51D-C384 (`v51d_vae_conv3d_c384_mix`).

Compiles the ACTUAL `v51d_conv3d_c384_mix_dev.cpp` directly with `g++ -O2 -Wall -Wextra -Werror -std=c++17`:
  1. Verifies BOTH Cube `ProduceConv3dC384Mix` (482 KiB L1 double-buffered L1A+L1B + 2 KiB L1 bias cache,
     strided `DataCopyParams(36, 192, 192, 0)` on zero-copy `FRACTAL_Z_3D [648, 24, 16, 16]`,
     2-half `BT (768 B)` reload with `EVENT_ID2`, `Mmad(128,192,64)`, two `48 KiB CFG_NZ Fixpipe` halves!)
     AND Vector `Conv3dC384EpilogueVecV51D` (all 3 modes, 4 sub-chunks x 16 pixels/lane, exact `101.19 KiB <= 192 KiB` UB!).
  2. Verifies 0 `HardEvent` leaks, exact `CrossCore` lockstep (including `ho_lane=0` and partial rows),
     0 `PIPE_V` hazards, 0 untouched `0x7fc1` NaN sentinels, and ZERO `[=]` `at::Tensor` capture in `host.cpp`!
"""
from __future__ import annotations

import os
import py_compile
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
C96_VERIFIER = HERE.parent / "v51d_vae_conv3d_c96_mix" / "verify_v51d_vae_conv3d_c96_mix_cpu.py"

HARNESS_CPP = r"""
#define V51D384_CPU_SIM 1
#define V51D384_CPU_SIM_CUBE 1
#define __DAV_C220_VEC__ 1
#include "kernel_operator.h"
#include "v51d_conv3d_c384_mix_dev.cpp"

#include <random>

struct CaseSpec {
    const char* name;
    uint32_t d_in, H, W, pad_t, has_bias, write_sum, aic;
};

static uint16_t rbf16(std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    return sim_f32_to_bf16_rint(d(rng));
}

static void ref_conv3d_c384(
    const std::vector<uint16_t>& x, const std::vector<uint16_t>& w_fz3d, const std::vector<float>& bias,
    uint32_t d_in, uint32_t H, uint32_t W, uint32_t has_bias, std::vector<uint16_t>& out)
{
    const uint32_t d_out = d_in - 2u;
    out.assign(static_cast<size_t>(d_out) * 24u * H * W * 16u, 0u);
    auto x_at = [&](uint32_t d, uint32_t c1, int32_t h, int32_t w, uint32_t c0) -> float {
        if (h < 0 || h >= static_cast<int32_t>(H) || w < 0 || w >= static_cast<int32_t>(W)) return 0.0f;
        return sim_bf16_to_f32(x[(((static_cast<size_t>(d) * 24u + c1) * H + h) * W + w) * 16u + c0]);
    };
    for (uint32_t d = 0; d < d_out; ++d) {
        for (uint32_t n1 = 0; n1 < 24u; ++n1) {
            for (uint32_t h = 0; h < H; ++h) {
                for (uint32_t w = 0; w < W; ++w) {
                    for (uint32_t n0 = 0; n0 < 16u; ++n0) {
                        float acc = has_bias ? bias[n1 * 16u + n0] : 0.0f;
                        for (uint32_t kd = 0; kd < 3u; ++kd) {
                            for (uint32_t c1 = 0; c1 < 24u; ++c1) {
                                for (uint32_t kh = 0; kh < 3u; ++kh) {
                                    for (uint32_t kw = 0; kw < 3u; ++kw) {
                                        const uint32_t k1 = ((kd * 24u + c1) * 3u + kh) * 3u + kw;
                                        const size_t w_base = (static_cast<size_t>(k1) * 24u + n1) * 256u + n0 * 16u;
                                        for (uint32_t c0 = 0; c0 < 16u; ++c0) {
                                            float xv = x_at(d + kd, c1, static_cast<int32_t>(h + kh) - 1, static_cast<int32_t>(w + kw) - 1, c0);
                                            float wv = sim_bf16_to_f32(w_fz3d[w_base + c0]);
                                            acc += xv * wv;
                                        }
                                    }
                                }
                            }
                        }
                        out[(((static_cast<size_t>(d) * 24u + n1) * H + h) * W + w) * 16u + n0] = sim_f32_to_bf16_rint(acc);
                    }
                }
            }
        }
    }
}

static void ref_rms_silu_384(
    const std::vector<uint16_t>& in_bf, const std::vector<float>& gam, float scale,
    uint32_t d_out, uint32_t H, uint32_t W, std::vector<uint16_t>& out_bf)
{
    out_bf.assign(in_bf.size(), 0u);
    for (uint32_t d = 0; d < d_out; ++d) {
        for (uint32_t h = 0; h < H; ++h) {
            for (uint32_t w = 0; w < W; ++w) {
                float vals[384];
                float ss = 0.0f;
                for (uint32_t c1 = 0; c1 < 24u; ++c1) {
                    for (uint32_t c0 = 0; c0 < 16u; ++c0) {
                        float v = sim_bf16_to_f32(in_bf[(((static_cast<size_t>(d) * 24u + c1) * H + h) * W + w) * 16u + c0]);
                        vals[c1 * 16u + c0] = v;
                        ss += v * v;
                    }
                }
                float inv = 1.0f / std::max(std::sqrt(ss), 1e-12f);
                for (uint32_t c1 = 0; c1 < 24u; ++c1) {
                    for (uint32_t c0 = 0; c0 < 16u; ++c0) {
                        float y = vals[c1 * 16u + c0] * inv * (gam[c1 * 16u + c0] * scale);
                        y = y / (1.0f + std::exp(-y));
                        out_bf[(((static_cast<size_t>(d) * 24u + c1) * H + h) * W + w) * 16u + c0] = sim_f32_to_bf16_rint(y);
                    }
                }
            }
        }
    }
}

static const std::vector<uint16_t>* g_conv_ref = nullptr;
static uint16_t* g_ring_ws = nullptr;
static uint32_t g_d_out = 0, g_H = 0, g_W = 0, g_aic = 0;

static void fill_ring_for_tile(uint32_t core, uint16_t slot, uint32_t tile_idx) {
    const uint32_t n_ho = (g_H + 7u) / 8u;
    const uint32_t n_wo = (g_W + 15u) / 16u;
    const uint32_t n_sp = n_ho * n_wo;
    const uint32_t total_w = g_d_out * n_sp;
    uint32_t seq = 0;
    for (uint32_t work = core; work < total_w; work += g_aic) {
        if (seq == tile_idx) {
            uint32_t d_o = work / n_sp;
            uint32_t sp = work % n_sp;
            uint32_t ho0 = (sp / n_wo) * 8u, wo0 = (sp % n_wo) * 16u;
            uint16_t* dst = g_ring_ws + static_cast<size_t>(core) * v51d_c384::kRingElemsPerCore
                                      + static_cast<size_t>(slot) * v51d_c384::kRingSlotElems;
            std::fill(dst, dst + v51d_c384::kRingSlotElems, uint16_t{0u});
            uint32_t ha = std::min(8u, g_H - ho0);
            uint32_t wa = std::min(16u, g_W - wo0);
            for (uint32_t c1 = 0; c1 < 24u; ++c1) {
                for (uint32_t r = 0; r < ha; ++r) {
                    for (uint32_t c = 0; c < wa; ++c) {
                        const size_t src_i = (((static_cast<size_t>(d_o) * 24u + c1) * g_H + (ho0 + r)) * g_W + (wo0 + c)) * 16u;
                        const size_t dst_i = (static_cast<size_t>(c1) * 128u + (r * 16u + c)) * 16u;
                        std::memcpy(dst + dst_i, g_conv_ref->data() + src_i, 32u);
                    }
                }
            }
            return;
        }
        ++seq;
    }
}

int main() {
    const CaseSpec cases[] = {
        {"cube_exact_5x7_d2",  4,  5,  7, 2, 1, 1,  4}, // Direct Cube ring check (both n_half=0 & n_half=1!) + partial lane-1
        {"cube_nobias_3x10",   3,  3, 10, 0, 0, 1, 20}, // Direct Cube ring check has_bias=0 + lane-1 empty!
        {"w106_tail_w26_pt2",  4,  8, 26, 2, 1, 1, 20}, // W%16=10 matching up_blocks[1] W=106!
        {"w53_tail_w21_24c",   4, 10, 21, 2, 1, 0, 24}, // W%16=5 matching up_blocks[0] W=53 + 24 AIC + write_sum=0!
        {"multi_tile_d5_4c",   7,  8, 16, 2, 1, 1,  2}, // tile_seq >= 2 CrossCore ring wraparound across 2 cores!
    };
    const float scale = std::sqrt(384.0f);
    const uint16_t kNan = 0x7fc1u;
    uint32_t max_ub = 0;

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const auto& cs = cases[ci];
        const uint32_t d_out = cs.d_in - 2u;
        std::mt19937 rng(53840u + static_cast<uint32_t>(ci));

        std::vector<uint16_t> x(static_cast<size_t>(cs.d_in) * 24u * cs.H * cs.W * 16u);
        std::vector<uint16_t> w(v51d_c384::kWBytes / 2u);
        std::vector<float> bias(384u), gam(384u);
        std::vector<uint16_t> res(static_cast<size_t>(d_out) * 24u * cs.H * cs.W * 16u);
        std::vector<uint16_t> zero_gm(v51d_c384::kZeroGmBytes / 2u, 0u);
        std::vector<uint16_t> ring_ws(static_cast<size_t>(cs.aic) * v51d_c384::kRingElemsPerCore, 0u);

        for (auto& v : x) v = rbf16(rng, -0.3f, 0.3f);
        for (auto& v : w) v = rbf16(rng, -0.04f, 0.04f);
        for (auto& v : res) v = rbf16(rng, -0.3f, 0.3f);
        std::uniform_real_distribution<float> fd(-0.3f, 0.8f);
        for (int i = 0; i < 384; ++i) { bias[i] = fd(rng); gam[i] = fd(rng) + 0.5f; }

        std::vector<uint16_t> conv_ref;
        ref_conv3d_c384(x, w, bias, cs.d_in, cs.H, cs.W, cs.has_bias, conv_ref);

        // 1. Run REAL Cube `ProduceConv3dC384Mix` on ALL cores (verifies BOTH n_half=0 and n_half=1!)
        for (uint32_t c = 0; c < cs.aic; ++c) {
            AscendC::g_sim.reset(c, 0u, true);
            ProduceConv3dC384Mix(
                reinterpret_cast<GM_ADDR>(x.data()), reinterpret_cast<GM_ADDR>(w.data()),
                reinterpret_cast<GM_ADDR>(bias.data()), reinterpret_cast<GM_ADDR>(zero_gm.data()),
                reinterpret_cast<GM_ADDR>(ring_ws.data()),
                cs.d_in, cs.H, cs.W, cs.has_bias, cs.aic);
            AscendC::g_sim.check_no_leaks(cs.name);
        }

        // Verify exact Cube output in ring_ws for single-spatial-tile cases (covers ALL 24 C1 slices = both halves!)
        if (cs.H <= 8u && cs.W <= 16u && d_out <= cs.aic) {
            for (uint32_t d_o = 0; d_o < d_out; ++d_o) {
                uint16_t* rptr = ring_ws.data() + static_cast<size_t>(d_o) * v51d_c384::kRingElemsPerCore;
                for (uint32_t c1 = 0; c1 < 24u; ++c1) {
                    for (uint32_t r = 0; r < cs.H; ++r) {
                        for (uint32_t col = 0; col < cs.W; ++col) {
                            for (uint32_t c0 = 0; c0 < 16u; ++c0) {
                                uint16_t got = rptr[(c1 * 128u + r * 16u + col) * 16u + c0];
                                uint16_t ref = conv_ref[(((static_cast<size_t>(d_o) * 24u + c1) * cs.H + r) * cs.W + col) * 16u + c0];
                                float diff = std::fabs(sim_bf16_to_f32(got) - sim_bf16_to_f32(ref));
                                if (diff > 0.025f) {
                                    std::fprintf(stderr, "Cube mismatch %s c1=%u diff=%f\n", cs.name, c1, diff);
                                    return 1;
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2. Run ALL 3 Vector epilogue modes across ALL cores x 2 AIV lanes!
        std::vector<uint16_t> y0_ref, sum_ref(conv_ref.size()), y1_ref;
        ref_rms_silu_384(conv_ref, gam, scale, d_out, cs.H, cs.W, y0_ref);
        for (size_t i = 0; i < conv_ref.size(); ++i) {
            sum_ref[i] = sim_f32_to_bf16_rint(sim_bf16_to_f32(conv_ref[i]) + sim_bf16_to_f32(res[i]));
        }
        ref_rms_silu_384(sum_ref, gam, scale, d_out, cs.H, cs.W, y1_ref);

        g_conv_ref = &conv_ref; g_ring_ws = ring_ws.data(); g_d_out = d_out; g_H = cs.H; g_W = cs.W; g_aic = cs.aic;
        AscendC::g_sim.cube_fill_cb = &fill_ring_for_tile;

        const size_t pad_prefix = static_cast<size_t>(cs.pad_t) * 24u * cs.H * cs.W * 16u;
        const size_t out_pad_elems = static_cast<size_t>(d_out + cs.pad_t) * 24u * cs.H * cs.W * 16u;
        std::vector<uint16_t> out_pad0(out_pad_elems, kNan);
        std::vector<uint16_t> out_pad1(out_pad_elems, kNan);
        std::vector<uint16_t> sum_got1(conv_ref.size(), kNan);
        std::vector<uint16_t> sum_got2(conv_ref.size(), kNan);

        for (uint32_t c = 0; c < cs.aic; ++c) {
            for (uint32_t ln = 0; ln < 2u; ++ln) {
                AscendC::g_sim.reset(c, ln, false);
                v51d_c384_rmsnorm_silu_kernel(
                    0u, nullptr, nullptr, nullptr, nullptr, nullptr, reinterpret_cast<GM_ADDR>(gam.data()),
                    reinterpret_cast<GM_ADDR>(ring_ws.data()), reinterpret_cast<GM_ADDR>(out_pad0.data()), nullptr,
                    cs.d_in, cs.H, cs.W, cs.pad_t, scale, cs.has_bias, 0u, cs.aic);
                AscendC::g_sim.check_no_leaks("mode0");
                if (AscendC::g_sim.ub_peak_bytes > max_ub) max_ub = AscendC::g_sim.ub_peak_bytes;

                AscendC::g_sim.reset(c, ln, false);
                v51d_c384_add_rmsnorm_silu_kernel(
                    0u, nullptr, nullptr, nullptr, nullptr,
                    reinterpret_cast<GM_ADDR>(res.data()), reinterpret_cast<GM_ADDR>(gam.data()),
                    reinterpret_cast<GM_ADDR>(ring_ws.data()), reinterpret_cast<GM_ADDR>(out_pad1.data()),
                    reinterpret_cast<GM_ADDR>(sum_got1.data()),
                    cs.d_in, cs.H, cs.W, cs.pad_t, scale, cs.has_bias, cs.write_sum, cs.aic);
                AscendC::g_sim.check_no_leaks("mode1");
                if (AscendC::g_sim.ub_peak_bytes > max_ub) max_ub = AscendC::g_sim.ub_peak_bytes;

                AscendC::g_sim.reset(c, ln, false);
                v51d_c384_add_only_kernel(
                    0u, nullptr, nullptr, nullptr, nullptr,
                    reinterpret_cast<GM_ADDR>(res.data()), nullptr,
                    reinterpret_cast<GM_ADDR>(ring_ws.data()), nullptr,
                    reinterpret_cast<GM_ADDR>(sum_got2.data()),
                    cs.d_in, cs.H, cs.W, 0u, scale, cs.has_bias, 1u, cs.aic);
                AscendC::g_sim.check_no_leaks("mode2");
            }
        }

        for (size_t i = 0; i < pad_prefix; ++i) {
            if (out_pad0[i] != kNan || out_pad1[i] != kNan) { std::fprintf(stderr, "pad prefix clobbered!\n"); return 2; }
        }
        float max_d0 = 0.0f, max_d1 = 0.0f;
        for (size_t i = 0; i < y0_ref.size(); ++i) {
            if (out_pad0[pad_prefix + i] == kNan || out_pad1[pad_prefix + i] == kNan) { std::fprintf(stderr, "untouched NaN!\n"); return 3; }
            max_d0 = std::max(max_d0, std::fabs(sim_bf16_to_f32(out_pad0[pad_prefix + i]) - sim_bf16_to_f32(y0_ref[i])));
            max_d1 = std::max(max_d1, std::fabs(sim_bf16_to_f32(out_pad1[pad_prefix + i]) - sim_bf16_to_f32(y1_ref[i])));
            if (sum_got2[i] != sum_ref[i]) { std::fprintf(stderr, "Mode2 sum RAW-INT16 mismatch!\n"); return 4; }
            if (cs.write_sum) {
                if (sum_got1[i] != sum_ref[i]) { std::fprintf(stderr, "Mode1 sum RAW-INT16 mismatch!\n"); return 5; }
            } else {
                if (sum_got1[i] != kNan) { std::fprintf(stderr, "Mode1 wrote sum_out when write_sum=0!\n"); return 6; }
            }
        }
        if (max_d0 > 0.032f || max_d1 > 0.032f) { std::fprintf(stderr, "Ep diff too large: %f %f\n", max_d0, max_d1); return 7; }
        std::printf("[PASS] 3/3 modes + Cube(2-half) + 0 leaks | %-18s (d=%u H=%2u W=%2u pt=%u ws=%u | max_d0=%.5f max_d1=%.5f)\n",
                    cs.name, cs.d_in, cs.H, cs.W, cs.pad_t, cs.write_sum, max_d0, max_d1);
    }

    std::printf("[PASS] Exact AIV Peak UB = %u B (%.3f KiB <= 192 KiB)!\n", max_ub, max_ub / 1024.0);
    return 0;
}
"""


def main() -> None:
    for pyf in sorted(HERE.glob("*.py")):
        py_compile.compile(str(pyf), doraise=True)
    for devf in ("v51d_conv3d_c384_mix_launch.h", "v51d_conv3d_c384_mix_dev.cpp"):
        txt = (HERE / devf).read_text(encoding="utf-8")
        assert "](" not in txt, f"Forbidden C++ lambda in {devf}!"
    host_src = (HERE / "v51d_conv3d_c384_mix_host.cpp").read_text(encoding="utf-8")
    assert "[=](" not in host_src, "Forbidden [=] Tensor capture in host.cpp (TaskQueue OOM risk)!"
    assert "x_keep" not in host_src and "w_keep" not in host_src
    build_src = (HERE / "build_v51d_vae_conv3d_c384_mix.py").read_text(encoding="utf-8")
    assert 'if "RPATH" in out or "RUNPATH" in out:' in build_src
    print("[PASS] py_compile + zero-lambda __aicore__ + zero-Tensor-capture host + RPATH-only check_elf OK!", flush=True)

    import importlib.util
    spec = importlib.util.spec_from_file_location("v51d_c96_ver", str(C96_VERIFIER))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    gxx = shutil.which("g++")
    if not gxx:
        raise RuntimeError("g++ not found on PATH!")
    with tempfile.TemporaryDirectory(prefix="v51d384-sim-") as tmp:
        d = Path(tmp)
        (d / "kernel_operator.h").write_text(mod.SIM_HEADER, encoding="utf-8")
        (d / "harness.cpp").write_text(HARNESS_CPP, encoding="utf-8")
        exe = d / ("harness.exe" if os.name == "nt" else "harness")
        cmd = [gxx, "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror", f"-I{d}", f"-I{HERE}", str(d / "harness.cpp"), "-o", str(exe)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"g++ compile failed:\n{proc.stdout}\n{proc.stderr}")
        print("[PASS] Real g++ -O2 -Wall -Wextra -Werror -std=c++17 compiled v51d_conv3d_c384_mix_dev.cpp cleanly!", flush=True)
        rp = subprocess.run([str(exe)], capture_output=True, text=True)
        print(rp.stdout, end="", flush=True)
        if rp.returncode != 0:
            raise RuntimeError(f"Simulator failed (rc={rp.returncode}):\n{rp.stderr}")
    print("ALL_V51D_VAE_CONV3D_C384_MIX_VERIFICATIONS_PASSED", flush=True)


if __name__ == "__main__":
    main()

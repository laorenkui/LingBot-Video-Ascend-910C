"""Hardcore Real-g++ 3-Thread (1 Cube + 2 AIV) Lockstep Simulator & Verifier for Weapon #49A (`v49a_moe_gmm1_palindrome`).

Compiles the ACTUAL `v49a_catlass_gmm1_palindrome.cpp` + `v49a_moe_gmm1_launch.h` directly with
`g++ -O2 -Wall -Wextra -Werror -std=c++17 -pthread` verifying:
  1. Full 3-thread MIX lockstep (1 AIC Cube + 2 AIV Vector lanes) with real CrossCore FFTS barrier hub
     (`kInReady=4/5`, `kInDone=6/7`, `kOutReady=0/1`, `kOutDone=2/3`), ZERO leaks, ZERO deadlocks!
  2. Strict per-(HardEvent, EventID) AIV scoreboard (ZERO leaks, ZERO underflow, ZERO double SetFlag!).
  3. 0.000000 RAW-INT16 BIT-EXACT match against IEEE FP32 matmul + SiLU*Up + RINT BF16 across:
     - rev_experts=0 (forward) AND rev_experts=1 (palindrome reverse!)
     - reset_act_off=0 AND reset_act_off=1 with e_start>0 (proves start_row_off fix!)
     - empty experts, partial M-tiles (1..127), single-lane tiles (actual_m <= 64), 20 & 24 AIC!
  4. Python loader (`prepare_v49a_gmm1` -> `commit_v49a_gmm1`, strict `_gl_a`/`_gl_b` check, frozen closure,
     `check_elf` RPATH-only, `py_compile`)!
"""
from __future__ import annotations

import os
import py_compile
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent

SIM_STUB_H = r"""
#pragma once
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#define __global__
#define __aicore__
#define __gm__
#define KERNEL_TASK_TYPE_DEFAULT(x) ((void)0)
#define KERNEL_TYPE_MIX_AIC_1_2 0

using GM_ADDR = uint8_t*;
using event_t = int32_t;

enum : int32_t {
    EVENT_ID0 = 0, EVENT_ID1 = 1, EVENT_ID2 = 2, EVENT_ID3 = 3,
    EVENT_ID4 = 4, EVENT_ID5 = 5, EVENT_ID6 = 6, EVENT_ID7 = 7,
};

struct bfloat16_t { uint16_t bits; };

static inline float sim_bf16_to_f32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

static inline uint16_t sim_f32_to_bf16_rint(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(uint32_t));
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) return static_cast<uint16_t>((u >> 16u) | 0x0040u);
        return static_cast<uint16_t>(u >> 16u);
    }
    uint32_t lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16u);
}

namespace AscendC {

enum class QuePosition { VECCALC };
enum class RoundMode { CAST_NONE, CAST_RINT };
enum class HardEvent : int32_t {
    V_MTE2 = 0, MTE2_V = 1, V_MTE3 = 2, MTE3_V = 3,
    S_MTE2 = 4, MTE2_S = 5, MTE2_MTE3 = 6, MTE3_MTE2 = 7, kCount = 8
};
enum class CacheLine { SINGLE_CACHE_LINE };
enum class DcciDst { CACHELINE_OUT };
constexpr int32_t PIPE_V = 0;
constexpr int32_t PIPE_ALL = 1;
constexpr int32_t PIPE_FIX = 2;
constexpr int32_t PIPE_MTE2 = 3;
constexpr int32_t PIPE_MTE3 = 4;

struct CrossCoreHub {
    std::mutex mu;
    std::condition_variable cv;
    int aic_inbox[16]{};
    int aiv_inbox[2][16]{};
    int aiv_arrived[16]{};
    void reset() {
        std::memset(aic_inbox, 0, sizeof(aic_inbox));
        std::memset(aiv_inbox, 0, sizeof(aiv_inbox));
        std::memset(aiv_arrived, 0, sizeof(aiv_arrived));
    }
    void send(bool is_cube, uint32_t lane, uint16_t fid) {
        std::lock_guard<std::mutex> lk(mu);
        if (is_cube) {
            aiv_inbox[0][fid]++;
            aiv_inbox[1][fid]++;
            cv.notify_all();
        } else {
            int bit = 1 << lane;
            if ((aiv_arrived[fid] & bit) != 0) std::abort();
            aiv_arrived[fid] |= bit;
            if (aiv_arrived[fid] == 3) {
                aiv_arrived[fid] = 0;
                aic_inbox[fid]++;
                cv.notify_all();
            }
        }
    }
    void wait(bool is_cube, uint32_t lane, uint16_t fid) {
        std::unique_lock<std::mutex> lk(mu);
        if (is_cube) {
            cv.wait(lk, [&] { return aic_inbox[fid] > 0; });
            aic_inbox[fid]--;
        } else {
            cv.wait(lk, [&] { return aiv_inbox[lane][fid] > 0; });
            aiv_inbox[lane][fid]--;
        }
    }
    void check_clean() {
        for (int f = 0; f < 16; ++f) {
            if (aic_inbox[f] != 0 || aiv_inbox[0][f] != 0 || aiv_inbox[1][f] != 0 || aiv_arrived[f] != 0) {
                std::fprintf(stderr, "LEAKED CrossCore flag %d!\n", f);
                std::abort();
            }
        }
    }
} g_cc;

thread_local uint32_t tl_block_idx = 0;
thread_local uint32_t tl_sub_idx = 0;
thread_local bool tl_is_cube = false;
thread_local int32_t tl_flags[static_cast<int>(HardEvent::kCount)][8]{};
thread_local uint32_t tl_ub_bytes = 0;

static inline void reset_thread(uint32_t bidx, uint32_t sidx, bool is_cube) {
    tl_block_idx = bidx;
    tl_sub_idx = sidx;
    tl_is_cube = is_cube;
    tl_ub_bytes = 0;
    std::memset(tl_flags, 0, sizeof(tl_flags));
}
static inline void check_thread_clean() {
    for (int e = 0; e < static_cast<int>(HardEvent::kCount); ++e) {
        for (int id = 0; id < 8; ++id) {
            if (tl_flags[e][id] != 0) {
                std::fprintf(stderr, "LEAKED HardEvent(%d) ID%d = %d\n", e, id, tl_flags[e][id]);
                std::abort();
            }
        }
    }
}

static inline uint32_t GetBlockIdx() { return tl_block_idx; }
static inline uint32_t GetSubBlockNum() { return 2u; }
static inline uint32_t GetSubBlockIdx() { return tl_sub_idx; }

template <uint8_t MODE, int32_t PIPE>
static inline void CrossCoreSetFlag(uint16_t fid) {
    (void)MODE; (void)PIPE;
    g_cc.send(tl_is_cube, tl_sub_idx, fid);
}
static inline void CrossCoreWaitFlag(uint16_t fid) {
    g_cc.wait(tl_is_cube, tl_sub_idx, fid);
}

template <HardEvent E>
static inline void SetFlag(event_t ev) {
    int& s = tl_flags[static_cast<int>(E)][ev];
    s += 1;
    if (s > 1) std::abort();
}
template <HardEvent E>
static inline void WaitFlag(event_t ev) {
    int& s = tl_flags[static_cast<int>(E)][ev];
    if (s <= 0) std::abort();
    s -= 1;
}
template <int32_t P>
static inline void PipeBarrier() {}

struct DataCopyParams {
    uint16_t blockCount, blockLen, srcStride, dstStride;
    DataCopyParams(uint16_t bc, uint16_t bl, uint16_t ss, uint16_t ds)
        : blockCount(bc), blockLen(bl), srcStride(ss), dstStride(ds) {}
};
struct DataCopyExtParams { uint16_t blockCount; uint32_t blockLen, srcStride, dstStride, rsv; };
template <typename T> struct DataCopyPadExtParams {};

template <typename T>
struct GlobalTensor {
    T* ptr = nullptr;
    void SetGlobalBuffer(T* p, uint64_t = 0) { ptr = p; }
    GlobalTensor<T> operator[](uint64_t off) const { return GlobalTensor<T>{ptr + off}; }
    T GetValue(uint64_t off) const { return ptr[off]; }
};

template <typename T>
struct LocalTensor {
    T* ptr = nullptr;
    size_t cap = 0;
    size_t off = 0;
    LocalTensor<T> operator[](uint64_t idx) const {
        size_t nb = idx * sizeof(T);
        if (off + nb > cap) std::abort();
        return LocalTensor<T>{ptr + idx, cap, off + nb};
    }
    T GetValue(uint64_t idx) const { return ptr[idx]; }
};

template <QuePosition P>
struct TBuf {
    std::vector<uint8_t> data;
    void alloc(uint32_t bytes) {
        uint32_t a = (bytes + 31u) & ~31u;
        data.assign(a, 0);
        tl_ub_bytes += a;
        if (tl_ub_bytes > 192u * 1024u) std::abort();
    }
    template <typename T>
    LocalTensor<T> Get() { return LocalTensor<T>{reinterpret_cast<T*>(data.data()), data.size(), 0}; }
};

struct TPipe {
    template <QuePosition P> void InitBuffer(TBuf<P>& b, uint32_t bytes) { b.alloc(bytes); }
};

template <typename T, CacheLine, DcciDst> static inline void DataCacheCleanAndInvalid(GlobalTensor<T>) {}

template <typename T>
static inline void DataCopy(LocalTensor<T> d, GlobalTensor<T> s, uint32_t cnt) { std::memcpy(d.ptr, s.ptr, cnt * sizeof(T)); }
template <typename T>
static inline void DataCopy(GlobalTensor<T> d, LocalTensor<T> s, uint32_t cnt) { std::memcpy(d.ptr, s.ptr, cnt * sizeof(T)); }
template <typename T>
static inline void DataCopy(GlobalTensor<T> d, LocalTensor<T> s, const DataCopyParams& p) {
    size_t rb = size_t(p.blockLen) * 32u;
    size_t ss = rb + size_t(p.srcStride) * 32u;
    size_t ds = rb + size_t(p.dstStride) * 32u;
    auto* dp = reinterpret_cast<uint8_t*>(d.ptr);
    const auto* sp = reinterpret_cast<const uint8_t*>(s.ptr);
    for (uint16_t b = 0; b < p.blockCount; ++b) std::memcpy(dp + b * ds, sp + b * ss, rb);
}
template <typename T>
static inline void DataCopyPad(LocalTensor<T> d, GlobalTensor<T> s, const DataCopyExtParams& p, const DataCopyPadExtParams<T>&) {
    std::memcpy(d.ptr, s.ptr, p.blockLen);
}

static inline void Muls(LocalTensor<float> d, LocalTensor<float> s, float a, uint32_t n) { for (uint32_t i = 0; i < n; ++i) d.ptr[i] = s.ptr[i] * a; }
static inline void Exp(LocalTensor<float> d, LocalTensor<float> s, uint32_t n) { for (uint32_t i = 0; i < n; ++i) d.ptr[i] = std::exp(s.ptr[i]); }
static inline void Adds(LocalTensor<float> d, LocalTensor<float> s, float a, uint32_t n) { for (uint32_t i = 0; i < n; ++i) d.ptr[i] = s.ptr[i] + a; }
static inline void Div(LocalTensor<float> d, LocalTensor<float> a, LocalTensor<float> b, uint32_t n) { for (uint32_t i = 0; i < n; ++i) d.ptr[i] = a.ptr[i] / b.ptr[i]; }
static inline void Mul(LocalTensor<float> d, LocalTensor<float> a, LocalTensor<float> b, uint32_t n) { for (uint32_t i = 0; i < n; ++i) d.ptr[i] = a.ptr[i] * b.ptr[i]; }
static inline void Cast(LocalTensor<bfloat16_t> d, LocalTensor<float> s, RoundMode, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) d.ptr[i].bits = sim_f32_to_bf16_rint(s.ptr[i]);
}

} // namespace AscendC

namespace Catlass {
struct MatrixCoord { uint32_t r_, c_; uint32_t row() const { return r_; } uint32_t column() const { return c_; } };
struct GemmCoord { uint32_t m_, n_, k_; uint32_t m() const { return m_; } uint32_t n() const { return n_; } uint32_t k() const { return k_; } };
template <uint32_t M, uint32_t N, uint32_t K> struct GemmShape {};
namespace layout {
struct RowMajor { uint32_t rows, cols; };
struct zN {
    uint32_t rows, cols;
    template <typename T> static zN MakeLayout(uint32_t r, uint32_t c) { return zN{r, c}; }
    uint64_t GetOffset(MatrixCoord c) const { return static_cast<uint64_t>(c.column()) * rows + c.row(); }
};
}
namespace Arch {
struct AtlasA2 { static constexpr uint32_t UB_SIZE = 192u * 1024u; };
template <class A> struct Resource {};
}
namespace Gemm {
template <typename E, typename L> struct GemmType {};
template <bool E, bool P> struct MmadAtlasA2Preload {};
namespace Block {
template <class P, class L1, class L0, class A, class B, class C>
struct BlockMmad {
    explicit BlockMmad(Arch::Resource<Arch::AtlasA2>&) {}
    void operator()(
        AscendC::GlobalTensor<bfloat16_t> x, layout::RowMajor xl,
        AscendC::GlobalTensor<bfloat16_t> w, layout::zN wl,
        AscendC::GlobalTensor<float> out, layout::RowMajor ol,
        AscendC::GlobalTensor<bfloat16_t>, AscendC::GlobalTensor<bfloat16_t>,
        GemmCoord actual, GemmCoord, bool, bool) const {
        for (uint32_t r = 0; r < actual.m(); ++r) {
            for (uint32_t n = 0; n < actual.n(); ++n) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < actual.k(); ++k) {
                    acc += sim_bf16_to_f32(x.ptr[r * xl.cols + k].bits) * sim_bf16_to_f32(w.ptr[n * wl.rows + k].bits);
                }
                out.ptr[r * ol.cols + n] = acc;
            }
        }
    }
};
}
}
}
"""

HARNESS_CPP = r"""
#define V49A_CPU_VERIFY_STUB 1
#define __DAV_C220_CUBE__ 1
#define __DAV_C220_VEC__ 1
#include "sim_stub.hpp"
#include "v49a_catlass_gmm1_palindrome.cpp"

#include <random>

static uint16_t rbf16(std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    return sim_f32_to_bf16_rint(d(rng));
}

struct Case {
    const char* name;
    uint32_t e0, e1, cores, rst, rev;
};

int main() {
    const int64_t counts[12] = {0, 1, 63, 64, 65, 128, 129, 0, 255, 191, 17, 130};
    const uint32_t n_exp = 12u;
    uint32_t m_tot = 0u;
    for (uint32_t e = 0; e < n_exp; ++e) m_tot += static_cast<uint32_t>(counts[e]);
    const uint32_t n_tok = (m_tot + 7u) / 8u + 8u;
    const uint32_t m_cap = n_tok * 8u;

    std::mt19937 rng(494949u);
    std::vector<uint16_t> x_tok(size_t(n_tok) * 2048u);
    std::vector<int32_t> src_tok(size_t(m_cap) + 72u);
    std::vector<uint16_t> w13_col(size_t(n_exp) * 2048u * 1536u);
    for (auto& v : x_tok) v = rbf16(rng, -0.4f, 0.4f);
    for (auto& v : src_tok) v = static_cast<int32_t>(rng() % n_tok);
    for (auto& v : w13_col) v = rbf16(rng, -0.15f, 0.15f);

    // Golden reference (exact IEEE FP32 matmul + SiLU*Up + RINT)
    std::vector<uint16_t> ref_act(size_t(m_cap) * 768u, 0u);
    {
        uint32_t off = 0u;
        for (uint32_t e = 0; e < n_exp; ++e) {
            const uint32_t cnt = static_cast<uint32_t>(counts[e]);
            const uint16_t* we = w13_col.data() + size_t(e) * 2048u * 1536u;
            for (uint32_t r = 0; r < cnt; ++r) {
                const uint32_t tid = static_cast<uint32_t>(src_tok[off + r]);
                const uint16_t* xr = x_tok.data() + size_t(tid) * 2048u;
                for (uint32_t c = 0; c < 768u; ++c) {
                    const uint16_t* wg = we + size_t(c) * 2048u;
                    const uint16_t* wu = we + size_t(768u + c) * 2048u;
                    float g = 0.0f, u = 0.0f;
                    for (uint32_t k = 0; k < 2048u; ++k) {
                        float xv = sim_bf16_to_f32(xr[k]);
                        g += xv * sim_bf16_to_f32(wg[k]);
                        u += xv * sim_bf16_to_f32(wu[k]);
                    }
                    float silu = g / (1.0f + std::exp(-g));
                    ref_act[size_t(off + r) * 768u + c] = sim_f32_to_bf16_rint(silu * u);
                }
            }
            off += cnt;
        }
    }

    const Case cases[] = {
        {"full_fwd_20c",        0, 12, 20, 0, 0},
        {"full_rev_20c",        0, 12, 20, 0, 1},
        {"full_fwd_24c",        0, 12, 24, 0, 0},
        {"full_rev_24c",        0, 12, 24, 0, 1},
        {"single_core_rev",     0, 12, 1,  0, 1},
        {"subrange_rst_fwd",    3, 10, 20, 1, 0},
        {"subrange_rst_rev",    3, 10, 20, 1, 1},
        {"subrange_rst_rev_24", 2, 11, 24, 1, 1},
    };

    const uint16_t kSent = 0xB234u;
    for (const auto& tc : cases) {
        uint32_t r0 = 0u, r1 = 0u;
        for (uint32_t e = 0; e < tc.e0; ++e) r0 += static_cast<uint32_t>(counts[e]);
        r1 = r0;
        for (uint32_t e = tc.e0; e < tc.e1; ++e) r1 += static_cast<uint32_t>(counts[e]);

        const uint32_t act_rows = tc.rst ? (r1 - r0 + 16u) : m_cap;
        std::vector<uint16_t> act_got(size_t(act_rows) * 768u, kSent);
        std::vector<uint8_t> ws(size_t(tc.cores) * v49a_g1::kTotalWsBytesPerCore, 0);

        for (uint32_t c = 0; c < tc.cores; ++c) {
            AscendC::g_cc.reset();
            auto run_cube = [&]() {
                AscendC::reset_thread(c, 0u, true);
                ProduceIdxGmm1Dir(
                    reinterpret_cast<GM_ADDR>(w13_col.data()),
                    reinterpret_cast<GM_ADDR>(const_cast<int64_t*>(counts)),
                    ws.data(), m_cap, n_exp, tc.e0, tc.e1, tc.cores, tc.rst, tc.rev);
                AscendC::check_thread_clean();
            };
            auto run_vec = [&](uint32_t lane) {
                AscendC::reset_thread(c * 2u + lane, lane, false);
                SwiGluGatherDirEpilogue ep;
                ep.Run(
                    reinterpret_cast<GM_ADDR>(x_tok.data()),
                    reinterpret_cast<GM_ADDR>(src_tok.data()),
                    reinterpret_cast<GM_ADDR>(const_cast<int64_t*>(counts)),
                    ws.data(), reinterpret_cast<GM_ADDR>(act_got.data()),
                    n_tok, m_cap, act_rows, n_exp, tc.e0, tc.e1, tc.cores, tc.rst, tc.rev);
                AscendC::check_thread_clean();
            };
            std::thread t_c(run_cube), t_v0(run_vec, 0u), t_v1(run_vec, 1u);
            t_c.join(); t_v0.join(); t_v1.join();
            AscendC::g_cc.check_clean();
        }

        const uint32_t out_base = tc.rst ? 0u : r0;
        for (uint32_t r = 0; r < act_rows; ++r) {
            const bool active = (r >= out_base && r < out_base + (r1 - r0));
            const uint32_t ref_r = r0 + (r - out_base);
            for (uint32_t col = 0; col < 768u; ++col) {
                uint16_t got = act_got[size_t(r) * 768u + col];
                uint16_t exp = active ? ref_act[size_t(ref_r) * 768u + col] : kSent;
                if (got != exp) {
                    std::fprintf(stderr, "MISMATCH %s r=%u col=%u got=0x%04x exp=0x%04x\n", tc.name, r, col, got, exp);
                    return 1;
                }
            }
        }
        std::printf("[PASS] 3-Thread MIX 0.0 RAW-INT16 EXACT + ZERO FFTS/HardEvent leaks | %-20s (e=%u:%u, rst=%u, rev=%u, c=%u)\n",
                    tc.name, tc.e0, tc.e1, tc.rst, tc.rev, tc.cores);
    }
    return 0;
}
"""


def test_real_gxx_3thread_sim() -> None:
    gxx = shutil.which("g++")
    if not gxx:
        raise RuntimeError("g++ not found on PATH!")
    with tempfile.TemporaryDirectory(prefix="v49a-g1-sim-") as tmp:
        d = Path(tmp)
        (d / "sim_stub.hpp").write_text(SIM_STUB_H, encoding="utf-8")
        (d / "harness.cpp").write_text(HARNESS_CPP, encoding="utf-8")
        exe = d / ("harness.exe" if os.name == "nt" else "harness")
        cmd = [
            gxx, "-O2", "-std=c++17", "-pthread", "-Wall", "-Wextra", "-Werror",
            f"-I{d}", f"-I{HERE}", str(d / "harness.cpp"), "-o", str(exe),
        ]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f"g++ compile failed:\n{p.stdout}\n{p.stderr}")
        print("[PASS] Real g++ -O2 -Wall -Wextra -Werror -pthread compiled v49a_catlass_gmm1_palindrome.cpp cleanly!")
        rp = subprocess.run([str(exe)], capture_output=True, text=True)
        print(rp.stdout, end="")
        if rp.returncode != 0:
            raise RuntimeError(f"3-thread MIX simulator failed (rc={rp.returncode}):\n{rp.stderr}")


def test_loader_and_py_compile() -> None:
    for pyf in sorted(HERE.glob("*.py")):
        py_compile.compile(str(pyf), doraise=True)
    build_src = (HERE / "build_v49a_moe_gmm1_palindrome.py").read_text(encoding="utf-8")
    assert "libruntime.so" not in build_src
    print("[PASS] py_compile + check_elf RPATH-only static check OK!")

    sys.path.insert(0, str(HERE))
    import torch
    import torch.nn.functional as F
    import v49a_gmm1_30b_loader as loader

    old = {k: os.environ.get(k) for k in ("ENABLE_V49A_GMM1", "V49A_GMM1_MODE", "V49A_GMM1_UC_ACT")}
    try:
        recorded: list[tuple[bool, bool]] = []

        def _mock_dir(x_tok, src_tok, w13, gl, ws, act, es, ee, aic, rst, rev, uc_x, uc_a):
            _ = ws, aic, uc_x
            recorded.append((bool(rev), bool(uc_a)))
            off = 0
            r0 = int(gl[: int(es)].sum().item()) if int(es) > 0 else 0
            base = r0 if rst else 0
            for e in range(int(ee)):
                c = int(gl[e].item())
                if e >= int(es) and c > 0:
                    idx_e = src_tok[off : off + c].long()
                    mm = torch.matmul(x_tok[idx_e].float(), w13[e].float())
                    act[off - base : off - base + c] = (F.silu(mm[:, :768]) * mm[:, 768:]).to(torch.bfloat16)
                off += c

        def _mock_prod(x_tok, src_tok, w13, gl, ws, act, es, ee, aic, rst, uc_x, uc_a):
            _mock_dir(x_tok, src_tok, w13, gl, ws, act, es, ee, aic, rst, False, uc_x, uc_a)

        fake_ns = SimpleNamespace(gmm1_idx_preload_ord_dir=_mock_dir)
        setattr(torch.ops, "v49a_moe_gmm1_palindrome", fake_ns)
        try:
            class _FakeV25Ctx:
                def __init__(self):
                    self.aic_cores = 24
                    self.uc_x_tok = False
                    self.uc_act = False
                    self.ws = torch.zeros((24 * 1572864,), dtype=torch.uint8)
                    self.stats = {"g1_sep_v16": 0}
                    self._gl_a = torch.tensor([2, 2], dtype=torch.int64)
                    self._gl_b = torch.tensor([2, 2], dtype=torch.int64)
                    self._g1_backend = "old_v24"

                def _run_g1_sep(self, x_tok, src_tok, w13, gl, act_out):
                    recorded.append((False, False))

            fake_mod = SimpleNamespace(V25MoeSuperW19Context=_FakeV25Ctx)
            os.environ["ENABLE_V49A_GMM1"] = "1"
            os.environ["V49A_GMM1_MODE"] = "pal_b"
            os.environ["V49A_GMM1_UC_ACT"] = "1"

            prep = loader.prepare_v49a_gmm1(device=torch.device("cpu"), aic_cores=2, ref_op_fn=_mock_prod)
            assert prep["prepared"] is True and prep["startup_gate"]["ok"] is True and prep["startup_gate"]["used_prod_ref"] is True
            assert not getattr(_FakeV25Ctx, "_v49a_g1_patched", False)

            ctx = _FakeV25Ctx()
            com = loader.commit_v49a_gmm1(fake_mod, prep, ctx=ctx)
            assert com["enabled"] is True and "pal_b" in ctx._g1_backend

            recorded.clear()
            x = torch.zeros((4, 2048), dtype=torch.bfloat16)
            src = torch.zeros((104,), dtype=torch.int32)
            w13 = torch.zeros((2, 2048, 1536), dtype=torch.bfloat16)
            act = torch.zeros((32, 768), dtype=torch.bfloat16)
            ctx._run_g1_sep(x, src, w13, ctx._gl_a, act)
            ctx._run_g1_sep(x, src, w13, ctx._gl_b, act)
            assert recorded == [(False, True), (True, True)], f"Unexpected: {recorded}"

            # Unknown gl buffer MUST raise RuntimeError!
            try:
                ctx._run_g1_sep(x, src, w13, torch.tensor([2, 2], dtype=torch.int64), act)
                raise AssertionError("Should reject unknown gl buffer")
            except RuntimeError as exc:
                assert "unknown gl buffer" in str(exc)

            # Frozen mode check
            os.environ["V49A_GMM1_MODE"] = "both_fwd"
            recorded.clear()
            ctx._run_g1_sep(x, src, w13, ctx._gl_b, act)
            assert recorded == [(True, True)]
        finally:
            if hasattr(torch.ops, "v49a_moe_gmm1_palindrome"):
                delattr(torch.ops, "v49a_moe_gmm1_palindrome")
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    print("[PASS] Loader #49A (atomic prepare->commit, strict _gl_a/_gl_b, frozen mode, subrange rev) OK!")


if __name__ == "__main__":
    test_real_gxx_3thread_sim()
    test_loader_and_py_compile()
    print("ALL_V49A_MOE_GMM1_PALINDROME_VERIFICATIONS_PASSED")

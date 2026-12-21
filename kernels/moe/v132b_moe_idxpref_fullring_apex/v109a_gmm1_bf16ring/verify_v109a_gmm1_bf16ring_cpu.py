"""Offline CPU Formal & Bit-Exact Verification Suite for Weapon #109A (`v109a_gmm1_bf16ring`).

Verifies with ZERO NPU hardware required:
  1. Static compliance & hygiene audit (zero quantization/vand/V_bf16r/RPATH/`[=]`/bare `assert`).
  2. Real host `g++ -Wall -Wextra -Werror` compilation & execution of the EXACT `v109a_gmm1_bf16ring_dev.cpp`
     (`-DV109A_CPU_SIM=1`) across ALL 3 compile-time arms (`bf16ring_g8`, `bf16ring_g4`, `fp32ring_ctrl`):
     - Strict hardware event tracker (`0` leaks / `0` underflows for ALL `V_MTE2/MTE2_V/MTE3_V/V_MTE3/MTE3_MTE2/MTE2_MTE3/MTE2_S/S_MTE2`)!
     - Strict CrossCore tracker verifying exact `kInReady`, `kInDone`, `kOutReady`, `kOutDone` counts across multi-tile cores (`local_tiles >= 4`)!
     - Dynamic `CrossCoreWaitFlag(kOutReady)` hook feeding exact Cube-produced BF16/FP32 `out_ring` tiles per `(tile, pair)` AND verifying `in_ring_gm` gathered by `GatherTile` matches exact `x_tok_a/b[src_tok_a/b]` (including straddling A/B chunks, `local_rows==0`, empty experts, `rev_experts=0/1`, contiguous `tok_ids` coalescing)!
     - Bit-for-bit `0` differing RAW-INT16 bits check on `act_a` and `act_b`!
  3. Mock 30B loader test of `v109a_30b_loader.py`!
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent


def _strip_cpp_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    src = re.sub(r"//[^\n]*", "", src)
    return src


def run_static_audit() -> None:
    print("[1/3] Running static compliance & hygiene audit...", flush=True)
    required = [
        "v109a_gmm1_bf16ring_launch.h",
        "v109a_gmm1_bf16ring_dev.cpp",
        "v109a_gmm1_bf16ring_host.cpp",
        "build_v109a_gmm1_bf16ring.py",
        "v109a_30b_loader.py",
        "bench_v109a_gmm1_bf16ring_npu.py",
    ]
    for fn in required:
        if not (HERE / fn).is_file():
            raise RuntimeError(f"Missing required file: {HERE / fn}")

    dev_src = _strip_cpp_comments((HERE / "v109a_gmm1_bf16ring_dev.cpp").read_text(encoding="utf-8"))
    host_src = _strip_cpp_comments((HERE / "v109a_gmm1_bf16ring_host.cpp").read_text(encoding="utf-8"))
    loader_src = (HERE / "v109a_30b_loader.py").read_text(encoding="utf-8")

    for bad in ("vand", "V_bf16r", "quant", "int8", "fp8", "RPATH", "RUNPATH"):
        if re.search(rf"\b{re.escape(bad)}\b", dev_src, flags=re.I):
            raise RuntimeError(f"Forbidden token {bad!r} in device code")
    if "[=]" in host_src:
        raise RuntimeError("Forbidden `[=]` capture in host OpCommand::RunOpApi")
    if re.search(r"^\s*assert\b", loader_src, flags=re.M):
        raise RuntimeError("Forbidden bare `assert` in v109a_30b_loader.py")
    for sym in ("gmm1_bf16ring_g8", "gmm1_bf16ring_g4", "gmm1_fp32ring_ctrl", "workspace_bytes", "workspace_bytes_bf16"):
        if f'"{sym}"' not in host_src and f'"{sym}(' not in host_src:
            raise RuntimeError(f"Missing TORCH_LIBRARY symbol {sym!r}")
    print("  [PASS] Static compliance & hygiene audit OK!", flush=True)


CPU_SIM_HARNESS = r'''
#define V109A_CPU_SIM 1
#define __DAV_C220_VEC__ 1
#define __aicore__
#define __global__
#define __gm__
#define KERNEL_TASK_TYPE_DEFAULT(x) do { (void)(x); } while (0)
#define KERNEL_TYPE_MIX_AIC_1_2 0

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using GM_ADDR = uint8_t*;
using event_t = int32_t;

constexpr event_t EVENT_ID0 = 0;
constexpr event_t EVENT_ID1 = 1;
constexpr event_t EVENT_ID2 = 2;
constexpr event_t EVENT_ID3 = 3;
constexpr event_t EVENT_ID4 = 4;
constexpr event_t EVENT_ID5 = 5;
constexpr event_t EVENT_ID6 = 6;
constexpr event_t EVENT_ID7 = 7;

namespace AscendC {

struct bfloat16_t {
    uint16_t bits;
    bfloat16_t() : bits(0) {}
    explicit bfloat16_t(uint16_t b) : bits(b) {}
};

inline float bf16_to_f32(bfloat16_t v)
{
    uint32_t u = static_cast<uint32_t>(v.bits) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline bfloat16_t f32_to_bf16_rne(float f)
{
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(uint32_t));
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) return bfloat16_t(static_cast<uint16_t>((u >> 16u) | 0x0040u));
        return bfloat16_t(static_cast<uint16_t>(u >> 16u));
    }
    uint32_t lsb = (u >> 16u) & 1u;
    return bfloat16_t(static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16u));
}

enum class QuePosition { VECCALC };
enum class RoundMode { CAST_NONE, CAST_RINT };
enum class HardEvent { V_MTE2, MTE2_V, S_MTE2, MTE2_S, V_MTE3, MTE3_V, MTE2_MTE3, MTE3_MTE2 };
enum class CacheLine { SINGLE_CACHE_LINE };
enum class DcciDst { CACHELINE_OUT };
constexpr int PIPE_V = 0;
constexpr int PIPE_MTE2 = 1;
constexpr int PIPE_MTE3 = 2;
constexpr int PIPE_ALL = 3;

struct DataCopyParams {
    uint16_t blockCount, blockLen, srcStride, dstStride;
    DataCopyParams(uint16_t a, uint16_t b, uint16_t c, uint16_t d)
        : blockCount(a), blockLen(b), srcStride(c), dstStride(d) {}
};

struct DataCopyExtParams {
    uint16_t blockCount;
    uint32_t blockLen, srcStride, dstStride, rsv;
};

template <typename T>
struct DataCopyPadExtParams {};

struct SimState {
    uint32_t block_idx = 0;
    uint32_t sub_idx = 0;
    uint32_t sub_num = 2;
    uint32_t ub_allocated = 0;
    std::map<std::pair<int, int>, int> ev_cnt;
    int cc_wait[8] = {0};
    int cc_set[8] = {0};
    uint64_t coalesced_gathers = 0;
    std::function<void(uint16_t)> on_wait_cc;
    std::function<void(uint16_t)> on_set_cc;
};

static SimState g_sim;

inline void SetSyncBaseAddr(uint64_t) {}
inline uint32_t GetBlockIdx() { return g_sim.block_idx; }
inline uint32_t GetSubBlockIdx() { return g_sim.sub_idx; }
inline uint32_t GetSubBlockNum() { return g_sim.sub_num; }

template <HardEvent EV>
inline void SetFlag(event_t id)
{
    auto key = std::make_pair(static_cast<int>(EV), static_cast<int>(id));
    g_sim.ev_cnt[key] += 1;
}

template <HardEvent EV>
inline void WaitFlag(event_t id)
{
    auto key = std::make_pair(static_cast<int>(EV), static_cast<int>(id));
    if (g_sim.ev_cnt[key] <= 0) {
        throw std::runtime_error("Event underflow ev=" + std::to_string(static_cast<int>(EV)) + " id=" + std::to_string(id));
    }
    g_sim.ev_cnt[key] -= 1;
}

template <int PIPE>
inline void PipeBarrier() {}

inline void CrossCoreWaitFlag(uint16_t flag)
{
    if (flag >= 8u) throw std::runtime_error("Bad CrossCoreWaitFlag");
    g_sim.cc_wait[flag] += 1;
    if (g_sim.on_wait_cc) g_sim.on_wait_cc(flag);
}

template <uint8_t PEER, int PIPE>
inline void CrossCoreSetFlag(uint16_t flag)
{
    if (flag >= 8u) throw std::runtime_error("Bad CrossCoreSetFlag");
    g_sim.cc_set[flag] += 1;
    if (g_sim.on_set_cc) g_sim.on_set_cc(flag);
}

template <typename T>
struct GlobalTensor {
    T* ptr = nullptr;
    uint64_t len = 0;
    void SetGlobalBuffer(T* p, uint64_t n = 0x7FFFFFFFull) { ptr = p; len = n; }
    GlobalTensor<T> operator[](uint64_t off) const {
        if (off > len) throw std::runtime_error("GlobalTensor OOB");
        GlobalTensor<T> r; r.ptr = ptr + off; r.len = len - off; return r;
    }
    T GetValue(uint64_t idx) const {
        if (idx >= len) throw std::runtime_error("GlobalTensor::GetValue OOB");
        return ptr[idx];
    }
};

template <typename T, CacheLine, DcciDst>
inline void DataCacheCleanAndInvalid(GlobalTensor<T>) {}

template <typename T>
struct LocalTensor {
    uint8_t* raw = nullptr;
    size_t nbytes = 0;
    size_t byte_off = 0;
    T* ptr() const { return reinterpret_cast<T*>(raw + byte_off); }
    size_t elem_cap() const { return (nbytes - byte_off) / sizeof(T); }
    LocalTensor<T> operator[](uint64_t off) const {
        size_t bo = byte_off + static_cast<size_t>(off) * sizeof(T);
        if (bo > nbytes) throw std::runtime_error("LocalTensor OOB");
        LocalTensor<T> r; r.raw = raw; r.nbytes = nbytes; r.byte_off = bo; return r;
    }
    T GetValue(uint64_t idx) const {
        if (idx >= elem_cap()) throw std::runtime_error("LocalTensor::GetValue OOB");
        return ptr()[idx];
    }
};

template <QuePosition Q>
struct TBuf {
    std::vector<uint8_t> mem;
    template <typename T>
    LocalTensor<T> Get() {
        LocalTensor<T> t; t.raw = mem.data(); t.nbytes = mem.size(); t.byte_off = 0; return t;
    }
};

struct TPipe {
    template <QuePosition Q>
    void InitBuffer(TBuf<Q>& b, uint32_t bytes) {
        if ((bytes % 32u) != 0u) throw std::runtime_error("TBuf not 32B aligned");
        b.mem.assign(bytes, 0u);
        g_sim.ub_allocated += bytes;
        if (g_sim.ub_allocated > 196608u) throw std::runtime_error("UB > 192 KiB");
    }
};

template <typename T>
inline void DataCopy(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t cnt)
{
    if (cnt > dst.elem_cap() || cnt > src.len) throw std::runtime_error("DataCopy GM->UB OOB");
    if (((cnt * sizeof(T)) % 32u) != 0u) throw std::runtime_error("DataCopy GM->UB not 32B aligned");
    std::memcpy(dst.ptr(), src.ptr, static_cast<size_t>(cnt) * sizeof(T));
    if (sizeof(T) == 2 && cnt > 2048u) g_sim.coalesced_gathers += 1;
}

template <typename T>
inline void DataCopy(GlobalTensor<T> dst, LocalTensor<T> src, uint32_t cnt)
{
    if (cnt > dst.len || cnt > src.elem_cap()) throw std::runtime_error("DataCopy UB->GM OOB");
    if (((cnt * sizeof(T)) % 32u) != 0u) throw std::runtime_error("DataCopy UB->GM not 32B aligned");
    std::memcpy(dst.ptr, src.ptr(), static_cast<size_t>(cnt) * sizeof(T));
}

template <typename T>
inline void DataCopy(GlobalTensor<T> dst, LocalTensor<T> src, DataCopyParams p)
{
    const size_t blk_elems = (static_cast<size_t>(p.blockLen) * 32u) / sizeof(T);
    const size_t src_step = blk_elems + (static_cast<size_t>(p.srcStride) * 32u) / sizeof(T);
    const size_t dst_step = blk_elems + (static_cast<size_t>(p.dstStride) * 32u) / sizeof(T);
    for (uint16_t b = 0; b < p.blockCount; ++b) {
        if (b * src_step + blk_elems > src.elem_cap() || b * dst_step + blk_elems > dst.len) {
            throw std::runtime_error("Strided DataCopy UB->GM OOB");
        }
        std::memcpy(dst.ptr + b * dst_step, src.ptr() + b * src_step, blk_elems * sizeof(T));
    }
}

template <typename T>
inline void DataCopyPad(LocalTensor<T> dst, GlobalTensor<T> src, DataCopyExtParams ext, DataCopyPadExtParams<T>)
{
    size_t cnt = ext.blockLen / sizeof(T);
    if (cnt > dst.elem_cap() || cnt > src.len) throw std::runtime_error("DataCopyPad OOB");
    std::memcpy(dst.ptr(), src.ptr, ext.blockLen);
}

inline void Cast(LocalTensor<float> dst, LocalTensor<bfloat16_t> src, RoundMode, uint32_t cnt)
{
    if (cnt > dst.elem_cap() || cnt > src.elem_cap()) throw std::runtime_error("Cast bf16->f32 OOB");
    float* d = dst.ptr(); const bfloat16_t* s = src.ptr();
    for (uint32_t i = 0; i < cnt; ++i) d[i] = bf16_to_f32(s[i]);
}

inline void Cast(LocalTensor<bfloat16_t> dst, LocalTensor<float> src, RoundMode, uint32_t cnt)
{
    if (cnt > dst.elem_cap() || cnt > src.elem_cap()) throw std::runtime_error("Cast f32->bf16 OOB");
    bfloat16_t* d = dst.ptr(); const float* s = src.ptr();
    for (uint32_t i = 0; i < cnt; ++i) d[i] = f32_to_bf16_rne(s[i]);
}

inline void Muls(LocalTensor<float> dst, LocalTensor<float> a, float s, uint32_t cnt)
{
    float* d = dst.ptr(); const float* x = a.ptr();
    for (uint32_t i = 0; i < cnt; ++i) d[i] = x[i] * s;
}

inline void Exp(LocalTensor<float> dst, LocalTensor<float> a, uint32_t cnt)
{
    float* d = dst.ptr(); const float* x = a.ptr();
    for (uint32_t i = 0; i < cnt; ++i) d[i] = std::exp(x[i]);
}

inline void Adds(LocalTensor<float> dst, LocalTensor<float> a, float s, uint32_t cnt)
{
    float* d = dst.ptr(); const float* x = a.ptr();
    for (uint32_t i = 0; i < cnt; ++i) d[i] = x[i] + s;
}

inline void Div(LocalTensor<float> dst, LocalTensor<float> a, LocalTensor<float> b, uint32_t cnt)
{
    float* d = dst.ptr(); const float* x = a.ptr(); const float* y = b.ptr();
    for (uint32_t i = 0; i < cnt; ++i) d[i] = x[i] / y[i];
}

inline void Mul(LocalTensor<float> dst, LocalTensor<float> a, LocalTensor<float> b, uint32_t cnt)
{
    float* d = dst.ptr(); const float* x = a.ptr(); const float* y = b.ptr();
    for (uint32_t i = 0; i < cnt; ++i) d[i] = x[i] * y[i];
}

} // namespace AscendC

#include "v109a_gmm1_bf16ring_dev.cpp"

namespace {

using AscendC::bfloat16_t;
using AscendC::bf16_to_f32;
using AscendC::f32_to_bf16_rne;

void run_case(uint32_t aic, uint32_t rev_experts, uint32_t seed)
{
    constexpr uint32_t num_e = 16u;
    constexpr uint32_t n_tok = 97u; // odd token count
    constexpr uint32_t m_cap = 8u * n_tok;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);

    std::vector<bfloat16_t> x_a(n_tok * v109a_g1::kK1), x_b(n_tok * v109a_g1::kK1);
    for (auto& v : x_a) v = f32_to_bf16_rne(dist(rng));
    for (auto& v : x_b) v = f32_to_bf16_rne(dist(rng));

    // Expert counts: empty (0), tiny (1), partial (<64), straddling (~195), multi-tile (~330)!
    std::vector<int64_t> gl_a(num_e), gl_b(num_e);
    uint32_t sum_a = 0, sum_b = 0;
    const uint32_t pat_a[num_e] = {0, 1, 17, 63, 64, 65, 95, 130, 0, 5, 48, 70, 33, 19, 12, 31};
    const uint32_t pat_b[num_e] = {0, 0, 13, 70, 64, 66, 99, 150, 7, 1, 55, 73, 41, 22, 18, 29};
    for (uint32_t e = 0; e < num_e; ++e) {
        gl_a[e] = pat_a[e];
        gl_b[e] = pat_b[e];
        sum_a += pat_a[e];
        sum_b += pat_b[e];
    }

    std::vector<int32_t> src_a(m_cap + v109a_g1::kSrcTokPad, 0), src_b(m_cap + v109a_g1::kSrcTokPad, 0);
    // Deliberately include consecutive token runs (to exercise coalescing!) + random token ids
    for (uint32_t i = 0; i < sum_a; ++i) src_a[i] = static_cast<int32_t>((i % 7 < 4) ? (i % n_tok) : (rng() % n_tok));
    for (uint32_t i = 0; i < sum_b; ++i) src_b[i] = static_cast<int32_t>((i % 5 < 3) ? (i % n_tok) : (rng() % n_tok));

    // Synthetic linear-like Cube oracle per (expert, col): Deterministic function of gathered x_tile row!
    // Verifies BOTH GatherTile correctness AND ProcessPair SwiGLU bit-exactness!
    v109a_g1::MoeG1DualSrcSchedule sched;
    sched.BuildFromCounts(gl_a.data(), gl_b.data(), 0u, num_e, m_cap, m_cap, 0u, 0u, rev_experts);

    const size_t ws_per_core = kOutRingBytesPerCoreCur + v109a_g1::kInRingBytesPerCore;
    std::vector<uint8_t> ws(static_cast<size_t>(aic) * ws_per_core, 0u);
    std::vector<bfloat16_t> act_a(m_cap * v109a_g1::kHidden, bfloat16_t(0x7FC0u));
    std::vector<bfloat16_t> act_b(m_cap * v109a_g1::kHidden, bfloat16_t(0x7FC0u));

    auto cube_val = [](const bfloat16_t* x_row, uint32_t expert, uint32_t col, bool is_up) -> float {
        float v0 = bf16_to_f32(x_row[(col * 3u + expert * 7u) % v109a_g1::kK1]);
        float v1 = bf16_to_f32(x_row[(col * 5u + expert * 11u + 13u) % v109a_g1::kK1]);
        float s = is_up ? (0.75f * v0 - 0.5f * v1) : (0.5f * v0 + 0.75f * v1);
        return s + (is_up ? 0.125f : -0.125f);
    };

    uint64_t total_coalesced = 0;
    for (uint32_t core = 0; core < aic; ++core) {
        if (core >= sched.total_tiles) continue;
        const uint32_t local_tiles = (sched.total_tiles - 1u - core) / aic + 1u;
        const uint64_t out_ring_total_bytes = static_cast<uint64_t>(aic) * kOutRingBytesPerCoreCur;
        OutRingElem* core_out_ring = reinterpret_cast<OutRingElem*>(ws.data()) + static_cast<uint64_t>(core) * v109a_g1::kOutRingElemsPerCore;
        bfloat16_t* core_in_ring = reinterpret_cast<bfloat16_t*>(ws.data() + out_ring_total_bytes) + static_cast<uint64_t>(core) * v109a_g1::kInRingElemsPerCore;

        for (uint32_t lane = 0; lane < 2u; ++lane) {
            AscendC::g_sim = AscendC::SimState{};
            AscendC::g_sim.block_idx = core * 2u + lane;
            AscendC::g_sim.sub_idx = lane;
            AscendC::g_sim.sub_num = 2u;

            uint32_t sim_tile = 0u;
            uint32_t sim_pair = 0u;
            uint32_t sim_cur_idx = 0u;
            AscendC::g_sim.on_wait_cc = [&](uint16_t flag) {
                if (flag < 2u) {
                    // kOutReady + out_slot: simulate Cube computing Gate & Up from gathered in_ring_gm!
                    const uint32_t g = core + sim_tile * aic;
                    sim_cur_idx = sched.AdvanceExpertIdx(sim_cur_idx, g);
                    const uint32_t expert = sched.exp_id[sim_cur_idx];
                    const uint32_t local_t = g - sched.exp_tile_off[sim_cur_idx];
                    const uint32_t m_off = local_t * v109a_g1::kM;
                    const uint32_t actual_m = v109a_g1::MinU32(v109a_g1::kM, sched.exp_cnt_tot[sim_cur_idx] - m_off);
                    const uint32_t lane_off = lane * kVecRows;
                    const uint32_t local_rows = (actual_m > lane_off) ? v109a_g1::MinU32(actual_m - lane_off, kVecRows) : 0u;
                    const uint16_t in_slot = static_cast<uint16_t>(sim_tile & 1u);
                    const uint32_t slot_off = static_cast<uint32_t>(flag) * 2u * v109a_g1::kTileElems;
                    const uint32_t col_base = sim_pair * v109a_g1::kN;

                    for (uint32_t r = 0; r < local_rows; ++r) {
                        const bfloat16_t* x_row = core_in_ring
                            + static_cast<uint64_t>(in_slot) * v109a_g1::kInSlotElems
                            + static_cast<uint64_t>(lane_off + r) * v109a_g1::kK1;
                        for (uint32_t c = 0; c < v109a_g1::kN; ++c) {
                            float ga = cube_val(x_row, expert, col_base + c, false);
                            float gb = cube_val(x_row, expert, col_base + c, true);
                            size_t idx_g = slot_off + (lane_off + r) * v109a_g1::kN + c;
                            size_t idx_u = idx_g + v109a_g1::kTileElems;
#if V109A_OUT_RING_BF16 == 1
                            core_out_ring[idx_g] = f32_to_bf16_rne(ga);
                            core_out_ring[idx_u] = f32_to_bf16_rne(gb);
#else
                            core_out_ring[idx_g] = ga;
                            core_out_ring[idx_u] = gb;
#endif
                        }
                    }
                    ++sim_pair;
                    if (sim_pair == v109a_g1::kPairs) {
                        sim_pair = 0u;
                        ++sim_tile;
                    }
                }
            };

            V109A_KERNEL_NAME(
                0u,
                reinterpret_cast<GM_ADDR>(x_a.data()),
                reinterpret_cast<GM_ADDR>(src_a.data()),
                reinterpret_cast<GM_ADDR>(gl_a.data()),
                reinterpret_cast<GM_ADDR>(x_b.data()),
                reinterpret_cast<GM_ADDR>(src_b.data()),
                reinterpret_cast<GM_ADDR>(gl_b.data()),
                nullptr,
                reinterpret_cast<GM_ADDR>(ws.data()),
                reinterpret_cast<GM_ADDR>(act_a.data()),
                reinterpret_cast<GM_ADDR>(act_b.data()),
                n_tok, m_cap, m_cap,
                n_tok, m_cap, m_cap,
                num_e, 0u, num_e, aic, 0u, 0u, rev_experts);

            for (const auto& kv : AscendC::g_sim.ev_cnt) {
                if (kv.second != 0) {
                    throw std::runtime_error("Event leak ev=" + std::to_string(kv.first.first) + " id=" + std::to_string(kv.first.second));
                }
            }
            const int exp_pairs = static_cast<int>(local_tiles * v109a_g1::kPairs);
            const int tot_out_wait = AscendC::g_sim.cc_wait[0] + AscendC::g_sim.cc_wait[1];
            const int tot_out_done = AscendC::g_sim.cc_set[2] + AscendC::g_sim.cc_set[3];
            const int tot_in_ready = AscendC::g_sim.cc_set[4] + AscendC::g_sim.cc_set[5];
            const int tot_in_done_w = AscendC::g_sim.cc_wait[6] + AscendC::g_sim.cc_wait[7];
            const int exp_in_done = (local_tiles > 2u) ? static_cast<int>(local_tiles - 2u) : 0;
            if (tot_out_wait != exp_pairs || tot_out_done != exp_pairs ||
                tot_in_ready != static_cast<int>(local_tiles) || tot_in_done_w != exp_in_done) {
                throw std::runtime_error("CrossCore count mismatch");
            }
            total_coalesced += AscendC::g_sim.coalesced_gathers;
        }
    }

    // Verify EVERY single row of act_a[0..sum_a-1] and act_b[0..sum_b-1] bit-for-bit!
    uint64_t diff_a = 0, diff_b = 0;
    for (uint32_t i = 0; i < sched.n_grp; ++i) {
        const uint32_t expert = sched.exp_id[i];
        const uint32_t ra0 = sched.exp_row_off_a[i];
        const uint32_t ca = sched.exp_cnt_a[i];
        const uint32_t rb0 = sched.exp_row_off_b[i];
        const uint32_t cb = sched.exp_cnt_b[i];
        for (uint32_t r = 0; r < ca; ++r) {
            const uint32_t tid = static_cast<uint32_t>(src_a[ra0 + r]);
            const bfloat16_t* x_row = x_a.data() + static_cast<size_t>(tid) * v109a_g1::kK1;
            for (uint32_t c = 0; c < v109a_g1::kHidden; ++c) {
                float ga = cube_val(x_row, expert, c, false);
                float gb = cube_val(x_row, expert, c, true);
#if V109A_OUT_RING_BF16 == 1
                ga = bf16_to_f32(f32_to_bf16_rne(ga));
                gb = bf16_to_f32(f32_to_bf16_rne(gb));
#endif
                float y = (ga / (1.0f + std::exp(-ga))) * gb;
                if (act_a[(ra0 + r) * v109a_g1::kHidden + c].bits != f32_to_bf16_rne(y).bits) ++diff_a;
            }
        }
        for (uint32_t r = 0; r < cb; ++r) {
            const uint32_t tid = static_cast<uint32_t>(src_b[rb0 + r]);
            const bfloat16_t* x_row = x_b.data() + static_cast<size_t>(tid) * v109a_g1::kK1;
            for (uint32_t c = 0; c < v109a_g1::kHidden; ++c) {
                float ga = cube_val(x_row, expert, c, false);
                float gb = cube_val(x_row, expert, c, true);
#if V109A_OUT_RING_BF16 == 1
                ga = bf16_to_f32(f32_to_bf16_rne(ga));
                gb = bf16_to_f32(f32_to_bf16_rne(gb));
#endif
                float y = (ga / (1.0f + std::exp(-ga))) * gb;
                if (act_b[(rb0 + r) * v109a_g1::kHidden + c].bits != f32_to_bf16_rne(y).bits) ++diff_b;
            }
        }
    }
    if (diff_a != 0 || diff_b != 0) {
        std::fprintf(stderr, "FAIL aic=%u rev=%u diff_a=%llu diff_b=%llu\n",
            aic, rev_experts, (unsigned long long)diff_a, (unsigned long long)diff_b);
        std::exit(1);
    }
    std::printf("  [PASS] arm=(bf16=%d,g=%d) aic=%u rev=%u tiles=%u raw_diff=0/0 coalesced=%llu ALL_EVENTS_DRAINED\n",
        V109A_OUT_RING_BF16, V109A_GATHER_BATCH, aic, rev_experts, sched.total_tiles, (unsigned long long)total_coalesced);
}

} // namespace

int main()
{
    run_case(4,  1, 10910); // small aic -> exercises local_tiles >= 5 (multiple kInDone cycles!)
    run_case(20, 1, 10911); // 20-AIC production config, rev_experts=1
    run_case(24, 0, 10912); // 24-AIC Judge config, rev_experts=0
    std::printf("CPU_SIM_V109A_OK\n");
    return 0;
}
'''


def run_cpp_sim() -> None:
    print("[2/3] Compiling & running 3x g++ host simulations of exact v109a_gmm1_bf16ring_dev.cpp...", flush=True)
    gxx = shutil.which("g++")
    if not gxx:
        raise RuntimeError("g++ not found on PATH")
    arms = [
        ("bf16ring_g8",      1, 8, 0),
        ("bf16ring_g4",      1, 4, 0),
        ("fp32ring_ctrl",    0, 4, 0),
        ("bf16ring_g4_idxp", 1, 4, 1),
        ("bf16ring_g8_idxp", 1, 8, 1),
    ]
    with tempfile.TemporaryDirectory(prefix="v109a_cpu_sim_") as tmp:
        d = Path(tmp)
        harness = d / "sim_main.cpp"
        harness.write_text(CPU_SIM_HARNESS, encoding="utf-8")
        for name, is_bf16, gb, idxp in arms:
            exe = d / (f"sim_{name}.exe" if sys.platform == "win32" else f"sim_{name}")
            cmd = [
                gxx, "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                f"-I{HERE}",
                f"-DV109A_OUT_RING_BF16={is_bf16}",
                f"-DV109A_GATHER_BATCH={gb}",
                "-DV109A_EARLY_INDONE=1",
                f"-DV132B_IDX_PREFETCH={idxp}",
                str(harness), "-o", str(exe),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"g++ compile failed for {name}:\n{proc.stdout}\n{proc.stderr}")
            run_p = subprocess.run([str(exe)], capture_output=True, text=True)
            if run_p.returncode != 0 or "CPU_SIM_V109A_OK" not in run_p.stdout:
                raise RuntimeError(f"sim execution failed for {name}:\n{run_p.stdout}\n{run_p.stderr}")
            for line in run_p.stdout.strip().splitlines():
                print(line, flush=True)


def run_mock_loader_test() -> None:
    print("[3/3] Testing v109a_30b_loader.py parity gate & zero-patch hot-swap...", flush=True)
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, str(HERE))
    import v109a_30b_loader as loader

    def _ref_gmm1(x_a, src_a, gl_a, x_b, src_b, gl_b, w13, act_a, act_b, bf16_ring: bool):
        off_a = 0
        off_b = 0
        for e in range(int(w13.shape[0])):
            ca = int(gl_a[e].item())
            cb = int(gl_b[e].item())
            we = w13[e].float()
            if ca > 0:
                xa = x_a.index_select(0, src_a[off_a : off_a + ca].to(torch.long)).float()
                gu = xa @ we
                if bf16_ring:
                    gu = gu.to(torch.bfloat16).float()
                act_a[off_a : off_a + ca] = (F.silu(gu[:, :768]) * gu[:, 768:]).to(torch.bfloat16)
                off_a += ca
            if cb > 0:
                xb = x_b.index_select(0, src_b[off_b : off_b + cb].to(torch.long)).float()
                gu = xb @ we
                if bf16_ring:
                    gu = gu.to(torch.bfloat16).float()
                act_b[off_b : off_b + cb] = (F.silu(gu[:, :768]) * gu[:, 768:]).to(torch.bfloat16)
                off_b += cb

    class MockOps109a:
        def workspace_bytes(self, aic): return int(aic) * 1572864
        def workspace_bytes_bf16(self, aic): return int(aic) * 1310720
        def gmm1_bf16ring_g8(self, xa, sa, gla, xb, sb, glb, w13, ws, aa, ab, *rest):
            _ = ws, rest
            _ref_gmm1(xa, sa, gla, xb, sb, glb, w13, aa, ab, True)
        def gmm1_fp32ring_ctrl(self, xa, sa, gla, xb, sb, glb, w13, ws, aa, ab, *rest):
            _ = ws, rest
            _ref_gmm1(xa, sa, gla, xb, sb, glb, w13, aa, ab, False)

    def _prior_v60(xa, sa, gla, xb, sb, glb, w13, ws, aa, ab, *rest):
        _ = ws, rest
        _ref_gmm1(xa, sa, gla, xb, sb, glb, w13, aa, ab, False)

    w13 = (torch.randn((8, 2048, 1536)) * 0.04).to(torch.bfloat16).contiguous()
    blk0 = SimpleNamespace(ffn=SimpleNamespace(_ascend_w13_t=w13))
    moe = SimpleNamespace(
        g1_mode="merged_v60",
        aic_cores=20,
        ws=torch.empty((20 * 1572864,), dtype=torch.uint8),
        _g1_op=_prior_v60,
        _g1_backend="v60_gmm1_dualsrc_merged_m.gmm1_dualsrc_merged",
    )
    engine = SimpleNamespace(
        rank=0,
        device=torch.device("cpu"),
        transformer=SimpleNamespace(blocks=[blk0]),
        _v18_moe=moe,
        _sync_bool_and=lambda ok: bool(ok),
    )

    ok_g8 = loader.maybe_activate_v109a_gmm1_bf16ring(engine, arm="bf16ring_g8", ops_override=MockOps109a())
    if not ok_g8 or moe._g1_backend != "v109a_gmm1_bf16ring.gmm1_bf16ring_g8":
        raise RuntimeError(f"bf16ring_g8 activation failed: ok={ok_g8}, backend={moe._g1_backend}")

    moe._g1_op = _prior_v60
    ok_ctrl = loader.maybe_activate_v109a_gmm1_bf16ring(engine, arm="fp32ring_ctrl", ops_override=MockOps109a())
    if not ok_ctrl or moe._g1_backend != "v109a_gmm1_bf16ring.gmm1_fp32ring_ctrl":
        raise RuntimeError(f"fp32ring_ctrl activation failed: ok={ok_ctrl}, backend={moe._g1_backend}")

    print("  [PASS] Mock 30B loader & parity gate OK!", flush=True)


def main() -> int:
    run_static_audit()
    run_cpp_sim()
    run_mock_loader_test()
    print("\nALL_V109A_GMM1_BF16RING_CPU_VERIFICATIONS_PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

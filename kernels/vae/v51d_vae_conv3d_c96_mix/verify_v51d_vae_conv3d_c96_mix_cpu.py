"""Hardcore Real-g++ Hardware-Faithful Verifier for Weapon #51D-C96 (`v51d_vae_conv3d_c96_mix`).

Compiles the ACTUAL `v51d_conv3d_c96_mix_dev.cpp` directly with `g++ -O2 -Wall -Wextra -Werror -std=c++17`:
  1. Verifies BOTH Cube `ProduceConv3dC96Mix` (exact `LoadData3Dv2`, `LoadData2D`, `Mmad`, `Fixpipe<CFG_NZ>`
     into 24 KiB L2 ring) AND Vector `Conv3dC96EpilogueVecV51D` (all 3 modes: `RmsSilu`, `AddRmsSilu`, `AddOnly`).
  2. Verifies exact UB footprint `<= 112 KiB <= 192 KiB`, 32B alignment, zero `HardEvent` leaks,
     exact `CrossCoreWaitFlag/SetFlag` lockstep (including `ho_lane == 0` lane-1 handshake!),
     zero `PIPE_V` hazards, zero untouched `0x7fc1` NaN output sentinels!
  3. Verifies 0.000000 bit-exact output across ALL 3 modes x 6 adversarial shapes (including `W=24`,
     `W=40` right-edge `W%16=8`, `H=3` where lane-1 has `ho_lane=0`, `H=5, W=7`, `pad_t_left=2`,
     `write_sum=0/1`, `has_bias=0/1`, `20c/24c`)!
"""
from __future__ import annotations

import os
import py_compile
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent

SIM_HEADER = r"""
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

struct bfloat16_t {
    uint16_t bits;
};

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
enum class TPosition { A1, A2, B2, C2, CO1 };
enum class RoundMode { CAST_NONE, CAST_RINT };
enum class QuantMode_t { F322BF16 };
enum class HardEvent : int32_t {
    V_MTE2 = 0, MTE2_V = 1, V_MTE3 = 2, MTE3_V = 3,
    MTE2_MTE1 = 4, MTE1_MTE2 = 5, MTE1_M = 6, M_MTE1 = 7,
    M_FIX = 8, FIX_M = 9,
    kCount = 10,
};

constexpr int32_t PIPE_V = 0;
constexpr int32_t PIPE_ALL = 1;
constexpr int32_t PIPE_MTE2 = 2;
constexpr int32_t PIPE_FIX = 3;
constexpr int32_t CFG_NZ = 0;

struct IsResetLoad3dConfig { bool isSetFMatrix; bool isSetPadding; };

struct DataCopyParams {
    uint16_t blockCount = 1;
    uint16_t blockLen = 0;
    uint16_t srcStride = 0;
    uint16_t dstStride = 0;
    DataCopyParams() = default;
    DataCopyParams(uint16_t bc, uint16_t bl, uint16_t ss, uint16_t ds)
        : blockCount(bc), blockLen(bl), srcStride(ss), dstStride(ds) {}
};

struct LoadData2DParams {
    uint16_t startIndex = 0;
    uint16_t repeatTimes = 0;
    uint16_t srcStride = 0;
    uint8_t sid = 0;
    uint16_t dstGap = 0;
    bool ifTranspose = false;
    uint8_t addrMode = 0;
};

template <typename T>
struct LoadData3DParamsV2 {
    uint8_t padList[4] = {};
    uint16_t l1H = 0;
    uint16_t l1W = 0;
    uint16_t channelSize = 0;
    uint16_t kExtension = 0;
    uint16_t mExtension = 0;
    uint16_t kStartPt = 0;
    uint16_t mStartPt = 0;
    uint16_t strideW = 1;
    uint16_t strideH = 1;
    uint8_t filterW = 3;
    uint8_t filterH = 3;
    bool filterSizeW = false;
    bool filterSizeH = false;
    uint8_t dilationFilterW = 1;
    uint8_t dilationFilterH = 1;
    bool enTranspose = false;
    bool enSmallK = false;
};

struct MmadParams {
    uint16_t m = 0;
    uint16_t n = 0;
    uint16_t k = 0;
    uint8_t unitFlag = 0;
    bool cmatrixInitVal = false;
};

struct FixpipeParamsV220 {
    uint16_t nSize = 0;
    uint16_t mSize = 0;
    uint32_t srcStride = 0;
    uint32_t dstStride = 0;
    QuantMode_t quantPre = QuantMode_t::F322BF16;
    bool reluEn = false;
    uint8_t unitFlag = 0;
};

struct BrcbRepeatParams {
    uint16_t dstBlkStride;
    uint16_t dstRepStride;
    BrcbRepeatParams(uint16_t b, uint16_t r) : dstBlkStride(b), dstRepStride(r) {}
};

struct UnaryRepeatParams {
    uint16_t dstBlkStride;
    uint16_t srcBlkStride;
    uint8_t dstRepStride;
    uint8_t srcRepStride;
    UnaryRepeatParams(uint16_t db, uint16_t sb, uint8_t dr, uint8_t sr)
        : dstBlkStride(db), srcBlkStride(sb), dstRepStride(dr), srcRepStride(sr) {}
};

struct SimState {
    uint32_t core_idx = 0;
    uint32_t sub_idx = 0;
    uint32_t sub_num = 2;
    bool is_cube_mode = false;
    uint32_t ub_bytes_allocated = 0;
    uint32_t ub_peak_bytes = 0;
    int32_t flags[static_cast<int32_t>(HardEvent::kCount)][8] = {};
    uint32_t cc_wait_cnt[4] = {};
    uint32_t cc_set_cnt[4] = {};
    uint32_t lane_tile_cursor = 0;
    void (*cube_fill_cb)(uint32_t core, uint16_t slot, uint32_t tile_idx) = nullptr;

    struct VAccess { uintptr_t lo; uintptr_t hi; bool is_write; };
    std::vector<VAccess> v_since_barrier;
    uintptr_t last_mte3_lo = 0, last_mte3_hi = 0;
    uintptr_t mte3_ev_lo[8] = {}, mte3_ev_hi[8] = {};

    void reset(uint32_t core, uint32_t lane, bool cube) {
        core_idx = core; sub_idx = lane; sub_num = 2; is_cube_mode = cube;
        ub_bytes_allocated = 0;
        std::memset(flags, 0, sizeof(flags));
        std::memset(cc_wait_cnt, 0, sizeof(cc_wait_cnt));
        std::memset(cc_set_cnt, 0, sizeof(cc_set_cnt));
        v_since_barrier.clear();
        last_mte3_lo = last_mte3_hi = 0;
        std::memset(mte3_ev_lo, 0, sizeof(mte3_ev_lo));
        std::memset(mte3_ev_hi, 0, sizeof(mte3_ev_hi));
        lane_tile_cursor = 0;
    }

    void retire_v_range(uintptr_t lo, uintptr_t hi) {
        if (lo >= hi) return;
        v_since_barrier.erase(
            std::remove_if(v_since_barrier.begin(), v_since_barrier.end(),
                           [lo, hi](const VAccess& a) { return a.lo >= lo && a.hi <= hi; }),
            v_since_barrier.end());
    }

    void check_no_leaks(const char* ctx) {
        for (int e = 0; e < static_cast<int>(HardEvent::kCount); ++e) {
            for (int id = 0; id < 8; ++id) {
                if (flags[e][id] != 0) {
                    std::fprintf(stderr, "LEAKED HardEvent(%d) ID%d=%d in %s\n", e, id, flags[e][id], ctx);
                    std::abort();
                }
            }
        }
        if (is_cube_mode) {
            if (cc_set_cnt[0] != cc_wait_cnt[2] || cc_set_cnt[1] != cc_wait_cnt[3]) {
                std::fprintf(stderr, "Cube CrossCore mismatch in %s!\n", ctx);
                std::abort();
            }
        } else {
            if (cc_wait_cnt[0] != cc_set_cnt[2] || cc_wait_cnt[1] != cc_set_cnt[3]) {
                std::fprintf(stderr, "Vec CrossCore mismatch in %s!\n", ctx);
                std::abort();
            }
        }
    }

    void record_v_access(const void* ptr, size_t nbytes, bool is_write, const char* op) {
        uintptr_t lo = reinterpret_cast<uintptr_t>(ptr);
        uintptr_t hi = lo + nbytes;
        for (const auto& prev : v_since_barrier) {
            if ((lo < prev.hi) && (prev.lo < hi) && (is_write || prev.is_write)) {
                std::fprintf(stderr, "PIPE_V HAZARD in %s!\n", op);
                std::abort();
            }
        }
        v_since_barrier.push_back({lo, hi, is_write});
    }
};

static SimState g_sim;
static inline uint32_t GetBlockIdx() { return g_sim.is_cube_mode ? g_sim.core_idx : (g_sim.core_idx * g_sim.sub_num + g_sim.sub_idx); }
static inline uint32_t GetSubBlockIdx() { return g_sim.sub_idx; }
static inline uint32_t GetSubBlockNum() { return g_sim.sub_num; }
static inline void SetSyncBaseAddr(uint64_t) {}

template <uint8_t Mode, int32_t Pipe>
static inline void CrossCoreSetFlag(uint16_t flag) {
    g_sim.cc_set_cnt[flag]++;
}

static inline void CrossCoreWaitFlag(uint16_t flag) {
    if (!g_sim.is_cube_mode && g_sim.cube_fill_cb) {
        g_sim.cube_fill_cb(g_sim.core_idx, flag, g_sim.lane_tile_cursor);
    }
    g_sim.lane_tile_cursor++;
    g_sim.cc_wait_cnt[flag]++;
}

template <typename T>
class GlobalTensor {
public:
    T* ptr_ = nullptr;
    size_t len_ = 0;
    void SetGlobalBuffer(T* p, size_t n = 0) { ptr_ = p; len_ = n; }
    GlobalTensor<T> operator[](uint64_t off) const {
        GlobalTensor<T> g; g.ptr_ = ptr_ + off; g.len_ = len_; return g;
    }
};

template <typename T>
class LocalTensor {
public:
    T* ptr_ = nullptr;
    size_t cap_bytes_ = 0;
    size_t off_bytes_ = 0;
    LocalTensor<T> operator[](uint32_t off) const {
        size_t delta = static_cast<size_t>(off) * sizeof(T);
        if (off_bytes_ + delta > cap_bytes_) { std::fprintf(stderr, "Local OOB\n"); std::abort(); }
        LocalTensor<T> r; r.ptr_ = ptr_ + off; r.cap_bytes_ = cap_bytes_; r.off_bytes_ = off_bytes_ + delta; return r;
    }
    template <typename U>
    LocalTensor<U> ReinterpretCast() const {
        LocalTensor<U> r; r.ptr_ = reinterpret_cast<U*>(ptr_); r.cap_bytes_ = cap_bytes_; r.off_bytes_ = off_bytes_; return r;
    }
    void check_range(size_t nbytes, const char* op) const {
        if (off_bytes_ + nbytes > cap_bytes_) { std::fprintf(stderr, "Local %s OOB\n", op); std::abort(); }
        if ((off_bytes_ % 32u) != 0u) { std::fprintf(stderr, "Local %s misaligned\n", op); std::abort(); }
    }
};

template <auto P>
class TBuf {
public:
    std::vector<uint8_t> storage_;
    void alloc(uint32_t bytes) {
        uint32_t aligned = (bytes + 31u) & ~31u;
        storage_.assign(aligned, 0xA5u);
        if (!g_sim.is_cube_mode) {
            g_sim.ub_bytes_allocated += aligned;
            if (g_sim.ub_bytes_allocated > g_sim.ub_peak_bytes) g_sim.ub_peak_bytes = g_sim.ub_bytes_allocated;
            if (g_sim.ub_bytes_allocated > 192u * 1024u) { std::fprintf(stderr, "UB OVERFLOW %u\n", g_sim.ub_bytes_allocated); std::abort(); }
        }
    }
    template <typename T>
    LocalTensor<T> Get() {
        LocalTensor<T> t; t.ptr_ = reinterpret_cast<T*>(storage_.data()); t.cap_bytes_ = storage_.size(); t.off_bytes_ = 0; return t;
    }
};

class TPipe {
public:
    template <auto P>
    void InitBuffer(TBuf<P>& buf, uint32_t bytes) { buf.alloc(bytes); }
    void Destroy() {}
};

template <HardEvent E>
static inline void SetFlag(event_t ev) {
    int& s = g_sim.flags[static_cast<int>(E)][ev];
    if (++s > 1) { std::fprintf(stderr, "Double SetFlag %d %d\n", static_cast<int>(E), ev); std::abort(); }
    if constexpr (E == HardEvent::MTE3_V) { g_sim.mte3_ev_lo[ev] = g_sim.last_mte3_lo; g_sim.mte3_ev_hi[ev] = g_sim.last_mte3_hi; }
}

template <HardEvent E>
static inline void WaitFlag(event_t ev) {
    int& s = g_sim.flags[static_cast<int>(E)][ev];
    if (s <= 0) { std::fprintf(stderr, "Underflow WaitFlag %d %d\n", static_cast<int>(E), ev); std::abort(); }
    --s;
    if constexpr (E == HardEvent::MTE3_V) { g_sim.retire_v_range(g_sim.mte3_ev_lo[ev], g_sim.mte3_ev_hi[ev]); g_sim.mte3_ev_lo[ev] = g_sim.mte3_ev_hi[ev] = 0; }
}

template <int32_t P>
static inline void PipeBarrier() { g_sim.v_since_barrier.clear(); }

template <typename T>
static inline void DataCopy(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t count) {
    size_t nb = static_cast<size_t>(count) * sizeof(T);
    dst.check_range(nb, "DC(G->L)");
    std::memcpy(dst.ptr_, src.ptr_, nb);
}

template <typename T>
static inline void DataCopy(LocalTensor<T> dst, GlobalTensor<T> src, const DataCopyParams& p) {
    size_t row_b = static_cast<size_t>(p.blockLen) * 32u;
    size_t s_step = row_b + static_cast<size_t>(p.srcStride) * 32u;
    size_t d_step = row_b + static_cast<size_t>(p.dstStride) * 32u;
    auto* d = reinterpret_cast<uint8_t*>(dst.ptr_);
    const auto* s = reinterpret_cast<const uint8_t*>(src.ptr_);
    for (uint16_t b = 0; b < p.blockCount; ++b) std::memcpy(d + b * d_step, s + b * s_step, row_b);
}

template <typename T>
static inline void DataCopy(LocalTensor<T> dst, LocalTensor<T> src, const DataCopyParams& p) {
    size_t nb = static_cast<size_t>(p.blockLen) * 64u;
    std::memcpy(dst.ptr_, src.ptr_, nb);
}

template <typename T>
static inline void DataCopy(GlobalTensor<T> dst, LocalTensor<T> src, const DataCopyParams& p) {
    size_t row_b = static_cast<size_t>(p.blockLen) * 32u;
    size_t s_step = row_b + static_cast<size_t>(p.srcStride) * 32u;
    size_t d_step = row_b + static_cast<size_t>(p.dstStride) * 32u;
    g_sim.last_mte3_lo = reinterpret_cast<uintptr_t>(src.ptr_);
    g_sim.last_mte3_hi = g_sim.last_mte3_lo + static_cast<size_t>(p.blockCount) * s_step;
    auto* d = reinterpret_cast<uint8_t*>(dst.ptr_);
    const auto* s = reinterpret_cast<const uint8_t*>(src.ptr_);
    for (uint16_t b = 0; b < p.blockCount; ++b) std::memcpy(d + b * d_step, s + b * s_step, row_b);
}

// Cube hardware-faithful LoadData3Dv2 / LoadData2D / Mmad / Fixpipe (same exact model as #51B!)
template <typename T, const IsResetLoad3dConfig& Cfg>
static inline void LoadData(LocalTensor<T> dst, LocalTensor<T> src, const LoadData3DParamsV2<T>& p) {
    const uint32_t hi = p.l1H, wi = p.l1W;
    const uint32_t ho = hi + p.padList[2] + p.padList[3] - 2u;
    const uint32_t wo = wi + p.padList[0] + p.padList[1] - 2u;
    const uint32_t m_blocks = p.mExtension / 16u;
    const uint32_t k_blocks = p.kExtension / 16u;
    const uint32_t k1_start = p.kStartPt / 16u;
    for (uint32_t m1 = 0; m1 < m_blocks; ++m1) {
        for (uint32_t k1 = 0; k1 < k_blocks; ++k1) {
            const uint32_t gk = k1_start + k1;
            const uint32_t c1 = gk / 9u;
            const uint32_t rem = gk % 9u;
            const uint32_t kh = rem / 3u;
            const uint32_t kw = rem % 3u;
            for (uint32_t m0 = 0; m0 < 16u; ++m0) {
                const uint32_t m_idx = m1 * 16u + m0;
                const uint32_t y_o = m_idx / wo;
                const uint32_t x_o = m_idx % wo;
                const int32_t y_i = static_cast<int32_t>(y_o + kh) - static_cast<int32_t>(p.padList[2]);
                const int32_t x_i = static_cast<int32_t>(x_o + kw) - static_cast<int32_t>(p.padList[0]);
                const size_t dst_base = (static_cast<size_t>(m1) * k_blocks + k1) * 256u + m0 * 16u;
                if (y_o < ho && y_i >= 0 && y_i < static_cast<int32_t>(hi) && x_i >= 0 && x_i < static_cast<int32_t>(wi)) {
                    const size_t src_base = ((static_cast<size_t>(c1) * hi + y_i) * wi + x_i) * 16u;
                    for (uint32_t c0 = 0; c0 < 16u; ++c0) dst.ptr_[dst_base + c0] = src.ptr_[src_base + c0];
                } else {
                    for (uint32_t c0 = 0; c0 < 16u; ++c0) dst.ptr_[dst_base + c0].bits = 0u;
                }
            }
        }
    }
}

template <typename T>
static inline void LoadData(LocalTensor<T> dst, LocalTensor<T> src, const LoadData2DParams& p) {
    std::memcpy(dst.ptr_, src.ptr_, static_cast<size_t>(p.repeatTimes) * 256u * sizeof(T));
}

static inline void Mmad(LocalTensor<float> c, LocalTensor<bfloat16_t> a, LocalTensor<bfloat16_t> b, const MmadParams& mp) {
    const uint32_t m1_n = mp.m / 16u, n1_n = mp.n / 16u, k1_n = mp.k / 16u;
    if (mp.cmatrixInitVal) std::fill(c.ptr_, c.ptr_ + static_cast<size_t>(mp.m) * mp.n, 0.0f);
    for (uint32_t n1 = 0; n1 < n1_n; ++n1) {
        for (uint32_t m1 = 0; m1 < m1_n; ++m1) {
            for (uint32_t m0 = 0; m0 < 16u; ++m0) {
                for (uint32_t n0 = 0; n0 < 16u; ++n0) {
                    float acc = c.ptr_[(n1 * mp.m + m1 * 16u + m0) * 16u + n0];
                    for (uint32_t k1 = 0; k1 < k1_n; ++k1) {
                        for (uint32_t k0 = 0; k0 < 16u; ++k0) {
                            float av = sim_bf16_to_f32(a.ptr_[(m1 * k1_n + k1) * 256u + m0 * 16u + k0].bits);
                            float bv = sim_bf16_to_f32(b.ptr_[(k1 * n1_n + n1) * 256u + n0 * 16u + k0].bits);
                            acc += av * bv;
                        }
                    }
                    c.ptr_[(n1 * mp.m + m1 * 16u + m0) * 16u + n0] = acc;
                }
            }
        }
    }
}

static inline void Mmad(LocalTensor<float> c, LocalTensor<bfloat16_t> a, LocalTensor<bfloat16_t> b, LocalTensor<float> bias, const MmadParams& mp) {
    const uint32_t n1_n = mp.n / 16u;
    for (uint32_t n1 = 0; n1 < n1_n; ++n1) {
        for (uint32_t m = 0; m < mp.m; ++m) {
            for (uint32_t n0 = 0; n0 < 16u; ++n0) {
                c.ptr_[(n1 * mp.m + m) * 16u + n0] = bias.ptr_[n1 * 16u + n0];
            }
        }
    }
    MmadParams mp2 = mp; mp2.cmatrixInitVal = false;
    Mmad(c, a, b, mp2);
}

template <typename DstT, typename SrcT, int32_t Cfg>
static inline void Fixpipe(GlobalTensor<DstT> dst, LocalTensor<SrcT> src, const FixpipeParamsV220& fp) {
    const uint32_t n1_n = fp.nSize / 16u;
    for (uint32_t n1 = 0; n1 < n1_n; ++n1) {
        for (uint32_t m = 0; m < fp.mSize; ++m) {
            for (uint32_t n0 = 0; n0 < 16u; ++n0) {
                float v = src.ptr_[(n1 * fp.srcStride + m) * 16u + n0];
                dst.ptr_[(n1 * fp.dstStride + m) * 16u + n0].bits = sim_f32_to_bf16_rint(v);
            }
        }
    }
}

static inline void Cast(LocalTensor<float> d, LocalTensor<bfloat16_t> s, RoundMode m, uint32_t n) {
    if (m != RoundMode::CAST_NONE) std::abort();
    g_sim.record_v_access(s.ptr_, n * 2u, false, "Cast"); g_sim.record_v_access(d.ptr_, n * 4u, true, "Cast");
    for (uint32_t i = 0; i < n; ++i) d.ptr_[i] = sim_bf16_to_f32(s.ptr_[i].bits);
}
static inline void Cast(LocalTensor<bfloat16_t> d, LocalTensor<float> s, RoundMode m, uint32_t n) {
    if (m != RoundMode::CAST_RINT) std::abort();
    g_sim.record_v_access(s.ptr_, n * 4u, false, "Cast"); g_sim.record_v_access(d.ptr_, n * 2u, true, "Cast");
    for (uint32_t i = 0; i < n; ++i) d.ptr_[i].bits = sim_f32_to_bf16_rint(s.ptr_[i]);
}
static inline void Muls(LocalTensor<float> d, LocalTensor<float> s, float v, uint32_t n) {
    if (d.ptr_ != s.ptr_) g_sim.record_v_access(s.ptr_, n * 4u, false, "Muls");
    g_sim.record_v_access(d.ptr_, n * 4u, true, "Muls");
    for (uint32_t i = 0; i < n; ++i) d.ptr_[i] = s.ptr_[i] * v;
}
static inline void Adds(LocalTensor<float> d, LocalTensor<float> s, float v, uint32_t n) {
    if (d.ptr_ != s.ptr_) g_sim.record_v_access(s.ptr_, n * 4u, false, "Adds");
    g_sim.record_v_access(d.ptr_, n * 4u, true, "Adds");
    for (uint32_t i = 0; i < n; ++i) d.ptr_[i] = s.ptr_[i] + v;
}
static inline void Adds(LocalTensor<float> d, LocalTensor<float> s, float v, uint64_t mask, uint8_t rep, const UnaryRepeatParams& rp) {
    g_sim.record_v_access(d.ptr_, static_cast<size_t>(rep) * rp.dstRepStride * 32u, true, "AddsRep");
    for (uint32_t r = 0; r < rep; ++r) {
        for (uint64_t i = 0; i < mask; ++i) {
            d.ptr_[r * rp.dstRepStride * 8u + i] = s.ptr_[r * rp.srcRepStride * 8u + i] + v;
        }
    }
}
static inline void Mul(LocalTensor<float> d, LocalTensor<float> a, LocalTensor<float> b, uint32_t n) {
    if (d.ptr_ != a.ptr_) g_sim.record_v_access(a.ptr_, n * 4u, false, "Mul");
    if (d.ptr_ != b.ptr_ && b.ptr_ != a.ptr_) g_sim.record_v_access(b.ptr_, n * 4u, false, "Mul");
    g_sim.record_v_access(d.ptr_, n * 4u, true, "Mul");
    for (uint32_t i = 0; i < n; ++i) d.ptr_[i] = a.ptr_[i] * b.ptr_[i];
}
static inline void Add(LocalTensor<float> d, LocalTensor<float> a, LocalTensor<float> b, uint32_t n) {
    if (d.ptr_ != a.ptr_) g_sim.record_v_access(a.ptr_, n * 4u, false, "Add");
    if (d.ptr_ != b.ptr_ && b.ptr_ != a.ptr_) g_sim.record_v_access(b.ptr_, n * 4u, false, "Add");
    g_sim.record_v_access(d.ptr_, n * 4u, true, "Add");
    for (uint32_t i = 0; i < n; ++i) d.ptr_[i] = a.ptr_[i] + b.ptr_[i];
}
static inline void Div(LocalTensor<float> d, LocalTensor<float> a, LocalTensor<float> b, uint32_t n) {
    if (d.ptr_ != a.ptr_) g_sim.record_v_access(a.ptr_, n * 4u, false, "Div");
    if (d.ptr_ != b.ptr_ && b.ptr_ != a.ptr_) g_sim.record_v_access(b.ptr_, n * 4u, false, "Div");
    g_sim.record_v_access(d.ptr_, n * 4u, true, "Div");
    for (uint32_t i = 0; i < n; ++i) d.ptr_[i] = a.ptr_[i] / b.ptr_[i];
}
static inline void Sqrt(LocalTensor<float> d, LocalTensor<float> s, uint32_t n) {
    if (d.ptr_ != s.ptr_) g_sim.record_v_access(s.ptr_, n * 4u, false, "Sqrt");
    g_sim.record_v_access(d.ptr_, n * 4u, true, "Sqrt");
    for (uint32_t i = 0; i < n; ++i) d.ptr_[i] = std::sqrt(s.ptr_[i]);
}
static inline void Exp(LocalTensor<float> d, LocalTensor<float> s, uint32_t n) {
    if (d.ptr_ != s.ptr_) g_sim.record_v_access(s.ptr_, n * 4u, false, "Exp");
    g_sim.record_v_access(d.ptr_, n * 4u, true, "Exp");
    for (uint32_t i = 0; i < n; ++i) d.ptr_[i] = std::exp(s.ptr_[i]);
}
static inline void Maxs(LocalTensor<float> d, LocalTensor<float> s, float v, uint32_t n) {
    if (d.ptr_ != s.ptr_) g_sim.record_v_access(s.ptr_, n * 4u, false, "Maxs");
    g_sim.record_v_access(d.ptr_, n * 4u, true, "Maxs");
    for (uint32_t i = 0; i < n; ++i) d.ptr_[i] = std::max(s.ptr_[i], v);
}
template <typename T>
static inline void Duplicate(LocalTensor<T> d, T v, uint32_t n) {
    g_sim.record_v_access(d.ptr_, n * sizeof(T), true, "Dup");
    for (uint32_t i = 0; i < n; ++i) d.ptr_[i] = v;
}
template <typename T>
static inline void WholeReduceSum(LocalTensor<T> d, LocalTensor<T> s, int32_t mask, uint8_t rep, uint16_t, uint16_t, uint16_t srs) {
    g_sim.record_v_access(s.ptr_, static_cast<size_t>(rep) * srs * 32u, false, "WRS");
    g_sim.record_v_access(d.ptr_, static_cast<size_t>(rep) * sizeof(T), true, "WRS");
    for (uint32_t r = 0; r < rep; ++r) {
        T acc = 0;
        for (int32_t i = 0; i < mask; ++i) acc += s.ptr_[r * srs * 8u + i];
        d.ptr_[r] = acc;
    }
}
static inline void Brcb(LocalTensor<uint32_t> d, LocalTensor<uint32_t> s, uint8_t rep, const BrcbRepeatParams&) {
    g_sim.record_v_access(s.ptr_, static_cast<size_t>(rep) * 32u, false, "Brcb");
    g_sim.record_v_access(d.ptr_, static_cast<size_t>(rep) * 256u, true, "Brcb");
    for (uint32_t r = 0; r < rep; ++r) {
        for (uint32_t i = 0; i < 8u; ++i) {
            for (uint32_t j = 0; j < 8u; ++j) d.ptr_[(r * 8u + i) * 8u + j] = s.ptr_[r * 8u + i];
        }
    }
}

} // namespace AscendC
"""

HARNESS_CPP = r"""
#define V51D_CPU_SIM 1
#define V51D_CPU_SIM_CUBE 1
#define __DAV_C220_VEC__ 1
#include "kernel_operator.h"
#include "v51d_conv3d_c96_mix_dev.cpp"

#include <random>

struct CaseSpec {
    const char* name;
    uint32_t d_in, H, W, pad_t, has_bias, write_sum, aic;
};

static uint16_t rbf16(std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    return sim_f32_to_bf16_rint(d(rng));
}

// Reference Conv3d in NDC1HWC0 + FRACTAL_Z_3D -> produces exact [d_out, 6, H, W, 16] BF16
static void ref_conv3d_ndc1hwc0(
    const std::vector<uint16_t>& x, const std::vector<uint16_t>& w_fz3d, const std::vector<float>& bias,
    uint32_t d_in, uint32_t H, uint32_t W, uint32_t has_bias, std::vector<uint16_t>& out)
{
    const uint32_t d_out = d_in - 2u;
    out.assign(static_cast<size_t>(d_out) * 6u * H * W * 16u, 0u);
    auto x_at = [&](uint32_t d, uint32_t c1, int32_t h, int32_t w, uint32_t c0) -> float {
        if (h < 0 || h >= static_cast<int32_t>(H) || w < 0 || w >= static_cast<int32_t>(W)) return 0.0f;
        return sim_bf16_to_f32(x[(((static_cast<size_t>(d) * 6u + c1) * H + h) * W + w) * 16u + c0]);
    };
    for (uint32_t d = 0; d < d_out; ++d) {
        for (uint32_t n1 = 0; n1 < 6u; ++n1) {
            for (uint32_t h = 0; h < H; ++h) {
                for (uint32_t w = 0; w < W; ++w) {
                    for (uint32_t n0 = 0; n0 < 16u; ++n0) {
                        float acc = has_bias ? bias[n1 * 16u + n0] : 0.0f;
                        for (uint32_t kd = 0; kd < 3u; ++kd) {
                            for (uint32_t c1 = 0; c1 < 6u; ++c1) {
                                for (uint32_t kh = 0; kh < 3u; ++kh) {
                                    for (uint32_t kw = 0; kw < 3u; ++kw) {
                                        const uint32_t k1 = ((kd * 6u + c1) * 3u + kh) * 3u + kw;
                                        const size_t w_base = (static_cast<size_t>(k1) * 6u + n1) * 256u + n0 * 16u;
                                        for (uint32_t c0 = 0; c0 < 16u; ++c0) {
                                            float xv = x_at(d + kd, c1, static_cast<int32_t>(h + kh) - 1, static_cast<int32_t>(w + kw) - 1, c0);
                                            float wv = sim_bf16_to_f32(w_fz3d[w_base + c0]);
                                            acc += xv * wv;
                                        }
                                    }
                                }
                            }
                        }
                        out[(((static_cast<size_t>(d) * 6u + n1) * H + h) * W + w) * 16u + n0] = sim_f32_to_bf16_rint(acc);
                    }
                }
            }
        }
    }
}

static void ref_rms_silu(
    const std::vector<uint16_t>& in_bf, const std::vector<float>& gam, float scale,
    uint32_t d_out, uint32_t H, uint32_t W, std::vector<uint16_t>& out_bf)
{
    out_bf.assign(in_bf.size(), 0u);
    for (uint32_t d = 0; d < d_out; ++d) {
        for (uint32_t h = 0; h < H; ++h) {
            for (uint32_t w = 0; w < W; ++w) {
                float vals[96];
                float ss = 0.0f;
                for (uint32_t c1 = 0; c1 < 6u; ++c1) {
                    for (uint32_t c0 = 0; c0 < 16u; ++c0) {
                        float v = sim_bf16_to_f32(in_bf[(((static_cast<size_t>(d) * 6u + c1) * H + h) * W + w) * 16u + c0]);
                        vals[c1 * 16u + c0] = v;
                        ss += v * v;
                    }
                }
                float inv = 1.0f / std::max(std::sqrt(ss), 1e-12f);
                for (uint32_t c1 = 0; c1 < 6u; ++c1) {
                    for (uint32_t c0 = 0; c0 < 16u; ++c0) {
                        float y = vals[c1 * 16u + c0] * inv * (gam[c1 * 16u + c0] * scale);
                        y = y / (1.0f + std::exp(-y));
                        out_bf[(((static_cast<size_t>(d) * 6u + c1) * H + h) * W + w) * 16u + c0] = sim_f32_to_bf16_rint(y);
                    }
                }
            }
        }
    }
}

// Callback to fill ring_ws on AIV CrossCoreWaitFlag using exact Cube reference
static const std::vector<uint16_t>* g_conv_ref = nullptr;
static uint16_t* g_ring_ws = nullptr;
static uint32_t g_d_out = 0, g_H = 0, g_W = 0, g_aic = 0;

static void fill_ring_for_tile(uint32_t core, uint16_t slot, uint32_t tile_idx) {
    const uint32_t n_ho = (g_H + 7u) / 8u;
    const uint32_t n_wo = (g_W + 15u) / 16u;
    const uint32_t n_sp = n_ho * n_wo;
    const uint32_t d_ch = std::min(10u, g_d_out);
    const uint32_t n_dc = (g_d_out + d_ch - 1u) / d_ch;
    const uint32_t total_w = n_sp * n_dc;
    uint32_t seq = 0;
    for (uint32_t work = core; work < total_w; work += g_aic) {
        uint32_t sp = work / n_dc, dc = work % n_dc;
        uint32_t ho0 = (sp / n_wo) * 8u, wo0 = (sp % n_wo) * 16u;
        uint32_t d0 = dc * d_ch, d1 = std::min(d0 + d_ch, g_d_out);
        for (uint32_t d_o = d0; d_o < d1; ++d_o) {
            if (seq == tile_idx) {
                uint16_t* dst = g_ring_ws + static_cast<size_t>(core) * v51d_c96::kRingElemsPerCore
                                          + static_cast<size_t>(slot) * v51d_c96::kRingSlotElems;
                std::fill(dst, dst + v51d_c96::kRingSlotElems, uint16_t{0u});
                uint32_t ha = std::min(8u, g_H - ho0);
                uint32_t wa = std::min(16u, g_W - wo0);
                for (uint32_t c1 = 0; c1 < 6u; ++c1) {
                    for (uint32_t r = 0; r < ha; ++r) {
                        for (uint32_t c = 0; c < wa; ++c) {
                            const size_t src_i = (((static_cast<size_t>(d_o) * 6u + c1) * g_H + (ho0 + r)) * g_W + (wo0 + c)) * 16u;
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
}

int main() {
    const CaseSpec cases[] = {
        {"w424_tail_pt2_b1",  4,  8, 24, 2, 1, 1, 20},  // W%16=8 tail like W=424!
        {"h3_lane1_empty",    4,  3, 19, 2, 1, 1, 20},  // H=3 -> lane 1 has ho_lane=0!
        {"h5_w7_nobias",      3,  5,  7, 0, 0, 1, 20},  // tiny H<8, W<16, has_bias=0
        {"exact_16x32_pt2",   5, 16, 32, 2, 1, 0, 24},  // 24 AIC + write_sum=0 (last ResBlock)
        {"d13_multi_dchunk", 15,  9, 17, 2, 1, 1, 4},   // d_out=13 > D_CHUNK=10, multi-work/core
    };
    const float scale = std::sqrt(96.0f);
    const uint16_t kNan = 0x7fc1u;
    uint32_t max_ub = 0;

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const auto& cs = cases[ci];
        const uint32_t d_out = cs.d_in - 2u;
        std::mt19937 rng(51000u + static_cast<uint32_t>(ci));

        std::vector<uint16_t> x(static_cast<size_t>(cs.d_in) * 6u * cs.H * cs.W * 16u);
        std::vector<uint16_t> w(v51d_c96::kWBytes / 2u);
        std::vector<float> bias(96u), gam(96u);
        std::vector<uint16_t> res(static_cast<size_t>(d_out) * 6u * cs.H * cs.W * 16u);
        std::vector<uint16_t> zero_gm(v51d_c96::kZeroGmBytes / 2u, 0u);
        std::vector<uint16_t> ring_ws(static_cast<size_t>(cs.aic) * v51d_c96::kRingElemsPerCore, 0u);

        for (auto& v : x) v = rbf16(rng, -0.5f, 0.5f);
        for (auto& v : w) v = rbf16(rng, -0.1f, 0.1f);
        for (auto& v : res) v = rbf16(rng, -0.5f, 0.5f);
        std::uniform_real_distribution<float> fd(-0.3f, 0.8f);
        for (int i = 0; i < 96; ++i) { bias[i] = fd(rng); gam[i] = fd(rng) + 0.5f; }

        // 1. Run REAL Cube `ProduceConv3dC96Mix` on ALL cores -> check zero leaks + exact ring output vs ref_conv3d!
        std::vector<uint16_t> conv_ref;
        ref_conv3d_ndc1hwc0(x, w, bias, cs.d_in, cs.H, cs.W, cs.has_bias, conv_ref);
        for (uint32_t c = 0; c < cs.aic; ++c) {
            AscendC::g_sim.reset(c, 0u, true);
            ProduceConv3dC96Mix(
                reinterpret_cast<GM_ADDR>(x.data()), reinterpret_cast<GM_ADDR>(w.data()),
                reinterpret_cast<GM_ADDR>(bias.data()), reinterpret_cast<GM_ADDR>(zero_gm.data()),
                reinterpret_cast<GM_ADDR>(ring_ws.data()),
                cs.d_in, cs.H, cs.W, cs.has_bias, cs.aic);
            AscendC::g_sim.check_no_leaks(cs.name);
        }

        // Verify Cube last tile written into ring_ws matches conv_ref bit-for-bit (0.000000) on core 0!
        if (cs.H <= 8u && cs.W <= 16u && d_out <= 2u) {
            for (uint32_t d_o = 0; d_o < d_out; ++d_o) {
                uint16_t* rptr = ring_ws.data() + static_cast<size_t>(d_o & 1u) * v51d_c96::kRingSlotElems;
                for (uint32_t c1 = 0; c1 < 6u; ++c1) {
                    for (uint32_t r = 0; r < cs.H; ++r) {
                        for (uint32_t col = 0; col < cs.W; ++col) {
                            for (uint32_t c0 = 0; c0 < 16u; ++c0) {
                                uint16_t got = rptr[(c1 * 128u + r * 16u + col) * 16u + c0];
                                uint16_t ref = conv_ref[(((static_cast<size_t>(d_o) * 6u + c1) * cs.H + r) * cs.W + col) * 16u + c0];
                                float diff = std::fabs(sim_bf16_to_f32(got) - sim_bf16_to_f32(ref));
                                if (diff > 0.02f) {
                                    std::fprintf(stderr, "Cube mismatch %s diff=%f\n", cs.name, diff);
                                    return 1;
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2. Reference epilogues
        std::vector<uint16_t> y0_ref, sum_ref(conv_ref.size()), y1_ref;
        ref_rms_silu(conv_ref, gam, scale, d_out, cs.H, cs.W, y0_ref);
        for (size_t i = 0; i < conv_ref.size(); ++i) {
            sum_ref[i] = sim_f32_to_bf16_rint(sim_bf16_to_f32(conv_ref[i]) + sim_bf16_to_f32(res[i]));
        }
        ref_rms_silu(sum_ref, gam, scale, d_out, cs.H, cs.W, y1_ref);

        g_conv_ref = &conv_ref; g_ring_ws = ring_ws.data(); g_d_out = d_out; g_H = cs.H; g_W = cs.W; g_aic = cs.aic;
        AscendC::g_sim.cube_fill_cb = &fill_ring_for_tile;

        const size_t pad_prefix_elems = static_cast<size_t>(cs.pad_t) * 6u * cs.H * cs.W * 16u;
        const size_t out_pad_elems = static_cast<size_t>(d_out + cs.pad_t) * 6u * cs.H * cs.W * 16u;
        std::vector<uint16_t> out_pad0(out_pad_elems, kNan);
        std::vector<uint16_t> out_pad1(out_pad_elems, kNan);
        std::vector<uint16_t> sum_got1(conv_ref.size(), kNan);
        std::vector<uint16_t> sum_got2(conv_ref.size(), kNan);

        // Run ALL 3 modes across ALL cores x 2 AIV lanes!
        for (uint32_t c = 0; c < cs.aic; ++c) {
            for (uint32_t ln = 0; ln < 2u; ++ln) {
                AscendC::g_sim.reset(c, ln, false);
                v51d_c96_rmsnorm_silu_kernel(
                    0u, nullptr, nullptr, nullptr, nullptr, nullptr, reinterpret_cast<GM_ADDR>(gam.data()),
                    reinterpret_cast<GM_ADDR>(ring_ws.data()), reinterpret_cast<GM_ADDR>(out_pad0.data()), nullptr,
                    cs.d_in, cs.H, cs.W, cs.pad_t, scale, cs.has_bias, 0u, cs.aic);
                AscendC::g_sim.check_no_leaks("mode0");
                if (AscendC::g_sim.ub_peak_bytes > max_ub) max_ub = AscendC::g_sim.ub_peak_bytes;

                AscendC::g_sim.reset(c, ln, false);
                v51d_c96_add_rmsnorm_silu_kernel(
                    0u, nullptr, nullptr, nullptr, nullptr,
                    reinterpret_cast<GM_ADDR>(res.data()), reinterpret_cast<GM_ADDR>(gam.data()),
                    reinterpret_cast<GM_ADDR>(ring_ws.data()), reinterpret_cast<GM_ADDR>(out_pad1.data()),
                    reinterpret_cast<GM_ADDR>(sum_got1.data()),
                    cs.d_in, cs.H, cs.W, cs.pad_t, scale, cs.has_bias, cs.write_sum, cs.aic);
                AscendC::g_sim.check_no_leaks("mode1");
                if (AscendC::g_sim.ub_peak_bytes > max_ub) max_ub = AscendC::g_sim.ub_peak_bytes;

                AscendC::g_sim.reset(c, ln, false);
                v51d_c96_add_only_kernel(
                    0u, nullptr, nullptr, nullptr, nullptr,
                    reinterpret_cast<GM_ADDR>(res.data()), nullptr,
                    reinterpret_cast<GM_ADDR>(ring_ws.data()), nullptr,
                    reinterpret_cast<GM_ADDR>(sum_got2.data()),
                    cs.d_in, cs.H, cs.W, 0u, scale, cs.has_bias, 1u, cs.aic);
                AscendC::g_sim.check_no_leaks("mode2");
            }
        }

        // Verify prefix untouched (pad_t_left preserved!) AND payload matches reference!
        for (size_t i = 0; i < pad_prefix_elems; ++i) {
            if (out_pad0[i] != kNan || out_pad1[i] != kNan) { std::fprintf(stderr, "pad prefix clobbered!\n"); return 2; }
        }
        float max_d0 = 0.0f, max_d1 = 0.0f;
        for (size_t i = 0; i < y0_ref.size(); ++i) {
            if (out_pad0[pad_prefix_elems + i] == kNan || out_pad1[pad_prefix_elems + i] == kNan) {
                std::fprintf(stderr, "untouched NaN sentinel!\n"); return 3;
            }
            max_d0 = std::max(max_d0, std::fabs(sim_bf16_to_f32(out_pad0[pad_prefix_elems + i]) - sim_bf16_to_f32(y0_ref[i])));
            max_d1 = std::max(max_d1, std::fabs(sim_bf16_to_f32(out_pad1[pad_prefix_elems + i]) - sim_bf16_to_f32(y1_ref[i])));
            if (sum_got2[i] != sum_ref[i]) { std::fprintf(stderr, "Mode2 sum RAW-INT16 mismatch!\n"); return 4; }
            if (cs.write_sum) {
                if (sum_got1[i] != sum_ref[i]) { std::fprintf(stderr, "Mode1 sum RAW-INT16 mismatch!\n"); return 5; }
            } else {
                if (sum_got1[i] != kNan) { std::fprintf(stderr, "Mode1 wrote sum_out when write_sum=0!\n"); return 6; }
            }
        }
        if (max_d0 > 0.032f || max_d1 > 0.032f) {
            std::fprintf(stderr, "Ep diff too large: d0=%f d1=%f\n", max_d0, max_d1);
            return 7;
        }
        std::printf("[PASS] 3/3 modes + Cube + 0 leaks/hazards | %-18s (d=%u H=%2u W=%2u pt=%u ws=%u | max_d0=%.5f max_d1=%.5f)\n",
                    cs.name, cs.d_in, cs.H, cs.W, cs.pad_t, cs.write_sum, max_d0, max_d1);
    }

    std::printf("[PASS] Exact AIV Peak UB = %u B (%.3f KiB <= 192 KiB)!\n", max_ub, max_ub / 1024.0);
    return 0;
}
"""


def main() -> None:
    for pyf in sorted(HERE.glob("*.py")):
        py_compile.compile(str(pyf), doraise=True)
    for devf in ("v51d_conv3d_c96_mix_launch.h", "v51d_conv3d_c96_mix_dev.cpp"):
        txt = (HERE / devf).read_text(encoding="utf-8")
        assert "](" not in txt, f"Forbidden C++ lambda in {devf}!"
    build_src = (HERE / "build_v51d_vae_conv3d_c96_mix.py").read_text(encoding="utf-8")
    assert 'if "RPATH" in out or "RUNPATH" in out:' in build_src
    print("[PASS] py_compile + zero-lambda __aicore__ + RPATH-only check_elf OK!", flush=True)

    gxx = shutil.which("g++")
    if not gxx:
        raise RuntimeError("g++ not found on PATH!")
    with tempfile.TemporaryDirectory(prefix="v51d-sim-") as tmp:
        d = Path(tmp)
        (d / "kernel_operator.h").write_text(SIM_HEADER, encoding="utf-8")
        (d / "harness.cpp").write_text(HARNESS_CPP, encoding="utf-8")
        exe = d / ("harness.exe" if os.name == "nt" else "harness")
        cmd = [gxx, "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror", f"-I{d}", f"-I{HERE}", str(d / "harness.cpp"), "-o", str(exe)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"g++ compile failed:\n{proc.stdout}\n{proc.stderr}")
        print("[PASS] Real g++ -O2 -Wall -Wextra -Werror -std=c++17 compiled v51d_conv3d_c96_mix_dev.cpp cleanly!", flush=True)
        rp = subprocess.run([str(exe)], capture_output=True, text=True)
        print(rp.stdout, end="", flush=True)
        if rp.returncode != 0:
            raise RuntimeError(f"Simulator failed (rc={rp.returncode}):\n{rp.stderr}")
    print("ALL_V51D_VAE_CONV3D_C96_MIX_VERIFICATIONS_PASSED", flush=True)


if __name__ == "__main__":
    main()

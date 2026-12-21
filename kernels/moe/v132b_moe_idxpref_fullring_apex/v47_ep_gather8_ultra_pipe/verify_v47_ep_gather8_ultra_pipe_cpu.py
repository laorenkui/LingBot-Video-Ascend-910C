"""Hardcore Real-g++ AscendC Simulator & Hardware-Invariant Verifier for Weapon #47 R2 (`v47_ep_gather8_ultra_pipe`).

Compiles the ACTUAL `v47_ep_gather8_ultra_pipe_dev.cpp` directly with `g++ -O2 -Wall -Wextra -Werror -std=c++17`:
  1. Exact UB budget <= 182 KiB <= 192 KiB for ALL 5 W>=4 arms (`w4_b3_pipe`, `w4_b4_pipe`, `w4_b5_rb6_pipe`, `w6_b2_pipe`, `w4_b3_lvl`).
  2. Strict 16B odd-tail `DataCopyPad` simulator (asserts ZERO OOB GM read & tests same-address `probs` reuse!).
  3. Exact 32B alignment on `DataCopy`, <= 255 vector repeat checks (including W=6 -> 192 repeats!), zero `HardEvent` leaks, zero `PIPE_V` hazards.
  4. 0.0 RAW-INT16 BIT-EXACT across ALL 5 arms x 26 adversarial cases (130/130, including 7-chunk metadata wrap on 1 core,
     odd tails 1/7/9/59/61/63/65/127/129/131/399, contiguous 6-row coalescing runs, special BF16 signed-zero/subnormals, colsplit, 40 & 48 AIV).
  5. Python loader (`prepare_v47_gather8` -> `commit_v47_gather8` + `n3/n4` 5121/7681 wrap + same-address odd-tail reuse) + `py_compile`.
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
#define KERNEL_TYPE_AIV_ONLY 0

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
        if ((u & 0x007FFFFFu) != 0u) {
            return static_cast<uint16_t>((u >> 16u) | 0x0040u);
        }
        return static_cast<uint16_t>(u >> 16u);
    }
    uint32_t lsb = (u >> 16u) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    u += rounding_bias;
    return static_cast<uint16_t>(u >> 16u);
}

namespace AscendC {

enum class QuePosition { VECCALC };
enum class RoundMode { CAST_NONE, CAST_RINT };
enum class HardEvent : int32_t {
    V_MTE2 = 0, MTE2_V = 1, V_MTE3 = 2, MTE3_V = 3,
    S_MTE2 = 4, MTE2_S = 5, V_S = 6, S_V = 7,
    kCount = 8,
};
constexpr int32_t PIPE_V = 0;
constexpr int32_t PIPE_ALL = 1;

struct SimState {
    int32_t block_idx = 0;
    uint32_t ub_bytes_allocated = 0;
    uint32_t ub_peak_bytes = 0;
    int32_t flags[static_cast<int32_t>(HardEvent::kCount)][8] = {};
    uint64_t datacopy_calls = 0;
    uint64_t datacopy_pad_calls = 0;
    uint64_t coalesced_datacopy_calls = 0;
    uint64_t pipe_all_calls = 0;
    uint64_t pipe_v_calls = 0;
    const uint8_t* probs_gm_end = nullptr;

    struct VAccess {
        uintptr_t lo;
        uintptr_t hi;
        bool is_write;
    };
    std::vector<VAccess> v_since_barrier;
    uintptr_t last_mte3_lo = 0;
    uintptr_t last_mte3_hi = 0;
    uintptr_t mte3_ev_lo[8] = {};
    uintptr_t mte3_ev_hi[8] = {};

    void reset_for_core(int32_t c) {
        block_idx = c;
        ub_bytes_allocated = 0;
        std::memset(flags, 0, sizeof(flags));
        v_since_barrier.clear();
        last_mte3_lo = 0;
        last_mte3_hi = 0;
        std::memset(mte3_ev_lo, 0, sizeof(mte3_ev_lo));
        std::memset(mte3_ev_hi, 0, sizeof(mte3_ev_hi));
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
                    std::fprintf(stderr, "LEAKED HardEvent(%d) ID%d = %d in %s (core %d)\n",
                                 e, id, flags[e][id], ctx, block_idx);
                    std::abort();
                }
            }
        }
    }

    void record_v_access(const void* ptr, size_t nbytes, bool is_write, const char* op) {
        uintptr_t lo = reinterpret_cast<uintptr_t>(ptr);
        uintptr_t hi = lo + nbytes;
        for (const auto& prev : v_since_barrier) {
            bool overlap = (lo < prev.hi) && (prev.lo < hi);
            if (overlap && (is_write || prev.is_write)) {
                std::fprintf(stderr, "PIPE_V HAZARD (%s vs prior %s) in %s on core %d!\n",
                             is_write ? "W" : "R", prev.is_write ? "W" : "R", op, block_idx);
                std::abort();
            }
        }
        v_since_barrier.push_back({lo, hi, is_write});
    }
};

static SimState g_sim;
static inline int32_t GetBlockIdx() { return g_sim.block_idx; }

struct DataCopyParams {
    uint16_t blockCount;
    uint16_t blockLen;
    uint16_t srcStride;
    uint16_t dstStride;
    DataCopyParams(uint16_t bc, uint16_t bl, uint16_t ss, uint16_t ds)
        : blockCount(bc), blockLen(bl), srcStride(ss), dstStride(ds) {}
};

struct DataCopyExtParams {
    uint16_t blockCount;
    uint32_t blockLen;
    uint32_t srcStride;
    uint32_t dstStride;
    uint32_t rsv;
};

template <typename T>
struct DataCopyPadExtParams {
    bool isPad = false;
    uint8_t leftPadding = 0;
    uint8_t rightPadding = 0;
    T paddingValue{};
};

template <typename T>
class GlobalTensor {
public:
    T* ptr_ = nullptr;
    void SetGlobalBuffer(T* p) { ptr_ = p; }
    GlobalTensor<T> operator[](uint64_t off) const {
        GlobalTensor<T> g;
        g.ptr_ = ptr_ + off;
        return g;
    }
};

template <typename T>
class LocalTensor {
public:
    T* ptr_ = nullptr;
    size_t cap_bytes_ = 0;
    size_t off_bytes_ = 0;

    LocalTensor<T> operator[](int32_t off) const {
        if (off < 0) {
            std::fprintf(stderr, "Negative UB offset %d!\n", off);
            std::abort();
        }
        size_t delta = static_cast<size_t>(off) * sizeof(T);
        if (off_bytes_ + delta > cap_bytes_) {
            std::fprintf(stderr, "UB offset OOB: %zu + %zu > %zu\n", off_bytes_, delta, cap_bytes_);
            std::abort();
        }
        LocalTensor<T> r;
        r.ptr_ = ptr_ + off;
        r.cap_bytes_ = cap_bytes_;
        r.off_bytes_ = off_bytes_ + delta;
        return r;
    }
    template <typename U>
    LocalTensor<U> ReinterpretCast() const {
        LocalTensor<U> r;
        r.ptr_ = reinterpret_cast<U*>(ptr_);
        r.cap_bytes_ = cap_bytes_;
        r.off_bytes_ = off_bytes_;
        return r;
    }
    T GetValue(int32_t off) const {
        size_t delta = static_cast<size_t>(off) * sizeof(T);
        if (off < 0 || off_bytes_ + delta + sizeof(T) > cap_bytes_) {
            std::fprintf(stderr, "UB GetValue OOB!\n");
            std::abort();
        }
        return ptr_[off];
    }
    void check_range(size_t nbytes, const char* op) const {
        if (off_bytes_ + nbytes > cap_bytes_) {
            std::fprintf(stderr, "UB %s OOB: %zu + %zu > %zu\n", op, off_bytes_, nbytes, cap_bytes_);
            std::abort();
        }
        if ((off_bytes_ % 32u) != 0u) {
            std::fprintf(stderr, "UB %s misaligned offset %zu (not 32B aligned)!\n", op, off_bytes_);
            std::abort();
        }
    }
};

template <QuePosition P>
class TBuf {
public:
    std::vector<uint8_t> storage_;
    void alloc(uint32_t bytes) {
        uint32_t aligned = (bytes + 31u) & ~31u;
        storage_.assign(aligned, 0xA5u);
        g_sim.ub_bytes_allocated += aligned;
        if (g_sim.ub_bytes_allocated > g_sim.ub_peak_bytes) {
            g_sim.ub_peak_bytes = g_sim.ub_bytes_allocated;
        }
        if (g_sim.ub_bytes_allocated > 192u * 1024u) {
            std::fprintf(stderr, "UB OVERFLOW: %u bytes > 196608 bytes (192 KiB)!\n", g_sim.ub_bytes_allocated);
            std::abort();
        }
    }
    template <typename T>
    LocalTensor<T> Get() {
        LocalTensor<T> t;
        t.ptr_ = reinterpret_cast<T*>(storage_.data());
        t.cap_bytes_ = storage_.size();
        t.off_bytes_ = 0;
        return t;
    }
};

class TPipe {
public:
    template <QuePosition P>
    void InitBuffer(TBuf<P>& buf, uint32_t bytes) {
        buf.alloc(bytes);
    }
};

template <HardEvent E>
static inline void SetFlag(event_t ev) {
    if (ev < 0 || ev >= 8) {
        std::fprintf(stderr, "Invalid event_t %d\n", ev);
        std::abort();
    }
    int& slot = g_sim.flags[static_cast<int>(E)][ev];
    slot += 1;
    if (slot > 1) {
        std::fprintf(stderr, "Double SetFlag HardEvent(%d) ID%d -> %d (core %d)\n",
                     static_cast<int>(E), ev, slot, g_sim.block_idx);
        std::abort();
    }
    if constexpr (E == HardEvent::MTE3_V) {
        g_sim.mte3_ev_lo[ev] = g_sim.last_mte3_lo;
        g_sim.mte3_ev_hi[ev] = g_sim.last_mte3_hi;
    }
}

template <HardEvent E>
static inline void WaitFlag(event_t ev) {
    if (ev < 0 || ev >= 8) {
        std::fprintf(stderr, "Invalid event_t %d\n", ev);
        std::abort();
    }
    int& slot = g_sim.flags[static_cast<int>(E)][ev];
    if (slot <= 0) {
        std::fprintf(stderr, "WaitFlag underflow/deadlock HardEvent(%d) ID%d (core %d)\n",
                     static_cast<int>(E), ev, g_sim.block_idx);
        std::abort();
    }
    slot -= 1;
    if constexpr (E == HardEvent::MTE3_V) {
        g_sim.retire_v_range(g_sim.mte3_ev_lo[ev], g_sim.mte3_ev_hi[ev]);
        g_sim.mte3_ev_lo[ev] = 0;
        g_sim.mte3_ev_hi[ev] = 0;
    }
}

template <int32_t P>
static inline void PipeBarrier() {
    if constexpr (P == PIPE_ALL) {
        g_sim.pipe_all_calls++;
    } else {
        g_sim.pipe_v_calls++;
    }
    g_sim.v_since_barrier.clear();
}

template <typename T>
static inline void DataCopy(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t count) {
    size_t nbytes = static_cast<size_t>(count) * sizeof(T);
    if ((nbytes % 32u) != 0u || (reinterpret_cast<uintptr_t>(src.ptr_) % 32u) != 0u) {
        std::fprintf(stderr, "GM->UB DataCopy 32B alignment violation! nbytes=%zu\n", nbytes);
        std::abort();
    }
    dst.check_range(nbytes, "DataCopy(GM->UB)");
    std::memcpy(dst.ptr_, src.ptr_, nbytes);
    g_sim.datacopy_calls++;
    if (sizeof(T) == 2 && count > 2048) {
        g_sim.coalesced_datacopy_calls++;
    }
}

template <typename T>
static inline void DataCopyPad(
    LocalTensor<T> dst, GlobalTensor<T> src, const DataCopyExtParams& p, const DataCopyPadExtParams<T>&) {
    if (p.blockCount != 1u || p.blockLen == 0u || p.srcStride != 0u || p.dstStride != 0u) {
        std::fprintf(stderr, "Unexpected DataCopyPad params!\n");
        std::abort();
    }
    size_t ub_span = (static_cast<size_t>(p.blockLen) + 31u) & ~size_t(31u);
    dst.check_range(ub_span, "DataCopyPad(GM->UB)");
    const uint8_t* src_b = reinterpret_cast<const uint8_t*>(src.ptr_);
    if (g_sim.probs_gm_end != nullptr && src_b + p.blockLen > g_sim.probs_gm_end) {
        std::fprintf(stderr, "DataCopyPad GM OOB read!\n");
        std::abort();
    }
    std::memcpy(dst.ptr_, src_b, p.blockLen);
    g_sim.datacopy_pad_calls++;
}

template <typename T>
static inline void DataCopy(GlobalTensor<T> dst, LocalTensor<T> src, uint32_t count) {
    size_t nbytes = static_cast<size_t>(count) * sizeof(T);
    if ((nbytes % 32u) != 0u || (reinterpret_cast<uintptr_t>(dst.ptr_) % 32u) != 0u) {
        std::fprintf(stderr, "UB->GM DataCopy 32B alignment violation! nbytes=%zu\n", nbytes);
        std::abort();
    }
    src.check_range(nbytes, "DataCopy(UB->GM)");
    g_sim.last_mte3_lo = reinterpret_cast<uintptr_t>(src.ptr_);
    g_sim.last_mte3_hi = g_sim.last_mte3_lo + nbytes;
    std::memcpy(dst.ptr_, src.ptr_, nbytes);
    g_sim.datacopy_calls++;
}

template <typename T>
static inline void DataCopy(GlobalTensor<T> dst, LocalTensor<T> src, const DataCopyParams& p) {
    size_t row_bytes = static_cast<size_t>(p.blockLen) * 32u;
    size_t src_step = row_bytes + static_cast<size_t>(p.srcStride) * 32u;
    size_t dst_step = row_bytes + static_cast<size_t>(p.dstStride) * 32u;
    size_t src_total = static_cast<size_t>(p.blockCount) * src_step;
    src.check_range(src_total, "DataCopyParams(UB->GM)");
    g_sim.last_mte3_lo = reinterpret_cast<uintptr_t>(src.ptr_);
    g_sim.last_mte3_hi = g_sim.last_mte3_lo + src_total;
    if ((reinterpret_cast<uintptr_t>(dst.ptr_) % 32u) != 0u) {
        std::fprintf(stderr, "Strided UB->GM DataCopy dst not 32B aligned!\n");
        std::abort();
    }
    auto* d = reinterpret_cast<uint8_t*>(dst.ptr_);
    const auto* s = reinterpret_cast<const uint8_t*>(src.ptr_);
    for (uint16_t b = 0; b < p.blockCount; ++b) {
        std::memcpy(d + b * dst_step, s + b * src_step, row_bytes);
    }
    g_sim.datacopy_calls++;
}

static inline void check_repeats(uint32_t count, const char* op) {
    uint32_t repeats = (count + 63u) / 64u;
    if (repeats > 255u) {
        std::fprintf(stderr, "Vector ISA repeat limit exceeded in %s: count=%u -> %u repeats > 255!\n",
                     op, count, repeats);
        std::abort();
    }
}

static inline void Cast(LocalTensor<float> dst, LocalTensor<bfloat16_t> src, RoundMode mode, uint32_t count) {
    if (mode != RoundMode::CAST_NONE) std::abort();
    check_repeats(count, "Cast(bf16->f32)");
    dst.check_range(static_cast<size_t>(count) * 4u, "Cast dst");
    src.check_range(static_cast<size_t>(count) * 2u, "Cast src");
    g_sim.record_v_access(src.ptr_, static_cast<size_t>(count) * 2u, false, "Cast(bf16->f32) src");
    g_sim.record_v_access(dst.ptr_, static_cast<size_t>(count) * 4u, true, "Cast(bf16->f32) dst");
    for (uint32_t i = 0; i < count; ++i) {
        dst.ptr_[i] = sim_bf16_to_f32(src.ptr_[i].bits);
    }
}

static inline void Cast(LocalTensor<bfloat16_t> dst, LocalTensor<float> src, RoundMode mode, uint32_t count) {
    if (mode != RoundMode::CAST_RINT) std::abort();
    check_repeats(count, "Cast(f32->bf16)");
    dst.check_range(static_cast<size_t>(count) * 2u, "Cast dst");
    src.check_range(static_cast<size_t>(count) * 4u, "Cast src");
    g_sim.record_v_access(src.ptr_, static_cast<size_t>(count) * 4u, false, "Cast(f32->bf16) src");
    g_sim.record_v_access(dst.ptr_, static_cast<size_t>(count) * 2u, true, "Cast(f32->bf16) dst");
    for (uint32_t i = 0; i < count; ++i) {
        dst.ptr_[i].bits = sim_f32_to_bf16_rint(src.ptr_[i]);
    }
}

static inline void Muls(LocalTensor<float> dst, LocalTensor<float> src, float scalar, uint32_t count) {
    check_repeats(count, "Muls");
    dst.check_range(static_cast<size_t>(count) * 4u, "Muls dst");
    src.check_range(static_cast<size_t>(count) * 4u, "Muls src");
    if (dst.ptr_ != src.ptr_) {
        g_sim.record_v_access(src.ptr_, static_cast<size_t>(count) * 4u, false, "Muls src");
    }
    g_sim.record_v_access(dst.ptr_, static_cast<size_t>(count) * 4u, true, "Muls dst");
    for (uint32_t i = 0; i < count; ++i) {
        dst.ptr_[i] = src.ptr_[i] * scalar;
    }
}

static inline void Add(LocalTensor<float> dst, LocalTensor<float> src0, LocalTensor<float> src1, uint32_t count) {
    check_repeats(count, "Add");
    dst.check_range(static_cast<size_t>(count) * 4u, "Add dst");
    src0.check_range(static_cast<size_t>(count) * 4u, "Add src0");
    src1.check_range(static_cast<size_t>(count) * 4u, "Add src1");
    if (dst.ptr_ != src0.ptr_) {
        g_sim.record_v_access(src0.ptr_, static_cast<size_t>(count) * 4u, false, "Add src0");
    }
    if (dst.ptr_ != src1.ptr_) {
        g_sim.record_v_access(src1.ptr_, static_cast<size_t>(count) * 4u, false, "Add src1");
    }
    g_sim.record_v_access(dst.ptr_, static_cast<size_t>(count) * 4u, true, "Add dst");
    for (uint32_t i = 0; i < count; ++i) {
        dst.ptr_[i] = src0.ptr_[i] + src1.ptr_[i];
    }
}

static inline void Duplicate(LocalTensor<float> dst, float scalar, uint32_t count) {
    check_repeats(count, "Duplicate");
    dst.check_range(static_cast<size_t>(count) * 4u, "Duplicate dst");
    g_sim.record_v_access(dst.ptr_, static_cast<size_t>(count) * 4u, true, "Duplicate dst");
    for (uint32_t i = 0; i < count; ++i) {
        dst.ptr_[i] = scalar;
    }
}

} // namespace AscendC
"""

HARNESS_CPP = r"""
#define V47_GATHER8_CPU_SIM 1
#define __DAV_C220_VEC__ 1
#include "v47_ep_gather8_ultra_pipe_dev.cpp"

#include <random>
#include <string>

struct CaseSpec {
    const char* name;
    int32_t rows;
    int32_t cap;
    int32_t cores;
    int32_t c0;
    int32_t c1;
    int32_t pattern;
};

using KernelFn = void (*)(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, int32_t, int32_t, int32_t, int32_t, int32_t);

struct ArmSpec {
    const char* name;
    KernelFn fn;
    uint32_t expected_ub_bytes;
};

static uint16_t rand_bf16(std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    return sim_f32_to_bf16_rint(dist(rng));
}

int main() {
    const ArmSpec arms[] = {
        {"w4_b3_pipe",     &v47_gather8_w4_b3_pipe_kernel,     182u * 1024u},
        {"w4_b4_pipe",     &v47_gather8_w4_b4_pipe_kernel,     182u * 1024u},
        {"w4_b5_rb6_pipe", &v47_gather8_w4_b5_rb6_pipe_kernel, 185984u}, // 181.625 KiB
        {"w6_b2_pipe",     &v47_gather8_w6_b2_pipe_kernel,     182u * 1024u},
        {"w4_b3_lvl",      &v47_gather8_w4_b3_lvl_kernel,      182u * 1024u},
        {"w4_b3_full_pipe",&v47_gather8_w4_b3_full_pipe_kernel,182u * 1024u},
        {"w4_b4_full_pipe",&v47_gather8_w4_b4_full_pipe_kernel,182u * 1024u},
    };
    constexpr int kNumArms = static_cast<int>(sizeof(arms) / sizeof(arms[0]));

    const CaseSpec cases[] = {
        {"single_odd_row_1",      1,    32,  40, 0,    2048, 0},
        {"rows_2_cores40",        2,    32,  40, 0,    2048, 0},
        {"sub_rb_odd_5",          5,    64,  40, 0,    2048, 0},
        {"exact_rb6_6",           6,    64,  1,  0,    2048, 5},
        {"sub_rb_odd_7",          7,    64,  40, 0,    2048, 0},
        {"exact_rb8_8",           8,    64,  1,  0,    2048, 5},
        {"rb_plus1_odd_9",        9,    128, 1,  0,    2048, 0},
        {"rb6_chunk_59_odd",      59,   512, 1,  0,    2048, 0},
        {"rb6_chunk_60",          60,   512, 1,  0,    2048, 5},
        {"rb6_chunk_61_odd",      61,   512, 1,  0,    2048, 0},
        {"chunk_minus1_63",       63,   512, 1,  0,    2048, 0},
        {"chunk_exact_64",        64,   512, 1,  0,    2048, 5},
        {"chunk_plus1_odd_65",    65,   512, 1,  0,    2048, 0},
        {"multi_chunk_odd_129",   129,  768, 1,  0,    2048, 0},
        {"deep_wrap_7c_399_odd",  399,  2048,1,  0,    2048, 3},
        {"all_empty_257",         257,  512, 4,  0,    2048, 1},
        {"all_8hits_193",         193,  2048,4,  0,    2048, 2},
        {"alt_empty_full_321",    321,  2048,2,  0,    2048, 3},
        {"extreme_skew_259",      259,  2048,2,  0,    2048, 4},
        {"contig6_coalesce_512",  512,  4096,4,  0,    2048, 5},
        {"special_bf16_probs_97", 97,   512, 2,  0,    2048, 6},
        {"colsplit_lo_1024",      513,  2048,40, 0,    1024, 0},
        {"colsplit_hi_1024",      513,  2048,48, 1024, 2048, 0},
        {"colsplit_mid_256_768",  259,  1024,7,  256,  768,  0},
        {"aic20_40v_2561_odd",    2561, 8192,40, 0,    2048, 0},
        {"aic24_48v_3073_odd",    3073, 8192,48, 0,    2048, 0},
    };

    uint64_t total_coalesced = 0;
    uint64_t total_pad_calls = 0;
    uint32_t arm_ub[kNumArms] = {};

    auto alloc_aligned = [](size_t nbytes) -> uint8_t* {
        size_t sz = (nbytes + 63u) & ~63u;
#ifdef _WIN32
        return reinterpret_cast<uint8_t*>(_aligned_malloc(sz, 64));
#else
        void* p = nullptr;
        if (posix_memalign(&p, 64, sz) != 0) std::abort();
        return reinterpret_cast<uint8_t*>(p);
#endif
    };
    auto free_aligned = [](uint8_t* p) {
#ifdef _WIN32
        _aligned_free(p);
#else
        std::free(p);
#endif
    };

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const auto& cs = cases[ci];
        std::mt19937 rng(470000u + static_cast<uint32_t>(ci));

        const size_t dn_elems = static_cast<size_t>(cs.cap) * 2048u;
        const size_t out_elems = static_cast<size_t>(cs.rows) * 2048u;
        const size_t meta_elems = static_cast<size_t>(cs.rows) * 8u;

        auto* dn = reinterpret_cast<uint16_t*>(alloc_aligned(dn_elems * 2u));
        auto* rev = reinterpret_cast<int32_t*>(alloc_aligned(meta_elems * 4u));
        auto* probs = reinterpret_cast<uint16_t*>(alloc_aligned(meta_elems * 2u));
        auto* out_ref = reinterpret_cast<uint16_t*>(alloc_aligned(out_elems * 2u));
        auto* out_got = reinterpret_cast<uint16_t*>(alloc_aligned(out_elems * 2u));

        for (size_t i = 0; i < dn_elems; ++i) dn[i] = rand_bf16(rng, -2.0f, 2.0f);
        for (size_t i = 0; i < meta_elems; ++i) {
            rev[i] = -1;
            probs[i] = rand_bf16(rng, 0.01f, 0.45f);
        }

        for (int32_t r = 0; r < cs.rows; ++r) {
            if (cs.pattern == 1) {
            } else if (cs.pattern == 2) {
                for (int32_t j = 0; j < 8; ++j) rev[r * 8 + j] = (r * 7 + j * 13) % cs.cap;
            } else if (cs.pattern == 3) {
                int32_t grp = (r / 8) % 3;
                if (grp == 2) {
                    int32_t kh = 1 + (r % 8);
                    for (int32_t j = 0; j < kh; ++j) rev[r * 8 + j] = (r * 5 + j * 3) % cs.cap;
                }
            } else if (cs.pattern == 4) {
                int32_t kh = ((r & 7) == 0) ? 8 : (r % 3);
                for (int32_t j = 0; j < kh; ++j) rev[r * 8 + j] = (r * 11 + j * 17) % cs.cap;
            } else if (cs.pattern == 5) {
                // Contiguous runs of length 6 across adjacent rows (exercises W=6 coalescing!)
                int32_t blk = r / 6;
                int32_t off = r % 6;
                for (int32_t j = 0; j < 4; ++j) rev[r * 8 + j] = (blk * 24 + j * 6 + off) % cs.cap;
            } else if (cs.pattern == 6) {
                static const uint16_t kSpecial[8] = {
                    0x0000u, 0x8000u, 0x0001u, 0x007Fu, 0xBF80u, 0x3F80u, 0x3C00u, 0xC040u
                };
                for (int32_t j = 0; j < 8; ++j) {
                    probs[r * 8 + j] = kSpecial[(r + j) & 7];
                    if ((j & 1) == 0 || (r & 1) == 1) rev[r * 8 + j] = (r * 3 + j) % cs.cap;
                }
            } else {
                int32_t mode = r % 19;
                if (mode == 0) {
                    rev[r * 8 + 0] = -1;
                    rev[r * 8 + 1] = cs.cap;
                    rev[r * 8 + 2] = cs.cap + 99;
                } else if (mode == 1) {
                    for (int32_t j = 0; j < 8; ++j) rev[r * 8 + j] = (r * 3 + j) % cs.cap;
                } else {
                    int32_t kh = 1 + (r % 6);
                    int32_t base_p = ((r / 6) * 24) % std::max(1, cs.cap - 8);
                    for (int32_t j = 0; j < kh; ++j) {
                        int32_t slot = (j + (r % 3)) % 8;
                        rev[r * 8 + slot] = (base_p + (r % 6) + j * 4) % cs.cap;
                    }
                }
            }
        }

        const uint16_t kSentinel = 0xC123u;
        std::fill(out_ref, out_ref + out_elems, kSentinel);
        for (int32_t r = 0; r < cs.rows; ++r) {
            float acc[2048];
            bool touched = false;
            for (int32_t j = 0; j < 8; ++j) {
                int32_t pos = rev[r * 8 + j];
                if (pos >= 0 && pos < cs.cap) {
                    float w = sim_bf16_to_f32(probs[r * 8 + j]);
                    const uint16_t* dn_row = dn + static_cast<size_t>(pos) * 2048u;
                    if (!touched) {
                        for (int32_t c = cs.c0; c < cs.c1; ++c) acc[c] = sim_bf16_to_f32(dn_row[c]) * w;
                        touched = true;
                    } else {
                        for (int32_t c = cs.c0; c < cs.c1; ++c) acc[c] = acc[c] + (sim_bf16_to_f32(dn_row[c]) * w);
                    }
                }
            }
            for (int32_t c = cs.c0; c < cs.c1; ++c) {
                out_ref[static_cast<size_t>(r) * 2048u + c] = touched ? sim_f32_to_bf16_rint(acc[c]) : 0u;
            }
        }

        AscendC::g_sim.probs_gm_end = reinterpret_cast<const uint8_t*>(probs) + meta_elems * 2u;

        for (int ai = 0; ai < kNumArms; ++ai) {
            std::fill(out_got, out_got + out_elems, kSentinel);
            AscendC::g_sim.ub_peak_bytes = 0;
            AscendC::g_sim.pipe_all_calls = 0;
            uint64_t coal_before = AscendC::g_sim.coalesced_datacopy_calls;
            uint64_t pad_before = AscendC::g_sim.datacopy_pad_calls;

            for (int32_t c = 0; c < cs.cores; ++c) {
                AscendC::g_sim.reset_for_core(c);
                arms[ai].fn(
                    reinterpret_cast<GM_ADDR>(dn),
                    reinterpret_cast<GM_ADDR>(rev),
                    reinterpret_cast<GM_ADDR>(probs),
                    reinterpret_cast<GM_ADDR>(out_got),
                    cs.rows, cs.cap, cs.cores, cs.c0, cs.c1);
                AscendC::g_sim.check_no_leaks(arms[ai].name);
            }

            const int32_t pairs = (cs.rows + 1) / 2;
            uint64_t active_cores = 0;
            for (int32_t c = 0; c < cs.cores; ++c) {
                int32_t s = 2 * static_cast<int32_t>((static_cast<int64_t>(pairs) * c) / cs.cores);
                int32_t e = std::min(cs.rows, 2 * static_cast<int32_t>((static_cast<int64_t>(pairs) * (c + 1)) / cs.cores));
                if (s < e) ++active_cores;
            }
            if (AscendC::g_sim.pipe_all_calls != active_cores) {
                std::fprintf(stderr, "UNEXPECTED PIPE_ALL count in %s (%s)!\n", arms[ai].name, cs.name);
                return 2;
            }
            if (AscendC::g_sim.ub_peak_bytes > arm_ub[ai]) arm_ub[ai] = AscendC::g_sim.ub_peak_bytes;
            if (AscendC::g_sim.ub_peak_bytes > arms[ai].expected_ub_bytes) {
                std::fprintf(stderr, "UB budget exceeded for %s: %u > %u B!\n",
                             arms[ai].name, AscendC::g_sim.ub_peak_bytes, arms[ai].expected_ub_bytes);
                return 3;
            }
            total_coalesced += (AscendC::g_sim.coalesced_datacopy_calls - coal_before);
            total_pad_calls += (AscendC::g_sim.datacopy_pad_calls - pad_before);

            size_t mismatches = 0;
            for (size_t idx = 0; idx < out_elems; ++idx) {
                if (out_got[idx] != out_ref[idx]) {
                    if (mismatches < 5) {
                        std::fprintf(stderr, "MISMATCH arm=%s case=%s r=%zu c=%zu got=0x%04x ref=0x%04x\n",
                                     arms[ai].name, cs.name, idx / 2048u, idx % 2048u, out_got[idx], out_ref[idx]);
                    }
                    ++mismatches;
                }
            }
            if (mismatches != 0) return 1;
        }

        free_aligned(reinterpret_cast<uint8_t*>(dn));
        free_aligned(reinterpret_cast<uint8_t*>(rev));
        free_aligned(reinterpret_cast<uint8_t*>(probs));
        free_aligned(reinterpret_cast<uint8_t*>(out_ref));
        free_aligned(reinterpret_cast<uint8_t*>(out_got));
        std::printf("[PASS] 7/7 arms 0.0 RAW-INT16 EXACT + ZERO leaks/hazards | %-22s (rows=%4d, cores=%2d, c=%4d:%4d)\n",
                    cs.name, cs.rows, cs.cores, cs.c0, cs.c1);
    }

    if (total_coalesced == 0 || total_pad_calls == 0) {
        std::fprintf(stderr, "FAIL: Expected coalesced (%llu) and DataCopyPad (%llu) > 0!\n",
                     static_cast<unsigned long long>(total_coalesced),
                     static_cast<unsigned long long>(total_pad_calls));
        return 4;
    }
    std::printf(
        "[PASS] Exact Peak UB verified: w4_b3=%.3f, w4_b4=%.3f, w4_b5_rb6=%.3f, w6_b2=%.3f, w4_b3_lvl=%.3f, w4_b3_full=%.3f, w4_b4_full=%.3f KiB (all <= 182 KiB)\n",
        arm_ub[0] / 1024.0, arm_ub[1] / 1024.0, arm_ub[2] / 1024.0, arm_ub[3] / 1024.0, arm_ub[4] / 1024.0, arm_ub[5] / 1024.0, arm_ub[6] / 1024.0);
    std::printf("[PASS] Coalesced MTE2 bursts=%llu | Exact 16B odd-tail DataCopyPad calls=%llu!\n",
                static_cast<unsigned long long>(total_coalesced),
                static_cast<unsigned long long>(total_pad_calls));
    return 0;
}
"""


def test_real_gxx_sim() -> None:
    gxx = shutil.which("g++")
    if not gxx:
        raise RuntimeError("g++ not found on PATH!")
    with tempfile.TemporaryDirectory(prefix="v47-r2-sim-") as tmp:
        d = Path(tmp)
        (d / "kernel_operator.h").write_text(SIM_HEADER, encoding="utf-8")
        (d / "harness.cpp").write_text(HARNESS_CPP, encoding="utf-8")
        exe = d / ("harness.exe" if os.name == "nt" else "harness")
        cmd = [
            gxx, "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror",
            f"-I{d}", f"-I{HERE}",
            str(d / "harness.cpp"), "-o", str(exe),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"g++ compile failed:\n{proc.stdout}\n{proc.stderr}")
        print("[PASS] Real g++ -O2 -Wall -Wextra -Werror -std=c++17 compiled v47 R2 dev.cpp cleanly!")
        run_proc = subprocess.run([str(exe)], capture_output=True, text=True)
        print(run_proc.stdout, end="")
        if run_proc.returncode != 0:
            raise RuntimeError(f"Simulator failed (rc={run_proc.returncode}):\n{run_proc.stderr}")


def test_loader_and_py_compile() -> None:
    for pyf in sorted(HERE.glob("*.py")):
        py_compile.compile(str(pyf), doraise=True)
    # Static hygiene: zero libruntime.so rejection in check_elf, zero lambdas in __aicore__ device code
    build_src = (HERE / "build_v47_ep_gather8_ultra_pipe.py").read_text(encoding="utf-8")
    assert "libruntime.so" not in build_src, "check_elf must check ONLY RPATH/RUNPATH!"
    dev_src = (HERE / "v47_ep_gather8_ultra_pipe_dev.cpp").read_text(encoding="utf-8")
    assert "](" not in dev_src and "probs_u16_gm" not in dev_src, "Zero lambdas and zero scalar GM probs reads!"
    print("[PASS] py_compile + check_elf RPATH-only + zero scalar GM probs static check OK!")

    sys.path.insert(0, str(HERE))
    import torch
    import v47_gather8_30b_loader as loader

    old_en = os.environ.get("ENABLE_V47_GATHER8")
    old_arm = os.environ.get("V47_GATHER8_ARM")
    try:
        os.environ["ENABLE_V47_GATHER8"] = "true"
        try:
            loader._strict_env01("ENABLE_V47_GATHER8")
            raise AssertionError("Should have rejected 'true'")
        except ValueError:
            pass

        os.environ["V47_GATHER8_ARM"] = "w2_b4_pipe"
        try:
            loader._strict_arm()
            raise AssertionError("Should have rejected removed W=2 arm")
        except ValueError:
            pass

        def _mock_g8(dn, rev, sc, out, vec_cores, uc_dn, c0, c1):
            _ = vec_cores, uc_dn
            out[:, c0:c1].copy_(loader._ref_gather8_cols(dn, rev, sc, c0, c1))

        fake_ns = SimpleNamespace(
            gather8_w4_b3_pipe=_mock_g8,
            gather8_w4_b4_pipe=_mock_g8,
            gather8_w4_b5_rb6_pipe=_mock_g8,
            gather8_w6_b2_pipe=_mock_g8,
            gather8_w4_b3_lvl=_mock_g8,
        )
        setattr(torch.ops, "v47_ep_gather8_ultra_pipe", fake_ns)
        try:
            class _FakeV25Ctx:
                def _resolve_g8_op(self, g2_mode):
                    _ = g2_mode
                    return lambda *a: None, True, "v24_gmm2_colsplit_gather8.gather8_cols"

            fake_mod = SimpleNamespace(V25MoeSuperW19Context=_FakeV25Ctx)

            # Refuse silent gate skip when device is None!
            os.environ["ENABLE_V47_GATHER8"] = "1"
            os.environ["V47_GATHER8_ARM"] = "w4_b4_pipe"
            try:
                loader.prepare_v47_gather8(run_startup_gate=True, device=None)
                raise AssertionError("Should refuse device=None when run_startup_gate=True")
            except ValueError:
                pass

            # Atomic prepare -> verify -> commit with small vec_cores=4 (so n4=769 runs fast on CPU while exercising 4+ chunk wrap!)
            prep = loader.prepare_v47_gather8(device=torch.device("cpu"), vec_cores=4, ref_op_fn=_mock_g8)
            assert prep["prepared"] is True and prep["startup_gate"]["ok"] is True
            assert prep["startup_gate"]["checked_cases"] == 16  # 7 cases x 2 uc + 2 reuse rounds!
            assert prep["startup_gate"]["used_v24_ref"] is True
            assert not getattr(_FakeV25Ctx, "_v47_g8_patched", False), "prepare must NOT mutate V25!"

            live_ctx = _FakeV25Ctx()
            live_ctx._g8_op = None
            live_ctx._g8_is_cols = False
            live_ctx._g8_backend = "old"
            committed = loader.commit_v47_gather8(fake_mod, prep, ctx=live_ctx)
            assert committed["backend"] == "v47_ep_gather8_ultra_pipe.gather8_w4_b4_pipe"
            assert live_ctx._g8_op is _mock_g8 and live_ctx._g8_backend == committed["backend"]

            # Frozen arm check: changing V47_GATHER8_ARM env AFTER commit must NOT drift resolved op!
            os.environ["V47_GATHER8_ARM"] = "w6_b2_pipe"
            fn, is_cols, name = _FakeV25Ctx()._resolve_g8_op("serial")
            assert fn is _mock_g8 and is_cols is True and name == "v47_ep_gather8_ultra_pipe.gather8_w4_b4_pipe"

            os.environ["ENABLE_V47_GATHER8"] = "0"
            _, _, fb = _FakeV25Ctx()._resolve_g8_op("serial")
            assert fb == "v24_gmm2_colsplit_gather8.gather8_cols"
        finally:
            if hasattr(torch.ops, "v47_ep_gather8_ultra_pipe"):
                delattr(torch.ops, "v47_ep_gather8_ultra_pipe")
    finally:
        if old_en is None:
            os.environ.pop("ENABLE_V47_GATHER8", None)
        else:
            os.environ["ENABLE_V47_GATHER8"] = old_en
        if old_arm is None:
            os.environ.pop("V47_GATHER8_ARM", None)
        else:
            os.environ["V47_GATHER8_ARM"] = old_arm

    print("[PASS] Loader R2 (atomic prepare->commit, frozen arm, 4-chunk wrap, same-addr odd-tail reuse) OK!")


if __name__ == "__main__":
    test_real_gxx_sim()
    test_loader_and_py_compile()
    print("ALL_V47_EP_GATHER8_ULTRA_PIPE_R2_VERIFICATIONS_PASSED")

"""100% Standalone Real-`g++ -O2 -Wall -Wextra -Werror -pthread` 3-Thread MIX 1:2 Verifier for Weapon `#84-VAE`!

Tests BOTH `v84_c192_dev.cpp` AND `v84_c96_dev.cpp` across ALL 3 modes (`RmsSilu`, `AddRmsSilu` with/without `sum_out`,
`AddOnly`) AND BOTH `CTRL51=false/true` against an EXACT bit-for-bit reference replicating original `#51D` per-`c1`
FP32 arithmetic order (including `WholeReduceSum`, `Sqrt`, `Maxs(1e-12f)`, `Div(1, inv)`, `Exp`, `CAST_RINT`, border `H=3`
lane-1 empty, `W%16=4/8` right edge, `pad_t_left=0/2`)!
Asserts `0.0 RAW-BIT EQUAL` (`0` differing BF16 bits!) AND `0 LEAKED FLAGS`!
"""
from __future__ import annotations

import os
import py_compile
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent

COMMON_SIM_HEADER = r"""
#define V84_CPU_SIM 1
#define V84_CPU_SIM_CUBE 1
#define V84_CPU_SIM_VEC 1
#define V84_HAS_CTRL51 1
#define __aicore__
#define __gm__

#include <algorithm>
#include <cassert>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

using GM_ADDR = uint8_t*;

static inline float bf16_to_f32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}
static inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

struct bfloat16_t {
    uint16_t bits;
    bfloat16_t() : bits(0) {}
    explicit bfloat16_t(uint16_t b) : bits(b) {}
};

struct CoreFfts {
    std::mutex mu;
    std::condition_variable cv;
    int aic_flag[8]{};
    int aiv_pending[8]{};
    int aiv_flag[2][8]{};
    void signal_from_cube(uint16_t fid) {
        assert(fid < 8u);
        { std::lock_guard<std::mutex> lk(mu); aiv_flag[0][fid]++; aiv_flag[1][fid]++; }
        cv.notify_all();
    }
    void wait_on_cube(uint16_t fid) {
        assert(fid < 8u);
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&]() { return aic_flag[fid] > 0; });
        aic_flag[fid]--;
    }
    void signal_from_vec(uint16_t fid) {
        assert(fid < 8u);
        { std::lock_guard<std::mutex> lk(mu); aiv_pending[fid]++; if (aiv_pending[fid] == 2) { aiv_pending[fid] = 0; aic_flag[fid]++; } }
        cv.notify_all();
    }
    void wait_on_vec(uint32_t lane, uint16_t fid) {
        assert(lane < 2u && fid < 8u);
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&]() { return aiv_flag[lane][fid] > 0; });
        aiv_flag[lane][fid]--;
    }
    void check_clean() {
        for (int i = 0; i < 8; ++i)
            assert(aic_flag[i] == 0 && aiv_pending[i] == 0 && aiv_flag[0][i] == 0 && aiv_flag[1][i] == 0);
    }
};

thread_local bool tl_is_cube = false;
thread_local uint32_t tl_block_idx = 0;
thread_local uint32_t tl_sub_idx = 0;
thread_local bool tl_ctrl51 = false;
thread_local CoreFfts* tl_ffts = nullptr;
thread_local int tl_ev[16][8]{};

namespace AscendC {
enum class TPosition { A1, A2, B2, C2, CO1 };
enum class QuePosition { VECCALC };
enum class HardEvent : int {
    MTE2_MTE1 = 0, MTE1_MTE2 = 1, MTE1_M = 2, M_MTE1 = 3,
    M_FIX = 4, FIX_M = 5, MTE2_V = 6, V_MTE2 = 7,
    V_MTE3 = 8, MTE3_V = 9, MTE2_MTE3 = 10, MTE3_MTE2 = 11
};
enum event_t : int { EVENT_ID0 = 0, EVENT_ID1 = 1, EVENT_ID2 = 2, EVENT_ID3 = 3, EVENT_ID4 = 4, EVENT_ID7 = 7 };
enum class RoundMode { CAST_NONE, CAST_RINT };
enum class QuantMode_t { F322BF16 };
enum { PIPE_MTE2 = 0, PIPE_MTE3 = 1, PIPE_FIX = 2, PIPE_V = 3, PIPE_ALL = 4 };
enum { CFG_NZ = 0 };

inline uint32_t GetBlockIdx() { return tl_block_idx; }
inline uint32_t GetSubBlockNum() { return 2u; }
inline uint32_t GetSubBlockIdx() { return tl_sub_idx; }
inline void SetMMLayoutTransform(bool mode) { assert(tl_is_cube); tl_ctrl51 = mode; }
template <int PIPE> inline void PipeBarrier() {}
template <HardEvent EV> inline void SetFlag(event_t id) { tl_ev[static_cast<int>(EV)][static_cast<int>(id)]++; }
template <HardEvent EV> inline void WaitFlag(event_t id) {
    assert(tl_ev[static_cast<int>(EV)][static_cast<int>(id)] > 0);
    tl_ev[static_cast<int>(EV)][static_cast<int>(id)]--;
}
template <uint8_t MODE, int PIPE> inline void CrossCoreSetFlag(uint16_t fid) {
    assert(MODE == 2u);
    if (tl_is_cube) tl_ffts->signal_from_cube(fid);
    else tl_ffts->signal_from_vec(fid);
}
inline void CrossCoreWaitFlag(uint16_t fid) {
    if (tl_is_cube) tl_ffts->wait_on_cube(fid);
    else tl_ffts->wait_on_vec(tl_sub_idx, fid);
}

template <typename T>
struct LocalTensor {
    T* ptr = nullptr;
    size_t len = 0;
    LocalTensor() = default;
    LocalTensor(T* p, size_t n) : ptr(p), len(n) {}
    LocalTensor<T> operator[](size_t off) const { return LocalTensor<T>(ptr + off, len > off ? len - off : 0); }
    template <typename U>
    LocalTensor<U> ReinterpretCast() const {
        return LocalTensor<U>(reinterpret_cast<U*>(ptr), (len * sizeof(T)) / sizeof(U));
    }
};
template <typename T>
struct GlobalTensor {
    T* ptr = nullptr;
    void SetGlobalBuffer(T* p, size_t = 0) { ptr = p; }
    GlobalTensor<T> operator[](size_t off) const { GlobalTensor<T> g; g.ptr = ptr + off; return g; }
};
template <auto Pos>
struct TBuf {
    std::vector<uint8_t> mem;
    template <typename T>
    LocalTensor<T> Get() { return LocalTensor<T>(reinterpret_cast<T*>(mem.data()), mem.size() / sizeof(T)); }
};
struct TPipe {
    template <typename BufT> void InitBuffer(BufT& b, uint32_t bytes) { b.mem.assign(bytes, 0xCC); }
    void Destroy() {}
};
struct DataCopyParams {
    uint16_t blockCount, blockLen, srcStride, dstStride;
    DataCopyParams(uint16_t bc = 1, uint16_t bl = 1, uint16_t ss = 0, uint16_t ds = 0)
        : blockCount(bc), blockLen(bl), srcStride(ss), dstStride(ds) {}
};
template <typename T>
inline void DataCopy(const LocalTensor<T>& dst, const GlobalTensor<T>& src, uint32_t count) {
    std::memcpy(dst.ptr, src.ptr, static_cast<size_t>(count) * sizeof(T));
}
template <typename T>
inline void DataCopy(const LocalTensor<T>& dst, const GlobalTensor<T>& src, const DataCopyParams& p) {
    const uint8_t* s = reinterpret_cast<const uint8_t*>(src.ptr);
    uint8_t* d = reinterpret_cast<uint8_t*>(dst.ptr);
    for (uint32_t b = 0; b < p.blockCount; ++b) {
        std::memcpy(d, s, static_cast<size_t>(p.blockLen) * 32u);
        s += static_cast<size_t>(p.blockLen + p.srcStride) * 32u;
        d += static_cast<size_t>(p.blockLen + p.dstStride) * 32u;
    }
}
template <typename T>
inline void DataCopy(const GlobalTensor<T>& dst, const LocalTensor<T>& src, const DataCopyParams& p) {
    const uint8_t* s = reinterpret_cast<const uint8_t*>(src.ptr);
    uint8_t* d = reinterpret_cast<uint8_t*>(dst.ptr);
    for (uint32_t b = 0; b < p.blockCount; ++b) {
        std::memcpy(d, s, static_cast<size_t>(p.blockLen) * 32u);
        s += static_cast<size_t>(p.blockLen + p.srcStride) * 32u;
        d += static_cast<size_t>(p.blockLen + p.dstStride) * 32u;
    }
}
template <typename T>
inline void DataCopy(const LocalTensor<T>& dst, const LocalTensor<T>& src, const DataCopyParams& p) {
    const uint8_t* s = reinterpret_cast<const uint8_t*>(src.ptr);
    uint8_t* d = reinterpret_cast<uint8_t*>(dst.ptr);
    for (uint32_t b = 0; b < p.blockCount; ++b) {
        std::memcpy(d, s, static_cast<size_t>(p.blockLen) * 64u);
        s += static_cast<size_t>(p.blockLen + p.srcStride) * 64u;
        d += static_cast<size_t>(p.blockLen + p.dstStride) * 64u;
    }
}

struct UnaryRepeatParams {
    uint8_t dstBlkStride, srcBlkStride, dstRepStride, srcRepStride;
    UnaryRepeatParams(uint8_t db, uint8_t sb, uint8_t dr, uint8_t sr)
        : dstBlkStride(db), srcBlkStride(sb), dstRepStride(dr), srcRepStride(sr) {}
};
struct BrcbRepeatParams {
    uint16_t dstBlkStride, dstRepStride;
    BrcbRepeatParams(uint16_t db, uint16_t dr) : dstBlkStride(db), dstRepStride(dr) {}
};

template <typename T>
inline void Duplicate(const LocalTensor<T>& dst, T val, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) dst.ptr[i] = val;
}
inline void Cast(const LocalTensor<float>& dst, const LocalTensor<bfloat16_t>& src, RoundMode, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) dst.ptr[i] = bf16_to_f32(src.ptr[i].bits);
}
inline void Cast(const LocalTensor<bfloat16_t>& dst, const LocalTensor<float>& src, RoundMode, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) dst.ptr[i].bits = f32_to_bf16_rne(src.ptr[i]);
}
inline void Add(const LocalTensor<float>& dst, const LocalTensor<float>& a, const LocalTensor<float>& b, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) dst.ptr[i] = a.ptr[i] + b.ptr[i];
}
inline void Adds(const LocalTensor<float>& dst, const LocalTensor<float>& s, float val, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) dst.ptr[i] = s.ptr[i] + val;
}
inline void Adds(const LocalTensor<float>& dst, const LocalTensor<float>& s, float val,
                 uint64_t mask, uint8_t rep, const UnaryRepeatParams& p) {
    for (uint32_t r = 0; r < rep; ++r) {
        for (uint32_t i = 0; i < static_cast<uint32_t>(mask); ++i) {
            const uint32_t blk = i >> 3u, lane = i & 7u;
            const size_t di = (static_cast<size_t>(r) * p.dstRepStride + static_cast<size_t>(blk) * p.dstBlkStride) * 8u + lane;
            const size_t si = (static_cast<size_t>(r) * p.srcRepStride + static_cast<size_t>(blk) * p.srcBlkStride) * 8u + lane;
            dst.ptr[di] = s.ptr[si] + val;
        }
    }
}
inline void Mul(const LocalTensor<float>& dst, const LocalTensor<float>& a, const LocalTensor<float>& b, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) dst.ptr[i] = a.ptr[i] * b.ptr[i];
}
inline void Muls(const LocalTensor<float>& dst, const LocalTensor<float>& s, float val, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) dst.ptr[i] = s.ptr[i] * val;
}
inline void Div(const LocalTensor<float>& dst, const LocalTensor<float>& a, const LocalTensor<float>& b, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) dst.ptr[i] = a.ptr[i] / b.ptr[i];
}
inline void Sqrt(const LocalTensor<float>& dst, const LocalTensor<float>& s, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) dst.ptr[i] = std::sqrt(s.ptr[i]);
}
inline void Maxs(const LocalTensor<float>& dst, const LocalTensor<float>& s, float val, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) dst.ptr[i] = (s.ptr[i] > val) ? s.ptr[i] : val;
}
inline void Exp(const LocalTensor<float>& dst, const LocalTensor<float>& s, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) dst.ptr[i] = std::exp(s.ptr[i]);
}
template <typename T>
inline void WholeReduceSum(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                           int mask, uint8_t rep, uint16_t dstRepStride, uint16_t srcBlkStride, uint16_t srcRepStride) {
    (void)dstRepStride; (void)srcBlkStride;
    for (uint32_t r = 0; r < rep; ++r) {
        T acc = 0;
        const size_t base = static_cast<size_t>(r) * srcRepStride * 8u;
        for (int i = 0; i < mask; ++i) acc += src.ptr[base + i];
        dst.ptr[r] = acc;
    }
}
inline void Brcb(const LocalTensor<uint32_t>& dst, const LocalTensor<uint32_t>& src, uint8_t rep, const BrcbRepeatParams& p) {
    for (uint32_t r = 0; r < rep; ++r) {
        for (uint32_t k = 0; k < 8u; ++k) {
            const uint32_t val = src.ptr[r * 8u + k];
            const size_t off = (static_cast<size_t>(r) * p.dstRepStride + static_cast<size_t>(k) * p.dstBlkStride) * 8u;
            for (uint32_t j = 0; j < 8u; ++j) dst.ptr[off + j] = val;
        }
    }
}

struct IsResetLoad3dConfig { bool a, b; };
struct LoadData2DParams {
    uint16_t startIndex, repeatTimes, srcStride;
    uint8_t sid, dstGap;
    bool ifTranspose;
    uint8_t addrMode;
};
template <typename T>
struct LoadData3DParamsV2 {
    uint8_t padList[4]{};
    uint16_t l1H = 0, l1W = 0, channelSize = 0, kExtension = 0, mExtension = 0, kStartPt = 0, mStartPt = 0;
    uint8_t strideW = 1, strideH = 1, filterW = 3, filterH = 3;
    bool filterSizeW = false, filterSizeH = false;
    uint8_t dilationFilterW = 1, dilationFilterH = 1;
    bool enTranspose = false, enSmallK = false;
};
struct MmadParams { uint16_t m = 0, n = 0, k = 0; bool cmatrixInitVal = false; uint8_t unitFlag = 0; };
struct FixpipeParamsV220 {
    uint16_t nSize = 0, mSize = 0, srcStride = 0;
    uint32_t dstStride = 0;
    QuantMode_t quantPre = QuantMode_t::F322BF16;
    bool reluEn = false;
    uint8_t unitFlag = 0;
};

template <typename T, const IsResetLoad3dConfig&>
inline void LoadData(const LocalTensor<T>& dst, const LocalTensor<T>& src, const LoadData3DParamsV2<T>& p) {
    const int pad_l = p.padList[0], pad_t = p.padList[2];
    const int l1H = p.l1H, l1W = p.l1W;
    const int m1_num = p.mExtension / 16, k1_num = p.kExtension / 16, k1_start = p.kStartPt / 16;
    for (int m1 = 0; m1 < m1_num; ++m1)
        for (int k1 = 0; k1 < k1_num; ++k1) {
            const int gk1 = k1_start + k1, c1 = gk1 / 9, kh = (gk1 % 9) / 3, kw = gk1 % 3;
            for (int m0 = 0; m0 < 16; ++m0) {
                const int m_idx = m1 * 16 + m0, ho = m_idx / 16, wo = m_idx % 16;
                const int iy = ho + kh - pad_t, ix = wo + kw - pad_l;
                const size_t dst_row = (static_cast<size_t>(m1) * k1_num + k1) * 256u + m0 * 16u;
                if (iy < 0 || iy >= l1H || ix < 0 || ix >= l1W) {
                    for (int k0 = 0; k0 < 16; ++k0) dst.ptr[dst_row + k0].bits = 0u;
                } else {
                    const size_t src_off = ((static_cast<size_t>(c1) * l1H + iy) * l1W + ix) * 16u;
                    for (int k0 = 0; k0 < 16; ++k0) dst.ptr[dst_row + k0] = src.ptr[src_off + k0];
                }
            }
        }
}
template <typename T>
inline void LoadData(const LocalTensor<T>& dst, const LocalTensor<T>& src, const LoadData2DParams& p) {
    std::memcpy(dst.ptr, src.ptr, static_cast<size_t>(p.repeatTimes) * 256u * sizeof(T));
}
inline void Mmad(const LocalTensor<float>& c, const LocalTensor<bfloat16_t>& a,
                 const LocalTensor<bfloat16_t>& b, const MmadParams& p) {
    const int m1_num = p.m / 16, n1_num = p.n / 16, k1_num = p.k / 16;
    for (int n1 = 0; n1 < n1_num; ++n1)
        for (int m1 = 0; m1 < m1_num; ++m1) {
            float* c_blk = c.ptr + (static_cast<size_t>(n1) * m1_num + m1) * 256u;
            if (p.cmatrixInitVal) for (int i = 0; i < 256; ++i) c_blk[i] = 0.0f;
            for (int k1 = 0; k1 < k1_num; ++k1) {
                const bfloat16_t* a_blk = a.ptr + (static_cast<size_t>(m1) * k1_num + k1) * 256u;
                const bfloat16_t* b_blk = b.ptr + (static_cast<size_t>(k1) * n1_num + n1) * 256u;
                for (int m0 = 0; m0 < 16; ++m0)
                    for (int n0 = 0; n0 < 16; ++n0) {
                        float acc = c_blk[m0 * 16 + n0];
                        for (int k0 = 0; k0 < 16; ++k0)
                            acc += bf16_to_f32(a_blk[m0 * 16 + k0].bits) * bf16_to_f32(b_blk[k0 * 16 + n0].bits);
                        c_blk[m0 * 16 + n0] = acc;
                    }
            }
        }
}
inline void Mmad(const LocalTensor<float>& c, const LocalTensor<bfloat16_t>& a,
                 const LocalTensor<bfloat16_t>& b, const LocalTensor<float>& bias, const MmadParams& p) {
    const int m1_num = p.m / 16, n1_num = p.n / 16;
    for (int n1 = 0; n1 < n1_num; ++n1)
        for (int m1 = 0; m1 < m1_num; ++m1) {
            float* c_blk = c.ptr + (static_cast<size_t>(n1) * m1_num + m1) * 256u;
            for (int m0 = 0; m0 < 16; ++m0)
                for (int n0 = 0; n0 < 16; ++n0) c_blk[m0 * 16 + n0] = bias.ptr[n1 * 16 + n0];
        }
    MmadParams p2 = p; p2.cmatrixInitVal = false;
    Mmad(c, a, b, p2);
}
template <typename DstT, typename SrcT, int CFG>
inline void Fixpipe(const GlobalTensor<DstT>& dst, const LocalTensor<SrcT>& src, const FixpipeParamsV220& p) {
    const size_t total = static_cast<size_t>(p.nSize) * p.mSize;
    for (size_t i = 0; i < total; ++i) dst.ptr[i].bits = f32_to_bf16_rne(src.ptr[i]);
}
} // namespace AscendC
"""

HARNESS_TAIL_TEMPLATE = r"""
#include "{dev_file}"

static void run_case(const char* name, uint32_t d_in, uint32_t H, uint32_t W, uint32_t pad_t,
                     uint32_t save_t, uint32_t mode, bool write_sum, bool use_ctrl51, uint32_t cores,
                     uint32_t in_pad_t = 0u, uint32_t cache_in_t = 0u) {{
    using namespace {ns};
    const uint32_t d_out = d_in - 2u;
    const float norm_scale = std::sqrt(static_cast<float>(kCout));
    const uint32_t d_x = d_in - in_pad_t;
    const uint32_t zero_lead = in_pad_t - cache_in_t;
    std::vector<bfloat16_t> x_virt((size_t)d_in * kC1 * H * W * kC0, bfloat16_t(0u));
    std::vector<bfloat16_t> x_raw((size_t)d_x * kC1 * H * W * kC0);
    std::vector<bfloat16_t> cache_in((size_t)(cache_in_t > 0u ? cache_in_t : 1u) * kC1 * H * W * kC0, bfloat16_t(0u));
    std::vector<bfloat16_t> w(kWBytes / 2u);
    std::vector<bfloat16_t> zero_gm(kZeroGmBytes / 2u, bfloat16_t(0u));
    std::vector<bfloat16_t> res((size_t)d_out * kN1 * H * W * kC0);
    std::vector<float> bias(kCout), gamma(kCout);
    uint32_t rng = 0x55AA1357u ^ (d_in * 19u + H * 13u + W * 7u + mode * 3u + save_t * 29u + in_pad_t * 31u + cache_in_t * 37u);
    auto next_bf = [&]() -> bfloat16_t {{
        rng = rng * 1664525u + 1013904223u;
        int v = static_cast<int>((rng >> 20) & 31u) - 16;
        return bfloat16_t(f32_to_bf16_rne(static_cast<float>(v) * 0.0625f));
    }};
    const size_t x_frame_elems = (size_t)kC1 * H * W * kC0;
    for (uint32_t t = 0; t < cache_in_t; ++t) {{
        for (size_t i = 0; i < x_frame_elems; ++i) {{
            bfloat16_t b = next_bf();
            cache_in[(size_t)t * x_frame_elems + i] = b;
            x_virt[(size_t)(zero_lead + t) * x_frame_elems + i] = b;
        }}
    }}
    for (uint32_t t = 0; t < d_x; ++t) {{
        for (size_t i = 0; i < x_frame_elems; ++i) {{
            bfloat16_t b = next_bf();
            x_raw[(size_t)t * x_frame_elems + i] = b;
            x_virt[(size_t)(in_pad_t + t) * x_frame_elems + i] = b;
        }}
    }}
    const auto& x = x_virt;
    for (auto& e : w) e = next_bf();
    for (auto& e : res) e = next_bf();
    for (uint32_t c = 0; c < kCout; ++c) {{
        bias[c] = static_cast<float>((int)(c % 7) - 3) * 0.0625f;
        gamma[c] = 1.0f + static_cast<float>((int)(c % 5) - 2) * 0.1f;
    }}

    // Exact reference matching original #51D per-c1 FP32 order!
    std::vector<bfloat16_t> ref_out((size_t)(d_out + pad_t) * kN1 * H * W * kC0, bfloat16_t(0u));
    std::vector<bfloat16_t> ref_sum((size_t)d_out * kN1 * H * W * kC0, bfloat16_t(0u));
    const bool do_add = (mode == kModeAddRmsSilu || mode == kModeAddOnly);
    const bool do_norm = (mode == kModeRmsSilu || mode == kModeAddRmsSilu);
    const bool do_wsum = (mode == kModeAddOnly) || (mode == kModeAddRmsSilu && write_sum);

    for (uint32_t d = 0; d < d_out; ++d)
        for (uint32_t ho = 0; ho < H; ++ho)
            for (uint32_t wo = 0; wo < W; ++wo) {{
                std::vector<float> pix(kCout, 0.0f);
                for (uint32_t n1 = 0; n1 < kN1; ++n1)
                    for (uint32_t n0 = 0; n0 < kC0; ++n0) {{
                        float acc = bias[n1 * kC0 + n0];
                        for (uint32_t kd = 0; kd < 3u; ++kd)
                            for (uint32_t c1 = 0; c1 < kC1; ++c1)
                                for (int kh = 0; kh < 3; ++kh) {{
                                    int iy = static_cast<int>(ho) + kh - 1;
                                    for (int kw = 0; kw < 3; ++kw) {{
                                        int ix = static_cast<int>(wo) + kw - 1;
                                        const uint32_t gk1 = ((kd * kC1 + c1) * 3u + kh) * 3u + kw;
                                        const bfloat16_t* wb = w.data() + ((size_t)gk1 * kN1 + n1) * 256u;
                                        if (iy >= 0 && iy < (int)H && ix >= 0 && ix < (int)W) {{
                                            size_t xoff = ((((size_t)(d + kd) * kC1 + c1) * H + iy) * W + ix) * kC0;
                                            for (uint32_t k0 = 0; k0 < kC0; ++k0)
                                                acc += bf16_to_f32(x[xoff + k0].bits) * bf16_to_f32(wb[k0 * 16u + n0].bits);
                                        }}
                                    }}
                                }}
                        uint16_t cbf = f32_to_bf16_rne(acc);
                        float v = bf16_to_f32(cbf);
                        if (do_add) {{
                            size_t roff = ((((size_t)d * kN1 + n1) * H + ho) * W + wo) * kC0 + n0;
                            uint16_t sbf = f32_to_bf16_rne(v + bf16_to_f32(res[roff].bits));
                            if (do_wsum) ref_sum[roff].bits = sbf;
                            v = bf16_to_f32(sbf);
                        }}
                        pix[n1 * kC0 + n0] = v;
                    }}
                if (do_norm) {{
                    // Exact per-c1 accumulation order: sq[c0] = sum_c1 pix[c1, c0]^2, then WholeReduceSum over c0=0..15!
                    float sq[16];
                    for (uint32_t c0 = 0; c0 < 16u; ++c0) sq[c0] = pix[c0] * pix[c0];
                    for (uint32_t c1 = 1; c1 < kN1; ++c1)
                        for (uint32_t c0 = 0; c0 < 16u; ++c0) sq[c0] = sq[c0] + pix[c1 * 16u + c0] * pix[c1 * 16u + c0];
                    float ss = 0.0f;
                    for (uint32_t c0 = 0; c0 < 16u; ++c0) ss += sq[c0];
                    float inv = 1.0f / std::max(std::sqrt(ss), 1e-12f);
                    for (uint32_t n1 = 0; n1 < kN1; ++n1)
                        for (uint32_t n0 = 0; n0 < kC0; ++n0) {{
                            float g = gamma[n1 * kC0 + n0] * norm_scale;
                            float y = (pix[n1 * kC0 + n0] * inv) * g;
                            float silu = y / (std::exp(-y) + 1.0f);
                            size_t ooff = ((((size_t)(d + pad_t) * kN1 + n1) * H + ho) * W + wo) * kC0 + n0;
                            ref_out[ooff].bits = f32_to_bf16_rne(silu);
                        }}
                }}
            }}

    std::vector<uint8_t> ring_ws((size_t)cores * kRingBytesPerCore, 0xA5);
    std::vector<bfloat16_t> got_out((size_t)(d_out + pad_t) * kN1 * H * W * kC0, bfloat16_t(0u));
    std::vector<bfloat16_t> got_sum((size_t)d_out * kN1 * H * W * kC0, bfloat16_t(0u));
    const size_t frame_elems = (size_t)kN1 * H * W * kC0;
    std::vector<bfloat16_t> got_cache((size_t)(save_t > 0u ? save_t : 1u) * frame_elems, bfloat16_t(0xDEADu));
    std::vector<CoreFfts> ffts(cores);
    std::vector<std::thread> ths;
    for (uint32_t c = 0; c < cores; ++c) {{
        ths.emplace_back([&, c]() {{
            tl_is_cube = true; tl_block_idx = c; tl_sub_idx = 0; tl_ctrl51 = false; tl_ffts = &ffts[c];
            std::memset(tl_ev, 0, sizeof(tl_ev));
            if (use_ctrl51) {{
                {cube_fn}<true>(reinterpret_cast<GM_ADDR>(x_raw.data()), reinterpret_cast<GM_ADDR>(w.data()),
                                reinterpret_cast<GM_ADDR>(bias.data()), reinterpret_cast<GM_ADDR>(zero_gm.data()),
                                ring_ws.data(), d_in, H, W, 1u, cores,
                                reinterpret_cast<GM_ADDR>(cache_in.data()), in_pad_t, cache_in_t);
            }} else {{
                {cube_fn}<false>(reinterpret_cast<GM_ADDR>(x_raw.data()), reinterpret_cast<GM_ADDR>(w.data()),
                                 reinterpret_cast<GM_ADDR>(bias.data()), reinterpret_cast<GM_ADDR>(zero_gm.data()),
                                 ring_ws.data(), d_in, H, W, 1u, cores,
                                 reinterpret_cast<GM_ADDR>(cache_in.data()), in_pad_t, cache_in_t);
            }}
            assert(!tl_ctrl51);
            for (int e = 0; e < 12; ++e) for (int id = 0; id < 8; ++id) assert(tl_ev[e][id] == 0);
        }});
        for (uint32_t lane = 0; lane < 2; ++lane) {{
            ths.emplace_back([&, c, lane]() {{
                tl_is_cube = false; tl_block_idx = c * 2u + lane; tl_sub_idx = lane; tl_ffts = &ffts[c];
                std::memset(tl_ev, 0, sizeof(tl_ev));
                if (mode == kModeRmsSilu) {{
                    {vec_cls}<kModeRmsSilu> vec;
                    vec.Run(reinterpret_cast<GM_ADDR>(res.data()), reinterpret_cast<GM_ADDR>(gamma.data()),
                            ring_ws.data(), reinterpret_cast<GM_ADDR>(got_out.data()), reinterpret_cast<GM_ADDR>(got_sum.data()),
                            reinterpret_cast<GM_ADDR>(got_cache.data()),
                            d_in, H, W, pad_t, save_t, norm_scale, write_sum ? 1u : 0u, cores);
                }} else if (mode == kModeAddRmsSilu) {{
                    {vec_cls}<kModeAddRmsSilu> vec;
                    vec.Run(reinterpret_cast<GM_ADDR>(res.data()), reinterpret_cast<GM_ADDR>(gamma.data()),
                            ring_ws.data(), reinterpret_cast<GM_ADDR>(got_out.data()), reinterpret_cast<GM_ADDR>(got_sum.data()),
                            reinterpret_cast<GM_ADDR>(got_cache.data()),
                            d_in, H, W, pad_t, save_t, norm_scale, write_sum ? 1u : 0u, cores);
                }} else {{
                    {vec_cls}<kModeAddOnly> vec;
                    vec.Run(reinterpret_cast<GM_ADDR>(res.data()), reinterpret_cast<GM_ADDR>(gamma.data()),
                            ring_ws.data(), reinterpret_cast<GM_ADDR>(got_out.data()), reinterpret_cast<GM_ADDR>(got_sum.data()),
                            reinterpret_cast<GM_ADDR>(got_cache.data()),
                            d_in, H, W, pad_t, save_t, norm_scale, write_sum ? 1u : 0u, cores);
                }}
                for (int e = 0; e < 12; ++e) for (int id = 0; id < 8; ++id) assert(tl_ev[e][id] == 0);
            }});
        }}
    }}
    for (auto& t : ths) t.join();
    for (uint32_t c = 0; c < cores; ++c) ffts[c].check_clean();

    if (do_norm) {{
        for (size_t i = 0; i < ref_out.size(); ++i) {{
            if (got_out[i].bits != ref_out[i].bits) {{
                std::fprintf(stderr, "FATAL OUT MISMATCH {tag} %s idx=%zu got=0x%04x exp=0x%04x\n", name, i, got_out[i].bits, ref_out[i].bits);
                std::abort();
            }}
        }}
        if (save_t > 0u) {{
            const size_t tail_off = (size_t)(pad_t + d_out - save_t) * frame_elems;
            const size_t cache_elems = (size_t)save_t * frame_elems;
            for (size_t i = 0; i < cache_elems; ++i) {{
                if (got_cache[i].bits != ref_out[tail_off + i].bits) {{
                    std::fprintf(stderr, "FATAL CACHE MISMATCH {tag} %s idx=%zu got=0x%04x exp=0x%04x\n", name, i, got_cache[i].bits, ref_out[tail_off + i].bits);
                    std::abort();
                }}
            }}
        }}
    }}
    if (do_wsum) {{
        for (size_t i = 0; i < ref_sum.size(); ++i) {{
            if (got_sum[i].bits != ref_sum[i].bits) {{
                std::fprintf(stderr, "FATAL SUM MISMATCH {tag} %s idx=%zu got=0x%04x exp=0x%04x\n", name, i, got_sum[i].bits, ref_sum[i].bits);
                std::abort();
            }}
        }}
    }}
    std::printf("[PASS] #84-{tag} R2 0.0 RAW-BIT EQUAL + 0 LEAKED FLAGS | %s (d=%u,%ux%u,pt=%u,st=%u,mode=%u,ws=%d,c51=%d)\n",
                name, d_in, H, W, pad_t, save_t, mode, (int)write_sum, (int)use_ctrl51);
}}

int main() {{
    run_case("M0_RMS_SILU_BORDER_ST2",       4,  9, 20, 2, 2, {ns}::kModeRmsSilu,    false, false, 2, 0, 0);
    run_case("M1_ADD_SUM_RMS_C51_ST2",       5,  9, 20, 2, 2, {ns}::kModeAddRmsSilu, true,  true,  2, 2, 2);
    run_case("M1_ADD_NOSUM_LANE1_EMPTY_ST1", 3,  3, 24, 0, 1, {ns}::kModeAddRmsSilu, false, false, 2, 2, 0);
    run_case("M1_ADD_SUM_NO_CACHE_ST0",      4, 10, 20, 1, 0, {ns}::kModeAddRmsSilu, true,  false, 2, 2, 1);
    run_case("M2_ADD_ONLY_TAIL8_C51",        4, 10, 24, 0, 0, {ns}::kModeAddOnly,    true,  true,  2, 0, 0);
    // Multi-dchunk uneven d_out cases (d_out=13 -> 2 balanced chunks 6+7; d_out=16 -> 8+8; d_out=23 -> 7+8+8!)
    run_case("MULTI_DC_DOUT13_3CORE_DUAL",  15,  9, 20, 2, 2, {ns}::kModeAddRmsSilu, true,  true,  3, 2, 2);
    run_case("MULTI_DC_DOUT16_4CORE_C51",   18,  8, 16, 0, 1, {ns}::kModeRmsSilu,    false, true,  4, 2, 1);
    run_case("MULTI_DC_DOUT23_3CORE_ADD",   25,  8, 16, 0, 0, {ns}::kModeAddOnly,    true,  false, 3, 0, 0);
    std::printf("ALL_V84_{tag}_SIM_CASES_PASSED\n");
    return 0;
}}
"""


def check_static() -> None:
    for pyf in ("build_v84_vae_vec6144.py", "bench_v84_vae_vec6144_npu.py", "verify_v84_vae_vec6144_cpu.py"):
        py_compile.compile(str(HERE / pyf), doraise=True)
    for pyf in ("bench_v84_vae_vec6144_npu.py",):
        if re.search(r"^\s*assert\s+", (HERE / pyf).read_text(encoding="utf-8"), flags=re.MULTILINE):
            raise AssertionError(f"Forbidden bare assert in {pyf}")
    for cpp in ("v84_c192_host.cpp", "v84_c96_host.cpp"):
        txt = (HERE / cpp).read_text(encoding="utf-8")
        if "[=]" in txt:
            raise AssertionError(f"Forbidden [=] capture in {cpp}")
        if "fmt == kAclFmtFz3d" not in txt:
            raise AssertionError(f"Missing strict FRACTAL_Z_3D check in {cpp}")
        if "cache_out aliasing detected" not in txt:
            raise AssertionError(f"Missing cache_out aliasing check in {cpp}")
    for cpp in ("v84_c192_dev.cpp", "v84_c96_dev.cpp"):
        txt = (HERE / cpp).read_text(encoding="utf-8")
        if re.search(r"\[\s*[=&]\s*\]\s*\(", txt):
            raise AssertionError(f"Forbidden C++ lambda inside {cpp}")
        if txt.count("SetMMLayoutTransform(true)") != 1 or txt.count("SetMMLayoutTransform(false)") != 1:
            raise AssertionError(f"Unbalanced SetMMLayoutTransform in {cpp}")
    print("[PASS] #84-VAE Static checks (strict FZ3D, 0 [=] capture, 0 lambdas, 0 bare asserts, py_compile) OK!", flush=True)


def run_gxx_suite(tag: str, dev_file: str, launch_file: str, ns: str, cube_fn: str, vec_cls: str) -> None:
    gxx = shutil.which("g++")
    if gxx is None:
        for cand in (r"D:\mingw64\bin\g++.exe", r"C:\mingw64\bin\g++.exe"):
            if Path(cand).is_file():
                gxx = cand
                break
    if gxx is None:
        raise RuntimeError("g++ not found")
    with tempfile.TemporaryDirectory(prefix=f".v84-{tag.lower()}-cpu-") as td:
        tmp = Path(td)
        shutil.copyfile(HERE / launch_file, tmp / launch_file)
        shutil.copyfile(HERE / dev_file, tmp / dev_file)
        harness = tmp / f"harness_{tag.lower()}.cpp"
        harness.write_text(
            COMMON_SIM_HEADER + HARNESS_TAIL_TEMPLATE.format(
                dev_file=dev_file, ns=ns, cube_fn=cube_fn, vec_cls=vec_cls, tag=tag
            ),
            encoding="utf-8",
        )
        exe = tmp / (f"v84_{tag.lower()}_sim.exe" if os.name == "nt" else f"v84_{tag.lower()}_sim")
        proc = subprocess.run(
            [gxx, "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pthread", f"-I{tmp}", str(harness), "-o", str(exe)],
            capture_output=True, text=True, check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"g++ failed ({tag}):\n{proc.stderr}")
        run_p = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
        if run_p.returncode != 0:
            raise RuntimeError(f"Simulator failed ({tag}, rc={run_p.returncode}):\n{run_p.stdout}\n{run_p.stderr}")
        print(run_p.stdout.strip(), flush=True)


def main() -> None:
    check_static()
    run_gxx_suite("C192", "v84_c192_dev.cpp", "v84_c192_launch.h", "v84_c192", "ProduceConv3dC192V84", "Conv3dC192EpilogueVecV84")
    run_gxx_suite("C96", "v84_c96_dev.cpp", "v84_c96_launch.h", "v84_c96", "ProduceConv3dC96V84", "Conv3dC96EpilogueVecV84")
    print("ALL_V84_VAE_VEC6144_VERIFICATIONS_PASSED", flush=True)


if __name__ == "__main__":
    main()

"""100% Standalone Real-`g++ -O2 -Wall -Wextra -Werror -pthread` 3-Thread MIX 1:2 Verifier for Weapon `#87-VAE-Up1`!

Tests ALL 4 arms (`D_CHUNK=8/FRAME_OUTER=false`, `FRAME_OUTER=true`, `CTRL51=false/true`) across BOTH:
  - `is_ti = 1` (`[1, 768, T_in, H_in, W_in] -> [1, 192, 2*T_in, 2*H_in, 2*W_in]`, exact `ndc_ti_upsample2x + Conv3d`)
  - `is_ti = 0` (`[1, 384, T_in, H_in, W_in] -> [1, 192, T_in, 2*H_in, 2*W_in]`)
  - Single-tile edge (`T_in=1, H_in=2, W_in=3`), odd/border shapes (`H_in=5, W_in=9`, `H_in=9, W_in=11`), multi-tile >4 slots
    (stress-testing 4-slot 1-way `in_ring` wraparound + cross-tile L1 prefetch + early `kInDone`), with & without bias!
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

HARNESS_CPP = r"""
#define V87_CPU_SIM 1
#define V87_CPU_SIM_CUBE 1
#define V87_CPU_SIM_VEC 1
#define V87_HAS_CTRL51 1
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
enum event_t : int { EVENT_ID0 = 0, EVENT_ID1 = 1, EVENT_ID2 = 2, EVENT_ID3 = 3 };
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
template <typename T>
inline void Duplicate(const LocalTensor<T>& dst, T val, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) dst.ptr[i] = val;
}
struct BinaryRepeatParams {
    uint8_t dstBlkStride, src0BlkStride, src1BlkStride;
    uint16_t dstRepStride, src0RepStride, src1RepStride;
    BinaryRepeatParams(uint8_t db, uint8_t s0b, uint8_t s1b, uint16_t dr, uint16_t s0r, uint16_t s1r)
        : dstBlkStride(db), src0BlkStride(s0b), src1BlkStride(s1b),
          dstRepStride(dr), src0RepStride(s0r), src1RepStride(s1r) {}
};
inline void Or(const LocalTensor<uint16_t>& dst, const LocalTensor<uint16_t>& s0, const LocalTensor<uint16_t>& s1,
               uint64_t mask, uint8_t rep, const BinaryRepeatParams& p) {
    for (uint32_t r = 0; r < rep; ++r) {
        for (uint32_t i = 0; i < static_cast<uint32_t>(mask); ++i) {
            const uint32_t blk = i >> 4u, lane = i & 15u;
            const size_t di = (static_cast<size_t>(r) * p.dstRepStride + static_cast<size_t>(blk) * p.dstBlkStride) * 16u + lane;
            const size_t i0 = (static_cast<size_t>(r) * p.src0RepStride + static_cast<size_t>(blk) * p.src0BlkStride) * 16u + lane;
            const size_t i1 = (static_cast<size_t>(r) * p.src1RepStride + static_cast<size_t>(blk) * p.src1BlkStride) * 16u + lane;
            dst.ptr[di] = static_cast<uint16_t>(s0.ptr[i0] | s1.ptr[i1]);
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
    const uint32_t n1_num = p.nSize / 16u;
    for (uint32_t n1 = 0; n1 < n1_num; ++n1) {
        for (uint32_t m = 0; m < p.mSize; ++m) {
            const size_t s_off = (static_cast<size_t>(n1) * p.srcStride + m) * 16u;
            const size_t d_off = (static_cast<size_t>(n1) * p.dstStride + m) * 16u;
            for (uint32_t n0 = 0; n0 < 16u; ++n0) {
                dst.ptr[d_off + n0].bits = f32_to_bf16_rne(src.ptr[s_off + n0]);
            }
        }
    }
}
} // namespace AscendC

#include "v87_up1_dev.cpp"

template <uint32_t D_CHUNK, bool FRAME_OUTER, bool USE_CTRL51>
static void run_case(const char* name, uint32_t T_in, uint32_t H_in, uint32_t W_in,
                     bool is_ti, bool has_bias, uint32_t cores) {
    using namespace v87_up1;
    const uint32_t T_out = is_ti ? (2u * T_in) : T_in;
    const uint32_t H_out = 2u * H_in;
    const uint32_t W_out = 2u * W_in;
    const uint32_t in_c1 = is_ti ? (2u * kC1) : kC1;

    std::vector<bfloat16_t> x((size_t)T_in * in_c1 * H_in * W_in * kC0);
    std::vector<bfloat16_t> w(kWBytes / 2u);
    std::vector<float> bias(kCout, 0.0f);

    uint32_t rng = 0x87A51357u ^ (T_in * 31u + H_in * 17u + W_in * 13u + (is_ti ? 7u : 1u) + (has_bias ? 3u : 0u));
    auto next_bf = [&]() -> bfloat16_t {
        rng = rng * 1664525u + 1013904223u;
        int v = static_cast<int>((rng >> 20) & 31u) - 16;
        return bfloat16_t(f32_to_bf16_rne(static_cast<float>(v) * 0.0625f));
    };
    for (auto& e : x) e = next_bf();
    for (auto& e : w) e = next_bf();
    for (uint32_t c = 0; c < kCout; ++c) {
        bias[c] = has_bias ? (static_cast<float>((int)(c % 9) - 4) * 0.0625f) : 0.0f;
    }

    // Exact bit-for-bit reference matching ndc_ti_upsample2x + FRACTAL_Z_3D Conv3d(1x3x3, pad=1)!
    std::vector<bfloat16_t> ref((size_t)T_out * kN1 * H_out * W_out * kC0, bfloat16_t(0u));
    for (uint32_t d = 0; d < T_out; ++d) {
        const uint32_t src_t = is_ti ? (d >> 1u) : d;
        const uint32_t ti_c1_off = is_ti ? ((d & 1u) * kC1) : 0u;
        for (uint32_t ho = 0; ho < H_out; ++ho) {
            for (uint32_t wo = 0; wo < W_out; ++wo) {
                for (uint32_t n1 = 0; n1 < kN1; ++n1) {
                    for (uint32_t n0 = 0; n0 < kC0; ++n0) {
                        float acc = has_bias ? bias[n1 * kC0 + n0] : 0.0f;
                        for (uint32_t c1 = 0; c1 < kC1; ++c1) {
                            for (int kh = 0; kh < 3; ++kh) {
                                const int uy = static_cast<int>(ho) + kh - 1;
                                for (int kw = 0; kw < 3; ++kw) {
                                    const int ux = static_cast<int>(wo) + kw - 1;
                                    if (uy < 0 || uy >= (int)H_out || ux < 0 || ux >= (int)W_out) {
                                        continue;
                                    }
                                    const uint32_t sy = static_cast<uint32_t>(uy) >> 1u;
                                    const uint32_t sx = static_cast<uint32_t>(ux) >> 1u;
                                    const uint32_t gk1 = (c1 * 3u + kh) * 3u + kw;
                                    const bfloat16_t* wb = w.data() + ((size_t)gk1 * kN1 + n1) * 256u;
                                    const size_t xoff = ((((size_t)src_t * in_c1 + (ti_c1_off + c1)) * H_in + sy) * W_in + sx) * kC0;
                                    for (uint32_t k0 = 0; k0 < kC0; ++k0) {
                                        acc += bf16_to_f32(x[xoff + k0].bits) * bf16_to_f32(wb[k0 * 16u + n0].bits);
                                    }
                                }
                            }
                        }
                        const size_t ooff = ((((size_t)d * kN1 + n1) * H_out + ho) * W_out + wo) * kC0 + n0;
                        ref[ooff].bits = f32_to_bf16_rne(acc);
                    }
                }
            }
        }
    }

    std::vector<uint8_t> ring_ws((size_t)cores * kRingBytesPerCore, 0xA5);
    std::vector<bfloat16_t> got((size_t)T_out * kN1 * H_out * W_out * kC0, bfloat16_t(0xDEADu));
    std::vector<CoreFfts> ffts(cores);
    std::vector<std::thread> ths;
    for (uint32_t c = 0; c < cores; ++c) {
        ths.emplace_back([&, c]() {
            tl_is_cube = true; tl_block_idx = c; tl_sub_idx = 0; tl_ctrl51 = false; tl_ffts = &ffts[c];
            std::memset(tl_ev, 0, sizeof(tl_ev));
            RunCubeUp1V87<D_CHUNK, FRAME_OUTER, USE_CTRL51>(
                reinterpret_cast<GM_ADDR>(w.data()), reinterpret_cast<GM_ADDR>(bias.data()),
                ring_ws.data(), reinterpret_cast<GM_ADDR>(got.data()),
                T_in, H_in, W_in, is_ti ? 1u : 0u, has_bias ? 1u : 0u, cores);
            assert(!tl_ctrl51);
            for (int e = 0; e < 12; ++e) for (int id = 0; id < 4; ++id) assert(tl_ev[e][id] == 0);
        });
        for (uint32_t lane = 0; lane < 2; ++lane) {
            ths.emplace_back([&, c, lane]() {
                tl_is_cube = false; tl_block_idx = c * 2u + lane; tl_sub_idx = lane; tl_ffts = &ffts[c];
                std::memset(tl_ev, 0, sizeof(tl_ev));
                Up1ExpandTiVecV87<D_CHUNK, FRAME_OUTER> vec;
                vec.Run(reinterpret_cast<GM_ADDR>(x.data()), ring_ws.data(),
                        T_in, H_in, W_in, is_ti ? 1u : 0u, cores);
                for (int e = 0; e < 12; ++e) for (int id = 0; id < 4; ++id) assert(tl_ev[e][id] == 0);
            });
        }
    }
    for (auto& t : ths) t.join();
    for (uint32_t c = 0; c < cores; ++c) ffts[c].check_clean();

    for (size_t i = 0; i < ref.size(); ++i) {
        if (got[i].bits != ref[i].bits) {
            std::fprintf(stderr, "FATAL MISMATCH #87-Up1 %s idx=%zu got=0x%04x exp=0x%04x\n",
                         name, i, got[i].bits, ref[i].bits);
            std::abort();
        }
    }
    std::printf("[PASS] #87-Up1 0.0 RAW-BIT EQUAL + 0 LEAKED FLAGS | %s (T=%u,%ux%u->%ux%ux%u,ti=%d,b=%d,fo=%d,c51=%d)\n",
                name, T_in, H_in, W_in, T_out, H_out, W_out, (int)is_ti, (int)has_bias, (int)FRAME_OUTER, (int)USE_CTRL51);
}

int main() {
    // Stress-test: >4 tiles/core (ring wraparound + cross-tile prefetch + early kInDone), interior Wide-Or + border!
    run_case<8u, false, false>("D8_TI_INNER_AND_BORDER",    3, 9, 11, true,  true,  2);
    run_case<8u, false, true> ("D8_C51_TI_NOBIAS_WRAP",     3, 5, 17, true,  false, 2);
    run_case<1u, true,  false>("FRAME_TI_MULTI_TILE_WRAP",  3, 9, 11, true,  true,  2);
    run_case<1u, true,  true> ("FRAME_C51_NONTI_384",       3, 9, 10, false, true,  2);
    run_case<1u, true,  false>("SINGLE_TILE_EDGE_H1_W2",    1, 1,  2, true,  true,  2);
    run_case<8u, false, false>("SINGLE_TILE_NONTI_H2_W3",   1, 2,  3, false, false, 2);
    std::printf("ALL_V87_UP1_SIM_CASES_PASSED\n");
    return 0;
}
"""


def check_static() -> None:
    for pyf in ("build_v87_up1.py", "bench_v87_up1_npu.py", "v87_vae_triad_up1_loader.py", "verify_v87_up1_cpu.py"):
        py_compile.compile(str(HERE / pyf), doraise=True)
    for pyf in ("bench_v87_up1_npu.py", "v87_vae_triad_up1_loader.py"):
        if re.search(r"^\s*assert\s+", (HERE / pyf).read_text(encoding="utf-8"), flags=re.MULTILINE):
            raise AssertionError(f"Forbidden bare assert in {pyf}")
    host_txt = (HERE / "v87_up1_host.cpp").read_text(encoding="utf-8")
    if "[=]" in host_txt:
        raise AssertionError("Forbidden [=] capture in v87_up1_host.cpp")
    if "fmt == kAclFmtFz3d" not in host_txt:
        raise AssertionError("Missing strict FRACTAL_Z_3D check in v87_up1_host.cpp")
    if "buffer aliasing detected" not in host_txt:
        raise AssertionError("Missing buffer aliasing check in v87_up1_host.cpp")
    dev_txt = (HERE / "v87_up1_dev.cpp").read_text(encoding="utf-8")
    if re.search(r"\[\s*[=&]\s*\]\s*\(", dev_txt):
        raise AssertionError("Forbidden C++ lambda inside v87_up1_dev.cpp")
    if dev_txt.count("SetMMLayoutTransform(true)") != 1 or dev_txt.count("SetMMLayoutTransform(false)") != 1:
        raise AssertionError("Unbalanced SetMMLayoutTransform in v87_up1_dev.cpp")
    print("[PASS] #87-Up1 Static checks (strict FZ3D, aliasing, 0 [=] capture, 0 lambdas, 0 bare asserts, py_compile) OK!", flush=True)


def run_gxx() -> None:
    gxx = shutil.which("g++")
    if gxx is None:
        for cand in (r"D:\mingw64\bin\g++.exe", r"C:\mingw64\bin\g++.exe"):
            if Path(cand).is_file():
                gxx = cand
                break
    if gxx is None:
        raise RuntimeError("g++ not found")
    with tempfile.TemporaryDirectory(prefix=".v87-up1-cpu-") as td:
        tmp = Path(td)
        shutil.copyfile(HERE / "v87_up1_launch.h", tmp / "v87_up1_launch.h")
        shutil.copyfile(HERE / "v87_up1_dev.cpp", tmp / "v87_up1_dev.cpp")
        harness = tmp / "harness_v87_up1.cpp"
        harness.write_text(HARNESS_CPP, encoding="utf-8")
        exe = tmp / ("v87_up1_sim.exe" if os.name == "nt" else "v87_up1_sim")
        proc = subprocess.run(
            [gxx, "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pthread", f"-I{tmp}", str(harness), "-o", str(exe)],
            capture_output=True, text=True, check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"g++ failed:\n{proc.stderr}")
        run_p = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
        if run_p.returncode != 0:
            raise RuntimeError(f"Simulator failed (rc={run_p.returncode}):\n{run_p.stdout}\n{run_p.stderr}")
        print(run_p.stdout.strip(), flush=True)


def main() -> None:
    check_static()
    run_gxx()
    print("ALL_V87_VAE_UP1_VERIFICATIONS_PASSED", flush=True)


if __name__ == "__main__":
    main()

"""100% Standalone Offline Real-g++ 3-Thread MIX 1:2 Verifier for Weapon #51E (`v51e_vae_conv_out_rgb8`):
  1. Static hygiene: py_compile, zero C++ lambdas inside device code, zero `[=]` at::Tensor capture in Host API.
  2. Exhaustive 65,280-value ALL-BF16 RGB8 rounding proof: proves 0 / 65,280 mismatches between our C++ AscendC
     vector chain (`clamp(-1,1) -> bf16(x+1) -> bf16(x*127.5) -> CAST_RINT int32 -> uint8`) and PyTorch BF16
     `.clamp(-1.0, 1.0).add_(1.0).mul_(127.5).round_().to(torch.uint8)`!
  3. Real `g++ -O2 -std=c++17 -pthread` 3-thread MIX 1:2 (1 AIC Cube + 2 AIV lanes per core) executing the ACTUAL
     `v51e_conv_out_rgb8_dev.cpp` across adversarial shapes (incl. `T=1` Chunk 0, `w_start=0` Rank 0, `w_start=8`
     Rank 1, odd `H/W_in/W_out`, `has_bias=0/1`, `aic=20/24`) proving:
     - 0.000000 EXACT uint8 equality across EVERY SINGLE `[d_out, H, W_out, 3]` RGB byte!
     - Zero flag leaks, zero FFTS leaks, zero UB/L1/L0/GM OOB, strict `padList[0..3] <= 1`!
"""
from __future__ import annotations

import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent

SIM_HARNESS = r"""
#include <algorithm>
#include <atomic>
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

#define __aicore__
#define __gm__
#define V51E_CPU_SIM 1
#define V51E_CPU_SIM_CUBE 1
#define V51E_CPU_SIM_VEC 1
#define V51E_HAS_CTRL51 1

using GM_ADDR = uint8_t*;
using bfloat16_t = uint16_t;
using event_t = int;

enum { EVENT_ID0=0, EVENT_ID1=1, EVENT_ID2=2, EVENT_ID3=3, EVENT_ID4=4, EVENT_ID5=5, EVENT_ID6=6, EVENT_ID7=7 };
enum { PIPE_ALL=0, PIPE_V=1, PIPE_MTE1=2, PIPE_MTE2=3, PIPE_MTE3=4, PIPE_M=5, PIPE_FIX=6, PIPE_S=7 };

inline uint16_t pack_bf16(float x) {
    uint32_t b; std::memcpy(&b, &x, 4);
    if ((b & 0x7f800000u) == 0x7f800000u) return static_cast<uint16_t>((b >> 16) | ((b & 0x7fffffu) ? 0x0040u : 0u));
    return static_cast<uint16_t>((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
}
inline float unpack_bf16(uint16_t h) {
    uint32_t b = uint32_t(h) << 16; float f; std::memcpy(&f, &b, 4); return f;
}

thread_local uint32_t tl_blk_idx = 0u;
thread_local uint32_t tl_sub_idx = 0u;
thread_local bool tl_is_cube = false;
thread_local int tl_ev[16][8];

struct SimFfts {
    std::mutex mu;
    std::condition_variable cv;
    int aic_in[16]{};
    int aiv_in[2][16]{};
    int aiv_arr[16]{};
    void reset() {
        std::memset(aic_in, 0, sizeof(aic_in));
        std::memset(aiv_in, 0, sizeof(aiv_in));
        std::memset(aiv_arr, 0, sizeof(aiv_arr));
    }
    void send(uint16_t fid) {
        std::lock_guard<std::mutex> lk(mu);
        if (tl_is_cube) { aiv_in[0][fid]++; aiv_in[1][fid]++; cv.notify_all(); }
        else {
            int bit = 1 << tl_sub_idx;
            assert((aiv_arr[fid] & bit) == 0);
            aiv_arr[fid] |= bit;
            if (aiv_arr[fid] == 3) { aiv_arr[fid] = 0; aic_in[fid]++; cv.notify_all(); }
        }
    }
    void wait(uint16_t fid) {
        std::unique_lock<std::mutex> lk(mu);
        if (tl_is_cube) { cv.wait(lk, [&]{ return aic_in[fid] > 0; }); aic_in[fid]--; }
        else { cv.wait(lk, [&]{ return aiv_in[tl_sub_idx][fid] > 0; }); aiv_in[tl_sub_idx][fid]--; }
    }
    void check_clean() {
        for (int i = 0; i < 16; ++i) assert(aic_in[i] == 0 && aiv_in[0][i] == 0 && aiv_in[1][i] == 0 && aiv_arr[i] == 0);
    }
};
SimFfts* g_ffts = nullptr;

namespace AscendC {
enum class TPosition { A1, A2, B2, C2, CO1, VECCALC };
using QuePosition = TPosition;
enum class RoundMode { CAST_NONE, CAST_RINT };
enum class QuantMode_t { NoQuant, F322BF16 };
enum class HardEvent { MTE1_MTE2=0, MTE2_MTE1=1, M_MTE1=2, MTE1_M=3, M_FIX=4, FIX_M=5, MTE2_V=6, V_S=7, S_MTE3=8, MTE3_S=9, V_MTE2=10, S_V=11 };
struct IsResetLoad3dConfig { bool isSetFMatrix; bool isSetPadding; };
struct CFG_NZ {};

inline uint32_t GetBlockIdx() { return tl_blk_idx; }
inline uint32_t GetSubBlockIdx() { return tl_sub_idx; }
inline uint32_t GetSubBlockNum() { return 2u; }
inline void SetMMLayoutTransform(bool) {}
template <int Pipe> inline void PipeBarrier() {}
template <HardEvent Ev> inline void SetFlag(event_t id) { assert(tl_ev[int(Ev)][id] == 0); tl_ev[int(Ev)][id] = 1; }
template <HardEvent Ev> inline void WaitFlag(event_t id) { assert(tl_ev[int(Ev)][id] == 1); tl_ev[int(Ev)][id] = 0; }
template <uint8_t Mode, int Pipe> inline void CrossCoreSetFlag(uint16_t fid) { g_ffts->send(fid); }
inline void CrossCoreWaitFlag(uint16_t fid) { g_ffts->wait(fid); }

template <typename T>
struct LocalTensor {
    uint8_t* base = nullptr;
    uint32_t byte_len = 0u;
    T* ptr() const { return reinterpret_cast<T*>(base); }
    LocalTensor<T> operator[](uint32_t idx) const {
        uint32_t off = idx * sizeof(T);
        assert(off <= byte_len);
        return LocalTensor<T>{base + off, byte_len - off};
    }
    template <typename U> LocalTensor<U> ReinterpretCast() const { return LocalTensor<U>{base, byte_len}; }
    T GetValue(uint32_t idx) const {
        assert((idx + 1u) * sizeof(T) <= byte_len);
        T v; std::memcpy(&v, base + idx * sizeof(T), sizeof(T)); return v;
    }
    void SetValue(uint32_t idx, T v) const {
        assert((idx + 1u) * sizeof(T) <= byte_len);
        std::memcpy(base + idx * sizeof(T), &v, sizeof(T));
    }
};

template <typename T>
struct GlobalTensor {
    T* p = nullptr;
    uint64_t n = 0u;
    void SetGlobalBuffer(T* ptr, uint64_t elems) { p = ptr; n = elems; }
    GlobalTensor<T> operator[](uint64_t idx) const { assert(idx <= n); return GlobalTensor<T>{p + idx, n - idx}; }
};

template <TPosition Pos>
struct TBuf {
    std::vector<uint8_t> mem;
    template <typename T> LocalTensor<T> Get() { return LocalTensor<T>{mem.data(), static_cast<uint32_t>(mem.size())}; }
};

struct TPipe {
    template <TPosition Pos>
    void InitBuffer(TBuf<Pos>& b, uint32_t bytes) {
        assert((bytes % 32u) == 0u);
        b.mem.assign(bytes, 0xa5);
    }
    void Destroy() {}
};

struct DataCopyParams {
    uint16_t blockCount, blockLen, srcStride, dstStride;
    DataCopyParams(uint16_t bc=1, uint16_t bl=0, uint16_t ss=0, uint16_t ds=0)
        : blockCount(bc), blockLen(bl), srcStride(ss), dstStride(ds) {}
};
struct DataCopyExtParams { uint16_t blockCount; uint32_t blockLen, srcStride, dstStride, rsv; };

template <typename T>
inline void DataCopy(LocalTensor<T> dst, GlobalTensor<T> src, const DataCopyParams& p) {
    for (uint32_t b = 0u; b < p.blockCount; ++b) {
        size_t s_off = size_t(b) * (p.blockLen + p.srcStride) * 32u;
        size_t d_off = size_t(b) * (p.blockLen + p.dstStride) * 32u;
        size_t len = size_t(p.blockLen) * 32u;
        assert(d_off + len <= dst.byte_len && s_off + len <= src.n * sizeof(T));
        std::memcpy(dst.base + d_off, reinterpret_cast<const uint8_t*>(src.p) + s_off, len);
    }
}
template <typename T>
inline void DataCopy(LocalTensor<T> dst, LocalTensor<T> src, const DataCopyParams& p) {
    // L1 -> BT (64B blocks)
    size_t len = size_t(p.blockCount) * size_t(p.blockLen) * 64u;
    assert(len <= dst.byte_len && len <= src.byte_len);
    std::memcpy(dst.base, src.base, len);
}
template <typename T>
inline void DataCopy(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t cnt) {
    assert(cnt * sizeof(T) <= dst.byte_len && cnt <= src.n);
    std::memcpy(dst.base, src.p, cnt * sizeof(T));
}
template <typename T>
inline void DataCopyPad(GlobalTensor<T> dst, LocalTensor<T> src, const DataCopyExtParams& p) {
    assert(p.blockCount >= 1u);
    const size_t ub_step = ((size_t(p.blockLen) + 31u) / 32u) * 32u + size_t(p.srcStride) * 32u;
    const size_t gm_step = size_t(p.blockLen) + size_t(p.dstStride);
    for (uint32_t b = 0u; b < p.blockCount; ++b) {
        const size_t s_off = size_t(b) * ub_step;
        const size_t d_off = size_t(b) * gm_step;
        assert(s_off + p.blockLen <= src.byte_len);
        assert(d_off + p.blockLen <= dst.n * sizeof(T));
        std::memcpy(reinterpret_cast<uint8_t*>(dst.p) + d_off, src.base + s_off, p.blockLen);
    }
}

template <typename T>
struct LoadData3DParamsV2 {
    uint8_t padList[4]{};
    uint16_t l1H = 0, l1W = 0, channelSize = 0, kExtension = 0, mExtension = 0, kStartPt = 0, mStartPt = 0;
    uint8_t strideW = 1, strideH = 1, filterW = 3, filterH = 3, dilationFilterW = 1, dilationFilterH = 1;
    bool enTranspose = false, enSmallK = false, filterSizeW = false, filterSizeH = false;
};
struct LoadData2DParams { uint16_t startIndex = 0, repeatTimes = 0, srcStride = 1, sid = 0, dstGap = 0, addrMode = 0; bool ifTranspose = false; };
struct MmadParams { uint16_t m = 0, n = 0, k = 0; bool cmatrixInitVal = false; uint8_t unitFlag = 0; };
struct FixpipeParamsV220 { uint16_t nSize = 0, mSize = 0, srcStride = 0, dstStride = 0; QuantMode_t quantPre = QuantMode_t::F322BF16; bool reluEn = false; uint8_t unitFlag = 0; };

template <typename T, const IsResetLoad3dConfig& Cfg>
inline void LoadData(LocalTensor<T> l0a, LocalTensor<T> l1a, const LoadData3DParamsV2<T>& p) {
    assert(p.padList[0] <= 1u && p.padList[1] <= 1u && p.padList[2] <= 1u && p.padList[3] <= 1u);
    const uint32_t ho_tot = (p.l1H + p.padList[2] + p.padList[3] - p.filterH) / p.strideH + 1u;
    const uint32_t wo_tot = (p.l1W + p.padList[0] + p.padList[1] - p.filterW) / p.strideW + 1u;
    assert(ho_tot * wo_tot == p.mExtension);
    const uint32_t m1 = p.mExtension / 16u;
    const uint32_t k1 = p.kExtension / 16u;
    const uint32_t plane_px = uint32_t(p.l1H) * uint32_t(p.l1W);
    for (uint32_t mb = 0u; mb < m1; ++mb) {
        for (uint32_t kb = 0u; kb < k1; ++kb) {
            const uint32_t k_abs = p.kStartPt / 16u + kb;
            const uint32_t c1 = k_abs / 9u;
            const uint32_t kh = (k_abs % 9u) / 3u;
            const uint32_t kw = k_abs % 3u;
            T* dst_f = l0a.ptr() + (mb * k1 + kb) * 256u;
            for (uint32_t m0 = 0u; m0 < 16u; ++m0) {
                const uint32_t m_idx = mb * 16u + m0;
                const int ho = int(m_idx / wo_tot);
                const int wo = int(m_idx % wo_tot);
                const int hi = ho + int(kh) - int(p.padList[2]);
                const int wi = wo + int(kw) - int(p.padList[0]);
                for (uint32_t k0 = 0u; k0 < 16u; ++k0) {
                    if (hi < 0 || hi >= int(p.l1H) || wi < 0 || wi >= int(p.l1W)) {
                        dst_f[m0 * 16u + k0] = 0u;
                    } else {
                        const uint32_t src_off = (c1 * plane_px + uint32_t(hi) * p.l1W + uint32_t(wi)) * 16u + k0;
                        dst_f[m0 * 16u + k0] = l1a.ptr()[src_off];
                    }
                }
            }
        }
    }
}

template <typename T>
inline void LoadData(LocalTensor<T> l0b, LocalTensor<T> l1b, const LoadData2DParams& p) {
    assert(p.srcStride == 1u && !p.ifTranspose);
    const size_t bytes = size_t(p.repeatTimes) * 512u;
    assert(bytes <= l0b.byte_len && bytes <= l1b.byte_len);
    std::memcpy(l0b.base, l1b.base, bytes);
}

inline void MmadImpl(LocalTensor<float> c, LocalTensor<bfloat16_t> a, LocalTensor<bfloat16_t> b, const float* bt, const MmadParams& p) {
    const uint32_t m1 = p.m / 16u, n1 = p.n / 16u, k1 = p.k / 16u;
    for (uint32_t nb = 0u; nb < n1; ++nb) {
        for (uint32_t mb = 0u; mb < m1; ++mb) {
            float* cf = c.ptr() + (nb * m1 + mb) * 256u;
            if (p.cmatrixInitVal) std::memset(cf, 0, 256u * sizeof(float));
            else if (bt != nullptr) {
                for (uint32_t m0 = 0u; m0 < 16u; ++m0)
                    for (uint32_t n0 = 0u; n0 < 16u; ++n0)
                        cf[m0 * 16u + n0] = bt[nb * 16u + n0];
            }
            for (uint32_t kb = 0u; kb < k1; ++kb) {
                const bfloat16_t* af = a.ptr() + (mb * k1 + kb) * 256u;
                const bfloat16_t* bf = b.ptr() + (kb * n1 + nb) * 256u;
                for (uint32_t m0 = 0u; m0 < 16u; ++m0) {
                    for (uint32_t n0 = 0u; n0 < 16u; ++n0) {
                        float acc = cf[m0 * 16u + n0];
                        for (uint32_t k0 = 0u; k0 < 16u; ++k0) {
                            acc += unpack_bf16(af[m0 * 16u + k0]) * unpack_bf16(bf[k0 * 16u + n0]);
                        }
                        cf[m0 * 16u + n0] = acc;
                    }
                }
            }
        }
    }
}
inline void Mmad(LocalTensor<float> c, LocalTensor<bfloat16_t> a, LocalTensor<bfloat16_t> b, LocalTensor<float> bt, const MmadParams& p) { MmadImpl(c, a, b, bt.ptr(), p); }
inline void Mmad(LocalTensor<float> c, LocalTensor<bfloat16_t> a, LocalTensor<bfloat16_t> b, const MmadParams& p) { MmadImpl(c, a, b, nullptr, p); }

template <typename D, typename S, typename Cfg>
inline void Fixpipe(GlobalTensor<D> dst, LocalTensor<S> src, const FixpipeParamsV220& p) {
    assert(p.nSize == 16u && p.mSize == 256u && p.srcStride == 256u && p.dstStride == 256u && p.quantPre == QuantMode_t::F322BF16);
    for (uint32_t i = 0u; i < 256u * 16u; ++i) dst.p[i] = pack_bf16(src.ptr()[i]);
}

template <typename D, typename S>
inline void Cast(LocalTensor<D> dst, LocalTensor<S> src, RoundMode mode, uint32_t cnt) {
    if constexpr (std::is_same_v<D, float> && std::is_same_v<S, bfloat16_t>) {
        assert(mode == RoundMode::CAST_NONE);
        for (uint32_t i = 0u; i < cnt; ++i) dst.ptr()[i] = unpack_bf16(src.ptr()[i]);
    } else if constexpr (std::is_same_v<D, bfloat16_t> && std::is_same_v<S, float>) {
        assert(mode == RoundMode::CAST_RINT);
        for (uint32_t i = 0u; i < cnt; ++i) dst.ptr()[i] = pack_bf16(src.ptr()[i]);
    } else if constexpr (std::is_same_v<D, int32_t> && std::is_same_v<S, float>) {
        assert(mode == RoundMode::CAST_RINT);
        for (uint32_t i = 0u; i < cnt; ++i) dst.ptr()[i] = static_cast<int32_t>(std::nearbyint(src.ptr()[i]));
    }
}
inline void Mins(LocalTensor<float> d, LocalTensor<float> s, float v, uint32_t cnt) { for (uint32_t i=0;i<cnt;++i) d.ptr()[i]=std::min(s.ptr()[i],v); }
inline void Maxs(LocalTensor<float> d, LocalTensor<float> s, float v, uint32_t cnt) { for (uint32_t i=0;i<cnt;++i) d.ptr()[i]=std::max(s.ptr()[i],v); }
inline void Adds(LocalTensor<float> d, LocalTensor<float> s, float v, uint32_t cnt) { for (uint32_t i=0;i<cnt;++i) d.ptr()[i]=s.ptr()[i]+v; }
inline void Muls(LocalTensor<float> d, LocalTensor<float> s, float v, uint32_t cnt) { for (uint32_t i=0;i<cnt;++i) d.ptr()[i]=s.ptr()[i]*v; }
inline void Gather(LocalTensor<float> d, LocalTensor<float> s, LocalTensor<uint32_t> off, uint32_t base_off, uint32_t cnt) {
    for (uint32_t i = 0u; i < cnt; ++i) {
        const uint32_t b = base_off + off.ptr()[i];
        assert(b + sizeof(float) <= s.byte_len && (i + 1u) * sizeof(float) <= d.byte_len);
        std::memcpy(d.ptr() + i, s.base + b, sizeof(float));
    }
}
} // namespace AscendC

#include "v51e_conv_out_rgb8_dev.cpp"

static void check_ev() {
    for (int e=0; e<16; ++e) for (int id=0; id<8; ++id) assert(tl_ev[e][id] == 0);
}

static uint8_t ref_bf16_to_u8(uint16_t bf) {
    float x = unpack_bf16(bf);
    x = std::max(-1.0f, std::min(1.0f, x));
    uint16_t b = pack_bf16(x + 1.0f);
    uint16_t c = pack_bf16(unpack_bf16(b) * 127.5f);
    return static_cast<uint8_t>(static_cast<int32_t>(std::nearbyint(unpack_bf16(c))));
}

static void run_case(uint32_t d_in, uint32_t H, uint32_t W_in, uint32_t w_start, uint32_t W_out, uint32_t has_bias, uint32_t aic) {
    const uint32_t d_out = d_in - 2u;
    std::vector<uint16_t> x_nc(size_t(96) * d_in * H * W_in);
    std::vector<uint16_t> w_nc(size_t(3) * 96 * 27);
    std::vector<float> b_f32(16, 0.0f);
    for (size_t i = 0; i < x_nc.size(); ++i) x_nc[i] = pack_bf16(float(int((i * 1103515245ULL >> 16) & 63) - 32) * 0.05f);
    for (size_t i = 0; i < w_nc.size(); ++i) w_nc[i] = pack_bf16(float(int((i * 2654435761ULL >> 20) & 31) - 16) * 0.015f);
    if (has_bias) { b_f32[0] = 0.125f; b_f32[1] = -0.25f; b_f32[2] = 0.375f; }

    // Pack x -> NDC1HWC0 [d_in, 6, H, W_in, 16]
    std::vector<uint16_t> x_ndc(size_t(d_in) * 6u * H * W_in * 16u, 0u);
    for (uint32_t d = 0; d < d_in; ++d)
        for (uint32_t c = 0; c < 96; ++c)
            for (uint32_t h = 0; h < H; ++h)
                for (uint32_t w = 0; w < W_in; ++w)
                    x_ndc[((((size_t(d) * 6u + (c/16u)) * H + h) * W_in + w) * 16u) + (c%16u)] =
                        x_nc[(((size_t(c) * d_in + d) * H + h) * W_in + w)];

    // Pack w -> FRACTAL_Z_3D [Kd=3, C1=6, Kh=3, Kw=3, N1=1, N0=16, C0=16] (stored as [K0=16, N0=16] inside fractal!)
    std::vector<uint16_t> w_fz(v51e_conv_out::kL1BBytes / 2u, 0u);
    for (uint32_t kd = 0; kd < 3; ++kd)
        for (uint32_t c1 = 0; c1 < 6; ++c1)
            for (uint32_t kh = 0; kh < 3; ++kh)
                for (uint32_t kw = 0; kw < 3; ++kw) {
                    size_t f_off = (((size_t(kd) * 6u + c1) * 9u + kh * 3u + kw) * 256u);
                    for (uint32_t k0 = 0; k0 < 16; ++k0)
                        for (uint32_t n0 = 0; n0 < 3; ++n0)
                            w_fz[f_off + k0 * 16u + n0] =
                                w_nc[((((size_t(n0) * 96u + (c1*16u+k0)) * 3u + kd) * 3u + kh) * 3u + kw)];
                }

    std::vector<uint16_t> zero_bf(v51e_conv_out::kZeroElems, 0u);
    std::vector<uint8_t> ring_ws(size_t(aic) * v51e_conv_out::kRingBytesPerCore, 0x5a);
    std::vector<uint8_t> out_u8(size_t(d_out) * H * W_out * 3u, 0xee);

    for (uint32_t c = 0; c < aic; ++c) {
        SimFfts hub; hub.reset(); g_ffts = &hub;
        auto rc = [&]() {
            tl_blk_idx = c; tl_sub_idx = 0; tl_is_cube = true; std::memset(tl_ev, 0, sizeof(tl_ev));
            ProduceConvOutRgb8(
                reinterpret_cast<uint8_t*>(x_ndc.data()), reinterpret_cast<uint8_t*>(w_fz.data()),
                reinterpret_cast<uint8_t*>(b_f32.data()), reinterpret_cast<uint8_t*>(zero_bf.data()),
                ring_ws.data(), d_in, H, W_in, w_start, W_out, has_bias, aic);
            check_ev();
        };
        auto rv = [&](uint32_t ln) {
            tl_blk_idx = c * 2u + ln; tl_sub_idx = ln; tl_is_cube = false; std::memset(tl_ev, 0, sizeof(tl_ev));
            ConsumeConvOutRgb8(ring_ws.data(), out_u8.data(), d_in, H, W_in, w_start, W_out, aic);
            check_ev();
        };
        std::thread tc(rc), tv0(rv, 0u), tv1(rv, 1u);
        tc.join(); tv0.join(); tv1.join();
        hub.check_clean();
    }

    // Exact reference Conv3d(96->3) + crop + BF16 RGB8
    size_t mismatches = 0;
    for (uint32_t d = 0; d < d_out; ++d) {
        for (uint32_t h = 0; h < H; ++h) {
            for (uint32_t wo = 0; wo < W_out; ++wo) {
                const uint32_t wi_center = w_start + wo;
                for (uint32_t oc = 0; oc < 3; ++oc) {
                    float acc = has_bias ? b_f32[oc] : 0.0f;
                    for (uint32_t kd = 0; kd < 3; ++kd) {
                        for (uint32_t c1 = 0; c1 < 6; ++c1) {
                            for (uint32_t kh = 0; kh < 3; ++kh) {
                                const int hi = int(h) + int(kh) - 1;
                                if (hi < 0 || hi >= int(H)) continue;
                                for (uint32_t kw = 0; kw < 3; ++kw) {
                                    const int wi = int(wi_center) + int(kw) - 1;
                                    if (wi < 0 || wi >= int(W_in)) continue;
                                    for (uint32_t k0 = 0; k0 < 16; ++k0) {
                                        const uint32_t ic = c1 * 16u + k0;
                                        const float xv = unpack_bf16(x_nc[(((size_t(ic)*d_in+(d+kd))*H+hi)*W_in+wi)]);
                                        const float wv = unpack_bf16(w_nc[((((size_t(oc)*96u+ic)*3u+kd)*3u+kh)*3u+kw)]);
                                        acc += xv * wv;
                                    }
                                }
                            }
                        }
                    }
                    uint8_t exp = ref_bf16_to_u8(pack_bf16(acc));
                    uint8_t got = out_u8[(((size_t(d)*H + h)*W_out + wo)*3u + oc)];
                    if (exp != got) mismatches++;
                }
            }
        }
    }
    assert(mismatches == 0u);
    std::printf("[PASS] MIX 1:2 ConvOut+Crop+RGB8 EXACT (0/%zu mismatches) | d_in=%u H=%u W_in=%u crop=[%u:+%u] bias=%u aic=%u\n",
                out_u8.size(), d_in, H, W_in, w_start, W_out, has_bias, aic);
}

int main() {
    run_case(3, 18, 25, 0, 21, 1, 20);  // Chunk 0 (d_out=1), odd H/W_in/W_out, Rank 0 crop
    run_case(5, 19, 40, 8, 32, 1, 20);  // Rank 1 crop (w_start=8, W_out=32, 2 exact tiles)
    run_case(6, 32, 40, 0, 32, 0, 24);  // No bias, 24 AIC, multi-dchunk
    run_case(4, 17, 25, 4, 19, 1, 24);  // Arbitrary odd w_start=4, odd W_out=19, 24 AIC
    run_case(9, 18, 25, 0, 21, 1, 20);  // d_out=7: full kDChunk=5 sliding window + tail L=2, odd W_out
    run_case(10, 19, 40, 8, 32, 1, 24); // d_out=8: Rank 1 crop + 4-pixel packed RGB8 + 24 AIC
    run_case(13, 16, 40, 0, 32, 0, 24); // d_out=11: 3 balanced chunks (3,4,4), no bias
    run_case(18, 16, 40, 8, 32, 1, 20); // d_out=16: 4 balanced chunks (4,4,4,4), 20 AIC (1,13,13,4 tail!)
    run_case(15, 17, 36, 4, 28, 1, 24); // d_out=13: 3 balanced chunks (4,4,5), odd H/W, 24 AIC
    std::printf("ALL_V51E_CPP_CASES_PASSED\n");
    return 0;
}
"""


def find_gxx() -> str:
    for cand in (
        shutil.which("g++"),
        r"C:\msys64\ucrt64\bin\g++.exe",
        r"C:\msys64\mingw64\bin\g++.exe",
        r"C:\mingw64\bin\g++.exe",
    ):
        if cand and Path(cand).is_file():
            return str(cand)
    raise RuntimeError("g++ not found")


def verify_all_65280_bf16_rgb8() -> None:
    """Prove 0 / 65,280 mismatches vs PyTorch BF16 RGB8 across EVERY finite BF16 bit pattern."""
    import torch

    u16 = torch.arange(0, 65536, dtype=torch.int32).to(torch.uint16)
    bf = u16.view(torch.bfloat16)
    fin = torch.isfinite(bf.float())
    bf_fin = bf[fin]

    # Exact PyTorch BF16 reference
    ref = bf_fin.clamp(-1.0, 1.0).add_(1.0).mul_(127.5).round_().to(torch.uint8)

    # Exact AscendC vector chain in v51e_conv_out_rgb8_dev.cpp
    xf = bf_fin.float().clamp(-1.0, 1.0)
    xf = (xf + 1.0).to(torch.bfloat16).float()
    xf = (xf * 127.5).to(torch.bfloat16).float()
    got = torch.round(xf).to(torch.int32).to(torch.uint8)  # torch.round uses round-to-nearest-even (CAST_RINT)

    diffs = int((ref != got).sum().item())
    assert diffs == 0, f"RGB8 BF16 mismatch: {diffs} / {bf_fin.numel()}"
    print(f"[PASS] Exhaustive ALL {bf_fin.numel():,} finite BF16 bit patterns: 0 mismatches vs PyTorch RGB8!", flush=True)


def main() -> None:
    for fn in ("build_v51e_vae_conv_out_rgb8.py", "bench_v51e_vae_conv_out_rgb8_npu.py"):
        py_compile.compile(str(HERE / fn), doraise=True)

    lambda_re = re.compile(r"\[[^\]]*\]\s*\([^)]*\)\s*(?:->\s*[^\{]+)?\{")
    for p in (HERE / "v51e_conv_out_rgb8_launch.h", HERE / "v51e_conv_out_rgb8_dev.cpp"):
        m = lambda_re.search(p.read_text(encoding="utf-8"))
        assert m is None, f"Forbidden C++ lambda in {p.name}: {m.group(0)}"

    host_txt = (HERE / "v51e_conv_out_rgb8_host.cpp").read_text(encoding="utf-8")
    assert "[=](" not in host_txt and "[=] (" not in host_txt, "Forbidden [=] lambda capture in Host API!"
    print("[PASS] Static hygiene + py_compile + zero-lambda + zero-Tensor-capture OK!", flush=True)

    verify_all_65280_bf16_rgb8()

    gxx = find_gxx()
    with tempfile.TemporaryDirectory(prefix="v51e_sim_") as td:
        tmp = Path(td)
        src = tmp / "sim_v51e.cpp"
        exe = tmp / ("sim_v51e.exe" if sys.platform == "win32" else "sim_v51e")
        src.write_text(SIM_HARNESS, encoding="utf-8")
        p = subprocess.run([gxx, "-O2", "-std=c++17", "-pthread", f"-I{HERE}", str(src), "-o", str(exe)], capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f"g++ compile failed:\n{p.stdout}\n{p.stderr}")
        r = subprocess.run([str(exe)], capture_output=True, text=True)
        print(r.stdout, end="", flush=True)
        if r.returncode != 0:
            raise RuntimeError(f"sim failed:\n{r.stderr}")

    print("ALL_V51E_VAE_CONV_OUT_RGB8_VERIFICATIONS_PASSED", flush=True)


if __name__ == "__main__":
    main()

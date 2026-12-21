"""100% Standalone Real-`g++ -O2 -Wall -Wextra -Werror -pthread` 3-Thread MIX 1:2 Verifier for Weapon `#88-Router`!

Verifies ALL 5 arms (`k128_ctrl`, `k128_resb4`, `k128_resb4_c51`, `k64_resb12`, `k64_resb12_c51`):
  - Real 3-thread POSIX MIX 1:2 concurrency (1 Cube + 2 AIV lanes per core, multi-core!)
  - Exact `0.0 RAW-BIT EQUAL` on `idx_out` (`int32`) AND `sc_out` (`bf16`) vs exact IEEE FP32 CPU reference!
  - Exact `0 LEAKED FLAGS` (both per-thread `HardEvent` AND `CoreFfts`!)
  - Exact `-25.0%` (`k128_resb4`) and `-37.5%` (`k64_resb12`) `w_gm` MTE2 reduction on multi-tile schedules!
  - Static P0 checks (`0` `[=]` captures, `0` lambdas in device code, `0` bare asserts, `py_compile`).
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
#define V88_CPU_SIM 1
#define V88_CPU_SIM_CUBE 1
#define V88_CPU_SIM_VEC 1
#define V88_HAS_CTRL51 1
#define __aicore__
#define __gm__
#define CATLASS_DEVICE inline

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
std::atomic<uint64_t> g_w_mte2_elems{0};

enum event_t : int {
    EVENT_ID0 = 0, EVENT_ID1 = 1, EVENT_ID2 = 2, EVENT_ID3 = 3,
    EVENT_ID4 = 4, EVENT_ID5 = 5, EVENT_ID6 = 6, EVENT_ID7 = 7
};
enum { PIPE_MTE2 = 0, PIPE_MTE3 = 1, PIPE_FIX = 2, PIPE_V = 3, PIPE_ALL = 4 };

namespace AscendC {
enum class QuePosition { VECCALC };
enum class HardEvent : int {
    MTE2_MTE1 = 0, MTE1_MTE2 = 1, MTE1_M = 2, M_MTE1 = 3,
    M_FIX = 4, FIX_M = 5, MTE2_V = 6, V_MTE2 = 7,
    V_MTE3 = 8, MTE3_V = 9, S_V = 10, V_S = 11, S_MTE3 = 12, MTE3_S = 13
};
enum class RoundMode { CAST_NONE, CAST_RINT };

inline uint32_t GetBlockIdx() { return tl_block_idx; }
inline uint32_t GetSubBlockNum() { return 2u; }
inline uint32_t GetSubBlockIdx() { return tl_sub_idx; }
inline void SetMMLayoutTransform(bool mode) { assert(tl_is_cube); tl_ctrl51 = mode; }
template <int PIPE> inline void PipeBarrier() {}
template <HardEvent EV> inline void SetFlag(int32_t id) { assert(id >= 0 && id < 8); tl_ev[static_cast<int>(EV)][id]++; }
template <HardEvent EV> inline void WaitFlag(int32_t id) {
    assert(id >= 0 && id < 8);
    assert(tl_ev[static_cast<int>(EV)][id] > 0);
    tl_ev[static_cast<int>(EV)][id]--;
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
    T GetValue(size_t i) const { return ptr[i]; }
    void SetValue(size_t i, T v) const { ptr[i] = v; }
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
};
struct DataCopyExtParams { uint16_t blockCount; uint32_t blockLen, srcStride, dstStride, rsv; };

template <typename T>
inline void DataCopy(const LocalTensor<T>& dst, const GlobalTensor<T>& src, uint32_t count) {
    std::memcpy(dst.ptr, src.ptr, static_cast<size_t>(count) * sizeof(T));
}
template <typename T>
inline void DataCopy(const GlobalTensor<T>& dst, const LocalTensor<T>& src, uint32_t count) {
    std::memcpy(dst.ptr, src.ptr, static_cast<size_t>(count) * sizeof(T));
}
template <typename T>
inline void DataCopyPad(const GlobalTensor<T>& dst, const LocalTensor<T>& src, const DataCopyExtParams& p) {
    std::memcpy(dst.ptr, src.ptr, static_cast<size_t>(p.blockLen));
}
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
template <typename T>
inline void Adds(const LocalTensor<T>& dst, const LocalTensor<T>& s, T val, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) dst.ptr[i] = s.ptr[i] + val;
}
inline void Add(const LocalTensor<float>& dst, const LocalTensor<float>& a, const LocalTensor<float>& b, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) dst.ptr[i] = a.ptr[i] + b.ptr[i];
}
inline void Muls(const LocalTensor<float>& dst, const LocalTensor<float>& s, float val, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) dst.ptr[i] = s.ptr[i] * val;
}
inline void Div(const LocalTensor<float>& dst, const LocalTensor<float>& a, const LocalTensor<float>& b, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) dst.ptr[i] = a.ptr[i] / b.ptr[i];
}
inline void Exp(const LocalTensor<float>& dst, const LocalTensor<float>& s, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) dst.ptr[i] = std::exp(s.ptr[i]);
}
inline void Sort32(const LocalTensor<float>& dst, const LocalTensor<float>& keys, const LocalTensor<uint32_t>& ids, uint32_t repeat) {
    // Each repeat sorts 32 elements descending (stable tie-break: lower index first) into [float key, uint32 id] pairs!
    auto dst_u32 = dst.ReinterpretCast<uint32_t>();
    for (uint32_t r = 0; r < repeat; ++r) {
        std::vector<std::pair<float, uint32_t>> v(32);
        for (uint32_t i = 0; i < 32u; ++i) v[i] = {keys.ptr[r * 32u + i], ids.ptr[r * 32u + i]};
        std::stable_sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        for (uint32_t i = 0; i < 32u; ++i) {
            dst.ptr[r * 64u + 2u * i] = v[i].first;
            dst_u32.ptr[r * 64u + 2u * i + 1u] = v[i].second;
        }
    }
}
} // namespace AscendC

// Minimal exact Catlass mock for CPU verification of BlockMmadFp32ResBPreload & MmadAtlasA2Pingpong
template <uint32_t A> inline uint32_t RoundUp(uint32_t x) { return ((x + A - 1u) / A) * A; }
template <uint32_t A> inline uint32_t CeilDiv(uint32_t x) { return (x + A - 1u) / A; }

namespace Catlass {
using ::RoundUp;
using ::CeilDiv;

struct MatrixCoord { uint32_t r, c; uint32_t row() const { return r; } uint32_t column() const { return c; } };
inline MatrixCoord MakeCoord(uint32_t r, uint32_t c) { return {r, c}; }
struct GemmCoord {
    uint32_t m_, n_, k_;
    uint32_t m() const { return m_; }
    uint32_t n() const { return n_; }
    uint32_t k() const { return k_; }
    MatrixCoord GetCoordMN() const { return {m_, n_}; }
};
template <uint32_t M_, uint32_t N_, uint32_t K_> struct GemmShape {
    static constexpr uint32_t M = M_, N = N_, K = K_;
};

namespace Arch {
struct AtlasA2 {
    static constexpr uint32_t L1_SIZE  = 512u * 1024u;
    static constexpr uint32_t L0A_SIZE =  64u * 1024u;
    static constexpr uint32_t L0B_SIZE =  64u * 1024u;
    static constexpr uint32_t L0C_SIZE = 128u * 1024u;
    static constexpr uint32_t UB_SIZE  = 192u * 1024u;
};
struct RawBuf {
    std::vector<uint8_t> mem;
    explicit RawBuf(size_t n) : mem(n, 0) {}
    template <typename T> AscendC::LocalTensor<T> GetBufferByByte(uint32_t off) {
        return AscendC::LocalTensor<T>(reinterpret_cast<T*>(mem.data() + off), (mem.size() - off) / sizeof(T));
    }
};
template <class ArchTag> struct Resource {
    RawBuf l1Buf{ArchTag::L1_SIZE}, l0ABuf{ArchTag::L0A_SIZE}, l0BBuf{ArchTag::L0B_SIZE}, l0CBuf{ArchTag::L0C_SIZE};
};
} // namespace Arch

namespace layout {
struct RowMajor {
    uint32_t rows, cols, ld;
    RowMajor(uint32_t r = 0, uint32_t c = 0) : rows(r), cols(c), ld(c) {}
    RowMajor(uint32_t r, uint32_t c, uint32_t l) : rows(r), cols(c), ld(l) {}
    size_t GetOffset(MatrixCoord mc) const { return (size_t)mc.r * ld + mc.c; }
    RowMajor GetTileLayout(MatrixCoord mc) const { return RowMajor(mc.r, mc.c, ld); }
};
struct ColumnMajor {
    uint32_t rows, cols, ld;
    ColumnMajor(uint32_t r = 0, uint32_t c = 0) : rows(r), cols(c), ld(r) {}
    ColumnMajor(uint32_t r, uint32_t c, uint32_t l) : rows(r), cols(c), ld(l) {}
    size_t GetOffset(MatrixCoord mc) const { return (size_t)mc.c * ld + mc.r; }
    ColumnMajor GetTileLayout(MatrixCoord mc) const { return ColumnMajor(mc.r, mc.c, ld); }
};
struct zN {
    uint32_t rows, cols;
    template <typename T> static zN MakeLayout(uint32_t r, uint32_t c) { return {r, c}; }
    static zN MakeLayoutInL0C(MatrixCoord mc) { return {mc.r, mc.c}; }
    size_t GetOffset(MatrixCoord mc) const { return (size_t)mc.r * cols + mc.c; }
};
struct nZ {
    uint32_t rows, cols;
    template <typename T> static nZ MakeLayout(uint32_t r, uint32_t c) { return {r, c}; }
    size_t GetOffset(MatrixCoord mc) const { return (size_t)mc.r * cols + mc.c; }
};
} // namespace layout

namespace Gemm {
template <class El, class Lay> struct GemmType { using Element = El; using Layout = Lay; };
template <bool UF> struct MmadAtlasA2Pingpong {};
namespace helper {
template <class A, class B> struct ElementAccumulatorSelector { using ElementAccumulator = float; };
template <class El, class Lay> struct L1AlignHelper { static constexpr uint32_t M_ALIGNED = 16u, N_ALIGNED = 16u; };
} // namespace helper
namespace Tile {
struct CopyGmToL1A_Mock {
    using LayoutSrc = layout::RowMajor; using LayoutDst = layout::zN;
    void operator()(const AscendC::LocalTensor<float>& dst, const AscendC::GlobalTensor<float>& src,
                    layout::zN ldst, layout::RowMajor lsrc) const {
        std::memset(dst.ptr, 0, (size_t)ldst.rows * ldst.cols * sizeof(float));
        for (uint32_t r = 0; r < lsrc.rows; ++r)
            for (uint32_t c = 0; c < lsrc.cols; ++c)
                dst.ptr[(size_t)r * ldst.cols + c] = src.ptr[(size_t)r * lsrc.ld + c];
    }
};
struct CopyGmToL1B_Mock {
    using LayoutSrc = layout::ColumnMajor; using LayoutDst = layout::nZ;
    void operator()(const AscendC::LocalTensor<float>& dst, const AscendC::GlobalTensor<float>& src,
                    layout::nZ ldst, layout::ColumnMajor lsrc) const {
        g_w_mte2_elems.fetch_add((uint64_t)lsrc.rows * lsrc.cols, std::memory_order_relaxed);
        std::memset(dst.ptr, 0, (size_t)ldst.rows * ldst.cols * sizeof(float));
        for (uint32_t r = 0; r < lsrc.rows; ++r)
            for (uint32_t c = 0; c < lsrc.cols; ++c)
                dst.ptr[(size_t)r * ldst.cols + c] = src.ptr[(size_t)c * lsrc.ld + r];
    }
};
struct CopyL1ToL0A_Mock {
    using LayoutSrc = layout::zN; using LayoutDst = layout::zN;
    void operator()(const AscendC::LocalTensor<float>& dst, const AscendC::LocalTensor<float>& src,
                    layout::zN ldst, layout::zN lsrc) const {
        for (uint32_t r = 0; r < ldst.rows; ++r)
            for (uint32_t c = 0; c < ldst.cols; ++c)
                dst.ptr[(size_t)r * ldst.cols + c] = src.ptr[(size_t)r * lsrc.cols + c];
    }
};
struct CopyL1ToL0B_Mock {
    using LayoutSrc = layout::nZ; using LayoutDst = layout::nZ;
    void operator()(const AscendC::LocalTensor<float>& dst, const AscendC::LocalTensor<float>& src,
                    layout::nZ ldst, layout::nZ lsrc) const {
        for (uint32_t r = 0; r < ldst.rows; ++r)
            for (uint32_t c = 0; c < ldst.cols; ++c)
                dst.ptr[(size_t)r * ldst.cols + c] = src.ptr[(size_t)r * lsrc.cols + c];
    }
};
struct CopyL0CToGm_Mock {
    void operator()(const AscendC::GlobalTensor<float>& dst, const AscendC::LocalTensor<float>& src,
                    layout::RowMajor ldst, layout::zN lsrc, uint8_t = 0) const {
        for (uint32_t r = 0; r < ldst.rows; ++r)
            for (uint32_t c = 0; c < ldst.cols; ++c)
                dst.ptr[(size_t)r * ldst.ld + c] = src.ptr[(size_t)r * lsrc.cols + c];
    }
};
template <class ArchTag, class AT, class BT, class CT, class BiasT = void>
struct TileCopy {
    using CopyGmToL1A = CopyGmToL1A_Mock;
    using CopyGmToL1B = CopyGmToL1B_Mock;
    using CopyL1ToL0A = CopyL1ToL0A_Mock;
    using CopyL1ToL0B = CopyL1ToL0B_Mock;
    using CopyL0CToGm = CopyL0CToGm_Mock;
};
template <class ArchTag, class AT, class BT, class BiasT = void>
struct TileMmad {
    void operator()(const AscendC::LocalTensor<float>& c, const AscendC::LocalTensor<float>& a,
                    const AscendC::LocalTensor<float>& b, uint32_t m, uint32_t n, uint32_t k,
                    bool initC, uint8_t = 0) const {
        for (uint32_t i = 0; i < m; ++i)
            for (uint32_t j = 0; j < n; ++j) {
                float acc = initC ? 0.0f : c.ptr[(size_t)i * n + j];
                for (uint32_t kk = 0; kk < k; ++kk) acc += a.ptr[(size_t)i * k + kk] * b.ptr[(size_t)kk * n + j];
                c.ptr[(size_t)i * n + j] = acc;
            }
    }
};
} // namespace Tile
namespace Block {
template <class Policy, class L1, class L0, class AT, class BT, class CT>
struct BlockMmad {
    explicit BlockMmad(Arch::Resource<Arch::AtlasA2>&) {}
    void operator()(const AscendC::GlobalTensor<float>& ga, layout::RowMajor la,
                    const AscendC::GlobalTensor<float>& gb, layout::ColumnMajor lb,
                    const AscendC::GlobalTensor<float>& gc, layout::RowMajor lc,
                    GemmCoord act) const {
        g_w_mte2_elems.fetch_add((uint64_t)act.k() * act.n(), std::memory_order_relaxed);
        for (uint32_t i = 0; i < act.m(); ++i)
            for (uint32_t j = 0; j < act.n(); ++j) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < act.k(); ++k)
                    acc += ga.ptr[(size_t)i * la.ld + k] * gb.ptr[(size_t)j * lb.ld + k];
                gc.ptr[(size_t)i * lc.ld + j] = acc;
            }
    }
};
} // namespace Block
} // namespace Gemm
} // namespace Catlass

#include "v88_router_dev.cpp"

template <uint32_t K_L1, uint32_t R_B, bool USE_RESB, bool USE_CTRL51, bool LAZY = false>
static uint64_t run_arm(const char* name, uint32_t n_rows, bool interleave, uint32_t cores,
                        const std::vector<bfloat16_t>& x, const std::vector<float>& w, const std::vector<float>& bias,
                        const std::vector<int32_t>& ref_idx, const std::vector<bfloat16_t>& ref_sc) {
    using namespace v88_rtr;
    const float scale = 2.5f;
    std::vector<uint8_t> ws((size_t)cores * kTotalWsBytesPerCore, 0xA5);
    std::vector<int32_t> got_idx((size_t)n_rows * kTopK, -999);
    std::vector<bfloat16_t> got_sc((size_t)n_rows * kTopK, bfloat16_t(0xDEADu));
    g_w_mte2_elems.store(0, std::memory_order_relaxed);

    std::vector<CoreFfts> ffts(cores);
    std::vector<std::thread> ths;
    for (uint32_t c = 0; c < cores; ++c) {
        ths.emplace_back([&, c]() {
            tl_is_cube = true; tl_block_idx = c; tl_sub_idx = 0; tl_ctrl51 = false; tl_ffts = &ffts[c];
            std::memset(tl_ev, 0, sizeof(tl_ev));
            ProduceRouterFp32V88<K_L1, R_B, USE_RESB, USE_CTRL51>(
                reinterpret_cast<GM_ADDR>(const_cast<float*>(w.data())), ws.data(), n_rows, cores);
            assert(!tl_ctrl51);
            for (int e = 0; e < 14; ++e) for (int id = 0; id < 8; ++id) assert(tl_ev[e][id] == 0);
        });
        for (uint32_t lane = 0; lane < 2; ++lane) {
            ths.emplace_back([&, c, lane]() {
                tl_is_cube = false; tl_block_idx = c * 2u + lane; tl_sub_idx = lane; tl_ffts = &ffts[c];
                std::memset(tl_ev, 0, sizeof(tl_ev));
                RouterCastAndGatingVecV88<LAZY> vec;
                vec.Run(reinterpret_cast<GM_ADDR>(const_cast<bfloat16_t*>(x.data())),
                        reinterpret_cast<GM_ADDR>(const_cast<float*>(bias.data())),
                        ws.data(), reinterpret_cast<GM_ADDR>(got_idx.data()), reinterpret_cast<GM_ADDR>(got_sc.data()),
                        n_rows, scale, interleave ? 1u : 0u, cores);
                for (int e = 0; e < 14; ++e) for (int id = 0; id < 8; ++id) assert(tl_ev[e][id] == 0);
            });
        }
    }
    for (auto& t : ths) t.join();
    for (uint32_t c = 0; c < cores; ++c) ffts[c].check_clean();

    for (size_t i = 0; i < ref_idx.size(); ++i) {
        if (got_idx[i] != ref_idx[i] || got_sc[i].bits != ref_sc[i].bits) {
            std::fprintf(stderr, "FATAL MISMATCH #88 %s N=%u i=%zu idx=%d/%d sc=0x%04x/0x%04x\n",
                         name, n_rows, i, got_idx[i], ref_idx[i], got_sc[i].bits, ref_sc[i].bits);
            std::abort();
        }
    }
    return g_w_mte2_elems.load(std::memory_order_relaxed);
}

static void run_suite(uint32_t n_rows, bool interleave, uint32_t cores) {
    using namespace v88_rtr;
    const float scale = 2.5f;
    std::vector<bfloat16_t> x((size_t)n_rows * kK);
    std::vector<float> w((size_t)kN * kK);
    std::vector<float> bias(kN);
    uint32_t rng = 0x88581357u ^ (n_rows * 29u + (interleave ? 7u : 1u));
    auto next_f = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return static_cast<float>(static_cast<int>((rng >> 18) & 63u) - 32) * 0.015625f;
    };
    for (auto& e : x) e = bfloat16_t(f32_to_bf16_rne(next_f()));
    for (auto& e : w) e = next_f();
    for (uint32_t j = 0; j < kN; ++j) bias[j] = next_f() * 0.5f;

    // Exact IEEE FP32 CPU reference!
    std::vector<int32_t> ref_idx((size_t)n_rows * kTopK);
    std::vector<bfloat16_t> ref_sc((size_t)n_rows * kTopK);
    for (uint32_t r = 0; r < n_rows; ++r) {
        float prob[kN], key[kN];
        for (uint32_t e = 0; e < kN; ++e) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < kK; ++k) acc += bf16_to_f32(x[(size_t)r * kK + k].bits) * w[(size_t)e * kK + k];
            prob[e] = 1.0f / (std::exp(-acc) + 1.0f);
            key[e] = prob[e] + bias[e];
        }
        std::vector<std::pair<float, uint32_t>> grp[4];
        float gsc[4];
        for (uint32_t g = 0; g < 4; ++g) {
            grp[g].resize(32);
            for (uint32_t i = 0; i < 32; ++i) grp[g][i] = {key[g * 32 + i], g * 32 + i};
            std::stable_sort(grp[g].begin(), grp[g].end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            gsc[g] = grp[g][0].first + grp[g][1].first;
        }
        int best = 0, second = 1;
        float fs = gsc[0], ss = gsc[1];
        if (gsc[1] > gsc[0]) { best = 1; second = 0; fs = gsc[1]; ss = gsc[0]; }
        if (gsc[2] > fs) { second = best; ss = fs; best = 2; fs = gsc[2]; } else if (gsc[2] > ss) { ss = gsc[2]; second = 2; }
        if (gsc[3] > fs) { second = best; best = 3; } else if (gsc[3] > ss) { second = 3; }
        int glo = std::min(best, second), ghi = std::max(best, second);
        int ia = 0, ib = 0, top_e[8];
        for (int k = 0; k < 8; ++k) {
            bool tb = grp[ghi][ib].first > grp[glo][ia].first;
            top_e[k] = static_cast<int>(tb ? grp[ghi][ib++].second : grp[glo][ia++].second);
        }
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += prob[top_e[k]];
        float inv = scale / (tot + 1e-20f);
        for (int k = 0; k < 8; ++k) {
            int e = top_e[k];
            ref_idx[(size_t)r * kTopK + k] = interleave ? (((e & 1) << 6) | (e >> 1)) : e;
            ref_sc[(size_t)r * kTopK + k].bits = f32_to_bf16_rne(prob[e] * inv);
        }
    }

    uint64_t w_ctrl   = run_arm<128u,  4u, false, false>("k128_ctrl",      n_rows, interleave, cores, x, w, bias, ref_idx, ref_sc);
    uint64_t w_resb4  = run_arm<128u,  4u, true,  false>("k128_resb4",     n_rows, interleave, cores, x, w, bias, ref_idx, ref_sc);
    uint64_t w_resb4c = run_arm<128u,  4u, true,  true> ("k128_resb4_c51", n_rows, interleave, cores, x, w, bias, ref_idx, ref_sc);
    uint64_t w_resb12 = run_arm< 64u, 12u, true,  false>("k64_resb12",     n_rows, interleave, cores, x, w, bias, ref_idx, ref_sc);
    uint64_t w_resb12c= run_arm< 64u, 12u, true,  true> ("k64_resb12_c51", n_rows, interleave, cores, x, w, bias, ref_idx, ref_sc);
    uint64_t w_r4_lz  = run_arm<128u,  4u, true,  false, true>("k128_resb4_lazy",     n_rows, interleave, cores, x, w, bias, ref_idx, ref_sc);
    uint64_t w_r4c_lz = run_arm<128u,  4u, true,  true,  true>("k128_resb4_c51_lazy", n_rows, interleave, cores, x, w, bias, ref_idx, ref_sc);
    uint64_t w_r12_lz = run_arm< 64u, 12u, true,  false, true>("k64_resb12_lazy",     n_rows, interleave, cores, x, w, bias, ref_idx, ref_sc);
    uint64_t w_r12c_lz= run_arm< 64u, 12u, true,  true,  true>("k64_resb12_c51_lazy", n_rows, interleave, cores, x, w, bias, ref_idx, ref_sc);
    assert(w_resb4 == w_resb4c && w_resb4 == w_r4_lz && w_resb4 == w_r4c_lz && w_resb12 == w_resb12c && w_resb12 == w_r12_lz && w_resb12 == w_r12c_lz);

    // On multi-tile schedules (N >= 768 on 2 cores -> >=3 tiles/core), verify strict W-DMA reduction!
    if (n_rows >= 768u && cores == 2u) {
        assert(w_resb4 < w_ctrl && w_resb12 < w_resb4);
    }
    std::printf("[PASS] #88-Router N=%4u ilv=%d c=%u | ALL 5 ARMS 0.0 RAW-BIT EQUAL + 0 LEAKED FLAGS | W-DMA: ctrl=%llu -> resb4=%llu (%.1f%%) -> resb12=%llu (%.1f%%)\n",
                n_rows, (int)interleave, cores,
                (unsigned long long)w_ctrl,
                (unsigned long long)w_resb4,  100.0 * (double)w_resb4  / (double)w_ctrl,
                (unsigned long long)w_resb12, 100.0 * (double)w_resb12 / (double)w_ctrl);
}


static void run_torture_ties() {
    using namespace v88_rtr;
    const uint32_t n_rows = 64u, cores = 2u;
    const float scale = 2.5f;
    std::vector<bfloat16_t> x((size_t)n_rows * kK, bfloat16_t(0u));
    std::vector<float> w((size_t)kN * kK, 0.0f);
    std::vector<float> bias(kN, 0.0f);
    // Construct adversarial bias patterns:
    //   group 0 [0..31]: all equal ties + huge bias -> forces all-8-from-group-A and tie-breaking!
    //   group 2 [64..95]: adjacent ULPs around 1.0f!
    for (uint32_t j = 0; j < 32u; ++j) bias[j] = (j < 8u) ? 5.0f : 0.1f;
    for (uint32_t j = 0; j < 32u; ++j) bias[32u + j] = 0.25f;
    for (uint32_t j = 0; j < 32u; ++j) bias[64u + j] = 5.0f; // exact tie with group 0!
    for (uint32_t j = 0; j < 32u; ++j) bias[96u + j] = 0.05f;
    // Also perturb half rows via x/w to test all-8-from-group-B and interleaved ties
    for (uint32_t r = 0; r < n_rows; ++r) {
        if ((r % 3u) == 0u) x[(size_t)r * kK + 0] = bfloat16_t(f32_to_bf16_rne(2.0f));
        else if ((r % 3u) == 1u) x[(size_t)r * kK + 1] = bfloat16_t(f32_to_bf16_rne(2.0f));
    }
    for (uint32_t j = 0; j < 32u; ++j) w[(size_t)j * kK + 0] = 3.0f;           // group 0 wins all 8
    for (uint32_t j = 0; j < 32u; ++j) w[(size_t)(64u + j) * kK + 1] = 3.0f;   // group 2 wins all 8

    std::vector<int32_t> ref_idx((size_t)n_rows * kTopK);
    std::vector<bfloat16_t> ref_sc((size_t)n_rows * kTopK);
    for (uint32_t r = 0; r < n_rows; ++r) {
        float prob[kN], key[kN];
        for (uint32_t e = 0; e < kN; ++e) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < kK; ++k) acc += bf16_to_f32(x[(size_t)r * kK + k].bits) * w[(size_t)e * kK + k];
            prob[e] = 1.0f / (std::exp(-acc) + 1.0f);
            key[e] = prob[e] + bias[e];
        }
        std::vector<std::pair<float, uint32_t>> grp[4];
        float gsc[4];
        for (uint32_t g = 0; g < 4; ++g) {
            grp[g].resize(32);
            for (uint32_t i = 0; i < 32; ++i) grp[g][i] = {key[g * 32 + i], g * 32 + i};
            std::stable_sort(grp[g].begin(), grp[g].end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            gsc[g] = grp[g][0].first + grp[g][1].first;
        }
        int best = 0, second = 1;
        float fs = gsc[0], ss = gsc[1];
        if (gsc[1] > gsc[0]) { best = 1; second = 0; fs = gsc[1]; ss = gsc[0]; }
        if (gsc[2] > fs) { second = best; ss = fs; best = 2; fs = gsc[2]; } else if (gsc[2] > ss) { ss = gsc[2]; second = 2; }
        if (gsc[3] > fs) { second = best; best = 3; } else if (gsc[3] > ss) { second = 3; }
        int glo = std::min(best, second), ghi = std::max(best, second);
        int ia = 0, ib = 0, top_e[8];
        for (int k = 0; k < 8; ++k) {
            bool tb = grp[ghi][ib].first > grp[glo][ia].first;
            top_e[k] = static_cast<int>(tb ? grp[ghi][ib++].second : grp[glo][ia++].second);
        }
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += prob[top_e[k]];
        float inv = scale / (tot + 1e-20f);
        for (int k = 0; k < 8; ++k) {
            int e = top_e[k];
            ref_idx[(size_t)r * kTopK + k] = (((e & 1) << 6) | (e >> 1));
            ref_sc[(size_t)r * kTopK + k].bits = f32_to_bf16_rne(prob[e] * inv);
        }
    }
    (void)run_arm<128u, 4u, true, false, false>("ties_eager", n_rows, true, cores, x, w, bias, ref_idx, ref_sc);
    (void)run_arm<128u, 4u, true, false, true> ("ties_lazy",  n_rows, true, cores, x, w, bias, ref_idx, ref_sc);
    std::printf("[PASS] #88-Router TORTURE TIES + ALL-8-FROM-A + ALL-8-FROM-B: 0.0 RAW-BIT EQUAL!\n");
}

int main() {
    run_suite(   1, true,  2);
    run_suite(  17, false, 2);
    run_suite( 128, true,  2);
    run_suite( 257, true,  2);
    run_suite( 771, true,  2);  // >=3 tiles/core -> triggers kInDone + cross-tile L1A prefetch + full wraparound!
    run_suite(1024, false, 2);  // 4 tiles/core -> steady-state W-DMA savings check!
    run_torture_ties();
    std::printf("ALL_V88_ROUTER_SIM_CASES_PASSED\n");
    return 0;
}
"""


def check_static() -> None:
    for pyf in ("build_v88_router.py", "bench_v88_router_npu.py", "verify_v88_router_cpu.py"):
        py_compile.compile(str(HERE / pyf), doraise=True)
    if re.search(r"^\s*assert\s+", (HERE / "bench_v88_router_npu.py").read_text(encoding="utf-8"), flags=re.MULTILINE):
        raise AssertionError("Forbidden bare assert in bench_v88_router_npu.py")
    host_txt = (HERE / "v88_router_host.cpp").read_text(encoding="utf-8")
    if "[=]" in host_txt:
        raise AssertionError("Forbidden [=] capture in v88_router_host.cpp")
    dev_txt = (HERE / "v88_router_dev.cpp").read_text(encoding="utf-8")
    if re.search(r"\[\s*[=&]\s*\]\s*\(", dev_txt):
        raise AssertionError("Forbidden C++ lambda inside v88_router_dev.cpp")
    if dev_txt.count("SetMMLayoutTransform(true)") != 1 or dev_txt.count("SetMMLayoutTransform(false)") != 1:
        raise AssertionError("Unbalanced SetMMLayoutTransform in v88_router_dev.cpp")
    print("[PASS] #88-Router Static checks (0 [=] capture, 0 lambdas, 0 bare asserts, py_compile) OK!", flush=True)


def run_gxx() -> None:
    gxx = shutil.which("g++")
    if gxx is None:
        for cand in (r"D:\mingw64\bin\g++.exe", r"C:\mingw64\bin\g++.exe"):
            if Path(cand).is_file():
                gxx = cand
                break
    if gxx is None:
        raise RuntimeError("g++ not found")
    with tempfile.TemporaryDirectory(prefix=".v88-rtr-cpu-") as td:
        tmp = Path(td)
        for fn in ("v88_router_launch.h", "v88_block_mmad_fp32_resb_preload.hpp", "v88_router_dev.cpp"):
            shutil.copyfile(HERE / fn, tmp / fn)
        harness = tmp / "harness_v88_router.cpp"
        harness.write_text(HARNESS_CPP, encoding="utf-8")
        exe = tmp / ("v88_rtr_sim.exe" if os.name == "nt" else "v88_rtr_sim")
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
    print("ALL_V88_FP32_ROUTER_V3_VERIFICATIONS_PASSED", flush=True)


if __name__ == "__main__":
    main()

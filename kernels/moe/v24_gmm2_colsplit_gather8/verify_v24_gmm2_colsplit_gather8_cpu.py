"""Real MinGW G++ (-O2 -std=c++17 -Wall -Wextra -Werror) ACTUAL-SOURCE Verification for Weapon #17 (`v24_gmm2_colsplit_gather8`):
  Compiles and executes the REAL production device `.cpp` files directly (NOT a separate re-implementation!):
    1. `v24_catlass_gmm2_colsplit.cpp` (`-DV24_GMM2_POLICY=1`, MmadAtlasA2Preload<true, false>):
       - Verifies cross-M-tile preload pointer & shape match (`first_col = nb_begin * kN`!) on EVERY core & tile.
       - Verifies `isFirstBlock` / `hasNextBlock` protocol balance, Zero-GL early return, `m_act_cap` clipping,
         `reset_act_off=1`, `e_start/e_end` subsetting, `sort_lpt ∈ {0, 1}`, `aic_cores ∈ {20, 24}`,
         and 6 column splits `{4+4, 5+3, 6+2, 7+1, 1+7, 3+2+3}` -> 0.0 RAW-BIT BF16 EQUAL (`memcmp == 0`).
    2. `v24_catlass_gmm2_colsplit.cpp` (`-DV24_GMM2_POLICY=3`, MmadAtlasA2FullLoadA<true>):
       - Verifies `needLoadL1 == (nb == nb_begin)` L1A cache protocol across all 6 splits, 20/24-AIC, LPT=0/1
         -> 0.0 RAW-BIT BF16 EQUAL (`memcmp == 0`) to `POLICY=1` unsplit [0, 8)!
    3. `v24_ep_gather8_colsplit_dev.cpp` (`v24_ep_gather8_cols_kernel`, AIV-only):
       - Verifies `TPipe::InitBuffer` total UB <= 192 KiB, 32B pointer alignment on every `DataCopy` & `Cast`,
         exact AscendC HardEvent token balance (`V_MTE2`, `MTE2_V`, `V_MTE3`, `MTE3_V` — 0 leaks, 0 underflows),
         exact strided `DataCopyParams(m, C/16, 0, (2048-C)/16)` writeback,
         ZERO 64B cacheline overlap across concurrent splits, and 0.0 RAW-BIT BF16 EQUAL (`memcmp == 0`)
         across 7 row shapes `{1, 2, 7, 15, 16, 129, 513}` x `{1, 40, 48}` AIV cores x 5 splits!
    4. Syntax-compiles `build_v24_gmm2_colsplit_gather8.py` and `bench_v24_gmm2_colsplit_gather8_npu.py`.
"""
from __future__ import annotations

import py_compile
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent

MOCK_KERNEL_OPERATOR_H = r"""
#pragma once
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#ifndef __aicore__
#define __aicore__
#endif
#ifndef __global__
#define __global__
#endif
#ifndef __gm__
#define __gm__
#endif
#define KERNEL_TASK_TYPE_DEFAULT(x) do { (void)(x); } while (0)
#define KERNEL_TYPE_AIC_ONLY 1
#define KERNEL_TYPE_AIV_ONLY 2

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
    uint16_t raw{0};
    bfloat16_t() = default;
    explicit bfloat16_t(uint16_t r) : raw(r) {}
};

inline uint16_t f32_to_bf16_raw(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
inline float bf16_raw_to_f32(uint16_t r) {
    uint32_t u = static_cast<uint32_t>(r) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline thread_local uint32_t g_mock_block_idx = 0u;
inline uint32_t GetBlockIdx() { return g_mock_block_idx; }

enum class CacheLine { SINGLE_CACHE_LINE };
enum class DcciDst { CACHELINE_OUT };
enum class QuePosition { VECCALC };
enum class RoundMode { CAST_NONE, CAST_RINT };
enum class HardEvent : int { V_MTE2 = 0, MTE2_V = 1, V_MTE3 = 2, MTE3_V = 3, COUNT = 4 };
constexpr int PIPE_ALL = 0;
constexpr int PIPE_V = 1;

struct EventTracker {
    int counts[4][8]{};
    void reset() { std::memset(counts, 0, sizeof(counts)); }
    void set(HardEvent e, event_t id) {
        assert(id >= 0 && id < 8);
        counts[static_cast<int>(e)][id]++;
    }
    void wait(HardEvent e, event_t id) {
        assert(id >= 0 && id < 8);
        assert(counts[static_cast<int>(e)][id] > 0 && "WaitFlag underflow (deadlock on hardware)!");
        counts[static_cast<int>(e)][id]--;
    }
    void assert_balanced() const {
        for (int e = 0; e < 4; ++e)
            for (int id = 0; id < 8; ++id)
                assert(counts[e][id] == 0 && "Unbalanced SetFlag/WaitFlag token leak!");
    }
};
inline thread_local EventTracker g_ev_tracker;

// Optional 64B cacheline ownership tracker for Gather8 output writes
struct OutCachelineGuard {
    std::vector<int32_t>* owners{nullptr};
    const uint8_t* base_ptr{nullptr};
    int32_t slice_id{0};
    void record_write_range(const void* dst, size_t nbytes) const {
        if (!owners || !base_ptr) return;
        const auto p = reinterpret_cast<const uint8_t*>(dst);
        assert(p >= base_ptr);
        const size_t off = static_cast<size_t>(p - base_ptr);
        assert((off % 64u) == 0u && "Unaligned 64B output write across concurrent slices!");
        assert((nbytes % 64u) == 0u && "Non-multiple-of-64B output write across concurrent slices!");
        const size_t cl0 = off / 64u;
        const size_t cl1 = (off + nbytes) / 64u;
        for (size_t cl = cl0; cl < cl1; ++cl) {
            assert((*owners)[cl] == -1 || (*owners)[cl] == slice_id);
            (*owners)[cl] = slice_id;
        }
    }
};
inline thread_local OutCachelineGuard g_out_cl_guard;

template <HardEvent E>
inline void SetFlag(event_t id) { g_ev_tracker.set(E, id); }
template <HardEvent E>
inline void WaitFlag(event_t id) { g_ev_tracker.wait(E, id); }
template <int P>
inline void PipeBarrier() {}

template <typename T>
class GlobalTensor {
public:
    T* ptr{nullptr};
    uint64_t len{0};
    void SetGlobalBuffer(T* p, uint64_t n = 0) { ptr = p; len = n; }
    GlobalTensor<T> operator[](uint64_t off) const {
        GlobalTensor<T> g;
        g.ptr = ptr + off;
        g.len = (len > off) ? (len - off) : 0;
        return g;
    }
    T GetValue(uint64_t idx) const { return ptr[idx]; }
};

template <typename T, CacheLine CL, DcciDst DST>
inline void DataCacheCleanAndInvalid(const GlobalTensor<T>&) {}

template <typename T>
class LocalTensor {
public:
    T* ptr{nullptr};
    size_t byte_cap{0};
    LocalTensor<T> operator[](int64_t off) const {
        assert(off >= 0);
        const size_t boff = static_cast<size_t>(off) * sizeof(T);
        assert(boff <= byte_cap);
        LocalTensor<T> t;
        t.ptr = ptr + off;
        t.byte_cap = byte_cap - boff;
        return t;
    }
    template <typename U>
    LocalTensor<U> ReinterpretCast() const {
        LocalTensor<U> t;
        t.ptr = reinterpret_cast<U*>(ptr);
        t.byte_cap = byte_cap;
        return t;
    }
    T GetValue(int64_t idx) const {
        assert(idx >= 0 && static_cast<size_t>(idx + 1) * sizeof(T) <= byte_cap);
        return ptr[idx];
    }
    void SetValue(int64_t idx, T v) {
        assert(idx >= 0 && static_cast<size_t>(idx + 1) * sizeof(T) <= byte_cap);
        ptr[idx] = v;
    }
};

template <QuePosition Pos>
class TBuf {
public:
    uint8_t* mem{nullptr};
    size_t bytes{0};
    template <typename T>
    LocalTensor<T> Get() const {
        LocalTensor<T> t;
        t.ptr = reinterpret_cast<T*>(mem);
        t.byte_cap = bytes;
        return t;
    }
};

class TPipe {
public:
    static constexpr size_t kMaxUb = 192u * 1024u;
    alignas(64) uint8_t ub[kMaxUb]{};
    size_t cursor{0};
    template <QuePosition Pos>
    void InitBuffer(TBuf<Pos>& buf, uint32_t bytes) {
        const size_t aligned = (static_cast<size_t>(bytes) + 31u) & ~size_t(31u);
        assert(cursor + aligned <= kMaxUb && "UB budget exceeded 192 KiB!");
        buf.mem = ub + cursor;
        buf.bytes = aligned;
        cursor += aligned;
    }
};

struct DataCopyParams {
    uint16_t blockCount;
    uint16_t blockLen;
    uint16_t srcStride;
    uint16_t dstStride;
    DataCopyParams(uint16_t bc, uint16_t bl, uint16_t ss, uint16_t ds)
        : blockCount(bc), blockLen(bl), srcStride(ss), dstStride(ds) {}
};

template <typename T>
inline void DataCopy(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t count) {
    const size_t nbytes = static_cast<size_t>(count) * sizeof(T);
    assert((nbytes % 32u) == 0u && "GM->UB DataCopy must be 32B multiple!");
    assert((reinterpret_cast<uintptr_t>(dst.ptr) % 32u) == 0u);
    assert(nbytes <= dst.byte_cap);
    std::memcpy(dst.ptr, src.ptr, nbytes);
}

template <typename T>
inline void DataCopy(GlobalTensor<T> dst, LocalTensor<T> src, uint32_t count) {
    const size_t nbytes = static_cast<size_t>(count) * sizeof(T);
    assert((nbytes % 32u) == 0u && "UB->GM DataCopy must be 32B multiple!");
    assert((reinterpret_cast<uintptr_t>(src.ptr) % 32u) == 0u);
    assert(nbytes <= src.byte_cap);
    g_out_cl_guard.record_write_range(dst.ptr, nbytes);
    std::memcpy(dst.ptr, src.ptr, nbytes);
}

template <typename T>
inline void DataCopy(GlobalTensor<T> dst, LocalTensor<T> src, DataCopyParams p) {
    assert((reinterpret_cast<uintptr_t>(src.ptr) % 32u) == 0u);
    const size_t blk_bytes = static_cast<size_t>(p.blockLen) * 32u;
    const size_t src_step = blk_bytes + static_cast<size_t>(p.srcStride) * 32u;
    const size_t dst_step = blk_bytes + static_cast<size_t>(p.dstStride) * 32u;
    const auto* sp = reinterpret_cast<const uint8_t*>(src.ptr);
    auto* dp = reinterpret_cast<uint8_t*>(dst.ptr);
    for (uint16_t b = 0; b < p.blockCount; ++b) {
        assert(static_cast<size_t>(b) * src_step + blk_bytes <= src.byte_cap);
        g_out_cl_guard.record_write_range(dp + static_cast<size_t>(b) * dst_step, blk_bytes);
        std::memcpy(dp + static_cast<size_t>(b) * dst_step, sp + static_cast<size_t>(b) * src_step, blk_bytes);
    }
}

inline void Cast(LocalTensor<float> dst, LocalTensor<bfloat16_t> src, RoundMode mode, uint32_t count) {
    assert(mode == RoundMode::CAST_NONE);
    assert(count <= 255u * 64u && "Cast repeatCount > 255!");
    assert(static_cast<size_t>(count) * sizeof(float) <= dst.byte_cap);
    assert(static_cast<size_t>(count) * sizeof(bfloat16_t) <= src.byte_cap);
    for (uint32_t i = 0; i < count; ++i) dst.ptr[i] = bf16_raw_to_f32(src.ptr[i].raw);
}

inline void Cast(LocalTensor<bfloat16_t> dst, LocalTensor<float> src, RoundMode mode, uint32_t count) {
    assert(mode == RoundMode::CAST_RINT);
    assert(count <= 255u * 64u && "Cast repeatCount > 255!");
    assert(static_cast<size_t>(count) * sizeof(bfloat16_t) <= dst.byte_cap);
    assert(static_cast<size_t>(count) * sizeof(float) <= src.byte_cap);
    for (uint32_t i = 0; i < count; ++i) dst.ptr[i] = bfloat16_t{f32_to_bf16_raw(src.ptr[i])};
}

inline void Muls(LocalTensor<float> dst, LocalTensor<float> src, float scalar, uint32_t count) {
    assert(count <= 255u * 64u);
    assert(static_cast<size_t>(count) * sizeof(float) <= dst.byte_cap);
    assert(static_cast<size_t>(count) * sizeof(float) <= src.byte_cap);
    for (uint32_t i = 0; i < count; ++i) dst.ptr[i] = src.ptr[i] * scalar;
}

inline void Add(LocalTensor<float> dst, LocalTensor<float> a, LocalTensor<float> b, uint32_t count) {
    assert(count <= 255u * 64u);
    assert(static_cast<size_t>(count) * sizeof(float) <= dst.byte_cap);
    for (uint32_t i = 0; i < count; ++i) dst.ptr[i] = a.ptr[i] + b.ptr[i];
}

inline void Duplicate(LocalTensor<float> dst, float val, uint32_t count) {
    assert(count <= 255u * 64u);
    assert(static_cast<size_t>(count) * sizeof(float) <= dst.byte_cap);
    for (uint32_t i = 0; i < count; ++i) dst.ptr[i] = val;
}

} // namespace AscendC
"""

MOCK_CATLASS_ALL_H = r"""
#pragma once
#include "kernel_operator.h"
#include <cassert>
#include <cstdint>
#include <vector>

namespace Catlass {

struct MatrixCoord {
    uint32_t r{0}, c{0};
    MatrixCoord(uint32_t r_, uint32_t c_) : r(r_), c(c_) {}
    uint32_t row() const { return r; }
    uint32_t column() const { return c; }
};

struct GemmCoord {
    uint32_t m_{0}, n_{0}, k_{0};
    GemmCoord(uint32_t m, uint32_t n, uint32_t k) : m_(m), n_(n), k_(k) {}
    uint32_t m() const { return m_; }
    uint32_t n() const { return n_; }
    uint32_t k() const { return k_; }
};

template <uint32_t M_, uint32_t N_, uint32_t K_>
struct GemmShape {
    static constexpr uint32_t M = M_;
    static constexpr uint32_t N = N_;
    static constexpr uint32_t K = K_;
};

namespace Arch {
struct AtlasA2 {
    static constexpr uint32_t L1_SIZE = 512u * 1024u;
};
template <class ArchTag>
struct Resource {};
} // namespace Arch

namespace layout {
struct RowMajor {
    uint32_t rows{0}, cols{0};
    RowMajor(uint32_t r, uint32_t c) : rows(r), cols(c) {}
    uint64_t stride() const { return cols; }
};
struct zN {
    uint32_t rows{0}, cols{0};
    template <typename T>
    static zN MakeLayout(uint32_t r, uint32_t c) { return zN{r, c}; }
    // For mock verification, store W2 in row-major `[K, N]` linearly so offset(0, col) = col!
    uint64_t GetOffset(MatrixCoord mc) const {
        return static_cast<uint64_t>(mc.row()) * cols + mc.column();
    }
};
} // namespace layout

namespace Gemm {
template <typename Elem, typename Layout>
struct GemmType {
    using Element = Elem;
    using LayoutType = Layout;
};

template <bool ENABLE_UNIT_FLAG, bool ENABLE_SHUFFLE_K>
struct MmadAtlasA2Preload {};

template <bool ENABLE_UNIT_FLAG>
struct MmadAtlasA2FullLoadA {};

inline thread_local const AscendC::bfloat16_t* g_dn_base = nullptr;
inline thread_local std::vector<uint8_t>* g_dn_written = nullptr;
inline thread_local uint32_t g_expect_col_begin = 0u;
inline thread_local uint32_t g_expect_col_end = 2048u;

namespace Block {
template <class Policy, class L1, class L0, class A, class B, class C>
struct BlockMmad;

static inline void compute_block_dot(
    const AscendC::bfloat16_t* a_ptr, uint64_t a_stride,
    const AscendC::bfloat16_t* b_ptr, uint64_t b_stride,
    AscendC::bfloat16_t* c_ptr, uint64_t c_stride,
    uint32_t M, uint32_t N, uint32_t K)
{
    for (uint32_t r = 0; r < M; ++r) {
        const AscendC::bfloat16_t* ar = a_ptr + r * a_stride;
        AscendC::bfloat16_t* cr = c_ptr + r * c_stride;
        for (uint32_t c = 0; c < N; ++c) {
            if (g_dn_base && g_dn_written) {
                const size_t idx = static_cast<size_t>((cr + c) - g_dn_base);
                const uint32_t col_mod = static_cast<uint32_t>(idx % c_stride);
                assert(col_mod >= g_expect_col_begin && col_mod < g_expect_col_end && "GMM2 out-of-range col write!");
                assert((*g_dn_written)[idx] == 0u && "GMM2 duplicate write!");
                (*g_dn_written)[idx] = 1u;
            }
            float acc = 0.0f;
            // Exact deterministic ordered K-taps covering every K-chunk (0..767)
            for (uint32_t kk = 0; kk < K; kk += 48u) {
                acc += AscendC::bf16_raw_to_f32(ar[kk].raw) * AscendC::bf16_raw_to_f32(b_ptr[kk * b_stride + c].raw);
            }
            cr[c] = AscendC::bfloat16_t{AscendC::f32_to_bf16_raw(acc)};
        }
    }
}

template <bool UF, bool SK, class L1, class L0, class A, class B, class C>
struct BlockMmad<MmadAtlasA2Preload<UF, SK>, L1, L0, A, B, C> {
    static_assert((L1::M * L1::K * 2u + L1::N * L1::K * 2u) * 2u <= Arch::AtlasA2::L1_SIZE, "Preload L1 overflow!");
    bool saw_any{false};
    bool has_preloaded{false};
    const AscendC::bfloat16_t* pre_a{nullptr};
    const AscendC::bfloat16_t* pre_b{nullptr};
    GemmCoord pre_shape{0, 0, 0};

    explicit BlockMmad(Arch::Resource<Arch::AtlasA2>&) {}
    ~BlockMmad() {
        // Must have ended with hasNextBlock == false!
        assert(!has_preloaded && "Preload ended with dangling preloaded block!");
    }

    void operator()(
        const AscendC::GlobalTensor<AscendC::bfloat16_t>& gmA, const layout::RowMajor& layA,
        const AscendC::GlobalTensor<AscendC::bfloat16_t>& gmB, const layout::zN& layB,
        const AscendC::GlobalTensor<AscendC::bfloat16_t>& gmC, const layout::RowMajor& layC,
        const AscendC::GlobalTensor<AscendC::bfloat16_t>& gmNextA,
        const AscendC::GlobalTensor<AscendC::bfloat16_t>& gmNextB,
        const GemmCoord& actual, const GemmCoord& actualNext,
        bool isFirstBlock, bool hasNextBlock)
    {
        if (!saw_any) {
            assert(isFirstBlock && "First block on core must set isFirstBlock=true!");
            assert(!has_preloaded);
            saw_any = true;
        } else {
            assert(!isFirstBlock && "Subsequent block on core must set isFirstBlock=false!");
            assert(has_preloaded && "Previous block failed to set hasNextBlock=true!");
            // CRITICAL: This directly catches any cross-M-tile preload column bug (e.g., hardcoded col 0)!
            assert(pre_a == gmA.ptr && "Preloaded next_act pointer mismatch!");
            assert(pre_b == gmB.ptr && "Preloaded next_wb pointer mismatch (e.g. L184 col-0 bug)!");
            assert(pre_shape.m() == actual.m() && pre_shape.n() == actual.n() && pre_shape.k() == actual.k());
        }
        // Compute using what was actually loaded (pre_a/pre_b when preloaded, gmA/gmB when first)!
        const auto* use_a = isFirstBlock ? gmA.ptr : pre_a;
        const auto* use_b = isFirstBlock ? gmB.ptr : pre_b;
        compute_block_dot(use_a, layA.stride(), use_b, layB.cols, gmC.ptr, layC.stride(), actual.m(), actual.n(), actual.k());

        has_preloaded = hasNextBlock;
        if (hasNextBlock) {
            pre_a = gmNextA.ptr;
            pre_b = gmNextB.ptr;
            pre_shape = actualNext;
        }
    }
};

template <bool UF, class L1, class L0, class A, class B, class C>
struct BlockMmad<MmadAtlasA2FullLoadA<UF>, L1, L0, A, B, C> {
    static_assert(Arch::AtlasA2::L1_SIZE / 2u + L1::N * L1::K * 2u * 2u <= Arch::AtlasA2::L1_SIZE, "FullLoadA L1 overflow!");
    std::vector<AscendC::bfloat16_t> l1_a;
    uint32_t l1_a_m{0}, l1_a_k{0};
    const AscendC::bfloat16_t* l1_a_src{nullptr};

    explicit BlockMmad(Arch::Resource<Arch::AtlasA2>&) {}

    void operator()(
        const AscendC::GlobalTensor<AscendC::bfloat16_t>& gmA, const layout::RowMajor& layA,
        const AscendC::GlobalTensor<AscendC::bfloat16_t>& gmB, const layout::zN& layB,
        const AscendC::GlobalTensor<AscendC::bfloat16_t>& gmC, const layout::RowMajor& layC,
        const GemmCoord& actual, bool needLoadL1)
    {
        assert(static_cast<uint64_t>(actual.m()) * actual.k() * 2u <= Arch::AtlasA2::L1_SIZE / 2u);
        if (needLoadL1) {
            l1_a_m = actual.m();
            l1_a_k = actual.k();
            l1_a_src = gmA.ptr;
            l1_a.assign(gmA.ptr, gmA.ptr + static_cast<size_t>(actual.m()) * layA.stride());
        } else {
            assert(l1_a_src == gmA.ptr && l1_a_m == actual.m() && l1_a_k == actual.k()
                   && "FullLoadA reused stale L1A across different M-tile!");
        }
        compute_block_dot(l1_a.data(), layA.stride(), gmB.ptr, layB.cols, gmC.ptr, layC.stride(), actual.m(), actual.n(), actual.k());
    }
};

} // namespace Block
} // namespace Gemm
} // namespace Catlass
"""

# Include actual production device sources by stripping only the AscendC `<<<...>>>` host launch wrapper at the end!
CPP_DRIVER = r"""
#include "v24_gmm2_colsplit_gather8_launch.h"
#include "kernel_operator.h"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/matrix_coord.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

// Forward declarations of the real device kernels compiled from the actual production .cpp TUs!
extern "C" void v24_gmm2_preload_ord_range_kernel(
    GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
extern "C" void v24_gmm2_fullloadA_range_kernel(
    GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
extern "C" void v24_ep_gather8_cols_kernel(
    GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR,
    int32_t, int32_t, int32_t, int32_t, int32_t);

using namespace v24_g2g8;
using AscendC::bfloat16_t;
using AscendC::f32_to_bf16_raw;

template <typename Fn>
static void run_gmm2_all_cores(
    Fn kernel,
    const std::vector<bfloat16_t>& act,
    const std::vector<bfloat16_t>& w2,
    const std::vector<int64_t>& gl,
    std::vector<bfloat16_t>& dn,
    std::vector<uint8_t>& written,
    uint32_t m_cap, uint32_t m_act_cap, uint32_t num_exp,
    uint32_t e_start, uint32_t e_end, uint32_t aic_cores,
    uint32_t reset_act_off, uint32_t sort_lpt, uint32_t nb_begin, uint32_t nb_end)
{
    Catlass::Gemm::g_dn_base = dn.data();
    Catlass::Gemm::g_dn_written = &written;
    Catlass::Gemm::g_expect_col_begin = nb_begin * kN;
    Catlass::Gemm::g_expect_col_end = nb_end * kN;
    for (uint32_t core = 0u; core < aic_cores; ++core) {
        AscendC::g_mock_block_idx = core;
        kernel(
            reinterpret_cast<uint8_t*>(const_cast<bfloat16_t*>(act.data())),
            reinterpret_cast<uint8_t*>(const_cast<bfloat16_t*>(w2.data())),
            reinterpret_cast<uint8_t*>(const_cast<int64_t*>(gl.data())),
            reinterpret_cast<uint8_t*>(dn.data()),
            m_cap, m_act_cap, num_exp, e_start, e_end, aic_cores,
            reset_act_off, sort_lpt, nb_begin, nb_end);
    }
    Catlass::Gemm::g_dn_base = nullptr;
    Catlass::Gemm::g_dn_written = nullptr;
}

static void run_gather8_all_cores(
    const std::vector<bfloat16_t>& dn,
    const std::vector<int32_t>& rev,
    const std::vector<bfloat16_t>& probs,
    std::vector<bfloat16_t>& out,
    std::vector<int32_t>& cl_owners,
    int32_t slice_id,
    int32_t rows, int32_t capacity, int32_t vec_cores,
    int32_t col_begin, int32_t col_end)
{
    AscendC::g_out_cl_guard.owners = &cl_owners;
    AscendC::g_out_cl_guard.base_ptr = reinterpret_cast<const uint8_t*>(out.data());
    AscendC::g_out_cl_guard.slice_id = slice_id;
    for (int32_t c = 0; c < vec_cores; ++c) {
        AscendC::g_mock_block_idx = static_cast<uint32_t>(c);
        AscendC::g_ev_tracker.reset();
        v24_ep_gather8_cols_kernel(
            reinterpret_cast<uint8_t*>(const_cast<bfloat16_t*>(dn.data())),
            reinterpret_cast<uint8_t*>(const_cast<int32_t*>(rev.data())),
            reinterpret_cast<uint8_t*>(const_cast<bfloat16_t*>(probs.data())),
            reinterpret_cast<uint8_t*>(out.data()),
            rows, capacity, vec_cores, col_begin, col_end);
        AscendC::g_ev_tracker.assert_balanced();
    }
    AscendC::g_out_cl_guard.owners = nullptr;
}

int main()
{
    std::mt19937 rng(241701);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    // --- 1. REAL `v24_catlass_gmm2_colsplit.cpp` (POLICY=1 Preload + POLICY=3 FullLoadA) ---
    const uint32_t num_exp = 8u;
    const std::vector<int64_t> gl = {0, 1, 129, 64, 0, 257, 65, 127}; // total = 643 rows
    const std::vector<int64_t> gl_zero(num_exp, 0);
    const uint32_t m_valid = 643u;
    std::vector<bfloat16_t> act(m_valid * kK2);
    std::vector<bfloat16_t> w2(num_exp * kW2ExpertElems);
    for (auto& v : act) v = bfloat16_t{f32_to_bf16_raw(dist(rng))};
    for (auto& v : w2) v = bfloat16_t{f32_to_bf16_raw(dist(rng))};

    // Zero-GL safety check for BOTH policies
    {
        std::vector<bfloat16_t> dn_z(m_valid * kN2Total, bfloat16_t{0xbeef});
        std::vector<uint8_t> wr_z(dn_z.size(), 0u);
        run_gmm2_all_cores(v24_gmm2_preload_ord_range_kernel, act, w2, gl_zero, dn_z, wr_z, m_valid, m_valid, num_exp, 0u, num_exp, 20u, 0u, 0u, 0u, 5u);
        run_gmm2_all_cores(v24_gmm2_fullloadA_range_kernel, act, w2, gl_zero, dn_z, wr_z, m_valid, m_valid, num_exp, 0u, num_exp, 24u, 0u, 1u, 5u, 8u);
        for (uint8_t w : wr_z) assert(w == 0u);
    }

    const std::vector<std::vector<std::pair<uint32_t, uint32_t>>> nb_splits = {
        {{0, 4}, {4, 8}},
        {{0, 5}, {5, 8}},
        {{0, 6}, {6, 8}},
        {{0, 7}, {7, 8}},
        {{0, 1}, {1, 8}},
        {{0, 3}, {3, 5}, {5, 8}},
    };

    for (uint32_t aic : {20u, 24u}) {
        for (uint32_t lpt : {0u, 1u}) {
            std::vector<bfloat16_t> dn_ref(m_valid * kN2Total, bfloat16_t{0xbeef});
            std::vector<uint8_t> wr_ref(dn_ref.size(), 0u);
            run_gmm2_all_cores(v24_gmm2_preload_ord_range_kernel, act, w2, gl, dn_ref, wr_ref, m_valid, m_valid, num_exp, 0u, num_exp, aic, 0u, lpt, 0u, 8u);
            for (uint8_t w : wr_ref) assert(w == 1u);

            for (const auto& sp : nb_splits) {
                for (int pol : {1, 3}) {
                    std::vector<bfloat16_t> dn_tst(m_valid * kN2Total, bfloat16_t{0xbeef});
                    std::vector<uint8_t> wr_tst(dn_tst.size(), 0u);
                    for (auto [b, e] : sp) {
                        if (pol == 1) {
                            run_gmm2_all_cores(v24_gmm2_preload_ord_range_kernel, act, w2, gl, dn_tst, wr_tst, m_valid, m_valid, num_exp, 0u, num_exp, aic, 0u, lpt, b, e);
                        } else {
                            run_gmm2_all_cores(v24_gmm2_fullloadA_range_kernel, act, w2, gl, dn_tst, wr_tst, m_valid, m_valid, num_exp, 0u, num_exp, aic, 0u, lpt, b, e);
                        }
                    }
                    for (uint8_t w : wr_tst) assert(w == 1u);
                    assert(std::memcmp(dn_ref.data(), dn_tst.data(), dn_ref.size() * sizeof(bfloat16_t)) == 0);
                }
            }
        }
    }

    // Also test expert subset + reset_act_off=1 + m_act_cap clipping on BOTH policies!
    {
        const uint32_t e_start = 3u, e_end = 8u;
        const uint32_t act_base = static_cast<uint32_t>(gl[0] + gl[1] + gl[2]); // 130
        const uint32_t sub_rows = 300u; // deliberately clips inside expert 6!
        std::vector<bfloat16_t> act_sub(act.begin() + act_base * kK2, act.begin() + (act_base + sub_rows) * kK2);
        std::vector<bfloat16_t> dn_sub_ref(m_valid * kN2Total, bfloat16_t{0x5a5a});
        std::vector<uint8_t> wr_sub_ref(dn_sub_ref.size(), 0u);
        run_gmm2_all_cores(v24_gmm2_preload_ord_range_kernel, act_sub, w2, gl, dn_sub_ref, wr_sub_ref, m_valid, sub_rows, num_exp, e_start, e_end, 20u, 1u, 1u, 0u, 8u);

        for (int pol : {1, 3}) {
            std::vector<bfloat16_t> dn_sub_tst(m_valid * kN2Total, bfloat16_t{0x5a5a});
            std::vector<uint8_t> wr_sub_tst(dn_sub_tst.size(), 0u);
            for (auto [b, e] : std::vector<std::pair<uint32_t, uint32_t>>{{0, 5}, {5, 8}}) {
                if (pol == 1) {
                    run_gmm2_all_cores(v24_gmm2_preload_ord_range_kernel, act_sub, w2, gl, dn_sub_tst, wr_sub_tst, m_valid, sub_rows, num_exp, e_start, e_end, 20u, 1u, 1u, b, e);
                } else {
                    run_gmm2_all_cores(v24_gmm2_fullloadA_range_kernel, act_sub, w2, gl, dn_sub_tst, wr_sub_tst, m_valid, sub_rows, num_exp, e_start, e_end, 20u, 1u, 1u, b, e);
                }
            }
            assert(std::memcmp(dn_sub_ref.data(), dn_sub_tst.data(), dn_sub_ref.size() * sizeof(bfloat16_t)) == 0);
        }
    }
    std::printf("[PASS] REAL v24_catlass_gmm2_colsplit.cpp (POLICY=1 Preload + POLICY=3 FullLoadA x 6 splits x 20/24-AIC x LPT=0/1 + Zero-GL + subset/clip) = 0.0 RAW-BIT EQUAL!\n");

    // --- 2. REAL `v24_ep_gather8_colsplit_dev.cpp` (`v24_ep_gather8_cols_kernel`) ---
    const std::vector<std::vector<std::pair<int32_t, int32_t>>> col_splits = {
        {{0, 1024}, {1024, 2048}},
        {{0, 1280}, {1280, 2048}},
        {{0, 1536}, {1536, 2048}},
        {{0, 1792}, {1792, 2048}},
        {{0, 32}, {32, 544}, {544, 1312}, {1312, 2048}},
    };
    std::uniform_int_distribution<int32_t> pos_dist(-200, static_cast<int32_t>(m_valid) - 1);
    std::vector<bfloat16_t> dn_g8(m_valid * kHidden);
    for (auto& v : dn_g8) v = bfloat16_t{f32_to_bf16_raw(dist(rng))};

    for (int32_t rows : {1, 2, 7, 15, 16, 129, 513}) {
        std::vector<int32_t> rev(static_cast<size_t>(rows) * 8u);
        std::vector<bfloat16_t> probs(static_cast<size_t>(rows) * 8u);
        for (size_t i = 0; i < rev.size(); ++i) {
            rev[i] = (i % 19 == 0) ? -1 : pos_dist(rng);
            probs[i] = bfloat16_t{f32_to_bf16_raw(0.05f + 0.25f * std::fabs(dist(rng)))};
        }
        // Force row 0 completely untouched (-1) and last row untouched too -> tests Duplicate(0.0f) path!
        for (int j = 0; j < 8; ++j) {
            rev[j] = -1;
            rev[static_cast<size_t>(rows - 1) * 8u + j] = -1;
        }

        for (int32_t vc : {1, 40, 48}) {
            std::vector<bfloat16_t> out_ref(static_cast<size_t>(rows) * kHidden, bfloat16_t{0xdead});
            std::vector<int32_t> cl_ref((out_ref.size() * 2u + 63u) / 64u, -1);
            run_gather8_all_cores(dn_g8, rev, probs, out_ref, cl_ref, 0, rows, static_cast<int32_t>(m_valid), vc, 0, kHidden);
            for (int32_t o : cl_ref) assert(o == 0);

            for (const auto& sp : col_splits) {
                std::vector<bfloat16_t> out_tst(static_cast<size_t>(rows) * kHidden, bfloat16_t{0xdead});
                std::vector<int32_t> cl_tst((out_tst.size() * 2u + 63u) / 64u, -1);
                int32_t sid = 0;
                for (auto [cb, ce] : sp) {
                    run_gather8_all_cores(dn_g8, rev, probs, out_tst, cl_tst, sid++, rows, static_cast<int32_t>(m_valid), vc, cb, ce);
                }
                for (int32_t o : cl_tst) assert(o >= 0);
                assert(std::memcmp(out_ref.data(), out_tst.data(), out_ref.size() * sizeof(bfloat16_t)) == 0);
            }
        }
    }
    std::printf("[PASS] REAL v24_ep_gather8_colsplit_dev.cpp (7 row shapes x 1/40/48 AIV x 5 splits + UB<=192K + HardEvent balance + 64B isolation) = 0.0 RAW-BIT EQUAL!\n");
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
            return cand
    raise RuntimeError("g++ not found")


def strip_host_launch(src_text: str, marker: str) -> str:
    idx = src_text.find(marker)
    if idx < 0:
        raise RuntimeError(f"Expected launch marker {marker!r} not found")
    return src_text[:idx]


def main() -> None:
    # 1. Syntax-compile Python scripts
    for py_name in ("build_v24_gmm2_colsplit_gather8.py", "bench_v24_gmm2_colsplit_gather8_npu.py"):
        py_compile.compile(str(HERE / py_name), doraise=True)
    print("[PASS] Python syntax check (build + bench)", flush=True)

    # 2. Compile and run the ACTUAL production device C++ sources under strict `-Wall -Wextra -Werror`!
    gxx = find_gxx()
    with tempfile.TemporaryDirectory(prefix="v24_g2g8_real_") as td_s:
        td = Path(td_s)
        inc = td / "mock_inc"
        (inc / "catlass/arch").mkdir(parents=True)
        (inc / "catlass/gemm/block").mkdir(parents=True)
        (inc / "catlass/layout").mkdir(parents=True)

        (inc / "kernel_operator.h").write_text(MOCK_KERNEL_OPERATOR_H, encoding="utf-8")
        (inc / "catlass/mock_all.hpp").write_text(MOCK_CATLASS_ALL_H, encoding="utf-8")
        for rel in (
            "catlass/arch/arch.hpp",
            "catlass/arch/resource.hpp",
            "catlass/gemm/block/block_mmad.hpp",
            "catlass/gemm/block/block_mmad_preload.hpp",
            "catlass/gemm/block/block_mmad_pingpong_full_loadA.hpp",
            "catlass/gemm/dispatch_policy.hpp",
            "catlass/gemm/gemm_type.hpp",
            "catlass/layout/layout.hpp",
            "catlass/matrix_coord.hpp",
        ):
            (inc / rel).write_text('#pragma once\n#include "catlass/mock_all.hpp"\n', encoding="utf-8")

        gmm2_dev = strip_host_launch(
            (HERE / "v24_catlass_gmm2_colsplit.cpp").read_text(encoding="utf-8"),
            'extern "C" void V24_GMM2_LAUNCH_NAME',
        )
        g8_dev = strip_host_launch(
            (HERE / "v24_ep_gather8_colsplit_dev.cpp").read_text(encoding="utf-8"),
            'extern "C" void launch_v24_ep_gather8_cols',
        )
        (td / "tu_gmm2_po.cpp").write_text(gmm2_dev, encoding="utf-8")
        (td / "tu_gmm2_fla.cpp").write_text(gmm2_dev, encoding="utf-8")
        (td / "tu_g8.cpp").write_text(g8_dev, encoding="utf-8")
        (td / "driver.cpp").write_text(CPP_DRIVER, encoding="utf-8")

        common = [gxx, "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror", f"-I{HERE}", f"-I{inc}"]
        compile_jobs = [
            ([*common, "-D__DAV_C220_CUBE__", "-DV24_GMM2_POLICY=1", "-c", str(td / "tu_gmm2_po.cpp"), "-o", str(td / "tu_gmm2_po.o")]),
            ([*common, "-D__DAV_C220_CUBE__", "-DV24_GMM2_POLICY=3", "-c", str(td / "tu_gmm2_fla.cpp"), "-o", str(td / "tu_gmm2_fla.o")]),
            ([*common, "-D__DAV_C220_VEC__", "-c", str(td / "tu_g8.cpp"), "-o", str(td / "tu_g8.o")]),
            ([*common, "-c", str(td / "driver.cpp"), "-o", str(td / "driver.o")]),
        ]
        for cmd in compile_jobs:
            p = subprocess.run(cmd, capture_output=True, text=True)
            if p.returncode != 0:
                raise RuntimeError(f"Compile failed:\n{' '.join(cmd)}\n{p.stdout}\n{p.stderr}")

        exe = td / "verify_real.exe"
        link = subprocess.run(
            [gxx, "-O2", str(td / "tu_gmm2_po.o"), str(td / "tu_gmm2_fla.o"), str(td / "tu_g8.o"), str(td / "driver.o"), "-o", str(exe)],
            capture_output=True, text=True,
        )
        if link.returncode != 0:
            raise RuntimeError(f"Link failed:\n{link.stdout}\n{link.stderr}")

        r = subprocess.run([str(exe)], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"verify_real.exe failed (rc={r.returncode}):\n{r.stdout}\n{r.stderr}")
        print(r.stdout.strip(), flush=True)
    print("ALL_V24_GMM2_COLSPLIT_GATHER8_REAL_SOURCE_VERIFICATIONS_PASSED", flush=True)


if __name__ == "__main__":
    main()

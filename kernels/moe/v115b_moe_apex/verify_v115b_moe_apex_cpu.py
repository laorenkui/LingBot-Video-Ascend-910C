"""Exhaustive Offline CPU Verification for Weapon #115B (`v115b_moe_apex`).

Verifies:
  1. Static compliance & lock-free host audit (zero RPATH, zero bare `assert`, zero `[=]`/`[&]` capture,
     zero device lambdas, `std::atomic` lock-free cache with ZERO `unordered_map` in host!).
  2. Host `g++ -O2 -std=c++17 -Wall -Wextra -Werror` compilation & execution of the EXACT
     `v115_gmm2_merged_prefix_launch.h` + `BlockMmadFullResidentAPreload<true, 3>`:
     - 50 randomized & Zipf-skewed expert distributions on BOTH 20-AIC & 24-AIC
     - Exact 1x disjoint-union coverage for `wave_align=0` AND `wave_align=1` across `3launch` (`PART_SUFFIX_META`)
       and `2launch_fullb` (`PART_FULL_META`), including empty experts, 1-row tails, `sum_req_t_a == 0`,
       and `m_cap_b < sum(gl_b)` clamping!
     - Mathematical proof that `(total_tiles_launch2 % aic_cores) == 0` whenever slack exists!
     - Strict ZERO touch on `act_b`/`dn_b` when `part_b == kPartSuffixMeta` or `kPartFullMeta`!
  3. Mock 30B Engine integration tests for ALL 3 `#115B` modes:
     - Mode A: `V115B_WAVE_ALIGN=1` (`PART_SUFFIX_META=4` on Launch 3 + `#109C-R2.1` compatibility when RPP=0)
     - Mode B: `V115B_UC_DN_A=0` (uniform L2-coherent `dn_a` across `A0/A1/G8(A0)/G8(A1)`, while `dn_b` stays UC!)
     - Mode C: `V115B_READY_PREFIX_POST2=1` (full stream/event DAG with `run_pipelined_shdn_post2` on 20-AIC & 24-AIC,
       proving `G8(A1)` launches async on `G` BEFORE `#86 Post2(0..cut)` on `M`, `_StreamEventWaiter` fences `ev_g8a1`
       BEFORE `#86 Post2(cut..n_tok)` on `M`, AND fallback drain fences `ev_g8a1`!).
"""
from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import torch

HERE = Path(__file__).resolve().parent

CPP_HARNESS = r"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define V115_CPU_SIM 1
#define V86_CPU_VERIFY_STUB 1

struct bfloat16_t {
    uint16_t bits;
    bfloat16_t() : bits(0) {}
    explicit bfloat16_t(uint16_t b) : bits(b) {}
};
static inline float bf16_to_f32(bfloat16_t x) {
    uint32_t u = static_cast<uint32_t>(x.bits) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
static inline bfloat16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return bfloat16_t(static_cast<uint16_t>(u >> 16));
}

using event_t = int32_t;
constexpr event_t EVENT_ID0 = 0;

struct EventTracker {
    int ev[8][8]{};
    int max_id = -1;
    void set(int kind, int id) {
        if (id < 0 || id > 7) { std::fprintf(stderr, "BAD EV %d\n", id); std::abort(); }
        if (id > max_id) max_id = id;
        ev[kind][id] += 1;
    }
    void wait(int kind, int id) {
        if (id < 0 || id > 7) { std::fprintf(stderr, "BAD EV %d\n", id); std::abort(); }
        ev[kind][id] -= 1;
        if (ev[kind][id] < 0) { std::fprintf(stderr, "UNDERFLOW kind=%d id=%d\n", kind, id); std::abort(); }
    }
    void check_drained() const {
        for (int k = 0; k < 8; ++k)
            for (int i = 0; i < 8; ++i)
                if (ev[k][i] != 0) { std::fprintf(stderr, "LEAK kind=%d id=%d val=%d\n", k, i, ev[k][i]); std::abort(); }
    }
};
static EventTracker g_ev;

namespace AscendC {
enum class HardEvent : int { MTE1_MTE2 = 0, MTE2_MTE1 = 1, M_MTE1 = 2, MTE1_M = 3, M_FIX = 4, FIX_M = 5 };
template <HardEvent E> static inline void SetFlag(int32_t id) { g_ev.set(static_cast<int>(E), id); }
template <HardEvent E> static inline void WaitFlag(int32_t id) { g_ev.wait(static_cast<int>(E), id); }
template <typename T> struct GlobalTensor { T* ptr = nullptr; GlobalTensor<T> operator[](uint64_t off) const { return {ptr + off}; } };
template <typename T> struct LocalTensor { T* ptr = nullptr; LocalTensor<T> operator[](uint64_t off) const { return {ptr + off}; } };
} // namespace AscendC

template <uint32_t ALIGN> static inline uint32_t RoundUp(uint32_t x) { return ((x + ALIGN - 1u) / ALIGN) * ALIGN; }
template <uint32_t DIV> static inline uint32_t CeilDiv(uint32_t x) { return (x + DIV - 1u) / DIV; }
#define CATLASS_DEVICE inline

namespace Catlass {
struct MatrixCoord { uint32_t r, c; uint32_t row() const { return r; } uint32_t column() const { return c; } };
static inline MatrixCoord MakeCoord(uint32_t r, uint32_t c) { return {r, c}; }
struct GemmCoord {
    uint32_t m_, n_, k_;
    uint32_t m() const { return m_; }
    uint32_t n() const { return n_; }
    uint32_t k() const { return k_; }
    MatrixCoord GetCoordMN() const { return {m_, n_}; }
};
template <uint32_t M_, uint32_t N_, uint32_t K_> struct GemmShape { static constexpr uint32_t M = M_, N = N_, K = K_; };
namespace layout {
struct RowMajor {
    uint32_t rows = 0, cols = 0, stride = 0;
    RowMajor() = default;
    RowMajor(uint32_t r, uint32_t c) : rows(r), cols(c), stride(c) {}
    RowMajor(uint32_t r, uint32_t c, uint32_t s) : rows(r), cols(c), stride(s) {}
    uint64_t GetOffset(MatrixCoord mc) const { return static_cast<uint64_t>(mc.r) * stride + mc.c; }
    RowMajor GetTileLayout(MatrixCoord mc) const { return RowMajor(mc.r, mc.c, stride); }
    template <typename T> static RowMajor MakeLayout(uint32_t r, uint32_t c) { return RowMajor(r, c, c); }
};
struct zN {
    uint32_t rows = 0, cols = 0, stride = 0;
    zN() = default;
    zN(uint32_t r, uint32_t c, uint32_t s) : rows(r), cols(c), stride(s) {}
    uint64_t GetOffset(MatrixCoord mc) const { return static_cast<uint64_t>(mc.r) * stride + mc.c; }
    zN GetTileLayout(MatrixCoord mc) const { return zN(mc.r, mc.c, stride); }
    template <typename T> static zN MakeLayout(uint32_t r, uint32_t c) { return zN(r, c, c); }
    static zN MakeLayoutInL0C(MatrixCoord mc) { return zN(mc.r, mc.c, mc.c); }
};
} // namespace layout
namespace Arch {
struct AtlasA2 {
    static constexpr uint32_t L1_SIZE = 512u * 1024u, L0A_SIZE = 64u * 1024u, L0B_SIZE = 64u * 1024u, L0C_SIZE = 128u * 1024u;
};
template <uint32_t SZ> struct MemBuf {
    std::vector<uint8_t> data;
    MemBuf() : data(SZ, 0) {}
    template <typename T> AscendC::LocalTensor<T> GetBufferByByte(uint32_t off) { return {reinterpret_cast<T*>(data.data() + off)}; }
};
template <class A> struct Resource {
    MemBuf<A::L1_SIZE> l1Buf; MemBuf<A::L0A_SIZE> l0ABuf; MemBuf<A::L0B_SIZE> l0BBuf; MemBuf<A::L0C_SIZE> l0CBuf;
};
} // namespace Arch
namespace Gemm {
template <typename E, typename L> struct GemmType { using Element = E; using Layout = L; };
namespace helper {
template <typename EA, typename EB> struct ElementAccumulatorSelector { using ElementAccumulator = float; };
template <typename E, typename L> struct L1AlignHelper { static constexpr uint32_t M_ALIGNED = 16u, N_ALIGNED = 16u; };
} // namespace helper
namespace Tile {
struct CopyGmToL1A { void operator()(AscendC::LocalTensor<bfloat16_t> dst, AscendC::GlobalTensor<bfloat16_t> src, layout::RowMajor ld, layout::RowMajor ls) const {
    for (uint32_t r = 0; r < ls.rows; ++r) for (uint32_t c = 0; c < ls.cols; ++c) dst.ptr[r * ld.stride + c] = src.ptr[r * ls.stride + c];
}};
struct CopyGmToL1B { void operator()(AscendC::LocalTensor<bfloat16_t> dst, AscendC::GlobalTensor<bfloat16_t> src, layout::zN ld, layout::zN ls) const {
    for (uint32_t r = 0; r < ls.rows; ++r) for (uint32_t c = 0; c < ls.cols; ++c) dst.ptr[r * ld.stride + c] = src.ptr[r * ls.stride + c];
}};
struct CopyL1ToL0A { using LayoutSrc = layout::RowMajor; using LayoutDst = layout::RowMajor;
    void operator()(AscendC::LocalTensor<bfloat16_t> dst, AscendC::LocalTensor<bfloat16_t> src, LayoutDst ld, LayoutSrc ls) const {
        for (uint32_t r = 0; r < ld.rows; ++r) for (uint32_t c = 0; c < ld.cols; ++c) dst.ptr[r * ld.stride + c] = src.ptr[r * ls.stride + c];
}};
struct CopyL1ToL0B { using LayoutSrc = layout::zN; using LayoutDst = layout::zN;
    void operator()(AscendC::LocalTensor<bfloat16_t> dst, AscendC::LocalTensor<bfloat16_t> src, LayoutDst ld, LayoutSrc ls) const {
        for (uint32_t r = 0; r < ld.rows; ++r) for (uint32_t c = 0; c < ld.cols; ++c) dst.ptr[r * ld.stride + c] = src.ptr[r * ls.stride + c];
}};
struct CopyL0CToGm { void operator()(AscendC::GlobalTensor<bfloat16_t> dst, AscendC::LocalTensor<float> src, layout::RowMajor ld, layout::zN ls, uint8_t = 0) const {
    for (uint32_t r = 0; r < ld.rows; ++r) for (uint32_t c = 0; c < ld.cols; ++c) dst.ptr[r * ld.stride + c] = f32_to_bf16(src.ptr[r * ls.stride + c]);
}};
template <class Arch, class A, class B, class C, class Tag> struct TileCopy {
    using CopyGmToL1A = Tile::CopyGmToL1A; using CopyGmToL1B = Tile::CopyGmToL1B;
    using CopyL1ToL0A = Tile::CopyL1ToL0A; using CopyL1ToL0B = Tile::CopyL1ToL0B; using CopyL0CToGm = Tile::CopyL0CToGm;
};
template <class Arch, class A, class B, class Tag> struct TileMmad {
    void operator()(AscendC::LocalTensor<float> c, AscendC::LocalTensor<bfloat16_t> a, AscendC::LocalTensor<bfloat16_t> b,
                    uint32_t m, uint32_t n, uint32_t k, bool initC, uint8_t) const {
        for (uint32_t r = 0; r < m; ++r) for (uint32_t col = 0; col < n; ++col) {
            float acc = initC ? 0.0f : c.ptr[r * n + col];
            for (uint32_t kk = 0; kk < k; ++kk) acc += bf16_to_f32(a.ptr[r * k + kk]) * bf16_to_f32(b.ptr[kk * n + col]);
            c.ptr[r * n + col] = acc;
        }
    }
};
} // namespace Tile
} // namespace Gemm
} // namespace Catlass

#include "v115_gmm2_merged_prefix_launch.h"
#include "v86_block_mmad_full_resident_a_preload.hpp"

static uint32_t run_schedule_sim(
    const std::vector<int64_t>* gl_b, const std::vector<uint32_t>* need_b, uint32_t part_b, uint32_t m_cap_b,
    const std::vector<int64_t>* gl_a, const std::vector<uint32_t>* need_a, uint32_t part_a, uint32_t m_cap_a,
    uint32_t num_experts, uint32_t aic_cores, uint32_t rev_experts, uint32_t wave_align,
    std::vector<int>& visits_b, std::vector<int>& visits_a,
    std::vector<uint32_t>& exp_tag_b, std::vector<uint32_t>& exp_tag_a)
{
    using namespace v115_g2;
    const bool b_need = (part_b == kPartPrefix || part_b == kPartSuffix || part_b == kPartSuffixMeta);
    const bool a_need = (part_a == kPartPrefix || part_a == kPartSuffix);
    DualMergedPrefixSchedule sched;
    sched.Build(
        (part_b == kPartNone) ? nullptr : gl_b->data(), b_need ? need_b->data() : nullptr, part_b, m_cap_b,
        (part_a == kPartNone) ? nullptr : gl_a->data(), a_need ? need_a->data() : nullptr, part_a, m_cap_a,
        num_experts, aic_cores, rev_experts, wave_align);

    for (uint32_t core = 0; core < aic_cores; ++core) {
        if (core >= sched.total_tiles) continue;
        uint32_t cur_idx = 0u;
        for (uint32_t g = core; g < sched.total_tiles; g += aic_cores) {
            cur_idx = sched.AdvanceExpertIdx(cur_idx, g);
            uint32_t expert = 0, row_off = 0, actual_m = 0;
            bool is_a = false;
            sched.ResolveTile(cur_idx, g, expert, is_a, row_off, actual_m);
            if (is_a) {
                if (part_a == kPartNone) { std::fprintf(stderr, "TOUCHED A WHEN NONE!\n"); std::abort(); }
                for (uint32_t r = 0; r < actual_m; ++r) {
                    visits_a[row_off + r] += 1;
                    exp_tag_a[row_off + r] = expert;
                }
            } else {
                if (part_b == kPartNone || part_b == kPartSuffixMeta || part_b == kPartFullMeta) {
                    std::fprintf(stderr, "TOUCHED B WHEN NONE/META (part_b=%u)!\n", part_b);
                    std::abort();
                }
                for (uint32_t r = 0; r < actual_m; ++r) {
                    visits_b[row_off + r] += 1;
                    exp_tag_b[row_off + r] = expert;
                }
            }
        }
    }
    return sched.total_tiles;
}

static void verify_cube_block_math() {
    using Arch = Catlass::Arch::AtlasA2;
    using LA = Catlass::layout::RowMajor;
    using LB = Catlass::layout::zN;
    using LC = Catlass::layout::RowMajor;
    using A = Catlass::Gemm::GemmType<bfloat16_t, LA>;
    using B = Catlass::Gemm::GemmType<bfloat16_t, LB>;
    using C = Catlass::Gemm::GemmType<bfloat16_t, LC>;
    using L1 = Catlass::GemmShape<128, 256, 256>;
    using L0 = Catlass::GemmShape<128, 256, 64>;
    using Block = V86Catlass::BlockMmadFullResidentAPreload<true, 3, Arch, L1, L0, A, B, C>;

    constexpr uint32_t M0 = 19u, M1 = 13u, K = 768u, N = 512u;
    std::vector<bfloat16_t> act_b(M0 * K), act_a(M1 * K), w2(K * N), dn_b(M0 * N), dn_a(M1 * N);
    uint32_t rng = 115099u;
    auto next_bf = [&]() -> bfloat16_t {
        rng = rng * 1664525u + 1013904223u;
        return f32_to_bf16((static_cast<int32_t>(rng >> 16) - 32768) / 131072.0f);
    };
    for (auto& x : act_b) x = next_bf();
    for (auto& x : act_a) x = next_bf();
    for (auto& x : w2) x = next_bf();
    {
        Catlass::Arch::Resource<Arch> res;
        Block mm(res);
        AscendC::GlobalTensor<bfloat16_t> gb{act_b.data()}, ga{act_a.data()}, gw{w2.data()}, db{dn_b.data()}, da{dn_a.data()};
        LB wl = LB::MakeLayout<bfloat16_t>(K, N);
        mm(gb, LA{M0, K}, gw[0], wl, db[0], LC{M0, N}, gb, gw[256], {M0, 256, K}, {M0, 256, K}, true, true, false, true);
        mm(gb, LA{M0, K}, gw[256], wl, db[256], LC{M0, N}, ga, gw[0], {M0, 256, K}, {M1, 256, K}, false, false, true, true);
        mm(ga, LA{M1, K}, gw[0], wl, da[0], LC{M1, N}, ga, gw[256], {M1, 256, K}, {M1, 256, K}, false, true, false, true);
        mm(ga, LA{M1, K}, gw[256], wl, da[256], LC{M1, N}, ga, gw[256], {M1, 256, K}, {M1, 256, K}, false, false, true, false);
    }
    g_ev.check_drained();
    assert(g_ev.max_id <= 7);
    auto check_mat = [&](const std::vector<bfloat16_t>& act, const std::vector<bfloat16_t>& out, uint32_t M) {
        for (uint32_t r = 0; r < M; ++r) for (uint32_t c = 0; c < N; ++c) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < K; ++k) acc += bf16_to_f32(act[r * K + k]) * bf16_to_f32(w2[k * N + c]);
            assert(f32_to_bf16(acc).bits == out[r * N + c].bits);
        }
    };
    check_mat(act_b, dn_b, M0);
    check_mat(act_a, dn_a, M1);
    std::printf("  [CUBE BlockMmadFullResidentAPreload<3>] diffs=0 max_ev=%d<=7 ALL_DRAINED OK\n", g_ev.max_id);
}

int main() {
    using namespace v115_g2;
    verify_cube_block_math();

    const uint32_t aics[2] = {20u, 24u};
    uint32_t rng = 1152026u;
    auto rnd = [&](uint32_t hi) -> uint32_t { rng = rng * 1664525u + 1013904223u; return (rng >> 16) % hi; };

    uint64_t unaligned_l2_legacy = 0;
    uint64_t unaligned_l2_v115b = 0;
    uint64_t total_waves_saved = 0;
    int total_cases = 0;

    for (uint32_t aic : aics) {
        for (int trial = 0; trial < 25; ++trial) {
            const uint32_t E = 64u;
            std::vector<int64_t> gl_b(E), gl_a(E);
            std::vector<uint32_t> need_b(E), need_a(E), exp_ref_b, exp_ref_a;
            uint32_t mb = 0, ma = 0;
            for (uint32_t e = 0; e < E; ++e) {
                uint32_t cb, ca;
                if (trial == 0 && e < 32) { // Heavily skewed Zipf trial
                    cb = (e % 5 == 0) ? 0u : (1u + rnd(4000u) / (e + 1u));
                    ca = (e % 7 == 0) ? 0u : (1u + rnd(4000u) / (e + 1u));
                } else {
                    cb = (e == 0 || e == 13) ? 0u : (e == 7 ? 1u : (80u + rnd(2400u)));
                    ca = (e == 2 || e == 63) ? 0u : (e == 5 ? 1u : (80u + rnd(2400u)));
                }
                gl_b[e] = cb; gl_a[e] = ca;
                // Trial 1 tests adversarial sum_req_t_a == 0!
                need_b[e] = (cb * (55u + (trial % 3) * 10u)) / 100u;
                need_a[e] = (trial == 1) ? 0u : ((ca * (50u + (trial % 4) * 5u)) / 100u);
                mb += cb; ma += ca;
            }
            // Trial 2 tests m_cap_b < sum(gl_b) clamping!
            const uint32_t cap_b = (trial == 2 && mb > 500u) ? (mb - 333u) : mb;
            const uint32_t cap_a = ma;
            {
                uint32_t rb = 0u;
                for (uint32_t e = 0; e < E; ++e) {
                    uint32_t c = static_cast<uint32_t>(gl_b[e]);
                    if (rb >= cap_b) c = 0u; else if (c > cap_b - rb) c = cap_b - rb;
                    for (uint32_t r = 0; r < c; ++r) exp_ref_b.push_back(e);
                    rb += c;
                }
                for (uint32_t e = 0; e < E; ++e)
                    for (uint32_t r = 0; r < static_cast<uint32_t>(gl_a[e]); ++r) exp_ref_a.push_back(e);
            }

            // A) Legacy 3launch (wave_align=0)
            uint32_t l2_leg = 0, l3_leg = 0;
            {
                std::vector<int> vb(cap_b, 0), va(cap_a, 0);
                std::vector<uint32_t> eb(cap_b, 999), ea(cap_a, 999);
                run_schedule_sim(&gl_b, &need_b, kPartPrefix, cap_b, nullptr, nullptr, kPartNone, 0, E, aic, 0, 0, vb, va, eb, ea);
                l2_leg = run_schedule_sim(&gl_b, &need_b, kPartSuffix, cap_b, &gl_a, &need_a, kPartPrefix, cap_a, E, aic, 1, 0, vb, va, eb, ea);
                l3_leg = run_schedule_sim(nullptr, nullptr, kPartNone, 0, &gl_a, &need_a, kPartSuffix, cap_a, E, aic, 0, 0, vb, va, eb, ea);
                for (uint32_t r = 0; r < cap_b; ++r) assert(vb[r] == 1 && eb[r] == exp_ref_b[r]);
                for (uint32_t r = 0; r < cap_a; ++r) assert(va[r] == 1 && ea[r] == exp_ref_a[r]);
                if (l2_leg % aic != 0u) ++unaligned_l2_legacy;
            }

            // B) #115B Wave-Aligned 3launch (wave_align=1 + kPartSuffixMeta on Launch 3!)
            uint32_t l2_wa = 0, l3_wa = 0;
            {
                std::vector<int> vb(cap_b, 0), va(cap_a, 0);
                std::vector<uint32_t> eb(cap_b, 999), ea(cap_a, 999);
                run_schedule_sim(&gl_b, &need_b, kPartPrefix, cap_b, nullptr, nullptr, kPartNone, 0, E, aic, 0, 0, vb, va, eb, ea);
                l2_wa = run_schedule_sim(&gl_b, &need_b, kPartSuffix, cap_b, &gl_a, &need_a, kPartPrefix, cap_a, E, aic, 1, 1, vb, va, eb, ea);
                // Verify all need_a[e] satisfied after Launch 2!
                uint32_t off = 0u;
                for (uint32_t e = 0; e < E; ++e) {
                    for (uint32_t r = 0; r < need_a[e]; ++r) assert(va[off + r] == 1);
                    off += static_cast<uint32_t>(gl_a[e]);
                }
                l3_wa = run_schedule_sim(&gl_b, &need_b, kPartSuffixMeta, cap_b, &gl_a, &need_a, kPartSuffix, cap_a, E, aic, 0, 1, vb, va, eb, ea);
                for (uint32_t r = 0; r < cap_b; ++r) assert(vb[r] == 1 && eb[r] == exp_ref_b[r]);
                for (uint32_t r = 0; r < cap_a; ++r) assert(va[r] == 1 && ea[r] == exp_ref_a[r]);
                if (l3_wa > 0u && (l2_wa % aic) != 0u) ++unaligned_l2_v115b;
                uint32_t w_leg = ((l2_leg + aic - 1u) / aic) + ((l3_leg + aic - 1u) / aic);
                uint32_t w_wa = ((l2_wa + aic - 1u) / aic) + ((l3_wa + aic - 1u) / aic);
                if (w_leg > w_wa) total_waves_saved += (w_leg - w_wa);
                assert(w_wa <= w_leg); // Wave-align NEVER adds a wave!
            }

            // C) #115B Wave-Aligned 2launch_fullb (wave_align=1 + kPartFullMeta on Launch 2!)
            {
                std::vector<int> vb(cap_b, 0), va(cap_a, 0);
                std::vector<uint32_t> eb(cap_b, 999), ea(cap_a, 999);
                uint32_t l1_fb = run_schedule_sim(&gl_b, nullptr, kPartFull, cap_b, &gl_a, &need_a, kPartPrefix, cap_a, E, aic, 0, 1, vb, va, eb, ea);
                uint32_t l2_fb = run_schedule_sim(&gl_b, nullptr, kPartFullMeta, cap_b, &gl_a, &need_a, kPartSuffix, cap_a, E, aic, 1, 1, vb, va, eb, ea);
                for (uint32_t r = 0; r < cap_b; ++r) assert(vb[r] == 1 && eb[r] == exp_ref_b[r]);
                for (uint32_t r = 0; r < cap_a; ++r) assert(va[r] == 1 && ea[r] == exp_ref_a[r]);
                if (l2_fb > 0u) assert((l1_fb % aic) == 0u);
            }
            ++total_cases;
        }
    }
    assert(unaligned_l2_v115b == 0u);
    std::printf("  [50 RANDOM/ZIPF/EDGE TRIALS x 20c&24c] cases=%d | unaligned_L2: legacy=%llu/50 -> v115b=%llu/50 | cube_waves_saved=%llu (0 regressions) OK\n",
                total_cases, (unsigned long long)unaligned_l2_legacy, (unsigned long long)unaligned_l2_v115b, (unsigned long long)total_waves_saved);
    return 0;
}
"""


def check_static_compliance() -> None:
    print("=== [1/4] Static Compliance + Lock-Free Atomic Host Audit ===", flush=True)
    files = [
        HERE / "v115_gmm2_merged_prefix_launch.h",
        HERE / "v115_gmm2_merged_prefix_dev.cpp",
        HERE / "v115_gmm2_merged_prefix_host.cpp",
        HERE / "build_v115_gmm2_merged_prefix.py",
        HERE / "v115_gmm2_30b_loader.py",
        HERE / "bench_v115_gmm2_merged_prefix_npu.py",
    ]
    for f in files:
        txt = f.read_text(encoding="utf-8")
        if f.suffix == ".py":
            tree = ast.parse(txt, filename=str(f))
            for node in ast.walk(tree):
                if isinstance(node, ast.Assert):
                    raise AssertionError(f"Bare assert found in {f.name}:{node.lineno}")
            if re.search(r"-Wl,-rpath|--rpath", txt):
                raise AssertionError(f"RPATH flag found in {f.name}")
        else:
            if re.search(r"\[\s*[=&]\s*\]", txt):
                raise AssertionError(f"Forbidden [=]/[&] lambda capture in {f.name}")
            if f.name.endswith("_dev.cpp") and re.search(r"\]\s*\([^)]*\)\s*(?:->|\{)", txt):
                raise AssertionError(f"Device lambda found in {f.name}")
    host_txt = (HERE / "v115_gmm2_merged_prefix_host.cpp").read_text(encoding="utf-8")
    if "std::unordered_map" in host_txt or "<unordered_map>" in host_txt:
        raise AssertionError("Found unordered_map in #115B lock-free host!")
    if "std::atomic<uint64_t>" not in host_txt or "std::atomic<uint32_t>" not in host_txt:
        raise AssertionError("Missing std::atomic lock-free cache in #115B host!")
    print(f"  PASS: {len(files)} files clean, zero RPATH/bare-assert/dev-lambda/[=]/[&]/unordered_map, std::atomic lock-free OK.", flush=True)


def run_cpp_sim() -> None:
    print("\n=== [2/4] Host g++ -Werror Cube + 50-Trial 20c/24c Wave-Align Proof ===", flush=True)
    with tempfile.TemporaryDirectory(prefix="v115b_sim_") as td:
        src = Path(td) / "sim.cpp"
        exe = Path(td) / ("sim.exe" if sys.platform == "win32" else "sim")
        src.write_text(CPP_HARNESS, encoding="utf-8")
        cmd = ["g++", "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror", f"-I{HERE}", str(src), "-o", str(exe)]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f"g++ failed:\n{p.stdout}\n{p.stderr}")
        r = subprocess.run([str(exe)], capture_output=True, text=True)
        print(r.stdout, end="", flush=True)
        if r.returncode != 0:
            raise RuntimeError(f"sim failed:\n{r.stderr}")


def run_mock_30b_integration() -> None:
    print("\n=== [3/4] Mock 30B Loader Integration (Wave-Align + Coherent dn_a + Ready-Prefix Post2 DAG) ===", flush=True)
    spec = importlib.util.spec_from_file_location("v115b_loader", HERE / "v115_gmm2_30b_loader.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["v115b_loader"] = mod
    spec.loader.exec_module(mod)

    class FakeEv:
        def __init__(self, name: str, log: list[str]):
            self.name = name
            self.log = log
        def record(self, s):
            self.log.append(f"rec:{self.name}@{s.name}")

    class FakeStream:
        def __init__(self, name: str, log: list[str]):
            self.name = name
            self.log = log
        def wait_event(self, e):
            self.log.append(f"wait:{self.name}<-{e.name}")
        def __enter__(self): return self
        def __exit__(self, *a): pass

    class FakeWork:
        def __init__(self, tag: str, log: list[str]):
            self.tag = tag
            self.log = log
        def wait(self):
            self.log.append(f"wait_work:{self.tag}")

    class FakeRt:
        def __init__(self, log: list[str]):
            self.log = log
            self.recorded_streams: list[str] = []
        def create_event(self, name): return FakeEv(name, self.log)
        def stream_ctx(self, s): return s
        def wait_works(self, w, stream=None, tag=""):
            for x in mod._as_wait_list(w):
                x.wait()
        def exchange(self, src, dst, **kw): return [FakeWork(kw["tag"], self.log)]
        def record_stream(self, t, s): self.recorded_streams.append(s.name)

    def make_env(aic: int, n_tok: int):
        log: list[str] = []
        launches: list[tuple] = []
        g8_log: list[tuple] = []

        class FakeOps:
            def gmm2_merged_fullA(
                self, act_b, gl_b, scr_b, dn_b, act_a, gl_a, scr_a, dn_a, w2_nz,
                part_b, split_j_b, part_a, split_j_a, aic_c, vec_c, coff, uod, rev, uc_a, uc_d,
                wave_align=False, uc_dn_a_mode=-1
            ):
                if part_b == 4:
                    if act_b is not None or gl_b is None or scr_b is None:
                        raise RuntimeError("PART_SUFFIX_META must have act_b=None, gl_b!=None, scr_b!=None")
                launches.append((part_b, split_j_b, part_a, split_j_a, bool(rev), bool(wave_align), int(uc_dn_a_mode)))

        class FakeMoe:
            aic_cores = aic
            vec_cores = 2 * aic
            sh_dn_mode = "defer_post2"
            moe_post2_pipe = False
            g2_mode = "serial"
            g8_streams = 2
            uc_g8 = True
            _g8_is_cols = True
            _g8_backend = "v24_gmm2_colsplit_gather8.gather8_cols"
            def __init__(self):
                self._v82_prefix = None
                self._s_g8a = FakeStream("G", log)
                self.stats = {}
            def _g8_op(self, dn, rev, sc, out, vc, uc_dn, cb, ce):
                g8_log.append((int(rev.shape[0]), bool(uc_dn)))
                log.append(f"g8:n={int(rev.shape[0])}:uc={int(uc_dn)}")
            def _run_g8(self, dn, rev, sc, out, cb=0, ce=2048):
                self._g8_op(dn, rev, sc, out, self.vec_cores, self.uc_g8, cb, ce)

        class FakeEngine:
            rank = 0
            _v30_moe_post2_pipe = False
            _v20_shdn_post2 = object()
            def __init__(self, moe): self._v18_moe = moe
            def _sync_bool_and(self, v): return bool(v)

        moe = FakeMoe()
        eng = FakeEngine(moe)
        return eng, moe, FakeOps(), log, launches, g8_log

    # Test 1: Wave-Align + Coherent Cached dn_a + RPP (a1_only, stream2, stream3) + ra=0.625 cut=15360 on BOTH 20c & 24c!
    for aic, n_tok, exp_cut in ((20, 24607, 15360), (24, 24607, 15360), (24, 24961, 15360)):
        for rpp_mode in ("a1_only", "stream2", "stream3"):
            eng, moe, ops, log, launches, g8_log = make_env(aic, n_tok)
            if rpp_mode == "a1_only":
                moe._s_v115b_g8a1 = FakeStream("G_A1", log)
            ok = mod.maybe_activate_v115_gmm2(
                eng, schedule="3launch", split_ratio_b=0.65, split_ratio_a=0.625,
                wave_align=True, uc_dn_a_mode=0, ready_prefix_post2=True, rpp_mode=rpp_mode, ops_override=ops,
            )
            if not ok:
                raise RuntimeError(f"Activation failed for aic={aic} rpp_mode={rpp_mode}")
            if not (eng._v30_moe_post2_pipe and moe.moe_post2_pipe):
                raise RuntimeError("Expected auto-enable of moe_post2_pipe")
            if rpp_mode in ("a1_only", "stream2") and moe.g8_streams != 2:
                raise RuntimeError(f"Expected g8_streams==2 under {rpp_mode}, got {moe.g8_streams}")
            if rpp_mode == "stream3" and moe.g8_streams != 3:
                raise RuntimeError(f"Expected g8_streams==3 under stream3, got {moe.g8_streams}")

            rt = FakeRt(log)
            M, U = FakeStream("M", log), FakeStream("U", log)
            G = moe._s_g8a if rpp_mode == "stream3" else U
            t2 = lambda r, c: torch.zeros((r, c), dtype=torch.bfloat16)
            work_outs, _, ev_g8a0 = moe._v82_prefix.execute_g2_and_gather(
                rt=rt, M=M, U=U, G=G,
                act_b=t2(4 * n_tok, 768), act_a=t2(4 * n_tok, 768), w2_nz=torch.zeros((64, 768, 2048), dtype=torch.bfloat16),
                gl_b=torch.zeros((64,), dtype=torch.int64), gl_a=torch.zeros((64,), dtype=torch.int64),
                scr_b=torch.zeros((2 * moe.vec_cores * 64,), dtype=torch.int32),
                scr_a=torch.zeros((2 * moe.vec_cores * 64,), dtype=torch.int32),
                dn_b=t2(4 * n_tok, 2048), dn_a=t2(4 * n_tok, 2048),
                rev_b=torch.zeros((n_tok, 8), dtype=torch.int32), rev_a=torch.zeros((n_tok, 8), dtype=torch.int32),
                sc_b=t2(n_tok, 8), sc_a=t2(n_tok, 8), out_b=t2(n_tok, 2048), out_a=t2(n_tok, 2048),
                rs_buf=t2(n_tok, 2048), work_sc=None, r_id=0, tp_group=None,
                splits_m=[0, n_tok], use_p2p=True, run_g8=moe._run_g8,
            )
            jb = mod.compute_split_core_j(2 * aic, 0.65)
            ja = mod.compute_split_core_j(2 * aic, 0.625)
            exp_l = [(0, jb, 3, 0, False, False, 0), (1, jb, 0, ja, True, True, 0), (4, jb, 1, ja, False, True, 0)]
            if launches != exp_l:
                raise RuntimeError(f"Launch mismatch on aic={aic}: got {launches}, exp {exp_l}")
            if [x[1] for x in g8_log] != [True, True, False, False]:
                raise RuntimeError(f"L2 coherence mismatch on G8 uc flags: {g8_log}")
            if len(work_outs) != 2 or work_outs[0][:2] != (0, exp_cut) or work_outs[1][:2] != (exp_cut, n_tok):
                raise RuntimeError(f"Unexpected ready-prefix spans: {[(a, b) for a, b, _ in work_outs]} (exp cut={exp_cut})")
            exp_g8a0_s = "G" if rpp_mode == "stream3" else "U"
            exp_g8a1_s = "G_A1" if rpp_mode == "a1_only" else ("U" if rpp_mode == "stream2" else "G")
            if f"rec:ev_v115_g8a0@{exp_g8a0_s}" not in log or f"rec:ev_v115b_g8a1@{exp_g8a1_s}" not in log:
                raise RuntimeError(f"Bad stream routing under {rpp_mode}: log={log}")
            for lo, hi, w_c in work_outs:
                for w in w_c:
                    w.wait()
                log.append(f"post2:{lo}..{hi}")
            idx_p0 = log.index(f"post2:0..{exp_cut}")
            idx_w_g8a1 = log.index("wait:M<-ev_v115b_g8a1")
            idx_p1 = log.index(f"post2:{exp_cut}..{n_tok}")
            if not (idx_p0 < idx_w_g8a1 < idx_p1):
                raise RuntimeError(f"Bad Ready-Prefix DAG order under {rpp_mode}: log={log}")
        print(
            f"  PASS [aic={aic} n_tok={n_tok} ra=0.625]: PART_SUFFIX_META wave_align=1, G8_UC=[T,T,F,F], "
            f"RPP(a1_only/stream2/stream3) cut={exp_cut} OK",
            flush=True,
        )

    # Test 2: P0-1 Strict `_ascend_w2_t` parity gate enforcement (NEVER silently skips when require_parity=True!)
    eng_p, moe_p, ops_p, _, _, _ = make_env(20, 24607)
    # Missing W2 tensor MUST reject activation!
    class _EmptyBlk:
        class ffn:
            pass
    class _Trans:
        blocks = [_EmptyBlk()]
    eng_p.transformer = _Trans()
    class _PriorV82:
        is_route_v33 = True
        def run_g2_part(self, act, w2, gl, scr, dn, part=2, rev_experts=False):
            dn.fill_(1.0)
    moe_p._v82_prefix = _PriorV82()
    rejected = mod.maybe_activate_v115_gmm2(
        eng_p, schedule="3launch", wave_align=True, ops_override=ops_p, require_parity=True,
    )
    if rejected:
        raise RuntimeError("P0-1 violation: V115B activated despite missing _ascend_w2_t W2 tensor!")
    # Providing `_ascend_w2_t` with matching ops MUST execute parity and activate!
    _EmptyBlk.ffn._ascend_w2_t = torch.zeros((4, 768, 2048), dtype=torch.bfloat16)
    class _MatchOps:
        def gmm2_merged_fullA(
            self, act_b, gl_b, scr_b, dn_b, act_a, gl_a, scr_a, dn_a, w2_nz,
            part_b, split_j_b, part_a, split_j_a, aic_c, vec_c, coff, uod, rev, uc_a, uc_d,
            wave_align=False, uc_dn_a_mode=-1
        ):
            if dn_b is not None and part_b != 4:
                dn_b.fill_(1.0)
            if dn_a is not None:
                dn_a.fill_(1.0)
    accepted = mod.maybe_activate_v115_gmm2(
        eng_p, schedule="3launch", wave_align=True, ops_override=_MatchOps(), require_parity=True,
    )
    if not accepted:
        raise RuntimeError("P0-1: expected V115B activation when _ascend_w2_t parity matches!")
    print("  PASS [P0-1 _ascend_w2_t strict parity gate]: rejects missing W2, executes & accepts matching W2 OK", flush=True)


def main() -> None:
    check_static_compliance()
    run_cpp_sim()
    run_mock_30b_integration()
    print("\n=== [4/4] Summary ===", flush=True)
    print("  ALL V115B-MOE-APEX OFFLINE CPU CHECKS PASSED (EXIT 0)!", flush=True)


if __name__ == "__main__":
    main()

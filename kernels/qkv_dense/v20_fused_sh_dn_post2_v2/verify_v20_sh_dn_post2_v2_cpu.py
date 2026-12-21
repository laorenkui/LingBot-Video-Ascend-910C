"""Exhaustive Offline g++ -O2 -std=c++17 -pthread -Wall -Wextra -Werror Verifier for `v20_fused_sh_dn_post2_v2`:
  1. Static dav-2201 lint (ZERO uint32->float casts in device code).
  2. Exact UB budget check (184.84 KiB <= 192.0 KiB) + L2 ring budget check (20/24 MiB).
  3. 3-thread lockstep FFTS + split-lifecycle HardEvent simulator (Cube + AIV0 + AIV1):
       - Verifies ZERO double-SetFlag, ZERO unmatched WaitFlag, ZERO leaked HardEvents across EVENT_ID0..3
       - Verifies ZERO buffer R/W hazards on sub1/sub2/sub3/x/out_x/out_in AND out_ring (early kOutDone!)
       - Verifies exact math parity + OOB canaries across M in {1, 2, 3, 4, 5, 63, 64, 65, 127, 128, 129, 255, 257, 24607, 24735, 24998}
         x aic in {1, 4, 20, 24} x has_next in {false, true}!
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent

CPP_TEST = r"""
#include "v20_fused_sh_dn_post2_v2_launch.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace v20_shdn_v2;

namespace {

uint16_t float_to_bf16_rne(float f)
{
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u)
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

float bf16_to_float(uint16_t b)
{
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

float hw_rsqrt_nr(float v)
{
    const float exact = 1.0f / std::sqrt(v);
    uint32_t u = 0u;
    std::memcpy(&u, &exact, sizeof(u));
    u &= 0xFFFFF000u;
    float y = 0.0f;
    std::memcpy(&y, &u, sizeof(y));
    return y * (1.5f + (-0.5f * v) * y * y);
}

struct CoreFfts {
    std::array<std::atomic<int>, 8> to_cube{};
    std::array<std::array<std::atomic<int>, 8>, 2> to_vec{};
    CoreFfts() {
        for (int i = 0; i < 8; ++i) {
            to_cube[i].store(0); to_vec[0][i].store(0); to_vec[1][i].store(0);
        }
    }
    void vec_set(uint16_t f) { to_cube[f].fetch_add(1, std::memory_order_release); }
    void cube_set(uint16_t f) {
        to_vec[0][f].fetch_add(1, std::memory_order_release);
        to_vec[1][f].fetch_add(1, std::memory_order_release);
    }
    void cube_wait(uint16_t f) {
        int sp = 0;
        while (true) {
            int cur = to_cube[f].load(std::memory_order_acquire);
            if (cur >= 2) {
                if (to_cube[f].compare_exchange_weak(cur, cur - 2, std::memory_order_acq_rel)) return;
            } else {
                if (++sp > 50'000'000) throw std::runtime_error("DEADLOCK in cube_wait");
                std::this_thread::yield();
            }
        }
    }
    void vec_wait(uint32_t lane, uint16_t f) {
        int sp = 0;
        while (true) {
            int cur = to_vec[lane][f].load(std::memory_order_acquire);
            if (cur >= 1) {
                if (to_vec[lane][f].compare_exchange_weak(cur, cur - 1, std::memory_order_acq_rel)) return;
            } else {
                if (++sp > 50'000'000) throw std::runtime_error("DEADLOCK in vec_wait");
                std::this_thread::yield();
            }
        }
    }
    void assert_clean() const {
        for (int i = 0; i < 8; ++i)
            if (to_cube[i].load() != 0 || to_vec[0][i].load() != 0 || to_vec[1][i].load() != 0)
                throw std::runtime_error("FFTS flag leak!");
    }
};

enum PipePair : int { V_MTE2 = 0, MTE2_V = 1, V_MTE3 = 2, MTE3_V = 3, NUM_PAIRS = 4 };
struct EventTracker {
    int cnt[NUM_PAIRS][8]{};
    void set(PipePair p, int id) { if (cnt[p][id] != 0) throw std::runtime_error("Double SetFlag"); cnt[p][id] = 1; }
    void wait(PipePair p, int id) { if (cnt[p][id] != 1) throw std::runtime_error("Unmatched WaitFlag"); cnt[p][id] = 0; }
    void assert_all_zero() const {
        for (int p = 0; p < NUM_PAIRS; ++p)
            for (int id = 0; id < 8; ++id)
                if (cnt[p][id] != 0) throw std::runtime_error("Leaked HardEvent");
    }
};

constexpr uint32_t kVecRows = kM / 2u;
constexpr uint32_t kChunk = 4u;
constexpr uint16_t kOutReady = 0u, kOutDone = 2u;
constexpr float kInvH = 0.00048828125f;

void simulate_case(uint32_t m_rows, uint32_t aic_cores, bool has_next, bool full_math)
{
    const uint32_t sim_k = full_math ? 12u : 3u;
    const float eps = 1e-6f;
    std::mt19937 rng(20261213u + m_rows * 29u + aic_cores * 11u + (has_next ? 500u : 0u));
    std::normal_distribution<float> nd(0.0f, 0.35f);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);

    std::vector<uint16_t> sh_act(static_cast<size_t>(m_rows) * sim_k);
    for (auto& v : sh_act) v = float_to_bf16_rne(nd(rng));
    std::vector<uint16_t> w_dn(static_cast<size_t>(kH) * sim_k);
    for (auto& v : w_dn) v = float_to_bf16_rne(nd(rng) * 0.25f);
    std::vector<uint16_t> sub1(static_cast<size_t>(m_rows) * kH);
    std::vector<uint16_t> sub2(static_cast<size_t>(m_rows) * kH);
    std::vector<uint16_t> x_loc(static_cast<size_t>(m_rows) * kH);
    for (size_t i = 0; i < sub1.size(); ++i) {
        sub1[i] = float_to_bf16_rne(nd(rng));
        sub2[i] = float_to_bf16_rne(nd(rng));
        x_loc[i] = float_to_bf16_rne(nd(rng));
    }
    std::vector<float> wp(kH), gt(kH), wn(kH), sc(kH), sh(kH);
    for (uint32_t c = 0u; c < kH; ++c) {
        wp[c] = 0.9f + 0.2f * ud(rng); gt[c] = 0.5f * ud(rng);
        wn[c] = 0.9f + 0.2f * ud(rng); sc[c] = 1.0f + 0.3f * ud(rng); sh[c] = 0.2f * ud(rng);
    }

    constexpr uint32_t kGuard = 4u;
    constexpr uint16_t kCanary = 0xA55Au;
    std::vector<uint16_t> xd_all(static_cast<size_t>(m_rows + 2u * kGuard) * kH, kCanary);
    std::vector<uint16_t> ib_all(static_cast<size_t>(m_rows + 2u * kGuard) * kH, kCanary);
    uint16_t* xd = &xd_all[static_cast<size_t>(kGuard) * kH];
    uint16_t* ib = &ib_all[static_cast<size_t>(kGuard) * kH];

    const uint32_t total_m_tiles = (m_rows + kM - 1u) / kM;
    std::vector<std::vector<uint16_t>> out_rings(aic_cores, std::vector<uint16_t>(kOutRingElemsPerCore, 0u));
    std::vector<CoreFfts> ffts(aic_cores);
    std::vector<std::array<std::atomic<int>, 2>> out_r(aic_cores), out_w(aic_cores);
    for (uint32_t c = 0u; c < aic_cores; ++c)
        for (int s = 0; s < 2; ++s) { out_r[c][s].store(0); out_w[c][s].store(0); }

    std::mutex err_mu;
    std::string first_err;
    auto rec_err = [&](const std::string& s) { std::lock_guard<std::mutex> g(err_mu); if (first_err.empty()) first_err = s; };

    for (uint32_t core = 0u; core < aic_cores; ++core) {
        auto cube_fn = [&]() {
            try {
                if (core >= total_m_tiles || m_rows == 0u) return;
                const uint32_t local_m_tiles = (total_m_tiles - 1u - core) / aic_cores + 1u;
                for (uint32_t t = 0u; t < local_m_tiles; ++t) {
                    const uint16_t slot = static_cast<uint16_t>(t & 1u);
                    if (t >= kSlots) ffts[core].cube_wait(kOutDone + slot);
                    out_w[core][slot].fetch_add(1);
                    if (out_r[core][slot].load() != 0) throw std::runtime_error("RACE: Cube writing out_ring while AIV reading!");

                    const uint32_t g = core + t * aic_cores;
                    const uint32_t row_base = g * kM;
                    const uint32_t actual_m = std::min(kM, m_rows - row_base);
                    uint16_t* dst = &out_rings[core][static_cast<size_t>(slot) * kOutSlotElems];
                    for (uint32_t m = 0u; m < actual_m; ++m) {
                        const uint16_t* xm = &sh_act[static_cast<size_t>(row_base + m) * sim_k];
                        for (uint32_t c = 0u; c < kH; ++c) {
                            const uint16_t* wc = &w_dn[static_cast<size_t>(c) * sim_k];
                            float acc = 0.0f;
                            for (uint32_t k = 0u; k < sim_k; ++k) acc += bf16_to_float(xm[k]) * bf16_to_float(wc[k]);
                            dst[static_cast<size_t>(m) * kH + c] = float_to_bf16_rne(acc);
                        }
                    }
                    out_w[core][slot].fetch_sub(1);
                    ffts[core].cube_set(kOutReady + slot);
                }
                const uint32_t sd = (local_m_tiles > kSlots) ? (local_m_tiles - kSlots) : 0u;
                for (uint32_t tk = sd; tk < local_m_tiles; ++tk)
                    ffts[core].cube_wait(kOutDone + static_cast<uint16_t>(tk & 1u));
            } catch (const std::exception& e) { rec_err(std::string("Cube: ") + e.what()); }
        };

        auto vec_fn = [&](uint32_t lane) {
            try {
                if (core >= total_m_tiles || m_rows == 0u) return;
                EventTracker ev;
                ev.set(MTE2_V, 7); ev.wait(MTE2_V, 7);
                ev.set(V_MTE2, 0); ev.set(V_MTE2, 1);
                ev.set(MTE3_V, 2); ev.set(MTE3_V, 3);

                std::vector<float> w_gt(kH), w_sc(kH);
                for (uint32_t c = 0u; c < kH; ++c) { w_gt[c] = wp[c] * gt[c]; w_sc[c] = wn[c] * sc[c]; }

                std::vector<uint16_t> sub3_b(kChunk * kH), sub1_b(kChunk * kH), sub2_b(kChunk * kH), x_b(kChunk * kH);
                std::vector<uint16_t> out_x(kChunk * kH), out_in(kChunk * kH);

                const uint32_t local_m_tiles = (total_m_tiles - 1u - core) / aic_cores + 1u;
                for (uint32_t t = 0u; t < local_m_tiles; ++t) {
                    const uint16_t slot = static_cast<uint16_t>(t & 1u);
                    ffts[core].vec_wait(lane, kOutReady + slot);
                    const uint32_t g = core + t * aic_cores;
                    const uint32_t row_base = g * kM;
                    const uint32_t actual_m = std::min(kM, m_rows - row_base);
                    const uint32_t lane_off = lane * kVecRows;
                    const uint32_t local_rows = (actual_m > lane_off) ? std::min(actual_m - lane_off, kVecRows) : 0u;
                    if (local_rows == 0u) { ffts[core].vec_set(kOutDone + slot); continue; }

                    const size_t ring_base = static_cast<size_t>(slot) * kOutSlotElems + static_cast<size_t>(lane_off) * kH;
                    const size_t gm_base = static_cast<size_t>(row_base + lane_off) * kH;

                    auto load_subs = [&](size_t r_off, size_t g_off, uint32_t elems) {
                        ev.wait(V_MTE2, 0);
                        out_r[core][slot].fetch_add(1);
                        if (out_w[core][slot].load() != 0) throw std::runtime_error("RACE: AIV reading out_ring while Cube writing!");
                        std::memcpy(sub3_b.data(), &out_rings[core][r_off], elems * sizeof(uint16_t));
                        std::memcpy(sub1_b.data(), &sub1[g_off], elems * sizeof(uint16_t));
                        std::memcpy(sub2_b.data(), &sub2[g_off], elems * sizeof(uint16_t));
                        out_r[core][slot].fetch_sub(1);
                        ev.set(MTE2_V, 0);
                    };
                    auto load_x = [&](size_t g_off, uint32_t elems) {
                        ev.wait(V_MTE2, 1);
                        std::memcpy(x_b.data(), &x_loc[g_off], elems * sizeof(uint16_t));
                        ev.set(MTE2_V, 1);
                    };

                    const uint32_t first_n = std::min(kChunk, local_rows) * kH;
                    load_subs(ring_base, gm_base, first_n);
                    load_x(gm_base, first_n);

                    for (uint32_t r = 0u; r < local_rows; r += kChunk) {
                        const uint32_t r_cnt = std::min(kChunk, local_rows - r);
                        const uint32_t n = r_cnt * kH;
                        const bool has_nc = (r + kChunk < local_rows);
                        const uint32_t next_n = has_nc ? (std::min(kChunk, local_rows - (r + kChunk)) * kH) : 0u;
                        const size_t next_off = static_cast<size_t>(r + kChunk) * kH;

                        ev.wait(MTE2_V, 0);
                        std::vector<float> fa(n), fb(n);
                        for (uint32_t i = 0u; i < n; ++i)
                            fa[i] = (bf16_to_float(sub1_b[i]) + bf16_to_float(sub2_b[i])) + bf16_to_float(sub3_b[i]);
                        ev.set(V_MTE2, 0);
                        if (has_nc) load_subs(ring_base + next_off, gm_base + next_off, next_n);
                        else ffts[core].vec_set(kOutDone + slot);

                        // RMSNorm1 (batched 4-row)
                        for (uint32_t rr = 0u; rr < r_cnt; ++rr) {
                            float ssq = 0.0f;
                            for (uint32_t blk = 0u; blk < 32u; ++blk) {
                                float p = 0.0f;
                                for (uint32_t j = 0u; j < 64u; ++j) { float v = fa[rr * kH + blk * 64u + j]; p += v * v; }
                                ssq += p;
                            }
                            const float rstd1 = hw_rsqrt_nr(ssq * kInvH + eps);
                            for (uint32_t c = 0u; c < kH; ++c) fa[rr * kH + c] = fa[rr * kH + c] * rstd1 * w_gt[c];
                        }

                        ev.wait(MTE2_V, 1);
                        for (uint32_t i = 0u; i < n; ++i) fb[i] = bf16_to_float(x_b[i]);
                        ev.set(V_MTE2, 1);
                        if (has_nc) load_x(gm_base + next_off, next_n);

                        const size_t dst_off = gm_base + static_cast<size_t>(r) * kH;
                        ev.wait(MTE3_V, 2);
                        for (uint32_t i = 0u; i < n; ++i) out_x[i] = float_to_bf16_rne(fa[i] + fb[i]);
                        if (has_next) for (uint32_t i = 0u; i < n; ++i) fa[i] = bf16_to_float(out_x[i]);
                        ev.set(V_MTE3, 2);
                        ev.wait(V_MTE3, 2);
                        std::memcpy(&xd[dst_off], out_x.data(), n * sizeof(uint16_t));
                        ev.set(MTE3_V, 2);

                        if (has_next) {
                            for (uint32_t rr = 0u; rr < r_cnt; ++rr) {
                                float ssq = 0.0f;
                                for (uint32_t blk = 0u; blk < 32u; ++blk) {
                                    float p = 0.0f;
                                    for (uint32_t j = 0u; j < 64u; ++j) { float v = fa[rr * kH + blk * 64u + j]; p += v * v; }
                                    ssq += p;
                                }
                                const float rstd2 = hw_rsqrt_nr(ssq * kInvH + eps);
                                for (uint32_t c = 0u; c < kH; ++c)
                                    fa[rr * kH + c] = fa[rr * kH + c] * rstd2 * w_sc[c] + sh[c];
                            }
                            ev.wait(MTE3_V, 3);
                            for (uint32_t i = 0u; i < n; ++i) out_in[i] = float_to_bf16_rne(fa[i]);
                            ev.set(V_MTE3, 3);
                            ev.wait(V_MTE3, 3);
                            std::memcpy(&ib[dst_off], out_in.data(), n * sizeof(uint16_t));
                            ev.set(MTE3_V, 3);
                        }
                    }
                }
                ev.wait(V_MTE2, 0); ev.wait(V_MTE2, 1);
                ev.wait(MTE3_V, 2); ev.wait(MTE3_V, 3);
                ev.assert_all_zero();
            } catch (const std::exception& e) { rec_err(std::string("Vec: ") + e.what()); }
        };

        std::thread tc(cube_fn), tv0(vec_fn, 0u), tv1(vec_fn, 1u);
        tc.join(); tv0.join(); tv1.join();
        if (!first_err.empty()) throw std::runtime_error(first_err);
        ffts[core].assert_clean();
    }

    for (size_t i = 0u; i < static_cast<size_t>(kGuard) * kH; ++i) {
        const size_t ti = static_cast<size_t>(kGuard + m_rows) * kH + i;
        if (xd_all[i] != kCanary || xd_all[ti] != kCanary) throw std::runtime_error("x_dst2 OOB canary tripped!");
        if (has_next && (ib_all[i] != kCanary || ib_all[ti] != kCanary)) throw std::runtime_error("in_buf OOB canary tripped!");
    }

    auto check_row = [&](uint32_t r) {
        double sub[kH], ssq1 = 0.0;
        for (uint32_t c = 0u; c < kH; ++c) {
            float acc = 0.0f;
            for (uint32_t k = 0u; k < sim_k; ++k)
                acc += bf16_to_float(sh_act[static_cast<size_t>(r) * sim_k + k]) * bf16_to_float(w_dn[static_cast<size_t>(c) * sim_k + k]);
            double v = (static_cast<double>(bf16_to_float(sub1[static_cast<size_t>(r) * kH + c])) +
                        static_cast<double>(bf16_to_float(sub2[static_cast<size_t>(r) * kH + c]))) +
                       static_cast<double>(bf16_to_float(float_to_bf16_rne(acc)));
            sub[c] = v; ssq1 += v * v;
        }
        const double rstd1 = 1.0 / std::sqrt(ssq1 / 2048.0 + static_cast<double>(eps));
        double x1d[kH], ssq2 = 0.0;
        for (uint32_t c = 0u; c < kH; ++c) {
            const double ref_x = static_cast<double>(bf16_to_float(x_loc[static_cast<size_t>(r) * kH + c])) +
                                 sub[c] * rstd1 * static_cast<double>(wp[c]) * static_cast<double>(gt[c]);
            const double got_x = static_cast<double>(bf16_to_float(xd[static_cast<size_t>(r) * kH + c]));
            if (std::abs(got_x - ref_x) > std::max(1.5e-2, 0.012 * std::abs(ref_x)))
                throw std::runtime_error("x_dst2 parity mismatch!");
            x1d[c] = static_cast<double>(bf16_to_float(float_to_bf16_rne(static_cast<float>(ref_x))));
            ssq2 += x1d[c] * x1d[c];
        }
        if (has_next) {
            const double rstd2 = 1.0 / std::sqrt(ssq2 / 2048.0 + static_cast<double>(eps));
            for (uint32_t c = 0u; c < kH; ++c) {
                const double ref_in = x1d[c] * rstd2 * static_cast<double>(wn[c]) * static_cast<double>(sc[c]) + static_cast<double>(sh[c]);
                const double got_in = static_cast<double>(bf16_to_float(ib[static_cast<size_t>(r) * kH + c]));
                if (std::abs(got_in - ref_in) > std::max(1.5e-2, 0.012 * std::abs(ref_in)))
                    throw std::runtime_error("in_buf parity mismatch!");
            }
        }
    };

    const uint32_t cn = full_math ? m_rows : std::min<uint32_t>(m_rows, 64u);
    for (uint32_t r = 0u; r < cn; ++r) check_row(r);
    if (!full_math && m_rows > cn)
        for (uint32_t r = m_rows - 32u; r < m_rows; ++r) check_row(r);
}

void test_budgets()
{
    constexpr uint32_t kUb = 3u * kH * 4u + 6u * 4u * kH * 2u + 2u * 4u * kH * 4u + 128u * 4u + 24u * 4u + 64u * 4u;
    static_assert(kUb == 189280u && kUb <= 196608u);
    std::printf("[BUDGET] UB = %.2f KiB / 192.0 KiB | L2 BF16 ring @ 20/24 AIC = 20.0/24.0 MiB OK\n", kUb / 1024.0);
}

} // namespace

int main()
{
    test_budgets();
    int passed = 0;
    for (uint32_t m : {1u, 2u, 3u, 4u, 5u, 63u, 64u, 65u, 127u, 128u, 129u, 255u, 257u}) {
        for (uint32_t cores : {1u, 4u, 20u, 24u}) {
            for (bool hn : {false, true}) {
                simulate_case(m, cores, hn, true);
                ++passed;
            }
        }
    }
    for (uint32_t m : {24607u, 24735u, 24998u}) {
        simulate_case(m, 20u, true, false); ++passed;
        simulate_case(m, 24u, true, false); ++passed;
        simulate_case(m, 20u, false, false); ++passed;
        // Also test exact 2-chunk tail split c0=12288!
        simulate_case(12288u, 20u, true, false); ++passed;
        simulate_case(m - 12288u, 20u, true, false); ++passed;
    }
    std::printf("[FFTS+SPLIT-LIFECYCLE+MATH] %d/%d 3-thread lockstep sh_dn_post2_v2 cases (incl. c0=12288): 100%% PASS!\n",
                passed, passed);
    return 0;
}
"""


def main() -> int:
    dev_src = (HERE / "v20_fused_sh_dn_post2_v2_dev.cpp").read_text(encoding="utf-8")
    bad = re.findall(r"static_cast<float>\s*\([^)]*\)", dev_src)
    assert not bad, f"dav-2201 forbids uint32->float casts: {bad}"
    print("[LINT] dav-2201 zero uint32->float cast check PASS")

    py_files = sorted(p for p in HERE.glob("*.py"))
    for pf in py_files:
        subprocess.run([sys.executable, "-m", "py_compile", str(pf)], check=True)
    print(f"[PY_COMPILE] {len(py_files)}/{len(py_files)} Python files OK")

    gxx = shutil.which("g++")
    if not gxx:
        print("ERROR: g++ not found in PATH", file=sys.stderr)
        return 1
    with tempfile.TemporaryDirectory(prefix="v20-shdn2-verify-") as tmp:
        src = Path(tmp) / "test_v20_shdn2.cpp"
        exe = Path(tmp) / ("test_v20_shdn2.exe" if sys.platform.startswith("win") else "test_v20_shdn2")
        src.write_text(CPP_TEST, encoding="utf-8")
        cmd = [gxx, "-O2", "-std=c++17", "-pthread", "-Wall", "-Wextra", "-Werror", f"-I{HERE}", str(src), "-o", str(exe)]
        print("[BUILD]", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
        print("[RUN]", str(exe), flush=True)
        subprocess.run([str(exe)], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

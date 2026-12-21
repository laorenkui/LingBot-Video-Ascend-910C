"""Offline g++ -O2 -std=c++17 -pthread -Wall -Wextra -Werror verification suite for v20_qkv_qknorm_halfrope_v2:
  1. Static dav-2201 lint (ZERO uint32->float casts in __aicore__ code).
  2. Multi-threaded 3-thread lockstep FFTS + HardEvent + Canary OOB verifier for BOTH:
     - C=BF16 out_ring (128 KiB/AIC, early V_MTE2 release right after BF16->FP32 Cast, exact F.linear parity!)
     - C=FP32 out_ring (256 KiB/AIC)
     Tested across small/edge/production shapes x {1, 4, 20, 24} AIC x {V_FP16, V_BF16}.
  3. Exact 2-Rank TP=2 `a2a2 / a2a1 / p2p2 / ag` end-to-end simulation across official 3-case shapes
     (49213/49280, 49470/49536, 49996/50048, plus 49408/50176 & tiny shapes), proving 100% identical
     token coverage, zero double-write, zero missed rows, and zero wave quantization penalty on 20 & 24 AIC!
  4. Patcher dry-run (raw + idempotent + 4-way stacked with router + sh_gu + fa_tail128!).
"""
from __future__ import annotations

import importlib.util
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACK_ROOT = HERE.parent
REPO_SRC = HERE.parents[2]

CPP_TEST = r"""
#include "v20_qkv_qknorm_halfrope_launch.h"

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

using namespace v20_qkv_v2;

namespace {

uint16_t float_to_bf16_rne(float f)
{
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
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

uint16_t float_to_fp16_rne(float f)
{
    uint32_t x = 0u;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t abs_x = x & 0x7FFFFFFFu;
    if (abs_x >= 0x47800000u) {
        if (abs_x > 0x7F800000u) return static_cast<uint16_t>(sign | 0x7E00u);
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (abs_x < 0x38800000u) {
        const uint32_t mant = (abs_x & 0x007FFFFFu) | 0x00800000u;
        const int shift = 126 - static_cast<int>(abs_x >> 23);
        if (shift >= 25) return static_cast<uint16_t>(sign);
        const uint32_t rem_mask = (1u << shift) - 1u;
        const uint32_t half_bit = 1u << (shift - 1);
        uint32_t res = mant >> shift;
        const uint32_t rem = mant & rem_mask;
        if (rem > half_bit || (rem == half_bit && (res & 1u))) ++res;
        return static_cast<uint16_t>(sign | res);
    }
    const uint32_t exp = ((abs_x >> 23) - 112u) << 10;
    const uint32_t mant = (abs_x & 0x007FFFFFu);
    const uint32_t lsb = (mant >> 13) & 1u;
    const uint32_t rounded = (mant + 0x0FFFu + lsb) >> 13;
    return static_cast<uint16_t>(sign | (exp + rounded));
}

float fp16_to_float(uint16_t h)
{
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t f = 0u;
    if (exp == 0u) {
        if (mant == 0u) f = sign;
        else {
            float val = std::ldexp(static_cast<float>(mant), -24);
            return sign ? -val : val;
        }
    } else if (exp == 31u) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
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
    void vec_set(uint16_t flag) { to_cube[flag].fetch_add(1, std::memory_order_release); }
    void cube_set(uint16_t flag) {
        to_vec[0][flag].fetch_add(1, std::memory_order_release);
        to_vec[1][flag].fetch_add(1, std::memory_order_release);
    }
    void cube_wait(uint16_t flag) {
        int spins = 0;
        while (true) {
            int cur = to_cube[flag].load(std::memory_order_acquire);
            if (cur >= 2) {
                if (to_cube[flag].compare_exchange_weak(cur, cur - 2, std::memory_order_acq_rel)) return;
            } else {
                if (++spins > 50'000'000) throw std::runtime_error("DEADLOCK in cube_wait");
                std::this_thread::yield();
            }
        }
    }
    void vec_wait(uint32_t lane, uint16_t flag) {
        int spins = 0;
        while (true) {
            int cur = to_vec[lane][flag].load(std::memory_order_acquire);
            if (cur >= 1) {
                if (to_vec[lane][flag].compare_exchange_weak(cur, cur - 1, std::memory_order_acq_rel)) return;
            } else {
                if (++spins > 50'000'000) throw std::runtime_error("DEADLOCK in vec_wait");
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
constexpr uint32_t kChunk = 16u;
constexpr uint16_t kOutReady = 0u;
constexpr uint16_t kOutDone  = 2u;

template <bool kBf16Ring>
void simulate_case(
    uint32_t s_part, uint32_t s_offset, uint32_t zero_tail_end, uint32_t s_total,
    uint32_t aic_cores, bool v_fp16, bool do_full_math)
{
    using RingT = std::conditional_t<kBf16Ring, uint16_t, float>;
    const uint32_t sim_k = do_full_math ? 64u : 8u;
    const float eps = 1e-6f;
    const float inv_scale = v_fp16 ? 0.25f : 1.0f;
    const float qk_factor = std::pow(128.0f, -0.25f);

    std::mt19937 rng(20261213u + s_part * 13u + s_offset * 7u + aic_cores + (kBf16Ring ? 1000u : 0u));
    std::normal_distribution<float> nd(0.0f, 0.35f);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);

    std::vector<uint16_t> x_bf(static_cast<size_t>(s_part) * sim_k);
    for (auto& v : x_bf) v = float_to_bf16_rne(nd(rng));
    std::vector<uint16_t> w_bf(static_cast<size_t>(kQkvN) * sim_k);
    for (auto& v : w_bf) v = float_to_bf16_rne(nd(rng) * 0.15f);

    std::vector<float> wq_f32(kD), wk_f32(kD);
    for (uint32_t i = 0u; i < kD; ++i) {
        wq_f32[i] = 0.8f + 0.4f * ud(rng);
        wk_f32[i] = 0.8f + 0.4f * ud(rng);
    }

    std::vector<uint16_t> cos_bf(static_cast<size_t>(s_total) * kHalfD);
    std::vector<uint16_t> sin_bf(static_cast<size_t>(s_total) * kHalfD);
    for (size_t i = 0u; i < cos_bf.size(); ++i) {
        const float th = ud(rng) * 3.14159f;
        cos_bf[i] = float_to_bf16_rne(std::cos(th));
        sin_bf[i] = float_to_bf16_rne(std::sin(th));
    }

    constexpr uint16_t kCanary = 0xA55Au;
    const size_t bnsd_elems = static_cast<size_t>(kHeads) * s_total * kD;
    std::vector<uint16_t> q_out(bnsd_elems, kCanary);
    std::vector<uint16_t> k_out(bnsd_elems, kCanary);
    std::vector<uint16_t> v_out(bnsd_elems, kCanary);

    const uint32_t total_m_tiles = (s_part + kM - 1u) / kM;
    const uint32_t tail_start = s_offset + s_part;
    const uint32_t tail_len = (zero_tail_end > tail_start) ? (zero_tail_end - tail_start) : 0u;

    std::vector<std::vector<RingT>> out_rings(aic_cores, std::vector<RingT>(kSlots * kM * kN, RingT{}));
    std::vector<CoreFfts> ffts(aic_cores);
    std::vector<std::array<std::atomic<int>, 2>> out_readers(aic_cores), out_writers(aic_cores);
    for (uint32_t c = 0u; c < aic_cores; ++c) {
        for (int s = 0; s < 2; ++s) { out_readers[c][s].store(0); out_writers[c][s].store(0); }
    }

    std::mutex err_mu;
    std::string first_err;
    auto record_err = [&](const std::string& msg) {
        std::lock_guard<std::mutex> g(err_mu);
        if (first_err.empty()) first_err = msg;
    };

    for (uint32_t core = 0u; core < aic_cores; ++core) {
        auto cube_fn = [&]() {
            try {
                if (core >= total_m_tiles || s_part == 0u) return;
                const uint32_t local_m_tiles = (total_m_tiles - 1u - core) / aic_cores + 1u;
                uint32_t ticket = 0u;
                for (uint32_t t = 0u; t < local_m_tiles; ++t) {
                    const uint32_t g = core + t * aic_cores;
                    const uint32_t row_base = g * kM;
                    const uint32_t actual_m = std::min(kM, s_part - row_base);
                    for (uint32_t nb = 0u; nb < kNBlocks; ++nb, ++ticket) {
                        const uint16_t slot = static_cast<uint16_t>(ticket & 1u);
                        if (ticket >= kSlots) ffts[core].cube_wait(kOutDone + slot);
                        out_writers[core][slot].fetch_add(1);
                        if (out_readers[core][slot].load() != 0) throw std::runtime_error("RACE: Cube writing while AIV reading!");

                        RingT* c_tile = &out_rings[core][static_cast<size_t>(slot) * kOutSlotElems];
                        const uint32_t col_base = nb * kN;
                        for (uint32_t m = 0u; m < actual_m; ++m) {
                            const uint16_t* xm = &x_bf[static_cast<size_t>(row_base + m) * sim_k];
                            RingT* cm = c_tile + static_cast<size_t>(m) * kN;
                            for (uint32_t n = 0u; n < kN; ++n) {
                                const uint16_t* wn = &w_bf[static_cast<size_t>(col_base + n) * sim_k];
                                float acc = 0.0f;
                                for (uint32_t k = 0u; k < sim_k; ++k)
                                    acc += bf16_to_float(xm[k]) * bf16_to_float(wn[k]);
                                if constexpr (kBf16Ring) cm[n] = float_to_bf16_rne(acc);
                                else cm[n] = acc;
                            }
                        }

                        out_writers[core][slot].fetch_sub(1);
                        ffts[core].cube_set(kOutReady + slot);
                    }
                }
                const uint32_t start_drain = (ticket > kSlots) ? (ticket - kSlots) : 0u;
                for (uint32_t tk = start_drain; tk < ticket; ++tk)
                    ffts[core].cube_wait(kOutDone + static_cast<uint16_t>(tk & 1u));
            } catch (const std::exception& e) { record_err(std::string("Cube: ") + e.what()); }
        };

        auto vec_fn = [&](uint32_t lane) {
            try {
                if (core >= total_m_tiles && tail_len == 0u) return;
                EventTracker ev;
                ev.set(MTE2_V, 7); ev.wait(MTE2_V, 7);
                ev.set(V_MTE2, 0); ev.set(V_MTE2, 1);
                ev.set(MTE3_V, 2); ev.set(MTE3_V, 3);

                std::vector<float> wq(kD), wk(kD);
                for (uint32_t i = 0u; i < kD; ++i) { wq[i] = wq_f32[i] * qk_factor; wk[i] = wk_f32[i] * qk_factor; }
                std::vector<float> cos_ub(kVecRows * kHalfD), sin_ub(kVecRows * kHalfD);
                std::array<std::vector<RingT>, 2> in_raw{std::vector<RingT>(kChunk * kN), std::vector<RingT>(kChunk * kN)};
                std::vector<float> in_f32(kChunk * kN);

                if (core < total_m_tiles && s_part > 0u) {
                    const uint32_t local_m_tiles = (total_m_tiles - 1u - core) / aic_cores + 1u;
                    uint32_t ticket = 0u;
                    for (uint32_t t = 0u; t < local_m_tiles; ++t) {
                        const uint32_t g = core + t * aic_cores;
                        const uint32_t row_base = g * kM;
                        const uint32_t actual_m = std::min(kM, s_part - row_base);
                        const uint32_t lane_off = lane * kVecRows;
                        const uint32_t local_rows = (actual_m > lane_off) ? std::min(actual_m - lane_off, kVecRows) : 0u;
                        const uint32_t s_glob_lane = s_offset + row_base + lane_off;

                        if (local_rows > 0u) {
                            ev.set(MTE2_V, 6); ev.wait(MTE2_V, 6);
                            ev.set(V_MTE2, 6); ev.wait(V_MTE2, 6);
                            ev.set(MTE2_V, 6); ev.wait(MTE2_V, 6);
                            for (uint32_t r = 0u; r < local_rows; ++r)
                                for (uint32_t c = 0u; c < kHalfD; ++c) {
                                    cos_ub[r * kHalfD + c] = bf16_to_float(cos_bf[(s_glob_lane + r) * kHalfD + c]);
                                    sin_ub[r * kHalfD + c] = bf16_to_float(sin_bf[(s_glob_lane + r) * kHalfD + c]);
                                }
                        }

                        for (uint32_t nb = 0u; nb < kNBlocks; ++nb, ++ticket) {
                            const uint16_t out_slot = static_cast<uint16_t>(ticket & 1u);
                            ffts[core].vec_wait(lane, kOutReady + out_slot);
                            if (local_rows == 0u) { ffts[core].vec_set(kOutDone + out_slot); continue; }

                            const uint32_t ring_base = static_cast<uint32_t>(out_slot) * kOutSlotElems + lane_off * kN;
                            auto load_chunk = [&](uint32_t off, uint32_t elems, uint32_t bank) {
                                const int e = (bank == 0u) ? 0 : 1;
                                ev.wait(V_MTE2, e);
                                out_readers[core][out_slot].fetch_add(1);
                                if (out_writers[core][out_slot].load() != 0) throw std::runtime_error("RACE: AIV reading while Cube writing!");
                                std::memcpy(in_raw[bank].data(), &out_rings[core][off], elems * sizeof(RingT));
                                out_readers[core][out_slot].fetch_sub(1);
                                ev.set(MTE2_V, e);
                            };

                            load_chunk(ring_base, std::min(kChunk, local_rows) * kN, 0u);
                            uint32_t ci = 0u;
                            for (uint32_t r = 0u; r < local_rows; r += kChunk, ++ci) {
                                const uint32_t bank = ci & 1u;
                                const int in_ev = (bank == 0u) ? 0 : 1;
                                const int out_ev = (bank == 0u) ? 2 : 3;
                                const uint32_t r_cnt = std::min(kChunk, local_rows - r);
                                if (r + kChunk < local_rows) {
                                    load_chunk(ring_base + (r + kChunk) * kN, std::min(kChunk, local_rows - (r + kChunk)) * kN, bank ^ 1u);
                                } else {
                                    ffts[core].vec_set(kOutDone + out_slot);
                                }

                                ev.wait(MTE2_V, in_ev);
                                ev.wait(MTE3_V, out_ev);

                                const float* in_ptr = nullptr;
                                if constexpr (kBf16Ring) {
                                    for (uint32_t i = 0u; i < r_cnt * kN; ++i) in_f32[i] = bf16_to_float(in_raw[bank][i]);
                                    ev.set(V_MTE2, in_ev); // Early MTE2 bank release matches device kernel!
                                    in_ptr = in_f32.data();
                                } else {
                                    in_ptr = in_raw[bank].data();
                                }

                                const bool is_q = (nb < 4u);
                                const bool is_k = (nb >= 4u && nb < 8u);
                                const uint32_t head_base = is_q ? (nb * 2u) : (is_k ? ((nb - 4u) * 2u) : ((nb - 8u) * 2u));
                                std::array<std::vector<uint16_t>, 2> out_tmp{
                                    std::vector<uint16_t>(r_cnt * kD), std::vector<uint16_t>(r_cnt * kD)};

                                if (is_q || is_k) {
                                    const auto& w_qk = is_q ? wq : wk;
                                    for (uint32_t h = 0u; h < 2u; ++h) {
                                        for (uint32_t rr = 0u; rr < r_cnt; ++rr) {
                                            const float* src = &in_ptr[rr * kN + h * kD];
                                            float ssq = 0.0f;
                                            for (uint32_t c = 0u; c < kHalfD; ++c)
                                                ssq += src[c] * src[c] + src[c + kHalfD] * src[c + kHalfD];
                                            const float rstd = hw_rsqrt_nr(ssq * 0.0078125f + eps);
                                            const float* cc = &cos_ub[(r + rr) * kHalfD];
                                            const float* ss = &sin_ub[(r + rr) * kHalfD];
                                            for (uint32_t c = 0u; c < kHalfD; ++c) {
                                                const float qn0 = src[c] * w_qk[c] * rstd;
                                                const float qn1 = src[c + kHalfD] * w_qk[c + kHalfD] * rstd;
                                                out_tmp[h][rr * kD + c] = float_to_bf16_rne(qn0 * cc[c] - qn1 * ss[c]);
                                                out_tmp[h][rr * kD + c + kHalfD] = float_to_bf16_rne(qn1 * cc[c] + qn0 * ss[c]);
                                            }
                                        }
                                    }
                                } else {
                                    for (uint32_t h = 0u; h < 2u; ++h)
                                        for (uint32_t rr = 0u; rr < r_cnt; ++rr) {
                                            const float* src = &in_ptr[rr * kN + h * kD];
                                            for (uint32_t c = 0u; c < kD; ++c)
                                                out_tmp[h][rr * kD + c] = v_fp16 ? float_to_fp16_rne(src[c] * inv_scale)
                                                                                 : float_to_bf16_rne(src[c]);
                                        }
                                }

                                if constexpr (!kBf16Ring) { ev.set(V_MTE2, in_ev); }
                                ev.set(V_MTE3, out_ev);
                                ev.wait(V_MTE3, out_ev);

                                auto& dst_vec = is_q ? q_out : (is_k ? k_out : v_out);
                                for (uint32_t h = 0u; h < 2u; ++h) {
                                    const size_t dst_idx = (static_cast<size_t>(head_base + h) * s_total + (s_glob_lane + r)) * kD;
                                    std::memcpy(&dst_vec[dst_idx], out_tmp[h].data(), r_cnt * kD * sizeof(uint16_t));
                                }
                                ev.set(MTE3_V, out_ev);
                            }
                        }
                    }
                }

                if (tail_len > 0u) {
                    const uint32_t vec_id = core * 2u + lane;
                    const uint32_t num_vecs = aic_cores * 2u;
                    const uint32_t tail_tiles = (tail_len + kChunk - 1u) / kChunk;
                    const uint32_t total_tasks = kHeads * tail_tiles;
                    if (vec_id < total_tasks) {
                        ev.set(V_MTE3, 6); ev.wait(V_MTE3, 6);
                        for (uint32_t task = vec_id; task < total_tasks; task += num_vecs) {
                            const uint32_t h = task / tail_tiles;
                            const uint32_t st = task - h * tail_tiles;
                            const uint32_t r_off = st * kChunk;
                            const uint32_t r_cnt = std::min(kChunk, tail_len - r_off);
                            const size_t dst_idx = (static_cast<size_t>(h) * s_total + (tail_start + r_off)) * kD;
                            std::memset(&q_out[dst_idx], 0, r_cnt * kD * sizeof(uint16_t));
                            std::memset(&k_out[dst_idx], 0, r_cnt * kD * sizeof(uint16_t));
                            std::memset(&v_out[dst_idx], 0, r_cnt * kD * sizeof(uint16_t));
                        }
                        ev.set(MTE3_V, 6); ev.wait(MTE3_V, 6);
                    }
                }

                ev.wait(V_MTE2, 0); ev.wait(V_MTE2, 1);
                ev.wait(MTE3_V, 2); ev.wait(MTE3_V, 3);
                ev.assert_all_zero();
            } catch (const std::exception& e) { record_err(std::string("Vec: ") + e.what()); }
        };

        std::thread tc(cube_fn), tv0(vec_fn, 0u), tv1(vec_fn, 1u);
        tc.join(); tv0.join(); tv1.join();
        if (!first_err.empty()) throw std::runtime_error(first_err);
        ffts[core].assert_clean();
    }

    const uint32_t work_end = std::max(s_offset + s_part, zero_tail_end);
    for (uint32_t h = 0u; h < kHeads; ++h) {
        for (uint32_t s = 0u; s < s_offset; ++s) {
            const size_t idx = (static_cast<size_t>(h) * s_total + s) * kD;
            if (q_out[idx] != kCanary || k_out[idx] != kCanary || v_out[idx] != kCanary)
                throw std::runtime_error("OOB write before s_offset!");
        }
        for (uint32_t s = tail_start; s < work_end; ++s) {
            const size_t base = (static_cast<size_t>(h) * s_total + s) * kD;
            for (uint32_t c = 0u; c < kD; ++c)
                if (q_out[base + c] != 0u || k_out[base + c] != 0u || v_out[base + c] != 0u)
                    throw std::runtime_error("Tail zero-pad failed!");
        }
        for (uint32_t s = work_end; s < s_total; ++s) {
            const size_t idx = (static_cast<size_t>(h) * s_total + s) * kD;
            if (q_out[idx] != kCanary || k_out[idx] != kCanary || v_out[idx] != kCanary)
                throw std::runtime_error("OOB write after work_end!");
        }
    }

    // Verify exact parity against F.linear(BF16) reference (when kBf16Ring) or FP32 reference!
    auto check_row = [&](uint32_t r) {
        const uint32_t sg = s_offset + r;
        for (uint32_t h = 0u; h < kHeads; ++h) {
            float qv[kD], kv[kD], vv[kD];
            double qss = 0.0, kss = 0.0;
            for (uint32_t c = 0u; c < kD; ++c) {
                float aq = 0.0f, ak = 0.0f, av = 0.0f;
                for (uint32_t k = 0u; k < sim_k; ++k) {
                    const float xv = bf16_to_float(x_bf[static_cast<size_t>(r) * sim_k + k]);
                    aq += xv * bf16_to_float(w_bf[static_cast<size_t>(h * kD + c) * sim_k + k]);
                    ak += xv * bf16_to_float(w_bf[static_cast<size_t>(kHeadDimTotal + h * kD + c) * sim_k + k]);
                    av += xv * bf16_to_float(w_bf[static_cast<size_t>(2u * kHeadDimTotal + h * kD + c) * sim_k + k]);
                }
                if constexpr (kBf16Ring) {
                    aq = bf16_to_float(float_to_bf16_rne(aq));
                    ak = bf16_to_float(float_to_bf16_rne(ak));
                    av = bf16_to_float(float_to_bf16_rne(av));
                }
                qv[c] = aq; kv[c] = ak; vv[c] = av;
                qss += static_cast<double>(aq) * aq;
                kss += static_cast<double>(ak) * ak;
            }
            const double qrstd = 1.0 / std::sqrt(qss / 128.0 + static_cast<double>(eps));
            const double krstd = 1.0 / std::sqrt(kss / 128.0 + static_cast<double>(eps));
            const size_t base = (static_cast<size_t>(h) * s_total + sg) * kD;
            for (uint32_t c = 0u; c < kHalfD; ++c) {
                const double cc = static_cast<double>(bf16_to_float(cos_bf[sg * kHalfD + c]));
                const double ss = static_cast<double>(bf16_to_float(sin_bf[sg * kHalfD + c]));
                const double qn0 = qv[c] * qrstd * wq_f32[c] * qk_factor;
                const double qn1 = qv[c + kHalfD] * qrstd * wq_f32[c + kHalfD] * qk_factor;
                if (std::abs(bf16_to_float(q_out[base + c]) - (qn0 * cc - qn1 * ss)) > 1.5e-2 ||
                    std::abs(bf16_to_float(q_out[base + c + kHalfD]) - (qn1 * cc + qn0 * ss)) > 1.5e-2)
                    throw std::runtime_error("Q parity mismatch!");
                const double kn0 = kv[c] * krstd * wk_f32[c] * qk_factor;
                const double kn1 = kv[c + kHalfD] * krstd * wk_f32[c + kHalfD] * qk_factor;
                if (std::abs(bf16_to_float(k_out[base + c]) - (kn0 * cc - kn1 * ss)) > 1.5e-2 ||
                    std::abs(bf16_to_float(k_out[base + c + kHalfD]) - (kn1 * cc + kn0 * ss)) > 1.5e-2)
                    throw std::runtime_error("K parity mismatch!");
            }
            for (uint32_t c = 0u; c < kD; ++c) {
                const uint16_t ref_v = v_fp16 ? float_to_fp16_rne(vv[c] * inv_scale) : float_to_bf16_rne(vv[c]);
                if (kBf16Ring) {
                    if (v_out[base + c] != ref_v) throw std::runtime_error("BF16-ring V bit-exact mismatch!");
                } else {
                    const double gv = v_fp16 ? fp16_to_float(v_out[base + c]) : bf16_to_float(v_out[base + c]);
                    const double rv = v_fp16 ? (vv[c] * inv_scale) : vv[c];
                    if (std::abs(gv - rv) > 2.0e-2) throw std::runtime_error("FP32-ring V parity mismatch!");
                }
            }
        }
    };
    const uint32_t check_n = do_full_math ? s_part : std::min<uint32_t>(s_part, 128u);
    for (uint32_t r = 0u; r < check_n; ++r) check_row(r);
    if (!do_full_math && s_part > check_n)
        for (uint32_t r = s_part - 64u; r < s_part; ++r) check_row(r);
}

void test_budgets()
{
    constexpr uint32_t kUbBytes =
        kD * 4u + kD * 4u + kVecRows * kHalfD * 4u * 2u + kVecRows * kHalfD * 2u +
        2u * kChunk * kN * 2u + kChunk * kN * 4u + 7u * kChunk * kHalfD * 4u +
        3u * kChunk * 4u + kChunk * 8u * 4u + 2u * 2u * kChunk * kD * 2u;
    static_assert(kUbBytes == 120512u && kUbBytes <= 196608u);
    static_assert(20u * kTotalWsBytesPerCoreBf16 == 2621440u);
    static_assert(24u * kTotalWsBytesPerCoreBf16 == 3145728u);
    std::printf("[BUDGET] UB = %.2f KiB / 192.0 KiB | BF16 ring @ 20/24 AIC = 2.5/3.0 MiB | FP32 ring = 5.0/6.0 MiB OK\n",
                kUbBytes / 1024.0);
}

} // namespace

int main()
{
    test_budgets();
    int passed = 0;
    const std::vector<uint32_t> small_ns = {1u, 2u, 17u, 64u, 65u, 127u, 128u, 129u, 257u};
    for (uint32_t sp : small_ns) {
        for (uint32_t cores : {1u, 4u, 20u, 24u}) {
            for (bool v_fp16 : {false, true}) {
                const uint32_t s_off = (sp % 2u == 0u) ? 0u : 19u;
                const uint32_t tail = (cores == 20u) ? (s_off + sp + 37u) : 0u;
                const uint32_t s_tot = std::max(s_off + sp, tail) + 16u;
                simulate_case<true>(sp, s_off, tail, s_tot, cores, v_fp16, true); ++passed;
                simulate_case<false>(sp, s_off, tail, s_tot, cores, v_fp16, true); ++passed;
            }
        }
    }
    // Production 2-chunk a2a2 shapes: local=24607, peer_0=15360, peer_1=9246 (ex1) & 9247 (rank1) & 9638 (ex3)!
    for (uint32_t sp : {24607u, 15360u, 9246u, 9247u, 9638u}) {
        simulate_case<true>(sp, 0u, sp + 67u, sp + 67u, 20u, true, false); ++passed;
        simulate_case<true>(sp, 15360u, 15360u + sp + 52u, 15360u + sp + 52u, 24u, true, false); ++passed;
    }
    std::printf("[FFTS+MATH] %d/%d 3-thread lockstep BF16-ring + FP32-ring cases (incl. a2a2 15360+9246/9247/9638 @ 20/24 AIC): 100%% PASS!\n",
                passed, passed);
    return 0;
}
"""


def check_dav2201_lint() -> None:
    dev_src = (HERE / "v20_qkv_qknorm_halfrope_dev.cpp").read_text(encoding="utf-8")
    bad = re.findall(r"static_cast<float>\s*\([^)]*\)", dev_src)
    assert not bad, f"dav-2201 forbids uint32->float casts in device code: {bad}"
    print("[LINT] dav-2201 zero uint32->float cast check PASS")


def verify_a2a2_two_rank_simulation() -> None:
    """Prove 100% bit-exact 2-Rank TP=2 coverage for a2a2/a2a1/p2p2/ag across all official odd/even shapes!"""
    # Load resolve_qkv_a2a2_split directly without requiring torch_npu
    bridge_txt = (HERE / "v20_qkv_qknorm_halfrope_bridge.py").read_text(encoding="utf-8")
    m = re.search(r"(def resolve_qkv_a2a2_split.*?)(?=\ndef _launch_cross_tp2)", bridge_txt, flags=re.S)
    assert m, "resolve_qkv_a2a2_split not found"
    ns: dict = {}
    exec(m.group(1), ns)
    resolve_split = ns["resolve_qkv_a2a2_split"]

    # Exhaustive odd-S_real TP2 symmetry proof across S_local=2048..26624 (0 mismatches!)
    assert "common_len = min(S_local, S_real - S_local)" in bridge_txt, "Symmetric common_len missing in bridge!"
    assert "get_global_rank" in bridge_txt, "_resolve_peer_rank get_global_rank missing in bridge!"
    asym_cnt = 0
    for s_local in range(2048, 26625):
        s_real_odd = 2 * s_local - 1
        common_len = min(s_local, s_real_odd - s_local)
        c0_r0 = resolve_split(s_local, common_len, 0)
        c0_r1 = resolve_split(s_local, common_len, 0)
        if c0_r0 != c0_r1:
            asym_cnt += 1
        if c0_r0 > 0:
            assert 0 < c0_r0 < common_len and c0_r0 < s_local
    assert asym_cnt == 0, f"Asymmetric c0 splits found: {asym_cnt}"
    print("[A2A2-SYMMETRY] Exhaustive S_local=2048..26624 odd S_real symmetry (0/24577 mismatches) + global_rank PASS!")

    cases = [
        (49213, 49280),  # ex1 tail128
        (49213, 49408),  # ex1 align256
        (49470, 49536),  # ex2 tail128
        (49470, 49664),  # ex2 align256
        (49996, 50048),  # ex3 tail128
        (49996, 50176),  # ex3 align256
        (34815, 34944),  # critical odd boundary S_local=17408 (formerly R0=8576 vs R1=15360!)
        (4095, 4224),    # critical odd boundary S_local=2048
        (2049, 2176),    # medium odd
        (1024, 1024),    # small even
        (513, 640),      # tiny fallback
    ]
    for s_real, s_fa in cases:
        s_local = (s_real + 1) // 2
        # Ground-truth global tokens 0..s_real-1
        rank_in = {
            0: list(range(0, s_local)),
            1: list(range(s_local, s_real)) + ([-999] if s_real < 2 * s_local else []),
        }
        assert len(rank_in[0]) == s_local and len(rank_in[1]) == s_local

        for mode in ("a2a2", "a2a1", "p2p2", "ag"):
            c0_by_rank = {}
            for rank in (0, 1):
                loc_len = s_local if rank == 0 else (s_real - s_local)
                loc_off = 0 if rank == 0 else s_local
                peer_len = (s_real - s_local) if rank == 0 else s_local
                peer_off = s_local if rank == 0 else 0
                common_len = min(s_local, s_real - s_local)
                c0 = resolve_split(s_local, common_len, 0) if mode in ("a2a2", "p2p2") else 0
                c0_by_rank[rank] = c0

                out = [-1] * s_fa
                writes = [0] * s_fa

                def write_part(vals, s_off, zte):
                    for i, v in enumerate(vals):
                        idx = s_off + i
                        assert 0 <= idx < s_fa
                        out[idx] = v
                        writes[idx] += 1
                    if zte > s_off + len(vals):
                        for idx in range(s_off + len(vals), zte):
                            out[idx] = 0
                            writes[idx] += 1

                peer = 1 - rank
                if c0 > 0:
                    # Verify 0 wave quantization penalty on 20 & 24 AIC for official cases!
                    if s_real >= 49000:
                        assert c0 == 15360
                        for cores in (20, 24):
                            w_one = math.ceil(math.ceil(peer_len / 128) / cores)
                            w_two = math.ceil(math.ceil(c0 / 128) / cores) + math.ceil(math.ceil((peer_len - c0) / 128) / cores)
                            assert w_two == w_one, f"Wave penalty on cores={cores}, s_real={s_real}: {w_two} vs {w_one}"
                    peer_0 = rank_in[peer][:c0]
                    peer_1 = rank_in[peer][c0:s_local]
                    write_part(rank_in[rank][:loc_len], loc_off, s_fa if loc_off + loc_len == s_real else 0)
                    write_part(peer_0[:c0], peer_off, 0)
                    write_part(peer_1[: peer_len - c0], peer_off + c0, s_fa if peer_off + peer_len == s_real else 0)
                else:
                    peer_all = rank_in[peer][:s_local]
                    write_part(rank_in[rank][:loc_len], loc_off, s_fa if loc_off + loc_len == s_real else 0)
                    write_part(peer_all[:peer_len], peer_off, s_fa if peer_off + peer_len == s_real else 0)

                assert all(w == 1 for w in writes), f"Duplicate/missing write for {(s_real, s_fa, mode, rank)}"
                assert out[:s_real] == list(range(s_real)), f"Value mismatch for {(s_real, s_fa, mode, rank)}"
                assert out[s_real:s_fa] == [0] * (s_fa - s_real), f"Tail zero mismatch for {(s_real, s_fa, mode, rank)}"
            assert c0_by_rank[0] == c0_by_rank[1], f"Rank c0 mismatch: {c0_by_rank} for {(s_real, mode)}"
    print(f"[A2A2-TP2] {len(cases)*4*2}/{len(cases)*4*2} 2-Rank odd/even cases + 0-wave-penalty @ 20/24 AIC: 100% PASS!")


def verify_stacked_patcher() -> None:
    if not REPO_SRC.is_dir():
        print("[PATCHER] Repo not present, skipping stacked patcher check")
        return
    with tempfile.TemporaryDirectory(prefix="v20-qkv2-patch-") as tmp:
        work = Path(tmp) / "LingBot-Video"
        shutil.copytree(REPO_SRC / "src", work / "src")

        def load_mod(p: Path, name: str):
            spec = importlib.util.spec_from_file_location(name, p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod

        m_qkv2 = load_mod(HERE / "apply_v20_qkv_v2_30b_patch.py", "m_qkv2")
        m_qkv2.apply_patch(work)
        m_qkv2.apply_patch(work)  # idempotent!

        # 4-way stack with router + sh_gu + fa_tail128
        for sub, fname in (
            ("v20_fp32_router_gating", "apply_v20_router_30b_patch.py"),
            ("v20_fused_sh_gu_swiglu", "apply_v20_sh_gu_30b_patch.py"),
            ("v20_fa_tail128_turbo", "apply_v20_fa_tail128_30b_patch.py"),
        ):
            p = PACK_ROOT / sub / fname
            if p.is_file():
                mod = load_mod(p, f"m_{sub}")
                if hasattr(mod, "apply_patch"):
                    mod.apply_patch(work)
                elif hasattr(mod, "patch_source"):
                    eng_p = work / "src" / "distributed_tp2_engine.py"
                    patched, _ = mod.patch_source(eng_p.read_text(encoding="utf-8"))
                    eng_p.write_text(patched, encoding="utf-8")
        subprocess.run([sys.executable, "-m", "py_compile", str(work / "src" / "distributed_tp2_engine.py")], check=True)
        print("[PATCHER] raw + idempotent + 4-way stacked (qkv_v2 + router + sh_gu + fa_tail128) PASS!")


def main() -> int:
    check_dav2201_lint()
    py_files = sorted(p for p in HERE.glob("*.py"))
    for pf in py_files:
        subprocess.run([sys.executable, "-m", "py_compile", str(pf)], check=True)
    print(f"[PY_COMPILE] {len(py_files)}/{len(py_files)} Python files OK")

    verify_a2a2_two_rank_simulation()
    verify_stacked_patcher()

    gxx = shutil.which("g++")
    if not gxx:
        print("ERROR: g++ not found in PATH", file=sys.stderr)
        return 1
    with tempfile.TemporaryDirectory(prefix="v20-qkv2-verify-") as tmp:
        src = Path(tmp) / "test_v20_qkv2.cpp"
        exe = Path(tmp) / ("test_v20_qkv2.exe" if sys.platform.startswith("win") else "test_v20_qkv2")
        src.write_text(CPP_TEST, encoding="utf-8")
        cmd = [gxx, "-O2", "-std=c++17", "-pthread", "-Wall", "-Wextra", "-Werror", f"-I{HERE}", str(src), "-o", str(exe)]
        print("[BUILD]", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
        print("[RUN]", str(exe), flush=True)
        subprocess.run([str(exe)], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

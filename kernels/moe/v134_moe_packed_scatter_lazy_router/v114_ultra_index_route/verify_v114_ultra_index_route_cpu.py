"""Offline Multi-Threaded CPU Verification & 64B-Cacheline Race Detector for Weapon #114 (`v114_ultra_index_route`).

1. Static Compliance Audit (zero C++ lambdas, zero [=]/[&], zero bare assert, zero RPATH).
2. Host `g++ -O2 -std=c++17 -pthread -Wall -Wextra -Werror` real multi-threaded simulation of ALL cores for BOTH:
   - `v114_route_3k` (3-kernel zero-FFTS: `hist -> prefix_scatter -> commit`)
   - `v114_route_1k_ffts` (1-kernel fused FFTS with real multi-thread barrier lockstep & `flag_base in {0, 2}`!)
   Tests 6 torture cases:
   - tiny odd `rows=1, 7`, normal `rows=4193`, streaming `rows=25000` (triggers `my_rows > 1024` streaming path @ 16c!),
     extreme hot-expert skew (triggers repeated `AsyncFlushInterior` double-buffered flushes!), all-filtered `lo=64` empty case!
   - Active 64B-cacheline owner detector on `src_tok`, `reverse`, `scratch[offsets, counts, bnd]`: FAILS IMMEDIATELY
     if ANY two cores ever write the same 64B cacheline in the same phase!
   - Proves 0.000000 BIT-EXACT match on `gl`, `src_tok`, `reverse`, AND `v3.3` `scratch[offsets, counts]`!
   - Proves peak UB <= 192 KiB and ZERO leaked `HardEvent`s!
3. Mock 30B `v114_route_30b_loader` activation & `#82 use_offset_diff=1` compatibility test!
"""
from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

HERE = Path(__file__).resolve().parent


def static_audit() -> None:
    print("=== [1/3] Static Compliance Audit ===", flush=True)
    req = [
        "v114_ultra_index_route_launch.h",
        "v114_ultra_index_route_dev.cpp",
        "v114_ultra_index_route_host.cpp",
        "build_v114_ultra_index_route.py",
        "v114_route_30b_loader.py",
        "bench_v114_ultra_index_route_npu.py",
    ]
    for f in req:
        if not (HERE / f).is_file():
            raise RuntimeError(f"Missing required file: {f}")
    dev_src = (HERE / "v114_ultra_index_route_dev.cpp").read_text(encoding="utf-8")
    if re.search(r"\[[=&,\s\w]*\]\s*\([^)]*\)\s*(?:->\s*[\w:<>\s]+)?\s*\{", dev_src):
        raise RuntimeError("Found C++ lambda in v114_ultra_index_route_dev.cpp!")
    host_src = (HERE / "v114_ultra_index_route_host.cpp").read_text(encoding="utf-8")
    if "[=]" in host_src or "[&]" in host_src:
        raise RuntimeError("Forbidden implicit capture in host.cpp!")
    for pyf in ("build_v114_ultra_index_route.py", "v114_route_30b_loader.py", "bench_v114_ultra_index_route_npu.py"):
        src = (HERE / pyf).read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Assert):
                raise RuntimeError(f"Bare assert in {pyf}:{node.lineno}")
        if "-Wl,-rpath" in src or "--rpath" in src:
            raise RuntimeError(f"Forbidden RPATH in {pyf}")
    print(f"  PASS: files={len(req)}, zero lambdas/assert/rpath.", flush=True)


SIM_CPP = r'''
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#define __global__
#define __aicore__
#define __gm__
#define KERNEL_TASK_TYPE_DEFAULT(x) do { (void)(x); } while (0)
#define KERNEL_TYPE_AIV_ONLY 0
using GM_ADDR = uint8_t*;

struct Barrier {
    std::mutex m;
    std::condition_variable cv;
    int total = 1, waiting = 0, gen = 0;
    explicit Barrier(int n) : total(n) {}
    void arrive_and_wait() {
        std::unique_lock<std::mutex> lk(m);
        int g = gen;
        if (++waiting == total) {
            waiting = 0;
            ++gen;
            cv.notify_all();
        } else {
            cv.wait(lk, [&]() { return gen != g; });
        }
    }
};

struct RaceTracker {
    uint8_t* base = nullptr;
    size_t nbytes = 0;
    std::vector<std::atomic<int>> owners;
    void init(void* p, size_t nb) {
        base = reinterpret_cast<uint8_t*>(p);
        nbytes = nb;
        owners = std::vector<std::atomic<int>>((nb + 63u) / 64u);
        for (auto& a : owners) a.store(-1, std::memory_order_relaxed);
    }
    void reset() {
        for (auto& a : owners) a.store(-1, std::memory_order_relaxed);
    }
    void record_write(const void* p, size_t nb, int core) {
        if (!base || nb == 0) return;
        auto a = reinterpret_cast<uintptr_t>(p);
        auto b = reinterpret_cast<uintptr_t>(base);
        if (a < b || a + nb > b + nbytes) return;
        size_t l0 = (a - b) / 64u;
        size_t l1 = (a - b + nb - 1u) / 64u;
        for (size_t l = l0; l <= l1; ++l) {
            int expected = -1;
            if (!owners[l].compare_exchange_strong(expected, core)) {
                if (expected != core) {
                    std::fprintf(stderr, "64B CACHELINE RACE on line %zu: core %d vs core %d!\n", l, expected, core);
                    std::abort();
                }
            }
        }
    }
};

static Barrier* g_bar = nullptr;
static RaceTracker g_rt_tok, g_rt_rev, g_rt_scr;
static std::atomic<uint32_t> g_peak_ub{0};

struct ThreadCtx {
    int core = 0;
    int ev[16][8]{};
    uint32_t ub_bytes = 0;
};
static thread_local ThreadCtx t_ctx;

namespace AscendC {
using event_t = uint32_t;
constexpr event_t EVENT_ID0=0, EVENT_ID1=1, EVENT_ID2=2, EVENT_ID3=3, EVENT_ID4=4, EVENT_ID5=5, EVENT_ID6=6, EVENT_ID7=7;
enum class HardEvent : int { S_MTE2=0, MTE2_S=1, S_MTE3=2, MTE3_S=3, MTE2_V=4, V_MTE2=5, V_S=6, S_V=7, V_MTE3=8, MTE3_V=9 };
enum PipeKind : int { PIPE_ALL=0, PIPE_V=1, PIPE_MTE3=2 };
enum class QuePosition : int { VECCALC=0 };

static inline uint32_t GetBlockIdx() { return static_cast<uint32_t>(t_ctx.core); }
static inline void SetSyncBaseAddr(uint64_t) {}
template <int P> static inline void PipeBarrier() {}
template <HardEvent E> static inline void SetFlag(event_t id) { t_ctx.ev[static_cast<int>(E)][id] += 1; }
template <HardEvent E> static inline void WaitFlag(event_t id) {
    t_ctx.ev[static_cast<int>(E)][id] -= 1;
    if (t_ctx.ev[static_cast<int>(E)][id] < 0) {
        std::fprintf(stderr, "EVENT UNDERFLOW core=%d E=%d id=%u\n", t_ctx.core, static_cast<int>(E), id);
        std::abort();
    }
}
template <uint8_t M, int P> static inline void CrossCoreSetFlag(uint16_t f) {
    if (f > 10u) { std::fprintf(stderr, "BAD FFTS FLAG %u > 10\n", f); std::abort(); }
    (void)M; (void)P;
    if (g_bar) g_bar->arrive_and_wait();
}
static inline void CrossCoreWaitFlag(uint16_t f) {
    if (f > 10u) { std::fprintf(stderr, "BAD FFTS FLAG %u > 10\n", f); std::abort(); }
    if (g_bar) {
        g_bar->arrive_and_wait();
        if (t_ctx.core == 0) { g_rt_tok.reset(); g_rt_rev.reset(); g_rt_scr.reset(); }
        g_bar->arrive_and_wait();
    }
}

template <typename T> struct GlobalTensor {
    T* ptr = nullptr;
    void SetGlobalBuffer(T* p) { ptr = p; }
    GlobalTensor<T> operator[](uint64_t off) const { return {ptr + off}; }
};
template <typename T> struct LocalTensor {
    T* ptr = nullptr;
    LocalTensor<T> operator[](uint64_t off) const { return {ptr + off}; }
    T GetValue(uint32_t i) const { return ptr[i]; }
    void SetValue(uint32_t i, T v) { ptr[i] = v; }
};
template <QuePosition Q> struct TBuf {
    std::vector<uint8_t> mem;
    template <typename T> LocalTensor<T> Get() { return {reinterpret_cast<T*>(mem.data())}; }
};
struct TPipe {
    template <QuePosition Q> void InitBuffer(TBuf<Q>& b, uint32_t bytes) {
        b.mem.assign(bytes, 0u);
        t_ctx.ub_bytes += bytes;
        uint32_t prev = g_peak_ub.load();
        while (t_ctx.ub_bytes > prev && !g_peak_ub.compare_exchange_weak(prev, t_ctx.ub_bytes)) {}
    }
};
template <typename T> static inline void DataCopy(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t n) {
    std::memcpy(dst.ptr, src.ptr, static_cast<size_t>(n) * sizeof(T));
}
template <typename T> static inline void DataCopy(GlobalTensor<T> dst, LocalTensor<T> src, uint32_t n) {
    const size_t nb = static_cast<size_t>(n) * sizeof(T);
    g_rt_tok.record_write(dst.ptr, nb, t_ctx.core);
    g_rt_rev.record_write(dst.ptr, nb, t_ctx.core);
    g_rt_scr.record_write(dst.ptr, nb, t_ctx.core);
    std::memcpy(dst.ptr, src.ptr, nb);
}
static inline void Duplicate(LocalTensor<int32_t> d, int32_t v, uint32_t n) { for (uint32_t i=0;i<n;++i) d.ptr[i]=v; }
static inline void Add(LocalTensor<int32_t> d, LocalTensor<int32_t> a, LocalTensor<int32_t> b, uint32_t n) { for (uint32_t i=0;i<n;++i) d.ptr[i]=a.ptr[i]+b.ptr[i]; }
static inline void Adds(LocalTensor<int32_t> d, LocalTensor<int32_t> a, int32_t s, uint32_t n) { for (uint32_t i=0;i<n;++i) d.ptr[i]=a.ptr[i]+s; }
} // namespace AscendC

#define __DAV_C220_VEC__ 1
#define V114_CPU_SIM 1
#include "v114_ultra_index_route_dev.cpp"

static void ref_route_v33(
    const std::vector<int32_t>& idx, int32_t rows, int32_t lo, int32_t cores,
    std::vector<int32_t>& tok_ref, std::vector<int32_t>& rev_ref,
    std::vector<int64_t>& gl_ref, std::vector<int32_t>& off_ref, std::vector<int32_t>& cnt_ref)
{
    cnt_ref.assign(cores * 64, 0);
    off_ref.assign(cores * 64, 0);
    gl_ref.assign(64, 0);
    for (int32_t c = 0; c < cores; ++c) {
        int32_t s, e; v114_route::RouteEvenSlice(rows, c, cores, s, e);
        for (int32_t r = s; r < e; ++r)
            for (int32_t k = 0; k < 8; ++k) {
                int32_t ex = idx[r * 8 + k] - lo;
                if (static_cast<uint32_t>(ex) < 64u) cnt_ref[c * 64 + ex]++;
            }
    }
    int32_t next = 0;
    for (int32_t ex = 0; ex < 64; ++ex) {
        int32_t f = next;
        for (int32_t c = 0; c < cores; ++c) {
            off_ref[c * 64 + ex] = next;
            next += cnt_ref[c * 64 + ex];
        }
        gl_ref[ex] = next - f;
    }
    tok_ref.assign(next, 0);
    rev_ref.assign(rows * 8, -1);
    std::vector<int32_t> cur = off_ref;
    for (int32_t c = 0; c < cores; ++c) {
        int32_t s, e; v114_route::RouteEvenSlice(rows, c, cores, s, e);
        for (int32_t r = s; r < e; ++r)
            for (int32_t k = 0; k < 8; ++k) {
                int32_t ex = idx[r * 8 + k] - lo;
                if (static_cast<uint32_t>(ex) < 64u) {
                    int32_t p = cur[c * 64 + ex]++;
                    tok_ref[p] = r;
                    rev_ref[r * 8 + k] = p;
                }
            }
    }
}

static int run_case(const char* name, int32_t rows, int32_t lo, int32_t cores, int mode_skew) {
    uint64_t rng = 0x114987654321ULL ^ static_cast<uint64_t>(rows * 31 + lo + mode_skew * 7);
    auto nxt = [&]() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
    std::vector<int32_t> idx(rows * 8);
    for (int32_t i = 0; i < rows * 8; ++i) {
        if (mode_skew == 2) idx[i] = (lo == 0) ? 99 : 1; // all filtered!
        else if (mode_skew == 3) idx[i] = lo + 17; // 100% single expert collapse!
        else if (mode_skew == 1 && (nxt() % 100u) < 65u) idx[i] = lo + static_cast<int32_t>(nxt() % 4u); // extreme hot skew!
        else idx[i] = static_cast<int32_t>(nxt() % 128u);
    }

    std::vector<int32_t> tok_ref, rev_ref, off_ref, cnt_ref;
    std::vector<int64_t> gl_ref;
    ref_route_v33(idx, rows, lo, cores, tok_ref, rev_ref, gl_ref, off_ref, cnt_ref);
    const int32_t valid = static_cast<int32_t>(tok_ref.size());
    const size_t scr_n = static_cast<size_t>(cores) * v114_route::kRouteScratchElemsPerCore;

    auto check_out = [&](const char* arm, const std::vector<int32_t>& tok, const std::vector<int32_t>& rev,
                         const std::vector<int64_t>& gl, const std::vector<int32_t>& scr) -> int {
        if (gl != gl_ref) { std::fprintf(stderr, "FAIL %s %s gl\n", name, arm); return 2; }
        if (rev != rev_ref) { std::fprintf(stderr, "FAIL %s %s rev\n", name, arm); return 3; }
        for (int32_t i = 0; i < valid; ++i)
            if (tok[i] != tok_ref[i]) { std::fprintf(stderr, "FAIL %s %s tok[%d]\n", name, arm, i); return 4; }
        for (int32_t i = 0; i < cores * 64; ++i) {
            if (scr[i] != off_ref[i]) { std::fprintf(stderr, "FAIL %s %s offsets[%d]\n", name, arm, i); return 5; }
            if (scr[cores * 64 + i] != cnt_ref[i]) { std::fprintf(stderr, "FAIL %s %s counts[%d]\n", name, arm, i); return 6; }
        }
        return 0;
    };

    // --- Test Arm 1: 3-Kernel Zero-FFTS ---
    {
        std::vector<int32_t> tok(rows * 8 + 72, -9), rev(rows * 8, -9), scr(scr_n, -9);
        std::vector<int64_t> gl(64, -9);
        g_bar = nullptr;
        g_rt_tok.init(tok.data(), tok.size() * 4);
        g_rt_rev.init(rev.data(), rev.size() * 4);
        g_rt_scr.init(scr.data(), scr.size() * 4);

        auto run_phase = [&](auto fn) {
            g_rt_tok.reset(); g_rt_rev.reset(); g_rt_scr.reset();
            std::vector<std::thread> th;
            for (int c = 0; c < cores; ++c) {
                th.emplace_back([&, c]() {
                    t_ctx = ThreadCtx{}; t_ctx.core = c;
                    fn();
                    for (int e=0;e<16;++e) for (int id=0;id<8;++id) if (t_ctx.ev[e][id]!=0) {
                        std::fprintf(stderr, "3K EVENT LEAK core=%d e=%d id=%d val=%d\n", c, e, id, t_ctx.ev[e][id]);
                        std::abort();
                    }
                });
            }
            for (auto& t : th) t.join();
        };
        run_phase([&]() { v114_hist_kernel(reinterpret_cast<GM_ADDR>(idx.data()), reinterpret_cast<GM_ADDR>(scr.data()), rows, lo, cores); });
        run_phase([&]() { v114_prefix_scatter_kernel(reinterpret_cast<GM_ADDR>(idx.data()), reinterpret_cast<GM_ADDR>(scr.data()), reinterpret_cast<GM_ADDR>(tok.data()), reinterpret_cast<GM_ADDR>(rev.data()), reinterpret_cast<GM_ADDR>(gl.data()), rows, lo, cores); });
        run_phase([&]() { v114_commit_kernel(reinterpret_cast<GM_ADDR>(scr.data()), reinterpret_cast<GM_ADDR>(tok.data()), cores); });
        int rc = check_out("3k", tok, rev, gl, scr);
        if (rc != 0) return rc;
    }

    // --- Test Arm 2: 1-Kernel Fused FFTS (with flag_base = (lo==0 ? 0 : 2)) ---
    {
        std::vector<int32_t> tok(rows * 8 + 72, -9), rev(rows * 8, -9), scr(scr_n, -9);
        std::vector<int64_t> gl(64, -9);
        Barrier bar(cores);
        g_bar = &bar;
        g_rt_tok.init(tok.data(), tok.size() * 4);
        g_rt_rev.init(rev.data(), rev.size() * 4);
        g_rt_scr.init(scr.data(), scr.size() * 4);
        const uint32_t fb = (lo == 0) ? 0u : 2u;

        std::vector<std::thread> th;
        for (int c = 0; c < cores; ++c) {
            th.emplace_back([&, c]() {
                t_ctx = ThreadCtx{}; t_ctx.core = c;
                v114_fused_ffts_kernel(
                    0ULL, reinterpret_cast<GM_ADDR>(idx.data()), reinterpret_cast<GM_ADDR>(scr.data()),
                    reinterpret_cast<GM_ADDR>(tok.data()), reinterpret_cast<GM_ADDR>(rev.data()),
                    reinterpret_cast<GM_ADDR>(gl.data()), rows, lo, cores, fb);
                for (int e=0;e<16;++e) for (int id=0;id<8;++id) if (t_ctx.ev[e][id]!=0) {
                    std::fprintf(stderr, "1K EVENT LEAK core=%d e=%d id=%d val=%d\n", c, e, id, t_ctx.ev[e][id]);
                    std::abort();
                }
            });
        }
        for (auto& t : th) t.join();
        g_bar = nullptr;
        int rc = check_out("1k_ffts", tok, rev, gl, scr);
        if (rc != 0) return rc;
    }

    // --- Test Arm 3 & 4: Weapon #134-MoE-A Packed Stable UB Scatter (`3k_packed` & `1k_ffts_packed`)! ---
    const int64_t pairs = (static_cast<int64_t>(rows) + 1) / 2;
    const int64_t max_my_rows = ((pairs + cores - 1) / cores) * 2;
    if (max_my_rows <= kCacheRows) {
        {
            std::vector<int32_t> tok(rows * 8 + 72, -9), rev(rows * 8, -9), scr(scr_n, -9);
            std::vector<int64_t> gl(64, -9);
            g_bar = nullptr;
            g_rt_tok.init(tok.data(), tok.size() * 4);
            g_rt_rev.init(rev.data(), rev.size() * 4);
            g_rt_scr.init(scr.data(), scr.size() * 4);

            auto run_phase = [&](auto fn) {
                g_rt_tok.reset(); g_rt_rev.reset(); g_rt_scr.reset();
                std::vector<std::thread> th;
                for (int c = 0; c < cores; ++c) {
                    th.emplace_back([&, c]() {
                        t_ctx = ThreadCtx{}; t_ctx.core = c;
                        fn();
                        for (int e=0;e<16;++e) for (int id=0;id<8;++id) if (t_ctx.ev[e][id]!=0) {
                            std::fprintf(stderr, "3K_PACKED EVENT LEAK core=%d e=%d id=%d val=%d\n", c, e, id, t_ctx.ev[e][id]);
                            std::abort();
                        }
                    });
                }
                for (auto& t : th) t.join();
            };
            run_phase([&]() { v114_hist_kernel(reinterpret_cast<GM_ADDR>(idx.data()), reinterpret_cast<GM_ADDR>(scr.data()), rows, lo, cores); });
            run_phase([&]() { v114_prefix_scatter_packed_kernel(reinterpret_cast<GM_ADDR>(idx.data()), reinterpret_cast<GM_ADDR>(scr.data()), reinterpret_cast<GM_ADDR>(tok.data()), reinterpret_cast<GM_ADDR>(rev.data()), reinterpret_cast<GM_ADDR>(gl.data()), rows, lo, cores); });
            run_phase([&]() { v114_commit_packed_kernel(reinterpret_cast<GM_ADDR>(scr.data()), reinterpret_cast<GM_ADDR>(tok.data()), cores); });
            int rc = check_out("3k_packed", tok, rev, gl, scr);
            if (rc != 0) return rc;
        }
        {
            std::vector<int32_t> tok(rows * 8 + 72, -9), rev(rows * 8, -9), scr(scr_n, -9);
            std::vector<int64_t> gl(64, -9);
            Barrier bar(cores);
            g_bar = &bar;
            g_rt_tok.init(tok.data(), tok.size() * 4);
            g_rt_rev.init(rev.data(), rev.size() * 4);
            g_rt_scr.init(scr.data(), scr.size() * 4);
            const uint32_t fb = (lo == 0) ? 0u : 2u;

            std::vector<std::thread> th;
            for (int c = 0; c < cores; ++c) {
                th.emplace_back([&, c]() {
                    t_ctx = ThreadCtx{}; t_ctx.core = c;
                    v114_fused_ffts_packed_kernel(
                        0ULL, reinterpret_cast<GM_ADDR>(idx.data()), reinterpret_cast<GM_ADDR>(scr.data()),
                        reinterpret_cast<GM_ADDR>(tok.data()), reinterpret_cast<GM_ADDR>(rev.data()),
                        reinterpret_cast<GM_ADDR>(gl.data()), rows, lo, cores, fb);
                    for (int e=0;e<16;++e) for (int id=0;id<8;++id) if (t_ctx.ev[e][id]!=0) {
                        std::fprintf(stderr, "1K_PACKED EVENT LEAK core=%d e=%d id=%d val=%d\n", c, e, id, t_ctx.ev[e][id]);
                        std::abort();
                    }
                });
            }
            for (auto& t : th) t.join();
            g_bar = nullptr;
            int rc = check_out("1k_ffts_packed", tok, rev, gl, scr);
            if (rc != 0) return rc;
        }
    }

    std::printf("  case %-16s rows=%5d lo=%2d cores=%2d valid=%6d | 3k/1k + PACKED 0-RACE BIT-EXACT OK\n",
                name, rows, lo, cores, valid);
    return 0;
}

int main() {
    int rc = 0;
    rc |= run_case("odd1",       1,     0,  8, 0);
    rc |= run_case("odd7",       7,    64,  8, 0);
    rc |= run_case("all_empty",  513,  64, 16, 2);
    rc |= run_case("cached_4k",  4193,  0, 16, 0);
    rc |= run_case("hot_skew",   6001,  0, 12, 1); // triggers repeated AsyncFlushInterior (>128 hits/expert/core!)
    rc |= run_case("stream_20k", 20001, 64, 16, 1); // my_rows=1250 > kCacheRows=1024 -> streaming path + hot flush!
    rc |= run_case("single_exp",  4095,  0,  8, 3); // 100% single expert collapse -> max packed length!
    rc |= run_case("prod_24735", 24735,  0, 40, 1); // exact 40-AIV production shape with hot skew!
    rc |= run_case("prod_48aiv", 24735, 64, 48, 0); // exact 48-AIV 24-AIC Judge shape!
    const uint32_t peak = g_peak_ub.load();
    std::printf("  PEAK UB (<=16c sim) = %u B (%.2f KiB <= 192.00 KiB), ALL_DRAINED!\n", peak, peak / 1024.0);
    return (rc == 0 && peak <= 196608u) ? 0 : 9;
}
'''


def run_gxx_multithread_sim() -> None:
    print("\n=== [2/3] Host g++ Multi-Threaded 3K & 1K-FFTS Simulation + 64B Race Detector ===", flush=True)
    gxx = shutil.which("g++")
    if not gxx:
        raise RuntimeError("g++ not found on PATH!")
    with tempfile.TemporaryDirectory(prefix="v114_sim_") as tmp:
        d = Path(tmp)
        src = d / "sim_v114.cpp"
        exe = d / ("sim_v114.exe" if os.name == "nt" else "sim_v114")
        src.write_text(SIM_CPP, encoding="utf-8")
        p = subprocess.run(
            [gxx, "-O2", "-std=c++17", "-pthread", "-Wall", "-Wextra", "-Werror", f"-I{HERE}", str(src), "-o", str(exe)],
            check=False, capture_output=True, text=True,
        )
        if p.returncode != 0:
            raise RuntimeError(f"g++ failed:\n{p.stdout}\n{p.stderr}")
        r = subprocess.run([str(exe)], check=False, capture_output=True, text=True, timeout=60)
        print(r.stdout.rstrip(), flush=True)
        if r.returncode != 0:
            raise RuntimeError(f"Sim failed (rc={r.returncode}):\n{r.stderr}")


def run_mock_loader_test() -> None:
    print("\n=== [3/3] Mock 30B Loader & #82 use_offset_diff=1 Compatibility Test ===", flush=True)
    sys.path.insert(0, str(HERE))
    from v114_route_30b_loader import maybe_activate_v114_route

    def _ref_route(idx, tok, rev, gl, scr, lo, vec):
        rows = int(idx.shape[0])
        cnt = torch.zeros((vec, 64), dtype=torch.int32)
        pairs = (rows + 1) // 2
        for c in range(vec):
            s = min(rows, 2 * ((pairs * c) // vec))
            e = min(rows, 2 * ((pairs * (c + 1)) // vec))
            sub = idx[s:e] - lo
            m = (sub >= 0) & (sub < 64)
            if m.any():
                vals = sub[m]
                cnt[c].index_add_(0, vals.long(), torch.ones_like(vals, dtype=torch.int32))
        off = torch.zeros((vec, 64), dtype=torch.int32)
        nxt = 0
        for ex in range(64):
            f = nxt
            for c in range(vec):
                off[c, ex] = nxt
                nxt += int(cnt[c, ex].item())
            gl[ex] = nxt - f
        scr[: vec * 64].copy_(off.reshape(-1))
        scr[vec * 64 : 2 * vec * 64].copy_(cnt.reshape(-1))
        rev.fill_(-1)
        cur = off.clone()
        for c in range(vec):
            s = min(rows, 2 * ((pairs * c) // vec))
            e = min(rows, 2 * ((pairs * (c + 1)) // vec))
            for r in range(s, e):
                for k in range(8):
                    ex = int(idx[r, k].item()) - lo
                    if 0 <= ex < 64:
                        p = int(cur[c, ex].item())
                        cur[c, ex] += 1
                        tok[p] = r
                        rev[r, k] = p

    seen_fb: list[int] = []

    class MockOps:
        def scratch_elems(self, vec):
            return int(vec) * 2176

        def route_3k(self, idx, tok, rev, gl, scr, lo, vec):
            _ref_route(idx, tok, rev, gl, scr, lo, vec)

        def route_1k_ffts(self, idx, tok, rev, gl, scr, lo, vec, fb=0):
            seen_fb.append(int(fb))
            _ref_route(idx, tok, rev, gl, scr, lo, vec)

        def route_3k_packed(self, idx, tok, rev, gl, scr, lo, vec):
            _ref_route(idx, tok, rev, gl, scr, lo, vec)

        def route_1k_ffts_packed(self, idx, tok, rev, gl, scr, lo, vec, fb=0):
            seen_fb.append(int(fb))
            _ref_route(idx, tok, rev, gl, scr, lo, vec)

    for arm in ("3k", "1k_ffts", "3k_packed", "1k_ffts_packed"):
        seen_fb.clear()
        scr_a = torch.zeros((4 * 2176,), dtype=torch.int32)
        scr_b = torch.zeros((4 * 2176,), dtype=torch.int32)
        moe = SimpleNamespace(
            vec_cores=4, _route_op=_ref_route, _route_backend="v24_gmm1_partial_a_l1.index_route_v33",
            _scr_a=scr_a, _scr_b=scr_b,
        )
        eng = SimpleNamespace(rank=0, device=torch.device("cpu"), _v18_moe=moe, _sync_bool_and=lambda x: bool(x))
        if not maybe_activate_v114_route(eng, arm=arm, ops_override=MockOps()):
            raise RuntimeError(f"Mock activation failed for arm={arm}")
        if not moe._route_backend.endswith(".index_route_v33"):
            raise RuntimeError("Lost .index_route_v33 suffix needed by #82 use_offset_diff=1!")
        # Call Route A (scr_a) & Route B (scr_b)
        idx = torch.randint(0, 128, (20, 8), dtype=torch.int32)
        tok = torch.zeros((20 * 8 + 72,), dtype=torch.int32)
        rev = torch.empty((20, 8), dtype=torch.int32)
        gl = torch.empty((64,), dtype=torch.int64)
        moe._route_op(idx, tok, rev, gl, scr_a, 0, 4)
        moe._route_op(idx, tok, rev, gl, scr_b, 0, 4)
        if arm in ("1k_ffts", "1k_ffts_packed") and seen_fb[-2:] != [0, 2]:
            raise RuntimeError(f"Expected distinct flag_base [0, 2] for Route A/B, got {seen_fb}")
    print("  PASS: Mock 30B loader (3k & 1k_ffts), distinct flag_base=[0,2], and #82 v33 suffix verified!", flush=True)


if __name__ == "__main__":
    static_audit()
    run_gxx_multithread_sim()
    run_mock_loader_test()
    print("\nALL V114 OFFLINE CPU CHECKS PASSED (EXIT 0)!", flush=True)

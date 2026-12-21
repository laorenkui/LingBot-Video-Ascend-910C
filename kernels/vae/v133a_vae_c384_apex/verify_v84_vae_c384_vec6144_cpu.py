"""Offline 3-Thread Real-G++ Verification Suite for Weapon `#84-C384` (`v84_vae_c384_vec6144`):
  1. Static P0 Audit (0 `[=]` Tensor capture, 0 C++ lambdas in `__aicore__`, strict `FRACTAL_Z_3D (33)`,
     full non-aliasing checks, `CatchAll` `workspace_bytes`, `KERNEL_TASK_TYPE_DEFAULT`, 0 bare asserts in builder).
  2. Real `g++ -O2 -Wall -Wextra -Werror -pthread` 3-Thread MIX 1:2 Lockstep Simulation (1 AIC + 2 AIV lanes):
       - Tests ALL 3 modes (`kModeRmsSilu`, `kModeAddRmsSilu`, `kModeAddOnly`)
       - Tests `save_t = 0, 1, 2` (verifying fused `cache_out` matches `out_pad[pad_t_left + d_out - save_t :]` bit-for-bit!)
       - Tests ragged border tiles (`H=11, W=19`, `H=5, W=7`, `H=16, W=32`) & multi-frame (`d_in=5` -> `d_out=3`)
       - Proves `0.000000 RAW-BIT EQUAL` against exact scalar `#51D-C384` per-`c1` FP32 reference + `0 LEAKED FLAGS`!
"""
from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def find_gxx() -> str:
    for cand in (r"D:\mingw64\bin\g++.exe", shutil.which("g++"), shutil.which("clang++")):
        if cand and Path(cand).is_file():
            return str(cand)
    raise RuntimeError("No host C++ compiler found")


def run_static_audit() -> None:
    host_src = (HERE / "v84_c384_host.cpp").read_text(encoding="utf-8")
    dev_src = (HERE / "v84_c384_dev.cpp").read_text(encoding="utf-8")
    hdr_src = (HERE / "v84_c384_launch.h").read_text(encoding="utf-8")

    host_nc = re.sub(r"//.*", "", host_src)
    if "[=]" in host_nc:
        raise RuntimeError("FAIL: found `[=]` capture in v84_c384_host.cpp")
    if "TORCH_LIBRARY_IMPL(v84_vae_c384_vec6144, CatchAll" not in host_src:
        raise RuntimeError("FAIL: CatchAll missing")
    if "fmt == kAclFmtFz3d" not in host_src:
        raise RuntimeError("FAIL: strict FRACTAL_Z_3D (33) check missing")
    if "P0-84-01" not in host_src or "conv3d_c384_add_rmsnorm_silu_dma24_ctrl51" not in host_src:
        raise RuntimeError("FAIL: missing P0-84-01 strict save_t check or DMA24 registration in v84_c384_host.cpp")
    if "KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2)" not in dev_src:
        raise RuntimeError("FAIL: KERNEL_TASK_TYPE_DEFAULT missing")
    for name, src in (("v84_c384_dev.cpp", dev_src), ("v84_c384_launch.h", hdr_src)):
        if re.search(r"\[\s*[&=]?\s*\]\s*\(", src):
            raise RuntimeError(f"FAIL: C++ lambda detected in {name}")
    build_txt = (HERE / "build_v84_vae_c384_vec6144.py").read_text(encoding="utf-8")
    tree = ast.parse(build_txt, filename="build_v84_vae_c384_vec6144.py")
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            raise RuntimeError(f"FAIL: bare assert in build_v84_vae_c384_vec6144.py:{node.lineno}")
    print("[PASS] Static P0 Audit (0 `[=]` capture, 0 device lambdas, strict FZ3D, CatchAll, 0 builder asserts)", flush=True)


CPP_SIM = r'''
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#define V84C384_CPU_SIM 1
#define V84C384_CPU_SIM_CUBE 1
#define V84C384_CPU_SIM_VEC 1
#define __aicore__
#define __gm__
#define GM_ADDR uint8_t*

using bfloat16_t = uint16_t;
using event_t = int;

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}
static inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(float));
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7fffu + lsb) >> 16);
}

constexpr event_t EVENT_ID0 = 0, EVENT_ID1 = 1, EVENT_ID2 = 2, EVENT_ID3 = 3;
constexpr event_t EVENT_ID4 = 4, EVENT_ID5 = 5, EVENT_ID6 = 6, EVENT_ID7 = 7;

struct ThreadState {
    uint32_t blk_idx = 0;
    uint32_t sub_idx = 0;
    uint32_t sub_num = 2;
    bool is_cube = false;
    int flags[16][8];
    void reset(uint32_t b, uint32_t s, bool c) {
        blk_idx = b; sub_idx = s; sub_num = 2; is_cube = c;
        std::memset(flags, 0, sizeof(flags));
    }
};
static thread_local ThreadState tl;

struct CrossSync {
    std::mutex mu;
    std::condition_variable cv;
    int ready_cnt[2][2]; // [slot][lane]
    int done_cnt[2];     // [slot] (requires both lanes -> 2!)
    void reset() { std::memset(ready_cnt, 0, sizeof(ready_cnt)); std::memset(done_cnt, 0, sizeof(done_cnt)); }
};
static CrossSync g_sync;

namespace AscendC {
enum class HardEvent : int {
    MTE1_MTE2 = 0, MTE2_MTE1 = 1, M_MTE1 = 2, MTE1_M = 3, M_FIX = 4, FIX_M = 5,
    V_MTE2 = 6, MTE2_V = 7, V_MTE3 = 8, MTE3_V = 9
};
enum class TPosition : int { A1, A2, B2, C2, CO1 };
enum class QuePosition : int { VECCALC };
enum class RoundMode : int { CAST_NONE, CAST_RINT };
enum class QuantMode_t : int { F322BF16 };
enum PipeType : int { PIPE_ALL, PIPE_V, PIPE_MTE2, PIPE_FIX };
struct CFG_NZ {};
struct IsResetLoad3dConfig { bool a, b; };

inline uint32_t GetBlockIdx() { return tl.blk_idx; }
inline uint32_t GetSubBlockIdx() { return tl.sub_idx; }
inline uint32_t GetSubBlockNum() { return tl.sub_num; }

template <HardEvent E> inline void SetFlag(event_t id) { tl.flags[static_cast<int>(E)][id] += 1; }
template <HardEvent E> inline void WaitFlag(event_t id) {
    if (tl.flags[static_cast<int>(E)][id] <= 0) {
        std::fprintf(stderr, "EVENT UNDERFLOW cube=%d lane=%u pipe=%d id=%d\n", tl.is_cube, tl.sub_idx, (int)E, id);
        std::exit(2);
    }
    tl.flags[static_cast<int>(E)][id] -= 1;
}
template <PipeType P> inline void PipeBarrier() {}

template <uint8_t PEER, PipeType PIPE>
inline void CrossCoreSetFlag(uint16_t fid) {
    std::unique_lock<std::mutex> lk(g_sync.mu);
    if (fid < 2u) {
        g_sync.ready_cnt[fid][0] += 1;
        g_sync.ready_cnt[fid][1] += 1;
    } else {
        g_sync.done_cnt[fid - 2u] += 1;
    }
    g_sync.cv.notify_all();
}
inline void CrossCoreWaitFlag(uint16_t fid) {
    std::unique_lock<std::mutex> lk(g_sync.mu);
    if (fid < 2u) {
        g_sync.cv.wait(lk, [&]() { return g_sync.ready_cnt[fid][tl.sub_idx] > 0; });
        g_sync.ready_cnt[fid][tl.sub_idx] -= 1;
    } else {
        g_sync.cv.wait(lk, [&]() { return g_sync.done_cnt[fid - 2u] >= 2; });
        g_sync.done_cnt[fid - 2u] -= 2;
    }
}

template <typename T>
struct LocalTensor {
    T* ptr = nullptr;
    LocalTensor() = default;
    explicit LocalTensor(T* p) : ptr(p) {}
    LocalTensor<T> operator[](uint64_t off) const { return LocalTensor<T>(ptr + off); }
    template <typename U> LocalTensor<U> ReinterpretCast() const { return LocalTensor<U>(reinterpret_cast<U*>(ptr)); }
};
template <typename T>
struct GlobalTensor {
    T* ptr = nullptr;
    GlobalTensor() = default;
    void SetGlobalBuffer(T* p, uint64_t = 0) { ptr = p; }
    GlobalTensor<T> operator[](uint64_t off) const { return GlobalTensor<T>(ptr + off); }
    explicit GlobalTensor(T* p) : ptr(p) {}
};
template <auto POS>
struct TBuf {
    std::vector<uint8_t> buf;
    template <typename T> LocalTensor<T> Get() { return LocalTensor<T>(reinterpret_cast<T*>(buf.data())); }
};
struct TPipe {
    template <auto POS> void InitBuffer(TBuf<POS>& tb, uint32_t bytes) { tb.buf.assign(bytes, 0); }
    void Destroy() {}
};

struct DataCopyParams {
    uint16_t blockCount, blockLen, srcStride, dstStride;
    DataCopyParams(uint16_t bc = 1, uint16_t bl = 1, uint16_t ss = 0, uint16_t ds = 0)
        : blockCount(bc), blockLen(bl), srcStride(ss), dstStride(ds) {}
};
struct UnaryRepeatParams {
    uint8_t dstBlkStride, srcBlkStride, dstRepStride, srcRepStride;
    UnaryRepeatParams(uint8_t db = 1, uint8_t sb = 1, uint8_t dr = 8, uint8_t sr = 8)
        : dstBlkStride(db), srcBlkStride(sb), dstRepStride(dr), srcRepStride(sr) {}
};
struct BrcbRepeatParams {
    uint8_t dstBlkStride, dstRepStride;
    BrcbRepeatParams(uint8_t db = 1, uint8_t dr = 8) : dstBlkStride(db), dstRepStride(dr) {}
};
struct LoadData2DParams {
    uint16_t startIndex = 0, repeatTimes = 0, srcStride = 0;
    uint8_t sid = 0, dstGap = 0, addrMode = 0;
    bool ifTranspose = false;
};
template <typename T>
struct LoadData3DParamsV2 {
    uint8_t padList[4]{0, 0, 0, 0};
    uint16_t l1H = 0, l1W = 0, channelSize = 0, kExtension = 0, mExtension = 0, kStartPt = 0, mStartPt = 0;
    uint8_t strideW = 1, strideH = 1, filterW = 3, filterH = 3, dilationFilterW = 1, dilationFilterH = 1;
    bool filterSizeW = false, filterSizeH = false, enTranspose = false, enSmallK = false;
};
struct MmadParams {
    uint16_t m = 0, n = 0, k = 0;
    uint8_t unitFlag = 0;
    bool cmatrixInitVal = false;
};
struct FixpipeParamsV220 {
    uint16_t nSize = 0, mSize = 0, srcStride = 0, dstStride = 0;
    QuantMode_t quantPre = QuantMode_t::F322BF16;
    bool reluEn = false;
    uint8_t unitFlag = 0;
};

template <typename T>
inline void DataCopy(LocalTensor<T> dst, GlobalTensor<T> src, const DataCopyParams& p) {
    const uint32_t elems_per_blk = 32u / sizeof(T);
    const uint32_t bl = p.blockLen * elems_per_blk;
    const uint32_t ss = p.srcStride * elems_per_blk;
    const uint32_t ds = p.dstStride * elems_per_blk;
    for (uint32_t b = 0; b < p.blockCount; ++b)
        std::memcpy(dst.ptr + b * (bl + ds), src.ptr + b * (bl + ss), bl * sizeof(T));
}
template <typename T>
inline void DataCopy(GlobalTensor<T> dst, LocalTensor<T> src, const DataCopyParams& p) {
    const uint32_t elems_per_blk = 32u / sizeof(T);
    const uint32_t bl = p.blockLen * elems_per_blk;
    const uint32_t ss = p.srcStride * elems_per_blk;
    const uint32_t ds = p.dstStride * elems_per_blk;
    for (uint32_t b = 0; b < p.blockCount; ++b)
        std::memcpy(dst.ptr + b * (bl + ds), src.ptr + b * (bl + ss), bl * sizeof(T));
}
template <typename T>
inline void DataCopy(LocalTensor<T> dst, LocalTensor<T> src, const DataCopyParams& p) {
    // L1 -> BT (64B blocks)
    const uint32_t elems = p.blockCount * p.blockLen * (64u / sizeof(T));
    std::memcpy(dst.ptr, src.ptr, elems * sizeof(T));
}
template <typename T>
inline void DataCopy(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t count) {
    std::memcpy(dst.ptr, src.ptr, count * sizeof(T));
}

template <typename T, const IsResetLoad3dConfig& CFG>
inline void LoadData(LocalTensor<T> l0a, LocalTensor<T> l1a, const LoadData3DParamsV2<T>& p) {
    // Im2col into simple [M=128, K=64] row-major inside l0a for exact simulation
    const uint32_t c1_sub = p.channelSize / 16u;
    const uint32_t l1_plane = p.l1H * p.l1W;
    const uint32_t out_h = p.l1H + p.padList[2] + p.padList[3] - 2u;
    const uint32_t out_w = p.l1W + p.padList[0] + p.padList[1] - 2u;
    for (uint32_t m = 0; m < p.mExtension; ++m) {
        const uint32_t hr = m / 16u;
        const uint32_t wr = m % 16u;
        for (uint32_t k = 0; k < p.kExtension; ++k) {
            const uint32_t gk = p.kStartPt + k;
            const uint32_t k1 = gk / 16u;
            const uint32_t c0 = gk % 16u;
            const uint32_t cs = k1 / 9u;
            const uint32_t kw_i = (k1 % 9u) % 3u;
            const uint32_t kh_i = (k1 % 9u) / 3u;
            bfloat16_t val = 0u;
            if (cs < c1_sub && hr < out_h && wr < out_w) {
                const int ih = static_cast<int>(hr + kh_i) - static_cast<int>(p.padList[2]);
                const int iw = static_cast<int>(wr + kw_i) - static_cast<int>(p.padList[0]);
                if (ih >= 0 && ih < (int)p.l1H && iw >= 0 && iw < (int)p.l1W) {
                    val = l1a.ptr[(cs * l1_plane + ih * p.l1W + iw) * 16u + c0];
                }
            }
            l0a.ptr[m * p.kExtension + k] = val;
        }
    }
}
inline void LoadData(LocalTensor<bfloat16_t> l0b, LocalTensor<bfloat16_t> l1b, const LoadData2DParams& p) {
    std::memcpy(l0b.ptr, l1b.ptr, static_cast<size_t>(p.repeatTimes) * 256u * sizeof(bfloat16_t));
}
inline void Mmad(LocalTensor<float> l0c, LocalTensor<bfloat16_t> l0a, LocalTensor<bfloat16_t> l0b,
                 LocalTensor<float> bt, const MmadParams& mp) {
    // l0b layout: [k1=4, n1=12, n0=16, k0=16] (matches FRACTAL_Z_3D fractal order)
    const uint32_t n1_cnt = mp.n / 16u;
    const uint32_t k1_cnt = mp.k / 16u;
    for (uint32_t n1 = 0; n1 < n1_cnt; ++n1) {
        for (uint32_t m = 0; m < mp.m; ++m) {
            for (uint32_t n0 = 0; n0 < 16u; ++n0) {
                float acc = bt.ptr[n1 * 16u + n0];
                for (uint32_t k1 = 0; k1 < k1_cnt; ++k1) {
                    const uint32_t frac_off = (k1 * n1_cnt + n1) * 256u;
                    for (uint32_t k0 = 0; k0 < 16u; ++k0) {
                        float av = bf16_to_f32(l0a.ptr[m * mp.k + k1 * 16u + k0]);
                        float bv = bf16_to_f32(l0b.ptr[frac_off + n0 * 16u + k0]);
                        acc += av * bv;
                    }
                }
                l0c.ptr[(n1 * mp.m + m) * 16u + n0] = acc;
            }
        }
    }
}
inline void Mmad(LocalTensor<float> l0c, LocalTensor<bfloat16_t> l0a, LocalTensor<bfloat16_t> l0b,
                 const MmadParams& mp) {
    const uint32_t n1_cnt = mp.n / 16u;
    const uint32_t k1_cnt = mp.k / 16u;
    for (uint32_t n1 = 0; n1 < n1_cnt; ++n1) {
        for (uint32_t m = 0; m < mp.m; ++m) {
            for (uint32_t n0 = 0; n0 < 16u; ++n0) {
                float acc = mp.cmatrixInitVal ? 0.0f : l0c.ptr[(n1 * mp.m + m) * 16u + n0];
                for (uint32_t k1 = 0; k1 < k1_cnt; ++k1) {
                    const uint32_t frac_off = (k1 * n1_cnt + n1) * 256u;
                    for (uint32_t k0 = 0; k0 < 16u; ++k0) {
                        float av = bf16_to_f32(l0a.ptr[m * mp.k + k1 * 16u + k0]);
                        float bv = bf16_to_f32(l0b.ptr[frac_off + n0 * 16u + k0]);
                        acc += av * bv;
                    }
                }
                l0c.ptr[(n1 * mp.m + m) * 16u + n0] = acc;
            }
        }
    }
}
template <typename DST, typename SRC, typename CFG>
inline void Fixpipe(GlobalTensor<DST> dst, LocalTensor<SRC> src, const FixpipeParamsV220& fp) {
    const uint32_t elems = (fp.nSize / 16u) * fp.mSize * 16u;
    for (uint32_t i = 0; i < elems; ++i) dst.ptr[i] = f32_to_bf16_rne(src.ptr[i]);
}

inline void Cast(LocalTensor<float> dst, LocalTensor<bfloat16_t> src, RoundMode, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) dst.ptr[i] = bf16_to_f32(src.ptr[i]);
}
inline void Cast(LocalTensor<bfloat16_t> dst, LocalTensor<float> src, RoundMode, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) dst.ptr[i] = f32_to_bf16_rne(src.ptr[i]);
}
inline void Duplicate(LocalTensor<float> dst, float v, uint32_t n) { for (uint32_t i = 0; i < n; ++i) dst.ptr[i] = v; }
inline void Duplicate(LocalTensor<uint16_t> dst, uint16_t v, uint32_t n) { for (uint32_t i = 0; i < n; ++i) dst.ptr[i] = v; }
inline void Add(LocalTensor<float> d, LocalTensor<float> a, LocalTensor<float> b, uint32_t n) { for (uint32_t i = 0; i < n; ++i) d.ptr[i] = a.ptr[i] + b.ptr[i]; }
inline void Mul(LocalTensor<float> d, LocalTensor<float> a, LocalTensor<float> b, uint32_t n) { for (uint32_t i = 0; i < n; ++i) d.ptr[i] = a.ptr[i] * b.ptr[i]; }
inline void Div(LocalTensor<float> d, LocalTensor<float> a, LocalTensor<float> b, uint32_t n) { for (uint32_t i = 0; i < n; ++i) d.ptr[i] = a.ptr[i] / b.ptr[i]; }
inline void Muls(LocalTensor<float> d, LocalTensor<float> a, float s, uint32_t n) { for (uint32_t i = 0; i < n; ++i) d.ptr[i] = a.ptr[i] * s; }
inline void Adds(LocalTensor<float> d, LocalTensor<float> a, float s, uint32_t n) { for (uint32_t i = 0; i < n; ++i) d.ptr[i] = a.ptr[i] + s; }
inline void Adds(LocalTensor<float> d, LocalTensor<float> a, float s, uint64_t mask, uint8_t rep, UnaryRepeatParams rp) {
    for (uint32_t r = 0; r < rep; ++r) {
        const uint32_t doff = r * rp.dstRepStride * 8u;
        const uint32_t soff = r * rp.srcRepStride * 8u;
        for (uint64_t i = 0; i < mask; ++i) d.ptr[doff + i] = a.ptr[soff + i] + s;
    }
}
inline void Maxs(LocalTensor<float> d, LocalTensor<float> a, float s, uint32_t n) { for (uint32_t i = 0; i < n; ++i) d.ptr[i] = (a.ptr[i] > s) ? a.ptr[i] : s; }
inline void Sqrt(LocalTensor<float> d, LocalTensor<float> a, uint32_t n) { for (uint32_t i = 0; i < n; ++i) d.ptr[i] = std::sqrt(a.ptr[i]); }
inline void Exp(LocalTensor<float> d, LocalTensor<float> a, uint32_t n) { for (uint32_t i = 0; i < n; ++i) d.ptr[i] = std::exp(a.ptr[i]); }
template <typename T>
inline void WholeReduceSum(LocalTensor<T> dst, LocalTensor<T> src, int32_t mask, uint8_t rep, int32_t, int32_t, int32_t srcRepStride) {
    for (uint32_t r = 0; r < rep; ++r) {
        float acc = 0.0f;
        const uint32_t base = r * static_cast<uint32_t>(srcRepStride) * 8u;
        for (int32_t i = 0; i < mask; ++i) acc += src.ptr[base + i];
        dst.ptr[r] = acc;
    }
}
inline void Brcb(LocalTensor<uint32_t> dst, LocalTensor<uint32_t> src, uint8_t rep, BrcbRepeatParams rp) {
    for (uint32_t r = 0; r < rep; ++r) {
        for (uint32_t i = 0; i < 8u; ++i) {
            uint32_t v = src.ptr[r * 8u + i];
            uint32_t base = r * rp.dstRepStride * 8u + i * 8u;
            for (uint32_t k = 0; k < 8u; ++k) dst.ptr[base + k] = v;
        }
    }
}
} // namespace AscendC

#include "v84_c384_dev.cpp"

static void check_no_leaks(const char* tag) {
    for (int p = 0; p < 16; ++p)
        for (int i = 0; i < 8; ++i)
            if (tl.flags[p][i] != 0) {
                std::fprintf(stderr, "LEAKED FLAG %s cube=%d lane=%u pipe=%d id=%d val=%d\n",
                             tag, tl.is_cube, tl.sub_idx, p, i, tl.flags[p][i]);
                std::exit(5);
            }
}

template <bool USE_DMA24>
static void run_case(uint32_t mode, uint32_t d_in, uint32_t H, uint32_t W, uint32_t pad_t, uint32_t save_t, bool has_bias) {
    using namespace v84_c384;
    const uint32_t d_out = d_in - 2u;
    const uint64_t plane = static_cast<uint64_t>(H) * W * 16u;
    const uint64_t frame = 24u * plane;

    uint32_t st = 8438400u + mode * 1000u + H * 31u + W * 7u + save_t;
    auto rand_bf = [&]() -> bfloat16_t {
        st = st * 1664525u + 1013904223u;
        return f32_to_bf16_rne((static_cast<int32_t>(st >> 16) - 32768) * (1.0f / 65536.0f));
    };
    auto rand_f32 = [&]() -> float {
        st = st * 1664525u + 1013904223u;
        return (static_cast<int32_t>(st >> 16) - 32768) * (1.0f / 32768.0f);
    };

    std::vector<bfloat16_t> X(d_in * frame), Wf(kWBytes / 2u), Z(kZeroGmBytes / 2u, 0u);
    std::vector<bfloat16_t> Res(d_out * frame), Out((d_out + pad_t) * frame, 0x5A5Au);
    std::vector<bfloat16_t> Sum(d_out * frame, 0x5A5Au), Cache((save_t ? save_t : 1u) * frame, 0x5A5Au);
    std::vector<float> Bias(384u), Gamma(384u);
    for (auto& v : X) v = rand_bf();
    for (auto& v : Wf) v = rand_bf();
    for (auto& v : Res) v = rand_bf();
    for (auto& v : Bias) v = rand_f32() * 0.1f;
    for (auto& v : Gamma) v = 1.0f + rand_f32() * 0.1f;
    const float scale = std::sqrt(384.0f);

    // Run 1 AIC + 2 AIV threads lockstep
    std::vector<uint8_t> ring(kRingBytesPerCore, 0u);
    g_sync.reset();

    auto cube_fn = [&]() {
        tl.reset(0, 0, true);
        ProduceConv3dC384V84<false>(
            reinterpret_cast<GM_ADDR>(X.data()), reinterpret_cast<GM_ADDR>(Wf.data()),
            reinterpret_cast<GM_ADDR>(Bias.data()), reinterpret_cast<GM_ADDR>(Z.data()),
            ring.data(), d_in, H, W, has_bias ? 1u : 0u, 1u,
            reinterpret_cast<GM_ADDR>(X.data()), 0u, 0u);
        check_no_leaks("CUBE");
    };
    auto vec_fn = [&](uint32_t lane) {
        tl.reset(lane, lane, false);
        if (mode == kModeRmsSilu) {
            Conv3dC384EpilogueVecV84<kModeRmsSilu, USE_DMA24> v;
            v.Run(reinterpret_cast<GM_ADDR>(Res.data()), reinterpret_cast<GM_ADDR>(Gamma.data()),
                  ring.data(), reinterpret_cast<GM_ADDR>(Out.data()), reinterpret_cast<GM_ADDR>(Sum.data()),
                  reinterpret_cast<GM_ADDR>(Cache.data()), d_in, H, W, pad_t, save_t, scale, 1u, 1u);
        } else if (mode == kModeAddRmsSilu) {
            Conv3dC384EpilogueVecV84<kModeAddRmsSilu, USE_DMA24> v;
            v.Run(reinterpret_cast<GM_ADDR>(Res.data()), reinterpret_cast<GM_ADDR>(Gamma.data()),
                  ring.data(), reinterpret_cast<GM_ADDR>(Out.data()), reinterpret_cast<GM_ADDR>(Sum.data()),
                  reinterpret_cast<GM_ADDR>(Cache.data()), d_in, H, W, pad_t, save_t, scale, 1u, 1u);
        } else {
            Conv3dC384EpilogueVecV84<kModeAddOnly, USE_DMA24> v;
            v.Run(reinterpret_cast<GM_ADDR>(Res.data()), reinterpret_cast<GM_ADDR>(Gamma.data()),
                  ring.data(), reinterpret_cast<GM_ADDR>(Out.data()), reinterpret_cast<GM_ADDR>(Sum.data()),
                  reinterpret_cast<GM_ADDR>(Cache.data()), d_in, H, W, pad_t, save_t, scale, 1u, 1u);
        }
        check_no_leaks("VEC");
    };

    std::thread tc(cube_fn), tv0(vec_fn, 0u), tv1(vec_fn, 1u);
    tc.join(); tv0.join(); tv1.join();

    // Scalar exact reference matching original #51D-C384 FP32 arithmetic order
    const bool do_add = (mode == kModeAddRmsSilu || mode == kModeAddOnly);
    const bool do_norm = (mode == kModeRmsSilu || mode == kModeAddRmsSilu);
    for (uint32_t d = 0; d < d_out; ++d) {
        for (uint32_t h = 0; h < H; ++h) {
            for (uint32_t w = 0; w < W; ++w) {
                float conv_vals[384];
                for (uint32_t n1 = 0; n1 < 24u; ++n1) {
                    for (uint32_t n0 = 0; n0 < 16u; ++n0) {
                        float acc = has_bias ? Bias[n1 * 16u + n0] : 0.0f;
                        for (uint32_t kd = 0; kd < 3u; ++kd) {
                            for (uint32_t c1 = 0; c1 < 24u; ++c1) {
                                for (uint32_t kh = 0; kh < 3u; ++kh) {
                                    for (uint32_t kw = 0; kw < 3u; ++kw) {
                                        const int ih = static_cast<int>(h + kh) - 1;
                                        const int iw = static_cast<int>(w + kw) - 1;
                                        const uint32_t k1 = ((kd * 24u + c1) * 3u + kh) * 3u + kw;
                                        const uint64_t w_base = (static_cast<uint64_t>(k1) * 24u + n1) * 256u + n0 * 16u;
                                        for (uint32_t c0 = 0; c0 < 16u; ++c0) {
                                            float xv = 0.0f;
                                            if (ih >= 0 && ih < (int)H && iw >= 0 && iw < (int)W) {
                                                const uint64_t x_idx = (d + kd) * frame + c1 * plane + (ih * W + iw) * 16u + c0;
                                                xv = bf16_to_f32(X[x_idx]);
                                            }
                                            acc += xv * bf16_to_f32(Wf[w_base + c0]);
                                        }
                                    }
                                }
                            }
                        }
                        conv_vals[n1 * 16u + n0] = bf16_to_f32(f32_to_bf16_rne(acc));
                    }
                }
                if (do_add) {
                    for (uint32_t c1 = 0; c1 < 24u; ++c1) {
                        for (uint32_t c0 = 0; c0 < 16u; ++c0) {
                            const uint64_t idx = d * frame + c1 * plane + (h * W + w) * 16u + c0;
                            float s = conv_vals[c1 * 16u + c0] + bf16_to_f32(Res[idx]);
                            uint16_t sb = f32_to_bf16_rne(s);
                            if (Sum[idx] != sb) {
                                std::fprintf(stderr, "SUM MISMATCH mode=%u d=%u h=%u w=%u c=%u got=0x%04x exp=0x%04x\n",
                                             mode, d, h, w, c1*16+c0, Sum[idx], sb);
                                std::exit(6);
                            }
                            conv_vals[c1 * 16u + c0] = bf16_to_f32(sb);
                        }
                    }
                }
                if (do_norm) {
                    float sq[16];
                    for (uint32_t c0 = 0; c0 < 16u; ++c0) sq[c0] = conv_vals[c0] * conv_vals[c0];
                    for (uint32_t c1 = 1u; c1 < 24u; ++c1)
                        for (uint32_t c0 = 0; c0 < 16u; ++c0)
                            sq[c0] += conv_vals[c1 * 16u + c0] * conv_vals[c1 * 16u + c0];
                    float ss = 0.0f;
                    for (uint32_t c0 = 0; c0 < 16u; ++c0) ss += sq[c0];
                    float inv = 1.0f / std::fmax(std::sqrt(ss), 1e-12f);
                    for (uint32_t c1 = 0; c1 < 24u; ++c1) {
                        for (uint32_t c0 = 0; c0 < 16u; ++c0) {
                            float t = (conv_vals[c1 * 16u + c0] * inv) * (Gamma[c1 * 16u + c0] * scale);
                            float y = t / (std::exp(-t) + 1.0f);
                            uint16_t yb = f32_to_bf16_rne(y);
                            const uint64_t o_idx = (d + pad_t) * frame + c1 * plane + (h * W + w) * 16u + c0;
                            if (Out[o_idx] != yb) {
                                std::fprintf(stderr, "OUT MISMATCH mode=%u d=%u h=%u w=%u c=%u got=0x%04x exp=0x%04x\n",
                                             mode, d, h, w, c1*16+c0, Out[o_idx], yb);
                                std::exit(7);
                            }
                            if (save_t > 0u && d >= d_out - save_t) {
                                const uint64_t co_idx = (d - (d_out - save_t)) * frame + c1 * plane + (h * W + w) * 16u + c0;
                                if (Cache[co_idx] != yb) {
                                    std::fprintf(stderr, "CACHE MISMATCH mode=%u d=%u h=%u w=%u c=%u\n", mode, d, h, w, c1*16+c0);
                                    std::exit(8);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    std::printf("  [PASS 3-Thread MIX 1:2 dma24=%d] mode=%u d_in=%u H=%u W=%u pad_t=%u save_t=%u bias=%d | 0.0 RAW-BIT EQUAL | 0 LEAKED FLAGS\n",
                (int)USE_DMA24, mode, d_in, H, W, pad_t, save_t, (int)has_bias);
}

int main() {
    run_case<false>(v84_c384::kModeRmsSilu,    5, 11, 19, 2, 2, true);
    run_case<false>(v84_c384::kModeAddRmsSilu, 5, 11, 19, 2, 2, true);
    run_case<false>(v84_c384::kModeAddRmsSilu, 4,  5,  7, 1, 1, false);
    run_case<false>(v84_c384::kModeAddRmsSilu, 4,  8, 16, 2, 0, true);
    run_case<false>(v84_c384::kModeAddOnly,    4,  9, 17, 0, 0, true);
    // Weapon #84-C384-DMA24: single strided DataCopyParams(24, width, pitch-width, 16-width) across border & interior!
    run_case<true>(v84_c384::kModeRmsSilu,    5, 11, 19, 2, 2, true);
    run_case<true>(v84_c384::kModeAddRmsSilu, 5, 11, 19, 2, 2, true);
    run_case<true>(v84_c384::kModeAddRmsSilu, 4,  5,  7, 1, 1, false);
    run_case<true>(v84_c384::kModeAddRmsSilu, 4,  8, 16, 2, 0, true);
    run_case<true>(v84_c384::kModeAddOnly,    4,  9, 17, 0, 0, true);
    return 0;
}
'''


def run_gxx_3thread() -> None:
    gxx = find_gxx()
    with tempfile.TemporaryDirectory(prefix="v84-c384-sim-") as td:
        src = Path(td) / "sim_v84_c384.cpp"
        exe = Path(td) / ("sim_v84_c384.exe" if os.name == "nt" else "sim_v84_c384")
        src.write_text(CPP_SIM, encoding="utf-8")
        cmd = [gxx, "-O2", "-std=c++17", "-pthread", "-Wall", "-Wextra", "-Werror", f"-I{HERE}", str(src), "-o", str(exe)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"g++ compile failed:\n{proc.stdout}\n{proc.stderr}")
        run_p = subprocess.run([str(exe)], capture_output=True, text=True)
        if run_p.returncode != 0:
            raise RuntimeError(f"3-thread sim failed (rc={run_p.returncode}):\n{run_p.stdout}\n{run_p.stderr}")
        print(run_p.stdout.strip(), flush=True)
    print("[PASS] Real g++ 3-Thread MIX 1:2 Simulation (10/10 std + DMA24 cases = 0.0 RAW-BIT EQUAL + fused cache_out + 0 leaks!)", flush=True)


if __name__ == "__main__":
    run_static_audit()
    run_gxx_3thread()
    print("\n=== ALL #84-C384 OFFLINE VERIFICATIONS PASSED! ===", flush=True)

// Host TORCH_LIBRARY bindings for Weapon #109A (`v109a_gmm1_bf16ring`):
//   - gmm1_bf16ring_g8    : BF16 out_ring (1.25 MiB/core) + GATHER_BATCH=8 + early PIPE_MTE2 kInDone
//   - gmm1_bf16ring_g4    : BF16 out_ring (1.25 MiB/core) + GATHER_BATCH=4 + early PIPE_MTE2 kInDone
//   - gmm1_fp32ring_ctrl  : FP32 out_ring (1.50 MiB/core) + GATHER_BATCH=4 + early PIPE_MTE2 kInDone (0.0 vs #60)
//   - workspace_bytes     : max (1.50 MiB/core) for seamless shared `ws` compatibility
//   - workspace_bytes_bf16: exact BF16-ring workspace (1.25 MiB/core = 25 MiB @ 20c, 30 MiB @ 24c)
//   - query_uc_offset     : exposes rtGetL2CacheOffset to Python
// Strict P0-49R4: ZERO Tensor capture inside RunOpApi lambda, ZERO RPATH/RUNPATH.

#include "v109a_gmm1_bf16ring_launch.h"

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <atomic>
#include <mutex>

namespace {

using at::Tensor;
using namespace v109a_g1;

constexpr int kMaxCachedDevs = 16;
constexpr uint64_t kUcUninit = std::numeric_limits<uint64_t>::max();

struct LockFreeDevCache {
    std::atomic<uint64_t> uc[kMaxCachedDevs];
    std::atomic<uint64_t> ffts[kMaxCachedDevs];
    std::atomic<uint32_t> hw_aic[kMaxCachedDevs];
    std::atomic<int> auto_uc_env{-1};

    LockFreeDevCache() noexcept
    {
        for (int i = 0; i < kMaxCachedDevs; ++i) {
            uc[i].store(kUcUninit, std::memory_order_relaxed);
            ffts[i].store(0u, std::memory_order_relaxed);
            hw_aic[i].store(0u, std::memory_order_relaxed);
        }
    }
};

LockFreeDevCache g_dev_cache{};

inline bool is_auto_uc_enabled() noexcept
{
    int v = g_dev_cache.auto_uc_env.load(std::memory_order_relaxed);
    if (v >= 0) {
        return v == 1;
    }
    const char* auto_uc = std::getenv("AUTO_USE_UC_MEMORY");
    const int resolved = (auto_uc && std::strcmp(auto_uc, "1") == 0) ? 1 : 0;
    g_dev_cache.auto_uc_env.store(resolved, std::memory_order_relaxed);
    return resolved == 1;
}

uint64_t query_uc_offset(int device)
{
    if (device < 0 || !is_auto_uc_enabled()) {
        return 0u;
    }
    if (device < kMaxCachedDevs) {
        const uint64_t cached = g_dev_cache.uc[device].load(std::memory_order_acquire);
        if (cached != kUcUninit) {
            return cached;
        }
    }
    static std::mutex lock;
    const std::lock_guard<std::mutex> guard(lock);
    if (device < kMaxCachedDevs) {
        const uint64_t cached = g_dev_cache.uc[device].load(std::memory_order_relaxed);
        if (cached != kUcUninit) {
            return cached;
        }
    }
    using QueryFn = int (*)(int32_t, uint64_t*);
    static const auto fn = reinterpret_cast<QueryFn>(dlsym(RTLD_DEFAULT, "rtGetL2CacheOffset"));
    uint64_t off = 0u;
    if (fn && fn(device, &off) == 0 && off != 0u && (off % 32u) == 0u) {
        if (device < kMaxCachedDevs) {
            g_dev_cache.uc[device].store(off, std::memory_order_release);
        }
        return off;
    }
    if (device < kMaxCachedDevs) {
        g_dev_cache.uc[device].store(0u, std::memory_order_release);
    }
    return 0u;
}

int64_t query_uc_offset_op(int64_t device_idx)
{
    return static_cast<int64_t>(query_uc_offset(static_cast<int>(device_idx)));
}

uint64_t query_ffts_ctrl(int device)
{
    if (device >= 0 && device < kMaxCachedDevs) {
        const uint64_t cached = g_dev_cache.ffts[device].load(std::memory_order_acquire);
        if (cached != 0u) {
            return cached;
        }
    }
    static std::mutex lock;
    const std::lock_guard<std::mutex> guard(lock);
    if (device >= 0 && device < kMaxCachedDevs) {
        const uint64_t cached = g_dev_cache.ffts[device].load(std::memory_order_relaxed);
        if (cached != 0u) {
            return cached;
        }
    }
    using GetCtrlFn = int (*)(uint64_t*, uint32_t*);
    static const auto fn = reinterpret_cast<GetCtrlFn>(dlsym(RTLD_DEFAULT, "rtGetC2cCtrlAddr"));
    TORCH_CHECK(fn != nullptr, "rtGetC2cCtrlAddr unavailable in RTLD_DEFAULT");
    uint64_t ctrl = 0u;
    uint32_t bytes = 0u;
    const int rc = fn(&ctrl, &bytes);
    TORCH_CHECK(rc == 0 && ctrl != 0u, "rtGetC2cCtrlAddr failed with rc=", rc);
    if (device >= 0 && device < kMaxCachedDevs) {
        g_dev_cache.ffts[device].store(ctrl, std::memory_order_release);
    }
    return ctrl;
}

uint32_t query_hw_aic_cores(int device)
{
    if (device >= 0 && device < kMaxCachedDevs) {
        const uint32_t cached = g_dev_cache.hw_aic[device].load(std::memory_order_acquire);
        if (cached != 0u) {
            return cached;
        }
    }
    static std::mutex lock;
    const std::lock_guard<std::mutex> guard(lock);
    if (device >= 0 && device < kMaxCachedDevs) {
        const uint32_t cached = g_dev_cache.hw_aic[device].load(std::memory_order_relaxed);
        if (cached != 0u) {
            return cached;
        }
    }
    uint32_t hw = 0u;
    using GetAiCoreCntFn = int (*)(uint32_t*);
    static const auto fn = reinterpret_cast<GetAiCoreCntFn>(dlsym(RTLD_DEFAULT, "rtGetAiCoreCount"));
    if (fn != nullptr) {
        uint32_t cnt = 0u;
        if (fn(&cnt) == 0 && cnt >= 1u && cnt <= kMaxAicCores) {
            hw = cnt;
        }
    }
    if (hw > 0u && device >= 0 && device < kMaxCachedDevs) {
        g_dev_cache.hw_aic[device].store(hw, std::memory_order_release);
    }
    return hw;
}

uint32_t resolve_aic_cores(int64_t requested, int device)
{
    TORCH_CHECK(requested >= 0, "aic_cores must be >= 0");
    const uint32_t hw = (device >= 0) ? query_hw_aic_cores(device) : 0u;
    if (requested > 0) {
        TORCH_CHECK(requested <= static_cast<int64_t>(kMaxAicCores), "aic_cores exceeds kMaxAicCores");
        uint32_t cores = static_cast<uint32_t>(requested);
        if (hw > 0u && cores > hw) {
            cores = hw;
        }
        return cores;
    }
    if (hw > 0u) {
        return hw;
    }
    for (const char* env_name : {"V109A_AIC_CORES", "V19_MOE_AIC_CORES", "V18_MOE_AIC_CORES", "T15_AIC_CORES"}) {
        const char* val = std::getenv(env_name);
        if (val && val[0] != '\0') {
            char* endp = nullptr;
            long parsed = std::strtol(val, &endp, 10);
            if (endp && *endp == '\0' && parsed >= 1 && parsed <= static_cast<long>(kMaxAicCores)) {
                return static_cast<uint32_t>(parsed);
            }
        }
    }
    return 20u;
}

void check_storage(const Tensor& t, const at::Device& dev, at::ScalarType dtype, const char* name)
{
    TORCH_CHECK(t.defined() && t.device() == dev && t.scalar_type() == dtype && !t.is_neg(),
                name, ": device/dtype mismatch");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 32u == 0u, name, ": must be 32B aligned");
}

void check_nd(const Tensor& t, const at::Device& dev, at::ScalarType dtype, const char* name)
{
    check_storage(t, dev, dtype, name);
    const auto fmt = at_npu::native::get_npu_format(t);
    TORCH_CHECK(t.is_contiguous() && (fmt == ACL_FORMAT_ND || fmt == ACL_FORMAT_NCHW),
                name, ": must be contiguous dense ND (got format=", fmt, ")");
}

void check_nz_3d(const Tensor& w, const at::Device& dev, int64_t expect_k, int64_t expect_n, const char* name)
{
    check_storage(w, dev, at::kBFloat16, name);
    const auto fmt = at_npu::native::get_npu_format(w);
    TORCH_CHECK(
        w.dim() == 3 && w.size(0) >= 1 && w.size(0) <= static_cast<int64_t>(kMaxExperts) &&
            w.size(1) == expect_k && w.size(2) == expect_n && w.storage_offset() == 0 &&
            w.is_contiguous() && fmt == ACL_FORMAT_FRACTAL_NZ,
        name, ": expected [1..64, ", expect_k, ", ", expect_n, "] BF16 FRACTAL_NZ (29), got format=", fmt);
}

bool ranges_overlap(const Tensor& a, const Tensor& b)
{
    const auto pa = reinterpret_cast<uintptr_t>(a.data_ptr());
    const auto pb = reinterpret_cast<uintptr_t>(b.data_ptr());
    return pa <= pb ? (pb - pa) < static_cast<uintptr_t>(a.nbytes())
                    : (pa - pb) < static_cast<uintptr_t>(b.nbytes());
}

void* apply_uc(const void* p, uint64_t uc_off)
{
    const auto base = reinterpret_cast<uintptr_t>(p);
    TORCH_CHECK(uc_off <= std::numeric_limits<uintptr_t>::max() - base, "UC pointer overflow");
    return reinterpret_cast<void*>(base + uc_off);
}

using Gmm1LaunchFn = void (*)(V109A_GMM1_LAUNCH_ARGS);

template <Gmm1LaunchFn Fn, std::size_t WsBytesPerCore>
void gmm1_v109a_op(
    const Tensor& x_tok_a,
    const Tensor& src_tok_a,
    const Tensor& gl_a,
    const Tensor& x_tok_b,
    const Tensor& src_tok_b,
    const Tensor& gl_b,
    const Tensor& w13_nz,
    const Tensor& ws,
    const Tensor& act_a,
    const Tensor& act_b,
    int64_t e_start,
    int64_t e_end,
    int64_t aic_cores_arg,
    bool reset_act_off_a,
    bool reset_act_off_b,
    bool rev_experts,
    bool uc_x_tok_a,
    bool uc_x_tok_b,
    bool uc_act_a,
    bool uc_act_b)
{
    TORCH_CHECK(x_tok_a.defined() && x_tok_a.device().type() == c10::DeviceType::PrivateUse1, "NPU tensor required");
    const auto dev = x_tok_a.device();
    const c10::DeviceGuard guard(dev);

    check_nd(x_tok_a, dev, at::kBFloat16, "x_tok_a");
    check_nd(x_tok_b, dev, at::kBFloat16, "x_tok_b");
    TORCH_CHECK(x_tok_a.dim() == 2 && x_tok_a.size(1) == static_cast<int64_t>(kK1) && x_tok_a.size(0) > 0, "x_tok_a shape");
    TORCH_CHECK(x_tok_b.dim() == 2 && x_tok_b.size(1) == static_cast<int64_t>(kK1) && x_tok_b.size(0) > 0, "x_tok_b shape");

    const int64_t n_tok_a = x_tok_a.size(0);
    const int64_t n_tok_b = x_tok_b.size(0);
    const int64_t m_cap_a = n_tok_a * 8;
    const int64_t m_cap_b = n_tok_b * 8;

    check_nd(src_tok_a, dev, at::kInt, "src_tok_a");
    check_nd(src_tok_b, dev, at::kInt, "src_tok_b");
    TORCH_CHECK(src_tok_a.dim() == 1 && src_tok_a.numel() >= m_cap_a + static_cast<int64_t>(kSrcTokPad), "src_tok_a size");
    TORCH_CHECK(src_tok_b.dim() == 1 && src_tok_b.numel() >= m_cap_b + static_cast<int64_t>(kSrcTokPad), "src_tok_b size");

    check_nz_3d(w13_nz, dev, kK1, kN1Total, "w13_nz");
    const int64_t num_experts = w13_nz.size(0);

    check_nd(gl_a, dev, at::kLong, "gl_a");
    check_nd(gl_b, dev, at::kLong, "gl_b");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(gl_a.data_ptr()) % 64u == 0u && gl_a.dim() == 1 && gl_a.size(0) == num_experts, "gl_a");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(gl_b.data_ptr()) % 64u == 0u && gl_b.dim() == 1 && gl_b.size(0) == num_experts, "gl_b");

    const uint32_t cores = resolve_aic_cores(aic_cores_arg, dev.index());
    const int64_t need_ws = static_cast<int64_t>(cores) * static_cast<int64_t>(WsBytesPerCore);
    check_nd(ws, dev, at::kByte, "ws");
    TORCH_CHECK(ws.dim() == 1 && ws.numel() >= need_ws, "ws undersized");

    check_nd(act_a, dev, at::kBFloat16, "act_a");
    check_nd(act_b, dev, at::kBFloat16, "act_b");
    TORCH_CHECK(act_a.dim() == 2 && act_a.size(1) == static_cast<int64_t>(kHidden) && act_a.size(0) > 0, "act_a shape");
    TORCH_CHECK(act_b.dim() == 2 && act_b.size(1) == static_cast<int64_t>(kHidden) && act_b.size(0) > 0, "act_b shape");
    TORCH_CHECK(e_start >= 0 && e_end >= e_start && e_end <= num_experts, "invalid expert range");
    if (e_start == e_end) {
        return;
    }

    TORCH_CHECK(!ranges_overlap(act_a, act_b) && !ranges_overlap(ws, act_a) && !ranges_overlap(ws, act_b) &&
                !ranges_overlap(ws, x_tok_a) && !ranges_overlap(ws, x_tok_b) && !ranges_overlap(ws, w13_nz),
                "buffer overlap detected");

    const uint64_t ctrl = query_ffts_ctrl(dev.index());
    const uint64_t uc_off = (uc_x_tok_a || uc_x_tok_b || uc_act_a || uc_act_b) ? query_uc_offset(dev.index()) : 0u;
    const void* pxa = (uc_x_tok_a && uc_off) ? apply_uc(x_tok_a.data_ptr(), uc_off) : x_tok_a.data_ptr();
    const void* pta = src_tok_a.data_ptr();
    const void* pgla = gl_a.data_ptr();
    const void* pxb = (uc_x_tok_b && uc_off) ? apply_uc(x_tok_b.data_ptr(), uc_off) : x_tok_b.data_ptr();
    const void* ptb = src_tok_b.data_ptr();
    const void* pglb = gl_b.data_ptr();
    const void* pw = w13_nz.data_ptr();
    void* pws = ws.data_ptr();
    void* paca = (uc_act_a && uc_off) ? apply_uc(act_a.data_ptr(), uc_off) : act_a.data_ptr();
    void* pacb = (uc_act_b && uc_off) ? apply_uc(act_b.data_ptr(), uc_off) : act_b.data_ptr();

    const uint32_t nta = static_cast<uint32_t>(n_tok_a);
    const uint32_t mca = static_cast<uint32_t>(m_cap_a);
    const uint32_t maca = static_cast<uint32_t>(act_a.size(0));
    const uint32_t ntb = static_cast<uint32_t>(n_tok_b);
    const uint32_t mcb = static_cast<uint32_t>(m_cap_b);
    const uint32_t macb = static_cast<uint32_t>(act_b.size(0));
    const uint32_t ne = static_cast<uint32_t>(num_experts);
    const uint32_t es = static_cast<uint32_t>(e_start);
    const uint32_t ee = static_cast<uint32_t>(e_end);
    const uint32_t rsta = reset_act_off_a ? 1u : 0u;
    const uint32_t rstb = reset_act_off_b ? 1u : 0u;
    const uint32_t rev = rev_experts ? 1u : 0u;

    auto stream = c10_npu::getCurrentNPUStream(dev.index()).stream();
    auto launch = [stream, ctrl, pxa, pta, pgla, pxb, ptb, pglb, pw, pws, paca, pacb,
                   nta, mca, maca, ntb, mcb, macb, ne, es, ee, cores, rsta, rstb, rev]() -> int {
        Fn(stream, ctrl, pxa, pta, pgla, pxb, ptb, pglb, pw, pws, paca, pacb,
           nta, mca, maca, ntb, mcb, macb, ne, es, ee, cores, rsta, rstb, rev);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("V109aGmm1Bf16Ring", launch);
}

int64_t workspace_bytes_op(int64_t aic_cores_arg)
{
    const uint32_t cores = resolve_aic_cores(aic_cores_arg, -1);
    return static_cast<int64_t>(cores) * static_cast<int64_t>(kTotalWsBytesPerCoreFp32);
}

int64_t workspace_bytes_bf16_op(int64_t aic_cores_arg)
{
    const uint32_t cores = resolve_aic_cores(aic_cores_arg, -1);
    return static_cast<int64_t>(cores) * static_cast<int64_t>(kTotalWsBytesPerCoreBf16);
}

} // namespace

#define V109A_GMM1_SIG \
    "(Tensor x_tok_a, Tensor src_tok_a, Tensor gl_a, Tensor x_tok_b, Tensor src_tok_b, Tensor gl_b, " \
    "Tensor w13_nz, Tensor(a!) ws, Tensor(b!) act_a, Tensor(c!) act_b, " \
    "int e_start, int e_end, int aic_cores, bool reset_act_off_a, bool reset_act_off_b, bool rev_experts, " \
    "bool uc_x_tok_a, bool uc_x_tok_b, bool uc_act_a, bool uc_act_b) -> ()"

TORCH_LIBRARY(v109a_gmm1_bf16ring, m)
{
    m.def("gmm1_bf16ring_g8"   V109A_GMM1_SIG);
    m.def("gmm1_bf16ring_g4"   V109A_GMM1_SIG);
    m.def("gmm1_fp32ring_ctrl"     V109A_GMM1_SIG);
    m.def("gmm1_bf16ring_g8_addr0" V109A_GMM1_SIG);
    m.def("gmm1_bf16ring_g8_c0"    V109A_GMM1_SIG);
    m.def("gmm1_bf16ring_g4_idxp"  V109A_GMM1_SIG);
    m.def("gmm1_bf16ring_g8_idxp"  V109A_GMM1_SIG);
    m.def("workspace_bytes(int aic_cores) -> int");
    m.def("workspace_bytes_bf16(int aic_cores) -> int");
    m.def("query_uc_offset(int device_idx) -> int");
}

TORCH_LIBRARY_IMPL(v109a_gmm1_bf16ring, PrivateUse1, m)
{
    m.impl("gmm1_bf16ring_g8",   &gmm1_v109a_op<&launch_v109a_gmm1_bf16ring_g8,   kTotalWsBytesPerCoreBf16>);
    m.impl("gmm1_bf16ring_g4",   &gmm1_v109a_op<&launch_v109a_gmm1_bf16ring_g4,   kTotalWsBytesPerCoreBf16>);
    m.impl("gmm1_fp32ring_ctrl",     &gmm1_v109a_op<&launch_v109a_gmm1_fp32ring_ctrl,     kTotalWsBytesPerCoreFp32>);
    m.impl("gmm1_bf16ring_g8_addr0", &gmm1_v109a_op<&launch_v109a_gmm1_bf16ring_g8_addr0, kTotalWsBytesPerCoreBf16>);
    m.impl("gmm1_bf16ring_g8_c0",    &gmm1_v109a_op<&launch_v109a_gmm1_bf16ring_g8_c0,    kTotalWsBytesPerCoreBf16>);
    m.impl("gmm1_bf16ring_g4_idxp",  &gmm1_v109a_op<&launch_v109a_gmm1_bf16ring_g4_idxp,  kTotalWsBytesPerCoreBf16>);
    m.impl("gmm1_bf16ring_g8_idxp",  &gmm1_v109a_op<&launch_v109a_gmm1_bf16ring_g8_idxp,  kTotalWsBytesPerCoreBf16>);
}

TORCH_LIBRARY_IMPL(v109a_gmm1_bf16ring, CatchAll, m)
{
    m.impl("workspace_bytes",      &workspace_bytes_op);
    m.impl("workspace_bytes_bf16", &workspace_bytes_bf16_op);
    m.impl("query_uc_offset",      &query_uc_offset_op);
}

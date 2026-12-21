// Host TORCH_LIBRARY bindings for Weapon #47 R2 (`v47_ep_gather8_ultra_pipe`):
//   - gather8_w4_b3_pipe     : RB=8, W=4, K=3, OUT=4 (182 KiB UB, 32 KiB lookahead, LIVE 1,018.6 GB/s ctrl)
//   - gather8_w4_b4_pipe     : RB=8, W=4, K=4, OUT=2 (182 KiB UB, 48 KiB lookahead = 3 full 4-row waves)
//   - gather8_w4_b5_rb6_pipe : RB=6, W=4, K=5, OUT=2 (181.6 KiB UB, 64 KiB lookahead = 4 full 4-row waves)
//   - gather8_w6_b2_pipe     : RB=8, W=6, K=2, OUT=2 (182 KiB UB, W=6 up to 24 KiB coalesced bursts)
//   - gather8_w4_b3_lvl      : RB=8, W=4, K=3, OUT=4 (182 KiB UB, level-by-level ablation on W=4)
//   - gather8_w4_b3_pipe_ucout / gather8_w4_b4_pipe_ucout : optional 9-arg UC_OUT ablation ops
//   - query_uc_offset(int device) -> int : exposes actual rtGetL2CacheOffset to Python telemetry
//
// Zero RPATH/RUNPATH. Exact 8-arg drop-in signature match to `v24_gmm2_colsplit_gather8.gather8_cols`.

#include "v47_ep_gather8_ultra_pipe_launch.h"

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
using namespace v47_g8;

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
    using GetCntFn = int (*)(uint32_t*);
    static const auto fn = reinterpret_cast<GetCntFn>(dlsym(RTLD_DEFAULT, "rtGetAiCoreCount"));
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

uint32_t resolve_aic_cores(int device)
{
    const uint32_t hw = (device >= 0) ? query_hw_aic_cores(device) : 0u;
    if (hw > 0u) {
        return hw;
    }
    for (const char* env_name : {"V19_MOE_AIC_CORES", "V18_MOE_AIC_CORES", "T15_AIC_CORES", "T14_AIC_CORES"}) {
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

int32_t resolve_vec_cores(int64_t requested, int device)
{
    TORCH_CHECK(requested >= 0, "vec_cores must be >= 0");
    if (requested > 0) {
        TORCH_CHECK(requested <= static_cast<int64_t>(kMaxVecCores), "vec_cores exceeds kMaxVecCores");
        return static_cast<int32_t>(requested);
    }
    for (const char* env_name : {"V20_G8P2_VEC_CORES", "TRITON_VEC_CORES"}) {
        const char* val = std::getenv(env_name);
        if (val && val[0] != '\0') {
            char* endp = nullptr;
            long parsed = std::strtol(val, &endp, 10);
            if (endp && *endp == '\0' && parsed >= 1 && parsed <= static_cast<long>(kMaxVecCores)) {
                return static_cast<int32_t>(parsed);
            }
        }
    }
    const uint32_t v = 2u * resolve_aic_cores(device);
    return static_cast<int32_t>(v <= static_cast<uint32_t>(kMaxVecCores) ? v : static_cast<uint32_t>(kMaxVecCores));
}

void check_nd(const Tensor& t, const at::Device& dev, at::ScalarType dtype, const char* name)
{
    TORCH_CHECK(t.defined() && t.device() == dev && t.scalar_type() == dtype && !t.is_neg(),
                name, ": device/dtype mismatch");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 32u == 0u, name, ": must be 32B aligned");
    const auto fmt = at_npu::native::get_npu_format(t);
    TORCH_CHECK(t.is_contiguous() && (fmt == ACL_FORMAT_ND || fmt == ACL_FORMAT_NCHW),
                name, ": must be contiguous dense ND (got format=", fmt, ")");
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

using Gather8Fn = void (*)(V47_GATHER8_LAUNCH_ARGS);

template <Gather8Fn Fn, const char* OpTag>
void gather8_ultra_impl(
    const Tensor& dn,
    const Tensor& rev,
    const Tensor& probs,
    const Tensor& out,
    int64_t vec_cores_arg,
    bool uc_dn,
    bool uc_out,
    int64_t col_begin,
    int64_t col_end)
{
    TORCH_CHECK(out.defined() && out.device().type() == c10::DeviceType::PrivateUse1, "out must be NPU tensor");
    const auto dev = out.device();
    const c10::DeviceGuard guard(dev);

    check_nd(out, dev, at::kBFloat16, "out");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(out.data_ptr()) & 63u) == 0u,
                "out must be 64B cacheline-aligned");
    TORCH_CHECK(out.dim() == 2 && out.size(0) > 0 && out.size(1) == static_cast<int64_t>(kHidden),
                "out must be [N>0, 2048] BF16");
    const int64_t rows = out.size(0);
    TORCH_CHECK(rows <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()), "rows exceeds int32");

    check_nd(dn, dev, at::kBFloat16, "dn");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(dn.data_ptr()) & 63u) == 0u,
                "dn must be 64B cacheline-aligned");
    TORCH_CHECK(dn.dim() == 2 && dn.size(0) > 0 && dn.size(1) == static_cast<int64_t>(kHidden),
                "dn must be [cap>0, 2048] BF16");
    const int64_t capacity = dn.size(0);
    TORCH_CHECK(capacity <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()), "capacity exceeds int32");

    check_nd(rev, dev, at::kInt, "rev");
    TORCH_CHECK(rev.dim() == 2 && rev.size(0) == rows && rev.size(1) == static_cast<int64_t>(kTopK),
                "rev must be [N, 8] int32");

    check_nd(probs, dev, at::kBFloat16, "probs");
    TORCH_CHECK(probs.dim() == 2 && probs.size(0) == rows && probs.size(1) == static_cast<int64_t>(kTopK),
                "probs must be [N, 8] BF16");

    TORCH_CHECK(
        col_begin >= 0 && col_begin < col_end && col_end <= static_cast<int64_t>(kHidden) &&
            (col_begin % 32) == 0 && (col_end % 32) == 0,
        "col_begin/col_end must satisfy 0 <= col_begin < col_end <= 2048 and 32-elem (64B) alignment");

    TORCH_CHECK(!ranges_overlap(out, dn) && !ranges_overlap(out, rev) && !ranges_overlap(out, probs),
                "out overlaps inputs");

    const int32_t vcores = resolve_vec_cores(vec_cores_arg, dev.index());
    const uint64_t uc_off = (uc_dn || uc_out) ? query_uc_offset(dev.index()) : 0u;
    const void* p_dn = uc_dn ? apply_uc(dn.data_ptr(), uc_off) : dn.data_ptr();
    const void* p_rev = rev.data_ptr();
    const void* p_probs = probs.data_ptr();
    void* p_out = uc_out ? apply_uc(out.data_ptr(), uc_off) : out.data_ptr();

    const int32_t r32 = static_cast<int32_t>(rows);
    const int32_t cap32 = static_cast<int32_t>(capacity);
    const int32_t cb32 = static_cast<int32_t>(col_begin);
    const int32_t ce32 = static_cast<int32_t>(col_end);

    auto stream = c10_npu::getCurrentNPUStream(dev.index()).stream();
    auto launch = [stream, p_dn, p_rev, p_probs, p_out, r32, cap32, vcores, cb32, ce32]() -> int {
        Fn(stream, p_dn, p_rev, p_probs, p_out, r32, cap32, vcores, cb32, ce32);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi(OpTag, launch);
}

template <Gather8Fn Fn, const char* OpTag>
void gather8_ultra_op(
    const Tensor& dn,
    const Tensor& rev,
    const Tensor& probs,
    const Tensor& out,
    int64_t vec_cores_arg,
    bool uc_dn,
    int64_t col_begin,
    int64_t col_end)
{
    gather8_ultra_impl<Fn, OpTag>(dn, rev, probs, out, vec_cores_arg, uc_dn, false, col_begin, col_end);
}

constexpr char kTagW4B3Pipe[] = "V47Gather8W4B3Pipe";
constexpr char kTagW4B4Pipe[] = "V47Gather8W4B4Pipe";
constexpr char kTagW4B5Rb6Pipe[] = "V47Gather8W4B5Rb6Pipe";
constexpr char kTagW6B2Pipe[] = "V47Gather8W6B2Pipe";
constexpr char kTagW4B3Lvl[] = "V47Gather8W4B3Lvl";
constexpr char kTagW4B3PipeUcOut[] = "V47Gather8W4B3PipeUcOut";
constexpr char kTagW4B4PipeUcOut[] = "V47Gather8W4B4PipeUcOut";
constexpr char kTagW4B3FullPipe[] = "V47Gather8W4B3FullPipe";
constexpr char kTagW4B4FullPipe[] = "V47Gather8W4B4FullPipe";
constexpr char kTagW4B3FullPipeUcOut[] = "V47Gather8W4B3FullPipeUcOut";

} // namespace

#define V47_G8_SIG "(Tensor dn, Tensor rev, Tensor probs, Tensor(a!) out, int vec_cores, bool uc_dn, int col_begin, int col_end) -> ()"
#define V47_G8_UCOUT_SIG "(Tensor dn, Tensor rev, Tensor probs, Tensor(a!) out, int vec_cores, bool uc_dn, bool uc_out, int col_begin, int col_end) -> ()"

TORCH_LIBRARY(v47_ep_gather8_ultra_pipe, m)
{
    m.def("gather8_w4_b3_pipe" V47_G8_SIG);
    m.def("gather8_w4_b4_pipe" V47_G8_SIG);
    m.def("gather8_w4_b5_rb6_pipe" V47_G8_SIG);
    m.def("gather8_w6_b2_pipe" V47_G8_SIG);
    m.def("gather8_w4_b3_lvl" V47_G8_SIG);
    m.def("gather8_w4_b3_pipe_ucout" V47_G8_UCOUT_SIG);
    m.def("gather8_w4_b4_pipe_ucout" V47_G8_UCOUT_SIG);
    m.def("gather8_w4_b3_full_pipe" V47_G8_SIG);
    m.def("gather8_w4_b4_full_pipe" V47_G8_SIG);
    m.def("gather8_w4_b3_full_pipe_ucout" V47_G8_UCOUT_SIG);
    m.def("query_uc_offset(int device_idx) -> int");
}

TORCH_LIBRARY_IMPL(v47_ep_gather8_ultra_pipe, PrivateUse1, m)
{
    m.impl("gather8_w4_b3_pipe", &gather8_ultra_op<&launch_v47_gather8_w4_b3_pipe, kTagW4B3Pipe>);
    m.impl("gather8_w4_b4_pipe", &gather8_ultra_op<&launch_v47_gather8_w4_b4_pipe, kTagW4B4Pipe>);
    m.impl("gather8_w4_b5_rb6_pipe", &gather8_ultra_op<&launch_v47_gather8_w4_b5_rb6_pipe, kTagW4B5Rb6Pipe>);
    m.impl("gather8_w6_b2_pipe", &gather8_ultra_op<&launch_v47_gather8_w6_b2_pipe, kTagW6B2Pipe>);
    m.impl("gather8_w4_b3_lvl", &gather8_ultra_op<&launch_v47_gather8_w4_b3_lvl, kTagW4B3Lvl>);
    m.impl("gather8_w4_b3_pipe_ucout", &gather8_ultra_impl<&launch_v47_gather8_w4_b3_pipe, kTagW4B3PipeUcOut>);
    m.impl("gather8_w4_b4_pipe_ucout", &gather8_ultra_impl<&launch_v47_gather8_w4_b4_pipe, kTagW4B4PipeUcOut>);
    m.impl("gather8_w4_b3_full_pipe", &gather8_ultra_op<&launch_v47_gather8_w4_b3_full_pipe, kTagW4B3FullPipe>);
    m.impl("gather8_w4_b4_full_pipe", &gather8_ultra_op<&launch_v47_gather8_w4_b4_full_pipe, kTagW4B4FullPipe>);
    m.impl("gather8_w4_b3_full_pipe_ucout", &gather8_ultra_impl<&launch_v47_gather8_w4_b3_full_pipe, kTagW4B3FullPipeUcOut>);
}

TORCH_LIBRARY_IMPL(v47_ep_gather8_ultra_pipe, CatchAll, m)
{
    m.impl("query_uc_offset", &query_uc_offset_op);
}

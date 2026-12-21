// Host TORCH_LIBRARY bindings for v20_fused_sh_gu_swiglu:
//   - run_nz          : Fused Shared-Expert Gate+Up (FRACTAL_NZ [2048, 3072]) + FP32 SwiGLU -> [M, 1536] BF16
//   - run_cm          : Fused Shared-Expert Gate+Up (ND [3072, 2048] ColumnMajor) + FP32 SwiGLU -> [M, 1536] BF16
//   - workspace_bytes : 128 KiB / AIC core (2.5 MiB @ 20 AIC, 3.0 MiB @ 24 AIC)
// Zero direct libruntime.so dependency (dlsym RTLD_DEFAULT), zero RPATH/RUNPATH.

#include "v20_fused_sh_gu_swiglu_launch.h"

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
#include <mutex>
#include <unordered_map>

namespace {

using at::Tensor;
using namespace v20_sh_gu;

uint64_t query_uc_offset(int device)
{
    const char* auto_uc = std::getenv("AUTO_USE_UC_MEMORY");
    if (device < 0 || !auto_uc || std::strcmp(auto_uc, "1") != 0) {
        return 0u;
    }
    static std::mutex lock;
    static std::unordered_map<int, uint64_t> cache;
    const std::lock_guard<std::mutex> guard(lock);
    auto it = cache.find(device);
    if (it != cache.end()) {
        return it->second;
    }
    using QueryFn = int (*)(int32_t, uint64_t*);
    auto fn = reinterpret_cast<QueryFn>(dlsym(RTLD_DEFAULT, "rtGetL2CacheOffset"));
    uint64_t off = 0u;
    if (!fn || fn(device, &off) != 0 || off == 0u || (off % 32u) != 0u) {
        return 0u;
    }
    cache.emplace(device, off);
    return off;
}

uint64_t query_ffts_ctrl()
{
    using GetCtrlFn = int (*)(uint64_t*, uint32_t*);
    static const auto fn = reinterpret_cast<GetCtrlFn>(dlsym(RTLD_DEFAULT, "rtGetC2cCtrlAddr"));
    TORCH_CHECK(fn != nullptr, "rtGetC2cCtrlAddr unavailable in RTLD_DEFAULT");
    uint64_t ctrl = 0u;
    uint32_t bytes = 0u;
    const int rc = fn(&ctrl, &bytes);
    TORCH_CHECK(rc == 0 && ctrl != 0u, "rtGetC2cCtrlAddr failed with rc=", rc);
    return ctrl;
}

uint32_t query_hw_aic_cores(int device)
{
    static std::mutex lock;
    static std::unordered_map<int, uint32_t> cache;
    const std::lock_guard<std::mutex> guard(lock);
    auto it = cache.find(device);
    if (it != cache.end()) {
        return it->second;
    }
    uint32_t hw_aic = 0u;
    using GetAiCoreCntFn = int (*)(uint32_t*);
    auto fn = reinterpret_cast<GetAiCoreCntFn>(dlsym(RTLD_DEFAULT, "rtGetAiCoreCount"));
    if (fn != nullptr) {
        uint32_t cnt = 0u;
        if (fn(&cnt) == 0 && cnt >= 1u && cnt <= kMaxAicCores) {
            hw_aic = cnt;
        }
    }
    if (hw_aic > 0u) {
        cache.emplace(device, hw_aic);
    }
    return hw_aic;
}

uint32_t resolve_aic_cores(int64_t requested, int device)
{
    uint32_t hw_aic = (device >= 0) ? query_hw_aic_cores(device) : 0u;
    uint32_t cores = 0u;
    if (requested > 0) {
        TORCH_CHECK(requested <= static_cast<int64_t>(kMaxAicCores), "aic_cores exceeds kMaxAicCores");
        cores = static_cast<uint32_t>(requested);
    } else {
        for (const char* env_name : {"V20_SH_GU_AIC_CORES", "V19_MOE_AIC_CORES", "V18_MOE_AIC_CORES", "T15_AIC_CORES"}) {
            const char* val = std::getenv(env_name);
            if (val && val[0] != '\0') {
                long parsed = std::strtol(val, nullptr, 10);
                if (parsed >= 1 && parsed <= static_cast<long>(kMaxAicCores)) {
                    cores = static_cast<uint32_t>(parsed);
                    break;
                }
            }
        }
        if (cores == 0u) {
            cores = (hw_aic > 0u) ? hw_aic : 20u;
        }
    }
    if (hw_aic > 0u && cores > hw_aic) {
        cores = hw_aic;
    }
    return cores;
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

bool ranges_overlap(const Tensor& a, const Tensor& b)
{
    const auto pa = reinterpret_cast<uintptr_t>(a.data_ptr());
    const auto pb = reinterpret_cast<uintptr_t>(b.data_ptr());
    return pa <= pb ? (pb - pa) < static_cast<uintptr_t>(a.nbytes())
                    : (pa - pb) < static_cast<uintptr_t>(b.nbytes());
}

void* apply_uc_mut(void* p, uint64_t uc_off)
{
    const auto base = reinterpret_cast<uintptr_t>(p);
    TORCH_CHECK(uc_off <= std::numeric_limits<uintptr_t>::max() - base, "UC pointer overflow");
    return reinterpret_cast<void*>(base + uc_off);
}

const void* apply_uc_const(const void* p, uint64_t uc_off)
{
    const auto base = reinterpret_cast<uintptr_t>(p);
    TORCH_CHECK(uc_off <= std::numeric_limits<uintptr_t>::max() - base, "UC pointer overflow");
    return reinterpret_cast<const void*>(base + uc_off);
}

using ShGuLaunchFn = void (*)(
    void*, uint64_t, const void*, const void*, void*, void*, uint32_t, uint32_t);

template <ShGuLaunchFn Fn, bool kExpectNz>
void sh_gu_swiglu_op(
    const Tensor& x_bf16,
    const Tensor& w_gu_paired,
    const Tensor& ws,
    const Tensor& act_out,
    int64_t aic_cores_arg,
    bool uc_x,
    bool uc_out)
{
    TORCH_CHECK(x_bf16.defined() && x_bf16.device().type() == c10::DeviceType::PrivateUse1, "x must be NPU tensor");
    const auto dev = x_bf16.device();
    const c10::DeviceGuard guard(dev);

    check_nd(x_bf16, dev, at::kBFloat16, "x_bf16");
    TORCH_CHECK(x_bf16.dim() == 2 && x_bf16.size(0) > 0 && x_bf16.size(1) == static_cast<int64_t>(kK),
                "x_bf16 must be [M>0, 2048] BF16");
    const int64_t m_rows = x_bf16.size(0);

    if constexpr (kExpectNz) {
        check_storage(w_gu_paired, dev, at::kBFloat16, "w_gu_paired_nz");
        const auto fmt = at_npu::native::get_npu_format(w_gu_paired);
        TORCH_CHECK(
            w_gu_paired.dim() == 2 && w_gu_paired.size(0) == static_cast<int64_t>(kK) &&
                w_gu_paired.size(1) == static_cast<int64_t>(kGuN) && w_gu_paired.storage_offset() == 0 &&
                w_gu_paired.is_contiguous() && fmt == ACL_FORMAT_FRACTAL_NZ,
            "w_gu_paired_nz must be [2048, 1536] BF16 FRACTAL_NZ (29), got format=", fmt);
    } else {
        check_nd(w_gu_paired, dev, at::kBFloat16, "w_gu_paired_cm");
        TORCH_CHECK(
            w_gu_paired.dim() == 2 && w_gu_paired.size(0) == static_cast<int64_t>(kGuN) &&
                w_gu_paired.size(1) == static_cast<int64_t>(kK),
            "w_gu_paired_cm must be [1536, 2048] ND BF16");
    }

    check_nd(act_out, dev, at::kBFloat16, "act_out");
    TORCH_CHECK(act_out.dim() == 2 && act_out.size(0) == m_rows && act_out.size(1) == static_cast<int64_t>(kInter),
                "act_out must be [M, 768] BF16");

    const uint32_t cores = resolve_aic_cores(aic_cores_arg, dev.index());
    const int64_t need_ws = static_cast<int64_t>(cores) * static_cast<int64_t>(kTotalWsBytesPerCore);
    check_nd(ws, dev, at::kByte, "ws");
    TORCH_CHECK(ws.dim() == 1 && ws.numel() >= need_ws,
                "ws undersized (need ", need_ws, " B = 128 KiB * aic_cores, got ", ws.numel(), ")");

    TORCH_CHECK(!ranges_overlap(ws, x_bf16) && !ranges_overlap(ws, w_gu_paired) && !ranges_overlap(ws, act_out),
                "ws overlap");
    TORCH_CHECK(!ranges_overlap(x_bf16, act_out), "x_bf16 / act_out overlap");

    const uint64_t ctrl = query_ffts_ctrl();
    const uint64_t uc_off = (uc_x || uc_out) ? query_uc_offset(dev.index()) : 0u;
    const void* px = uc_x ? apply_uc_const(x_bf16.data_ptr(), uc_off) : x_bf16.data_ptr();
    const void* pw = w_gu_paired.data_ptr();
    void* pws = ws.data_ptr();
    void* pout = uc_out ? apply_uc_mut(act_out.data_ptr(), uc_off) : act_out.data_ptr();
    const uint32_t m_u32 = static_cast<uint32_t>(m_rows);

    auto stream = c10_npu::getCurrentNPUStream(dev.index()).stream();
    auto launch = [stream, ctrl, px, pw, pws, pout, m_u32, cores]() -> int {
        Fn(stream, ctrl, px, pw, pws, pout, m_u32, cores);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("V20FusedShGuSwiGluMix", launch);
}

int64_t workspace_bytes_op(int64_t aic_cores_arg)
{
    const uint32_t cores = resolve_aic_cores(aic_cores_arg, -1);
    return static_cast<int64_t>(cores) * static_cast<int64_t>(kTotalWsBytesPerCore);
}

} // namespace

#define V20_SH_GU_SIG "(Tensor x_bf16, Tensor w_gu_paired, Tensor(a!) ws, Tensor(b!) act_out, int aic_cores, bool uc_x, bool uc_out) -> ()"

TORCH_LIBRARY(v20_fused_sh_gu_swiglu, m)
{
    m.def("run_nz" V20_SH_GU_SIG);
    m.def("run_cm" V20_SH_GU_SIG);
    m.def("workspace_bytes(int aic_cores) -> int");
}

TORCH_LIBRARY_IMPL(v20_fused_sh_gu_swiglu, PrivateUse1, m)
{
    m.impl("run_nz", &sh_gu_swiglu_op<&launch_v20_fused_sh_gu_swiglu_nz, true>);
    m.impl("run_cm", &sh_gu_swiglu_op<&launch_v20_fused_sh_gu_swiglu_cm, false>);
}

TORCH_LIBRARY_IMPL(v20_fused_sh_gu_swiglu, CatchAll, m)
{
    m.impl("workspace_bytes", &workspace_bytes_op);
}

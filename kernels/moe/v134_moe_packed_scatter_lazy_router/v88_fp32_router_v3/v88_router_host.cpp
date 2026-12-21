// Host TORCH_LIBRARY (`v88_fp32_router_v3`) for Weapon #88-Router:
//   - Hardened `OpCommand::RunOpApi` (ZERO `at::Tensor` capture!), per-device cached `ffts_ctrl`,
//     32B alignment checks, full canonical non-aliasing checks, scalar `workspace_bytes` in `CatchAll`!

#include "v88_router_launch.h"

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
using namespace v88_rtr;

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

uint64_t query_ffts_ctrl(int device)
{
    static std::mutex lock;
    static std::unordered_map<int, uint64_t> cache;
    const std::lock_guard<std::mutex> guard(lock);
    auto it = cache.find(device);
    if (it != cache.end()) {
        return it->second;
    }
    using GetCtrlFn = int (*)(uint64_t*, uint32_t*);
    static const auto fn = reinterpret_cast<GetCtrlFn>(dlsym(RTLD_DEFAULT, "rtGetC2cCtrlAddr"));
    TORCH_CHECK(fn != nullptr, "v88_rtr: rtGetC2cCtrlAddr unavailable");
    uint64_t ctrl = 0u;
    uint32_t bytes = 0u;
    const int rc = fn(&ctrl, &bytes);
    TORCH_CHECK(rc == 0 && ctrl != 0u, "v88_rtr: rtGetC2cCtrlAddr failed rc=", rc);
    cache.emplace(device, ctrl);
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
    uint32_t hw = 0u;
    using GetAiCoreCntFn = int (*)(uint32_t*);
    auto fn = reinterpret_cast<GetAiCoreCntFn>(dlsym(RTLD_DEFAULT, "rtGetAiCoreCount"));
    if (fn != nullptr) {
        uint32_t cnt = 0u;
        if (fn(&cnt) == 0 && cnt >= 1u && cnt <= kMaxAicCores) {
            hw = cnt;
        }
    }
    if (hw > 0u) {
        cache.emplace(device, hw);
    }
    return hw;
}

uint32_t resolve_aic_cores(int64_t requested, int device)
{
    const uint32_t hw = (device >= 0) ? query_hw_aic_cores(device) : 0u;
    uint32_t cores = 0u;
    if (requested > 0) {
        TORCH_CHECK(requested <= static_cast<int64_t>(kMaxAicCores), "v88_rtr: aic_cores exceeds kMaxAicCores");
        cores = static_cast<uint32_t>(requested);
    } else {
        cores = (hw > 0u) ? hw : 20u;
    }
    if (hw > 0u && cores > hw) {
        cores = hw;
    }
    return cores;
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

const void* apply_uc(const void* p, uint64_t uc_off)
{
    const auto base = reinterpret_cast<uintptr_t>(p);
    TORCH_CHECK(uc_off <= std::numeric_limits<uintptr_t>::max() - base, "v88_rtr: UC ptr overflow");
    return reinterpret_cast<const void*>(base + uc_off);
}

using RouterLaunchFn = void (*)(V88_ROUTER_LAUNCH_ARGS);

bool v88_lazy_env_enabled()
{
    const char* v = std::getenv("V88_LAZY_MERGE");
    return (v != nullptr && v[0] == '1' && v[1] == '\0');
}

template <RouterLaunchFn Fn, RouterLaunchFn FnLazy = Fn>
void router_v88_op(
    const Tensor& x_bf16,
    const Tensor& w_f32,
    const Tensor& bias_f32,
    const Tensor& ws,
    const Tensor& idx_out,
    const Tensor& sc_out,
    double route_scale,
    bool ep2_interleave,
    int64_t aic_cores_arg,
    bool uc_x)
{
    TORCH_CHECK(x_bf16.defined() && x_bf16.device().type() == c10::DeviceType::PrivateUse1, "v88_rtr: NPU tensor required");
    const auto dev = x_bf16.device();
    const c10::DeviceGuard guard(dev);

    check_nd(x_bf16, dev, at::kBFloat16, "x_bf16");
    TORCH_CHECK(x_bf16.dim() == 2 && x_bf16.size(0) > 0 && x_bf16.size(1) == static_cast<int64_t>(kK),
                "v88_rtr: x_bf16 must be [N>0, 2048] BF16");
    const int64_t n_rows = x_bf16.size(0);
    TORCH_CHECK(n_rows <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()), "v88_rtr: n_rows overflow");

    check_nd(w_f32, dev, at::kFloat, "w_f32");
    TORCH_CHECK(w_f32.dim() == 2 && w_f32.size(0) == static_cast<int64_t>(kN) && w_f32.size(1) == static_cast<int64_t>(kK),
                "v88_rtr: w_f32 must be [128, 2048] FP32");

    check_nd(bias_f32, dev, at::kFloat, "bias_f32");
    TORCH_CHECK(bias_f32.dim() == 1 && bias_f32.size(0) == static_cast<int64_t>(kN),
                "v88_rtr: bias_f32 must be [128] FP32");

    const uint32_t cores = resolve_aic_cores(aic_cores_arg, dev.index());
    const int64_t need_ws = static_cast<int64_t>(cores) * static_cast<int64_t>(kTotalWsBytesPerCore);
    check_nd(ws, dev, at::kByte, "ws");
    TORCH_CHECK(ws.dim() == 1 && ws.numel() >= need_ws, "v88_rtr: ws undersized");

    check_nd(idx_out, dev, at::kInt, "idx_out");
    TORCH_CHECK(idx_out.dim() == 2 && idx_out.size(0) == n_rows && idx_out.size(1) == static_cast<int64_t>(kTopK),
                "v88_rtr: idx_out must be [N, 8] int32");

    check_nd(sc_out, dev, at::kBFloat16, "sc_out");
    TORCH_CHECK(sc_out.dim() == 2 && sc_out.size(0) == n_rows && sc_out.size(1) == static_cast<int64_t>(kTopK),
                "v88_rtr: sc_out must be [N, 8] BF16");

    TORCH_CHECK(!ranges_overlap(ws, x_bf16) && !ranges_overlap(ws, w_f32) && !ranges_overlap(ws, bias_f32) &&
                !ranges_overlap(ws, idx_out) && !ranges_overlap(ws, sc_out), "v88_rtr: ws overlap");
    TORCH_CHECK(!ranges_overlap(idx_out, x_bf16) && !ranges_overlap(idx_out, w_f32) &&
                !ranges_overlap(idx_out, bias_f32) && !ranges_overlap(idx_out, sc_out), "v88_rtr: idx_out overlap");
    TORCH_CHECK(!ranges_overlap(sc_out, x_bf16) && !ranges_overlap(sc_out, w_f32) &&
                !ranges_overlap(sc_out, bias_f32), "v88_rtr: sc_out overlap");

    const uint64_t ctrl = query_ffts_ctrl(dev.index());
    const uint64_t uc_off = uc_x ? query_uc_offset(dev.index()) : 0u;
    const void* px = (uc_x && uc_off) ? apply_uc(x_bf16.data_ptr(), uc_off) : x_bf16.data_ptr();
    const void* pw = w_f32.data_ptr();
    const void* pb = bias_f32.data_ptr();
    void* pws = ws.data_ptr();
    void* pidx = idx_out.data_ptr();
    void* psc = sc_out.data_ptr();

    const uint32_t nr = static_cast<uint32_t>(n_rows);
    const float sc = static_cast<float>(route_scale);
    const uint32_t interleave = ep2_interleave ? 1u : 0u;
    auto stream = c10_npu::getCurrentNPUStream(dev.index()).stream();

    const RouterLaunchFn eff_fn = (FnLazy != Fn && v88_lazy_env_enabled()) ? FnLazy : Fn;
    auto launch = [eff_fn, stream, ctrl, px, pw, pb, pws, pidx, psc, nr, sc, interleave, cores]() -> int {
        eff_fn(stream, ctrl, px, pw, pb, pws, pidx, psc, nr, sc, interleave, cores);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("V88Fp32RouterV3", launch);
}

int64_t workspace_bytes_op(int64_t aic_cores_arg)
{
    const uint32_t cores = resolve_aic_cores(aic_cores_arg, -1);
    return static_cast<int64_t>(cores) * static_cast<int64_t>(kTotalWsBytesPerCore);
}

} // namespace

#define V88_ROUTER_SIG "(Tensor x_bf16, Tensor w_f32, Tensor bias_f32, Tensor(a!) ws, Tensor(b!) idx_out, Tensor(c!) sc_out, float route_scale, bool ep2_interleave, int aic_cores, bool uc_x) -> ()"

TORCH_LIBRARY(v88_fp32_router_v3, m)
{
    m.def("run_k128_ctrl"      V88_ROUTER_SIG);
    m.def("run_k128_resb4"     V88_ROUTER_SIG);
    m.def("run_k128_resb4_c51" V88_ROUTER_SIG);
    m.def("run_k64_resb12"     V88_ROUTER_SIG);
    m.def("run_k64_resb12_c51"      V88_ROUTER_SIG);
    m.def("run_k128_resb4_lazy"     V88_ROUTER_SIG);
    m.def("run_k128_resb4_c51_lazy" V88_ROUTER_SIG);
    m.def("run_k64_resb12_lazy"     V88_ROUTER_SIG);
    m.def("run_k64_resb12_c51_lazy" V88_ROUTER_SIG);
    m.def("workspace_bytes(int aic_cores) -> int");
}

TORCH_LIBRARY_IMPL(v88_fp32_router_v3, PrivateUse1, m)
{
    m.impl("run_k128_ctrl",           TORCH_FN((router_v88_op<&launch_v88_router_k128_ctrl>)));
    m.impl("run_k128_resb4",          TORCH_FN((router_v88_op<&launch_v88_router_k128_resb4, &launch_v88_router_k128_resb4_lazy>)));
    m.impl("run_k128_resb4_c51",      TORCH_FN((router_v88_op<&launch_v88_router_k128_resb4_c51, &launch_v88_router_k128_resb4_c51_lazy>)));
    m.impl("run_k64_resb12",          TORCH_FN((router_v88_op<&launch_v88_router_k64_resb12, &launch_v88_router_k64_resb12_lazy>)));
    m.impl("run_k64_resb12_c51",      TORCH_FN((router_v88_op<&launch_v88_router_k64_resb12_c51, &launch_v88_router_k64_resb12_c51_lazy>)));
    m.impl("run_k128_resb4_lazy",     TORCH_FN((router_v88_op<&launch_v88_router_k128_resb4_lazy>)));
    m.impl("run_k128_resb4_c51_lazy", TORCH_FN((router_v88_op<&launch_v88_router_k128_resb4_c51_lazy>)));
    m.impl("run_k64_resb12_lazy",     TORCH_FN((router_v88_op<&launch_v88_router_k64_resb12_lazy>)));
    m.impl("run_k64_resb12_c51_lazy", TORCH_FN((router_v88_op<&launch_v88_router_k64_resb12_c51_lazy>)));
}

TORCH_LIBRARY_IMPL(v88_fp32_router_v3, CatchAll, m)
{
    m.impl("workspace_bytes", TORCH_FN(workspace_bytes_op));
}

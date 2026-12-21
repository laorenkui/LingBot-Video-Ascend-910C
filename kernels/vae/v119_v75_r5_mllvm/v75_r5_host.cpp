// Host TORCH_LIBRARY bindings for Weapon #75-R5 (`v75_r5_vae_up2_2x_mix`):
//   - Hardened `P0-75-01/02/03`: STRICT `FRACTAL_Z_3D (33)` only, 32B bias alignment, uint32 Fixpipe dstStride bounds,
//     non-aliasing checks, and optional hardware-coherent `UC_OUT` (`rtGetL2CacheOffset` when `AUTO_USE_UC_MEMORY=1`).
//   - 100% `TASK_QUEUE_ENABLE=1` safe: ZERO `at::Tensor` capture in `OpCommand::RunOpApi`, scalar ops in `CatchAll`!

#include "v75_r5_launch.h"

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <c10/util/Optional.h>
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
using namespace v75_r5;

constexpr int64_t kAclFmtNdc1Hwc0 = 32;
constexpr int64_t kAclFmtFz3d = 33;

uint64_t query_ffts_ctrl()
{
    using GetCtrlFn = int (*)(uint64_t*, uint32_t*);
    static const auto fn = reinterpret_cast<GetCtrlFn>(dlsym(RTLD_DEFAULT, "rtGetC2cCtrlAddr"));
    TORCH_CHECK(fn != nullptr, "v75_r5: rtGetC2cCtrlAddr unavailable");
    uint64_t ctrl = 0u;
    uint32_t bytes = 0u;
    const int rc = fn(&ctrl, &bytes);
    TORCH_CHECK(rc == 0 && ctrl != 0u, "v75_r5: rtGetC2cCtrlAddr failed rc=", rc);
    return ctrl;
}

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
    TORCH_CHECK(requested >= 0, "v75_r5: aic_cores must be >= 0");
    const uint32_t hw = (device >= 0) ? query_hw_aic_cores(device) : 0u;
    if (requested > 0) {
        TORCH_CHECK(requested <= static_cast<int64_t>(kMaxAicCores), "v75_r5: aic_cores exceeds kMaxAicCores");
        uint32_t cores = static_cast<uint32_t>(requested);
        if (hw > 0u && cores > hw) {
            cores = hw;
        }
        return cores;
    }
    if (hw > 0u) {
        return hw;
    }
    for (const char* env_name : {"V75_UP2_AIC_CORES", "V51D_C192_AIC_CORES", "T14_AIC_CORES"}) {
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

bool ranges_overlap(const void* a, size_t a_bytes, const void* b, size_t b_bytes)
{
    if (!a || !b || a_bytes == 0u || b_bytes == 0u) {
        return false;
    }
    const auto a0 = reinterpret_cast<uintptr_t>(a);
    const auto b0 = reinterpret_cast<uintptr_t>(b);
    return (a0 < b0 + b_bytes) && (b0 < a0 + a_bytes);
}

int64_t check_ndc(const Tensor& t, const at::Device& dev, int64_t expect_c, const char* name)
{
    TORCH_CHECK(t.defined() && t.device() == dev && t.scalar_type() == at::kBFloat16 && !t.is_neg(),
                name, ": must be NPU BF16");
    TORCH_CHECK(t.dim() == 5 && t.size(0) == 1 && t.size(1) == expect_c, name, ": shape must be [1, C, T, H, W]");
    TORCH_CHECK(t.storage_offset() == 0, name, ": storage_offset must be 0");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 32u == 0u, name, ": must be 32B aligned");
    const int64_t fmt = static_cast<int64_t>(at_npu::native::get_npu_format(t));
    TORCH_CHECK(fmt == kAclFmtNdc1Hwc0, name, ": expected ACL_FORMAT_NDC1HWC0 (32), got ", fmt);
    const int64_t need_bytes = t.size(2) * (expect_c / static_cast<int64_t>(kC0)) * t.size(3) * t.size(4) *
                               static_cast<int64_t>(kC0) * 2;
    TORCH_CHECK(static_cast<int64_t>(t.storage().nbytes()) >= need_bytes, name, ": storage undersized");
    return need_bytes;
}

int64_t workspace_bytes_op(int64_t aic_cores_arg)
{
    const uint32_t cores = (aic_cores_arg > 0 && aic_cores_arg <= static_cast<int64_t>(kMaxAicCores))
        ? static_cast<uint32_t>(aic_cores_arg)
        : kMaxAicCores;
    return static_cast<int64_t>(static_cast<std::size_t>(cores) * kRingBytesPerCore);
}

int64_t uc_offset_op(int64_t device)
{
    return static_cast<int64_t>(query_uc_offset(static_cast<int>(device)));
}

using LaunchFn = void (*)(V75_R5_LAUNCH_ARGS);

template <LaunchFn Fn, bool USE_UC_OUT>
void run_op_impl(
    const Tensor& x,
    const c10::optional<Tensor>& h_add_opt,
    const Tensor& w_fz3d,
    const c10::optional<Tensor>& bias_opt,
    const Tensor& ring_ws,
    const Tensor& out,
    int64_t crop_ws_arg,
    int64_t crop_wc_arg,
    int64_t aic_cores_arg)
{
    TORCH_CHECK(x.defined() && x.device().type() == c10::DeviceType::PrivateUse1, "v75_r5: NPU tensor required");
    const auto dev = x.device();
    const c10::DeviceGuard guard(dev);

    const int64_t x_bytes = check_ndc(x, dev, static_cast<int64_t>(kCin), "x");
    const int64_t T = x.size(2);
    const int64_t H_in = x.size(3);
    const int64_t W_in = x.size(4);
    TORCH_CHECK(T > 0 && H_in > 0 && W_in > 0 && W_in <= 65535 && H_in <= 32767,
                "v75_r5: invalid input dims (T, H_in, W_in)");
    TORCH_CHECK(crop_ws_arg >= 0 && crop_wc_arg > 0 && crop_ws_arg + crop_wc_arg <= W_in && (2 * crop_wc_arg) <= 65535,
                "v75_r5: invalid crop (ws, wc) for W_in=", W_in);
    TORCH_CHECK((2 * H_in) * (2 * crop_wc_arg) <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
                "v75_r5: H_out * W_out exceeds uint32 Fixpipe dstStride");

    const bool has_add = h_add_opt.has_value() && h_add_opt->defined() && h_add_opt->numel() > 0;
    int64_t add_bytes = 0;
    if (has_add) {
        add_bytes = check_ndc(*h_add_opt, dev, static_cast<int64_t>(kCin), "h_add");
        TORCH_CHECK(h_add_opt->sizes() == x.sizes(), "v75_r5: h_add shape mismatch");
    }

    // P0-75-01: STRICT FRACTAL_Z_3D (33) ONLY — never silently accept raw NCDHW!
    TORCH_CHECK(w_fz3d.defined() && w_fz3d.device() == dev && w_fz3d.scalar_type() == at::kBFloat16 && !w_fz3d.is_neg(),
                "v75_r5: w_fz3d must be NPU BF16");
    TORCH_CHECK(w_fz3d.storage_offset() == 0 && reinterpret_cast<uintptr_t>(w_fz3d.data_ptr()) % 32u == 0u,
                "v75_r5: w_fz3d alignment/offset mismatch");
    const int64_t w_fmt = static_cast<int64_t>(at_npu::native::get_npu_format(w_fz3d));
    TORCH_CHECK(w_fmt == kAclFmtFz3d, "v75_r5: w_fz3d MUST be FRACTAL_Z_3D (33), got fmt=", w_fmt);
    TORCH_CHECK(w_fz3d.dim() == 5 && w_fz3d.size(0) == static_cast<int64_t>(kCout) &&
                    w_fz3d.size(1) == static_cast<int64_t>(kCin) && w_fz3d.size(2) == 1 &&
                    w_fz3d.size(3) == static_cast<int64_t>(kKh) && w_fz3d.size(4) == static_cast<int64_t>(kKw),
                "v75_r5: w_fz3d logical shape must be [96, 192, 1, 3, 3]");
    TORCH_CHECK(static_cast<int64_t>(w_fz3d.storage().nbytes()) >= static_cast<int64_t>(kWBytes),
                "v75_r5: w_fz3d storage undersized");

    const bool has_bias = bias_opt.has_value() && bias_opt->defined() && bias_opt->numel() > 0;
    if (has_bias) {
        TORCH_CHECK(bias_opt->device() == dev && bias_opt->scalar_type() == at::kFloat &&
                        bias_opt->is_contiguous() && bias_opt->numel() == static_cast<int64_t>(kCout) &&
                        reinterpret_cast<uintptr_t>(bias_opt->data_ptr()) % 32u == 0u,
                    "v75_r5: bias_f32 must be 32B-aligned contiguous [96] FP32 NPU tensor");
    }

    const int64_t out_bytes = check_ndc(out, dev, static_cast<int64_t>(kCout), "out");
    TORCH_CHECK(out.size(2) == T && out.size(3) == 2 * H_in && out.size(4) == 2 * crop_wc_arg,
                "v75_r5: out shape must be [1, 96, T, 2*H_in, 2*crop_wc]");

    const uint32_t cores = resolve_aic_cores(aic_cores_arg, dev.index());
    const int64_t need_ws = workspace_bytes_op(static_cast<int64_t>(cores));
    TORCH_CHECK(ring_ws.defined() && ring_ws.device() == dev && ring_ws.scalar_type() == at::kByte &&
                    ring_ws.is_contiguous() && static_cast<int64_t>(ring_ws.nbytes()) >= need_ws &&
                    reinterpret_cast<uintptr_t>(ring_ws.data_ptr()) % 32u == 0u,
                "v75_r5: ring_ws must be contiguous uint8 >= ", need_ws, " B and 32B aligned");

    const void* x_p = x.data_ptr();
    const void* add_p = has_add ? h_add_opt->data_ptr() : x_p;
    const void* w_p = w_fz3d.data_ptr();
    const void* b_p = has_bias ? bias_opt->data_ptr() : nullptr;
    void* ws_p = ring_ws.data_ptr();
    void* out_raw_p = out.data_ptr();

    // Non-aliasing checks on canonical addresses BEFORE applying optional UC offset!
    // Covers ALL output/workspace pairs against x, h_add, w_fz3d, and bias_f32 (per GPT Turn 24 Section 5.1!).
    const size_t b_bytes = has_bias ? static_cast<size_t>(kCout) * sizeof(float) : 0u;
    TORCH_CHECK(!ranges_overlap(out_raw_p, static_cast<size_t>(out_bytes), x_p, static_cast<size_t>(x_bytes)) &&
                    !ranges_overlap(out_raw_p, static_cast<size_t>(out_bytes), ws_p, static_cast<size_t>(need_ws)) &&
                    !ranges_overlap(out_raw_p, static_cast<size_t>(out_bytes), w_p, static_cast<size_t>(kWBytes)) &&
                    !ranges_overlap(ws_p, static_cast<size_t>(need_ws), x_p, static_cast<size_t>(x_bytes)) &&
                    !ranges_overlap(ws_p, static_cast<size_t>(need_ws), w_p, static_cast<size_t>(kWBytes)) &&
                    (!has_add || (!ranges_overlap(out_raw_p, static_cast<size_t>(out_bytes), add_p, static_cast<size_t>(add_bytes)) &&
                                  !ranges_overlap(ws_p, static_cast<size_t>(need_ws), add_p, static_cast<size_t>(add_bytes)))) &&
                    (!has_bias || (!ranges_overlap(out_raw_p, static_cast<size_t>(out_bytes), b_p, b_bytes) &&
                                   !ranges_overlap(ws_p, static_cast<size_t>(need_ws), b_p, b_bytes))),
                "v75_r5: input/output/workspace/weight/bias aliasing detected");

    void* out_p = out_raw_p;
    if constexpr (USE_UC_OUT) {
        const uint64_t uc_off = query_uc_offset(dev.index());
        TORCH_CHECK(uc_off <= std::numeric_limits<uintptr_t>::max() - reinterpret_cast<uintptr_t>(out_raw_p),
                    "v75_r5: out_p + uc_offset overflow");
        out_p = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(out_raw_p) + static_cast<uintptr_t>(uc_off));
    }

    void* stream = c10_npu::getCurrentNPUStream(dev.index()).stream();
    const uint64_t ffts_ctrl = query_ffts_ctrl();
    const uint32_t t_u = static_cast<uint32_t>(T);
    const uint32_t h_u = static_cast<uint32_t>(H_in);
    const uint32_t w_u = static_cast<uint32_t>(W_in);
    const uint32_t ws_u = static_cast<uint32_t>(crop_ws_arg);
    const uint32_t wc_u = static_cast<uint32_t>(crop_wc_arg);
    const uint32_t ha_u = has_add ? 1u : 0u;
    const uint32_t hb_u = has_bias ? 1u : 0u;

    auto cmd = [stream, ffts_ctrl, x_p, add_p, w_p, b_p, ws_p, out_p,
                t_u, h_u, w_u, ws_u, wc_u, ha_u, hb_u, cores]() -> int {
        Fn(stream, ffts_ctrl, x_p, add_p, w_p, b_p, ws_p, out_p,
           t_u, h_u, w_u, ws_u, wc_u, ha_u, hb_u, cores);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("V75R5VaeUp2Conv2xMix", cmd);
}

#define V75_R5_SIG "(Tensor x, Tensor? h_add, Tensor w_fz3d, Tensor? bias_f32, Tensor(a!) ring_ws, Tensor(b!) out, int crop_ws, int crop_wc, int aic_cores) -> ()"

TORCH_LIBRARY(v75_r5_vae_up2_2x_mix, m)
{
    m.def("workspace_bytes(int aic_cores) -> int");
    m.def("uc_offset(int device) -> int");
    m.def("run" V75_R5_SIG);
    m.def("run_direct_d8" V75_R5_SIG);
    m.def("run_direct_l1p_d8" V75_R5_SIG);
    m.def("run_direct_l1p_frame" V75_R5_SIG);
    m.def("run_direct_l1p_frame_uc" V75_R5_SIG);
}

TORCH_LIBRARY_IMPL(v75_r5_vae_up2_2x_mix, PrivateUse1, m)
{
    m.impl("run", TORCH_FN((run_op_impl<&launch_v75_r5_direct_l1p_frame, false>)));
    m.impl("run_direct_d8", TORCH_FN((run_op_impl<&launch_v75_r5_direct_d8, false>)));
    m.impl("run_direct_l1p_d8", TORCH_FN((run_op_impl<&launch_v75_r5_direct_l1p_d8, false>)));
    m.impl("run_direct_l1p_frame", TORCH_FN((run_op_impl<&launch_v75_r5_direct_l1p_frame, false>)));
    m.impl("run_direct_l1p_frame_uc", TORCH_FN((run_op_impl<&launch_v75_r5_direct_l1p_frame, true>)));
}

TORCH_LIBRARY_IMPL(v75_r5_vae_up2_2x_mix, CatchAll, m)
{
    m.impl("workspace_bytes", TORCH_FN(workspace_bytes_op));
    m.impl("uc_offset", TORCH_FN(uc_offset_op));
}

} // namespace

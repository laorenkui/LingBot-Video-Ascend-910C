// Host TORCH_LIBRARY bindings for Weapon #51E (`v51e_vae_conv_out_rgb8`):
//   - conv_out_rgb8(x_ndc, w_fz3d, bias_f32, zero_bf16, ring_ws, out_u8_hwc, d_in, H, W_in, w_start, W_out, has_bias, aic_cores)
//   - workspace_bytes(aic_cores) -> 16 KiB * aic_cores (320 KiB @ 20 AIC, 384 KiB @ 24 AIC)
//   - zero_elems() -> 31,104 BF16
// Zero `at::Tensor` capture in `OpCommand::RunOpApi` lambda (prevents torch_npu TaskQueue retention).
// NEVER calls `.contiguous()` on internal-format (`ACL_FORMAT_NDC1HWC0=32` / `ACL_FORMAT_FRACTAL_Z_3D=33`) tensors!

#include "v51e_conv_out_rgb8_launch.h"

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>
#include <array>
#include <atomic>

namespace {

using at::Tensor;
using namespace v51e_conv_out;

constexpr int64_t kFmtNdc1Hwc0 = 32;
constexpr int64_t kFmtFractalZ3d = 33;

constexpr int kMaxCachedDevices = 16;
std::array<std::atomic<uint64_t>, kMaxCachedDevices> g_ffts_cache{};
std::array<std::atomic<uint32_t>, kMaxCachedDevices> g_aic_cache{};

uint64_t query_ffts_ctrl(int device)
{
    if (device >= 0 && device < kMaxCachedDevices) {
        const uint64_t cached = g_ffts_cache[static_cast<size_t>(device)].load(std::memory_order_acquire);
        if (cached != 0u) {
            return cached;
        }
    }
    using GetCtrlFn = int (*)(uint64_t*, uint32_t*);
    static const auto fn = reinterpret_cast<GetCtrlFn>(dlsym(RTLD_DEFAULT, "rtGetC2cCtrlAddr"));
    TORCH_CHECK(fn != nullptr, "rtGetC2cCtrlAddr unavailable");
    uint64_t ctrl = 0u;
    uint32_t bytes = 0u;
    const int rc = fn(&ctrl, &bytes);
    TORCH_CHECK(rc == 0 && ctrl != 0u, "rtGetC2cCtrlAddr failed rc=", rc);
    if (device >= 0 && device < kMaxCachedDevices) {
        g_ffts_cache[static_cast<size_t>(device)].store(ctrl, std::memory_order_release);
    }
    return ctrl;
}

uint32_t query_hw_aic_cores(int device)
{
    if (device >= 0 && device < kMaxCachedDevices) {
        const uint32_t cached = g_aic_cache[static_cast<size_t>(device)].load(std::memory_order_acquire);
        if (cached != 0u) {
            return cached;
        }
    }
    uint32_t hw_aic = 0u;
    using GetAiCoreCntFn = int (*)(uint32_t*);
    static const auto fn = reinterpret_cast<GetAiCoreCntFn>(dlsym(RTLD_DEFAULT, "rtGetAiCoreCount"));
    if (fn != nullptr) {
        uint32_t cnt = 0u;
        if (fn(&cnt) == 0 && cnt >= 1u && cnt <= kMaxAicCores) {
            hw_aic = cnt;
        }
    }
    if (hw_aic > 0u && device >= 0 && device < kMaxCachedDevices) {
        g_aic_cache[static_cast<size_t>(device)].store(hw_aic, std::memory_order_release);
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
        cores = (hw_aic > 0u) ? hw_aic : 20u;
    }
    if (hw_aic > 0u && cores > hw_aic) {
        cores = hw_aic;
    }
    return cores;
}

void conv_out_rgb8_op(
    const Tensor& x_ndc,
    const Tensor& w_fz3d,
    const Tensor& bias_f32,
    const Tensor& zero_bf16,
    const Tensor& ring_ws,
    const Tensor& out_u8_hwc,
    int64_t d_in,
    int64_t H,
    int64_t W_in,
    int64_t w_start,
    int64_t W_out,
    bool has_bias,
    int64_t aic_cores_arg)
{
    TORCH_CHECK(x_ndc.defined() && x_ndc.device().type() == c10::DeviceType::PrivateUse1, "x must be NPU tensor");
    const auto dev = x_ndc.device();
    const c10::DeviceGuard guard(dev);

    TORCH_CHECK(d_in >= static_cast<int64_t>(kKd) && H > 0 && W_in > 0 && W_out > 0 && w_start >= 0 && w_start + W_out <= W_in,
                "invalid conv_out_rgb8 geometry");
    const int64_t d_out = d_in - 2;

    TORCH_CHECK(x_ndc.scalar_type() == at::kBFloat16 && reinterpret_cast<uintptr_t>(x_ndc.data_ptr()) % 32u == 0u,
                "x_ndc must be 32B-aligned BF16");
    const auto x_fmt = static_cast<int64_t>(at_npu::native::get_npu_format(x_ndc));
    const int64_t need_x_bytes = d_in * static_cast<int64_t>(kC1) * H * W_in * static_cast<int64_t>(kC0) * 2;
    TORCH_CHECK(x_fmt == kFmtNdc1Hwc0 || static_cast<int64_t>(x_ndc.storage().nbytes()) >= need_x_bytes,
                "x_ndc storage too small");

    TORCH_CHECK(w_fz3d.defined() && w_fz3d.device() == dev && w_fz3d.scalar_type() == at::kBFloat16,
                "w_fz3d must be NPU BF16");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(w_fz3d.data_ptr()) % 32u == 0u, "w_fz3d must be 32B aligned");
    const auto w_fmt = static_cast<int64_t>(at_npu::native::get_npu_format(w_fz3d));
    if (w_fmt == kFmtFractalZ3d) {
        TORCH_CHECK(w_fz3d.dim() == 5 && w_fz3d.size(0) == 3 && w_fz3d.size(1) == 96 &&
                        w_fz3d.size(2) == 3 && w_fz3d.size(3) == 3 && w_fz3d.size(4) == 3,
                    "w_fz3d fmt=33 must have logical shape [3, 96, 3, 3, 3]");
        TORCH_CHECK(static_cast<int64_t>(w_fz3d.storage().nbytes()) >= static_cast<int64_t>(kL1BBytes),
                    "w_fz3d storage < 81 KiB");
    } else {
        TORCH_CHECK(w_fz3d.is_contiguous() && w_fz3d.nbytes() >= static_cast<int64_t>(kL1BBytes),
                    "packed w_fz3d must be contiguous >= 81 KiB");
    }

    if (has_bias) {
        TORCH_CHECK(bias_f32.defined() && bias_f32.device() == dev && bias_f32.scalar_type() == at::kFloat &&
                        bias_f32.is_contiguous() && bias_f32.numel() >= static_cast<int64_t>(kCoutPad),
                    "bias_f32 must be contiguous [16] FP32 (pad channels 3..15 with 0.0f)");
    }

    TORCH_CHECK(zero_bf16.defined() && zero_bf16.device() == dev && zero_bf16.scalar_type() == at::kBFloat16 &&
                    zero_bf16.is_contiguous() && zero_bf16.numel() >= static_cast<int64_t>(kZeroElems),
                "zero_bf16 must have >= 31,104 BF16 zeros");

    const uint32_t cores = resolve_aic_cores(aic_cores_arg, dev.index());
    const int64_t need_ws = static_cast<int64_t>(cores) * static_cast<int64_t>(kRingBytesPerCore);
    TORCH_CHECK(ring_ws.defined() && ring_ws.device() == dev && ring_ws.scalar_type() == at::kByte &&
                    ring_ws.is_contiguous() && ring_ws.numel() >= need_ws,
                "ring_ws undersized");

    TORCH_CHECK(out_u8_hwc.defined() && out_u8_hwc.device() == dev && out_u8_hwc.scalar_type() == at::kByte &&
                    out_u8_hwc.is_contiguous() && out_u8_hwc.dim() == 4 &&
                    out_u8_hwc.size(0) == d_out && out_u8_hwc.size(1) == H &&
                    out_u8_hwc.size(2) == W_out && out_u8_hwc.size(3) == 3,
                "out_u8_hwc must be contiguous [d_out, H, W_out, 3] uint8");

    const uint64_t ctrl = query_ffts_ctrl(dev.index());
    const void* px = x_ndc.data_ptr();
    const void* pw = w_fz3d.data_ptr();
    const void* pb = has_bias ? bias_f32.data_ptr() : zero_bf16.data_ptr();
    const void* pz = zero_bf16.data_ptr();
    void* pws = ring_ws.data_ptr();
    void* pout = out_u8_hwc.data_ptr();
    const uint32_t d_in_u = static_cast<uint32_t>(d_in);
    const uint32_t h_u = static_cast<uint32_t>(H);
    const uint32_t win_u = static_cast<uint32_t>(W_in);
    const uint32_t ws_u = static_cast<uint32_t>(w_start);
    const uint32_t wout_u = static_cast<uint32_t>(W_out);
    const uint32_t hb_u = has_bias ? 1u : 0u;
    auto stream = c10_npu::getCurrentNPUStream(dev.index()).stream();

    // Capture ONLY raw pointers & scalars (ZERO at::Tensor capture!)
    auto launch = [stream, ctrl, px, pw, pb, pz, pws, pout, d_in_u, h_u, win_u, ws_u, wout_u, hb_u, cores]() -> int {
        launch_v51e_conv_out_rgb8(
            stream, ctrl, px, pw, pb, pz, pws, pout,
            d_in_u, h_u, win_u, ws_u, wout_u, hb_u, cores);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("V51eConvOutRgb8", launch);
}

int64_t workspace_bytes_op(int64_t aic_cores_arg)
{
    const uint32_t cores = resolve_aic_cores(aic_cores_arg, -1);
    return static_cast<int64_t>(cores) * static_cast<int64_t>(kRingBytesPerCore);
}

int64_t zero_elems_op()
{
    return static_cast<int64_t>(kZeroElems);
}

} // namespace

TORCH_LIBRARY(v51e_vae_conv_out_rgb8, m)
{
    m.def(
        "conv_out_rgb8("
        "Tensor x_ndc, Tensor w_fz3d, Tensor bias_f32, Tensor zero_bf16, "
        "Tensor(a!) ring_ws, Tensor(b!) out_u8_hwc, "
        "int d_in, int H, int W_in, int w_start, int W_out, bool has_bias, int aic_cores) -> ()"
    );
    m.def("workspace_bytes(int aic_cores) -> int");
    m.def("zero_elems() -> int");
}

TORCH_LIBRARY_IMPL(v51e_vae_conv_out_rgb8, PrivateUse1, m)
{
    m.impl("conv_out_rgb8", &conv_out_rgb8_op);
}

TORCH_LIBRARY_IMPL(v51e_vae_conv_out_rgb8, CatchAll, m)
{
    m.impl("workspace_bytes", &workspace_bytes_op);
    m.impl("zero_elems", &zero_elems_op);
}

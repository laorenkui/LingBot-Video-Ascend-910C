// Weapon #51D-C96: Host TORCH_LIBRARY (`v51d_vae_conv3d_c96_mix`) for MIX 1:2 Fused
// NDC1HWC0 + FRACTAL_Z_3D 96->96 3x3x3 Conv3d + WanRMSNorm + SiLU + ResidualAdd + Causal T-Pad!
//
// Zero-copy compatible with CANN internal formats (`acl_format=32` NDC1HWC0, `acl_format=33` FRACTAL_Z_3D):
// NEVER calls `.contiguous()` on internal-format tensors! Checks `get_npu_format()` + `storage().nbytes()`.

#include "v51d_conv3d_c96_mix_launch.h"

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
using namespace v51d_c96;

constexpr int64_t kAclFmtNdc1Hwc0 = 32;
constexpr int64_t kAclFmtFz3d = 33;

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

uint32_t resolve_aic(int64_t req, int device)
{
    const uint32_t hw = (device >= 0) ? query_hw_aic_cores(device) : 0u;
    uint32_t cores = 0u;
    if (req > 0) {
        TORCH_CHECK(req <= static_cast<int64_t>(kMaxAicCores), "aic_cores exceeds limit");
        cores = static_cast<uint32_t>(req);
    } else {
        cores = (hw > 0u) ? hw : 20u;
    }
    if (hw > 0u && cores > hw) {
        cores = hw;
    }
    return cores;
}

void* apply_uc_mut(void* p, uint64_t uc_off)
{
    const auto base = reinterpret_cast<uintptr_t>(p);
    TORCH_CHECK(uc_off <= std::numeric_limits<uintptr_t>::max() - base, "UC ptr overflow");
    return reinterpret_cast<void*>(base + uc_off);
}

const void* apply_uc_const(const void* p, uint64_t uc_off)
{
    const auto base = reinterpret_cast<uintptr_t>(p);
    TORCH_CHECK(uc_off <= std::numeric_limits<uintptr_t>::max() - base, "UC ptr overflow");
    return reinterpret_cast<const void*>(base + uc_off);
}

void check_ndc1hwc0_c96(const Tensor& t, const at::Device& dev, int64_t exp_d, int64_t H, int64_t W, const char* name)
{
    TORCH_CHECK(t.defined() && t.device() == dev && t.scalar_type() == at::kBFloat16 && !t.is_neg(),
                name, ": must be BF16 NPU tensor");
    TORCH_CHECK(t.storage_offset() == 0, name, ": storage_offset must be 0");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 32u == 0u, name, ": must be 32B aligned");
    const int64_t fmt = static_cast<int64_t>(at_npu::native::get_npu_format(t));
    const int64_t need_bytes = exp_d * static_cast<int64_t>(kN1) * H * W * static_cast<int64_t>(kC0) * 2;
    if (fmt == kAclFmtNdc1Hwc0) {
        TORCH_CHECK(t.dim() == 5 && t.size(0) == 1 && t.size(1) == static_cast<int64_t>(kCout) &&
                    t.size(2) == exp_d && t.size(3) == H && t.size(4) == W,
                    name, ": NDC1HWC0 shape mismatch");
        TORCH_CHECK(static_cast<int64_t>(t.storage().nbytes()) >= need_bytes, name, ": storage undersized");
    } else {
        TORCH_CHECK(t.is_contiguous() && t.dim() == 5 && t.size(0) == exp_d && t.size(1) == static_cast<int64_t>(kN1) &&
                    t.size(2) == H && t.size(3) == W && t.size(4) == static_cast<int64_t>(kC0),
                    name, ": expected NDC1HWC0(32) or raw [D,6,H,W,16] ND tensor (got fmt=", fmt, ")");
    }
}

void check_weight_fz3d_c96(const Tensor& w, const at::Device& dev)
{
    TORCH_CHECK(w.defined() && w.device() == dev && w.scalar_type() == at::kBFloat16 && !w.is_neg(),
                "w_fz3d: must be BF16 NPU tensor");
    TORCH_CHECK(w.storage_offset() == 0 && reinterpret_cast<uintptr_t>(w.data_ptr()) % 32u == 0u,
                "w_fz3d: must be 32B aligned with offset 0");
    const int64_t fmt = static_cast<int64_t>(at_npu::native::get_npu_format(w));
    TORCH_CHECK(static_cast<int64_t>(w.storage().nbytes()) >= static_cast<int64_t>(kWBytes),
                "w_fz3d: storage undersized");
    if (fmt != kAclFmtFz3d) {
        TORCH_CHECK(w.is_contiguous() && static_cast<int64_t>(w.nbytes()) == static_cast<int64_t>(kWBytes),
                    "w_fz3d: expected FRACTAL_Z_3D(33) or packed 486 KiB ND buffer (got fmt=", fmt, ")");
    }
}

Tensor get_zero_buf(const at::Device& dev)
{
    static std::mutex lock;
    static std::unordered_map<int, Tensor> cache;
    const std::lock_guard<std::mutex> guard(lock);
    auto it = cache.find(dev.index());
    if (it != cache.end()) {
        return it->second;
    }
    Tensor z = at::zeros({static_cast<int64_t>(kZeroGmBytes / 2u)}, at::TensorOptions().dtype(at::kBFloat16).device(dev));
    cache.emplace(dev.index(), z);
    return z;
}

using MixLaunchFn = void (*)(V51D_MIX_LAUNCH_ARGS);

template <MixLaunchFn Fn, uint32_t MODE>
void conv3d_c96_mix_op(
    const Tensor& x,
    const Tensor& w_fz3d,
    const c10::optional<Tensor>& bias_f32_opt,
    const c10::optional<Tensor>& residual_opt,
    const c10::optional<Tensor>& gamma_f32_opt,
    const Tensor& ring_ws,
    const c10::optional<Tensor>& out_pad_opt,
    const c10::optional<Tensor>& sum_out_opt,
    int64_t pad_t_left,
    double norm_scale,
    int64_t aic_cores_arg,
    bool uc_out)
{
    TORCH_CHECK(x.defined() && x.device().type() == c10::DeviceType::PrivateUse1, "NPU tensor required");
    const auto dev = x.device();
    const c10::DeviceGuard guard(dev);

    const int64_t fmt_x = static_cast<int64_t>(at_npu::native::get_npu_format(x));
    int64_t d_in = 0, H = 0, W = 0;
    if (fmt_x == kAclFmtNdc1Hwc0) {
        TORCH_CHECK(x.dim() == 5 && x.size(0) == 1 && x.size(1) == static_cast<int64_t>(kCin));
        d_in = x.size(2);
        H = x.size(3);
        W = x.size(4);
    } else {
        TORCH_CHECK(x.dim() == 5 && x.size(1) == static_cast<int64_t>(kC1) && x.size(4) == static_cast<int64_t>(kC0));
        d_in = x.size(0);
        H = x.size(2);
        W = x.size(3);
    }
    TORCH_CHECK(d_in >= static_cast<int64_t>(kKd) && H >= 1 && W >= 1, "Invalid input shape");
    check_ndc1hwc0_c96(x, dev, d_in, H, W, "x");
    check_weight_fz3d_c96(w_fz3d, dev);

    const int64_t d_out = d_in - static_cast<int64_t>(kKd - 1u);
    TORCH_CHECK(pad_t_left >= 0 && pad_t_left <= 4, "pad_t_left must be in [0, 4]");

    const bool has_bias = bias_f32_opt.has_value() && bias_f32_opt->defined();
    Tensor bias_keep;
    if (has_bias) {
        bias_keep = *bias_f32_opt;
        TORCH_CHECK(bias_keep.device() == dev && bias_keep.scalar_type() == at::kFloat &&
                    bias_keep.is_contiguous() && bias_keep.numel() == static_cast<int64_t>(kCout),
                    "bias_f32 must be contiguous 96-elem FP32 NPU tensor");
    }

    constexpr bool kNeedAdd = (MODE == kModeAddRmsSilu || MODE == kModeAddOnly);
    constexpr bool kNeedNorm = (MODE == kModeRmsSilu || MODE == kModeAddRmsSilu);

    Tensor res_keep, gamma_keep, out_pad_keep, sum_out_keep;
    if constexpr (kNeedAdd) {
        TORCH_CHECK(residual_opt.has_value() && residual_opt->defined(), "residual required for ADD mode");
        res_keep = *residual_opt;
        check_ndc1hwc0_c96(res_keep, dev, d_out, H, W, "residual");
    }
    if constexpr (kNeedNorm) {
        TORCH_CHECK(gamma_f32_opt.has_value() && gamma_f32_opt->defined(), "gamma_f32 required for RMSNorm mode");
        gamma_keep = *gamma_f32_opt;
        TORCH_CHECK(gamma_keep.device() == dev && gamma_keep.scalar_type() == at::kFloat &&
                    gamma_keep.is_contiguous() && gamma_keep.numel() == static_cast<int64_t>(kCout),
                    "gamma_f32 must be contiguous 96-elem FP32 NPU tensor");
        TORCH_CHECK(out_pad_opt.has_value() && out_pad_opt->defined(), "out_pad required for RMSNorm mode");
        out_pad_keep = *out_pad_opt;
        check_ndc1hwc0_c96(out_pad_keep, dev, d_out + pad_t_left, H, W, "out_pad");
    }

    const bool write_sum = (MODE == kModeAddOnly) || (MODE == kModeAddRmsSilu && sum_out_opt.has_value() && sum_out_opt->defined());
    if (write_sum) {
        TORCH_CHECK(sum_out_opt.has_value() && sum_out_opt->defined(), "sum_out required");
        sum_out_keep = *sum_out_opt;
        check_ndc1hwc0_c96(sum_out_keep, dev, d_out, H, W, "sum_out");
    }

    const uint32_t cores = resolve_aic(aic_cores_arg, dev.index());
    const int64_t need_ws = static_cast<int64_t>(cores) * static_cast<int64_t>(kRingBytesPerCore);
    TORCH_CHECK(ring_ws.defined() && ring_ws.device() == dev && ring_ws.scalar_type() == at::kByte &&
                ring_ws.is_contiguous() && ring_ws.numel() >= need_ws &&
                reinterpret_cast<uintptr_t>(ring_ws.data_ptr()) % 32u == 0u,
                "ring_ws undersized or misaligned");

    Tensor zero_keep = get_zero_buf(dev);
    const uint64_t ctrl = query_ffts_ctrl();
    const uint64_t uc_off = uc_out ? query_uc_offset(dev.index()) : 0u;

    const void* p_x = x.data_ptr();
    const void* p_w = w_fz3d.data_ptr();
    const void* p_b = has_bias ? bias_keep.data_ptr() : zero_keep.data_ptr();
    const void* p_z = zero_keep.data_ptr();
    const void* p_res = kNeedAdd ? res_keep.data_ptr() : p_x;
    const void* p_gam = kNeedNorm ? gamma_keep.data_ptr() : p_b;
    void* p_ws = ring_ws.data_ptr();
    void* p_out = kNeedNorm ? ((uc_out && uc_off) ? apply_uc_mut(out_pad_keep.data_ptr(), uc_off) : out_pad_keep.data_ptr()) : p_ws;
    void* p_sum = write_sum ? ((uc_out && uc_off) ? apply_uc_mut(sum_out_keep.data_ptr(), uc_off) : sum_out_keep.data_ptr()) : p_out;

    const uint32_t d32 = static_cast<uint32_t>(d_in);
    const uint32_t h32 = static_cast<uint32_t>(H);
    const uint32_t w32 = static_cast<uint32_t>(W);
    const uint32_t pt32 = static_cast<uint32_t>(pad_t_left);
    const float sc_f = static_cast<float>(norm_scale);
    const uint32_t hb32 = has_bias ? 1u : 0u;
    const uint32_t ws32 = write_sum ? 1u : 0u;

    Tensor x_keep = x, w_keep = w_fz3d, ws_keep = ring_ws;
    auto stream = c10_npu::getCurrentNPUStream(dev.index()).stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("V51DConv3dC96Mix");
    cmd.SetCustomHandler([=]() -> int {
        Fn(stream, ctrl, p_x, p_w, p_b, p_z, p_res, p_gam, p_ws, p_out, p_sum,
           d32, h32, w32, pt32, sc_f, hb32, ws32, cores);
        (void)x_keep; (void)w_keep; (void)bias_keep; (void)zero_keep;
        (void)res_keep; (void)gamma_keep; (void)ws_keep; (void)out_pad_keep; (void)sum_out_keep;
        return 0;
    });
    cmd.Run();
}

int64_t workspace_bytes_op(int64_t aic_cores_arg)
{
    const uint32_t cores = resolve_aic(aic_cores_arg, -1);
    return static_cast<int64_t>(cores) * static_cast<int64_t>(kRingBytesPerCore);
}

} // namespace

#define V51D_MIX_SIG \
    "(Tensor x, Tensor w_fz3d, Tensor? bias_f32, Tensor? residual, Tensor? gamma_f32, " \
    "Tensor(a!) ring_ws, Tensor(b!)? out_pad, Tensor(c!)? sum_out, " \
    "int pad_t_left=0, float norm_scale=9.797958971132712, int aic_cores=0, bool uc_out=True) -> ()"

TORCH_LIBRARY(v51d_vae_conv3d_c96_mix, m)
{
    m.def("conv3d_c96_rmsnorm_silu" V51D_MIX_SIG);
    m.def("conv3d_c96_add_rmsnorm_silu" V51D_MIX_SIG);
    m.def("conv3d_c96_add_only" V51D_MIX_SIG);
    m.def("workspace_bytes(int aic_cores) -> int");
}

TORCH_LIBRARY_IMPL(v51d_vae_conv3d_c96_mix, PrivateUse1, m)
{
    m.impl("conv3d_c96_rmsnorm_silu", &conv3d_c96_mix_op<&launch_v51d_c96_rmsnorm_silu, kModeRmsSilu>);
    m.impl("conv3d_c96_add_rmsnorm_silu", &conv3d_c96_mix_op<&launch_v51d_c96_add_rmsnorm_silu, kModeAddRmsSilu>);
    m.impl("conv3d_c96_add_only", &conv3d_c96_mix_op<&launch_v51d_c96_add_only, kModeAddOnly>);
}

TORCH_LIBRARY_IMPL(v51d_vae_conv3d_c96_mix, CatchAll, m)
{
    m.impl("workspace_bytes", &workspace_bytes_op);
}

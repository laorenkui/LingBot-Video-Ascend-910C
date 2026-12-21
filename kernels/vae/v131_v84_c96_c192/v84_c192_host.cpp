// Host TORCH_LIBRARY (`v84_vae_conv3d_c192_mix`) for Weapon #84-C192:
//   - Hardened `OpCommand::RunOpApi` (ZERO `at::Tensor` capture!), strict `FRACTAL_Z_3D (33)` only,
//     full non-aliasing checks, 32B alignment checks, and scalar `workspace_bytes` in `CatchAll`!

#include "v84_c192_launch.h"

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
using namespace v84_c192;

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
    TORCH_CHECK(fn != nullptr, "v84_c192: rtGetC2cCtrlAddr unavailable");
    uint64_t ctrl = 0u;
    uint32_t bytes = 0u;
    const int rc = fn(&ctrl, &bytes);
    TORCH_CHECK(rc == 0 && ctrl != 0u, "v84_c192: rtGetC2cCtrlAddr failed rc=", rc);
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

uint32_t resolve_aic(int64_t req, int device)
{
    TORCH_CHECK(req >= 0, "v84_c192: aic_cores must be >= 0");
    const uint32_t hw = (device >= 0) ? query_hw_aic_cores(device) : 0u;
    if (req > 0) {
        TORCH_CHECK(req <= static_cast<int64_t>(kMaxAicCores), "v84_c192: aic_cores exceeds limit");
        uint32_t cores = static_cast<uint32_t>(req);
        if (hw > 0u && cores > hw) {
            cores = hw;
        }
        return cores;
    }
    return (hw > 0u) ? hw : 20u;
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

void* apply_uc_mut(void* p, uint64_t uc_off)
{
    const auto base = reinterpret_cast<uintptr_t>(p);
    TORCH_CHECK(uc_off <= std::numeric_limits<uintptr_t>::max() - base, "v84_c192: UC ptr overflow");
    return reinterpret_cast<void*>(base + uc_off);
}

int64_t check_ndc1hwc0_c192(const Tensor& t, const at::Device& dev, int64_t exp_d, int64_t H, int64_t W, const char* name)
{
    TORCH_CHECK(t.defined() && t.device() == dev && t.scalar_type() == at::kBFloat16 && !t.is_neg(),
                name, ": must be BF16 NPU tensor");
    TORCH_CHECK(t.storage_offset() == 0 && reinterpret_cast<uintptr_t>(t.data_ptr()) % 32u == 0u,
                name, ": must be 32B aligned with offset 0");
    const int64_t fmt = static_cast<int64_t>(at_npu::native::get_npu_format(t));
    TORCH_CHECK(fmt == kAclFmtNdc1Hwc0, name, ": expected NDC1HWC0(32), got fmt=", fmt);
    TORCH_CHECK(t.dim() == 5 && t.size(0) == 1 && t.size(1) == static_cast<int64_t>(kCout) &&
                t.size(2) == exp_d && t.size(3) == H && t.size(4) == W,
                name, ": NDC1HWC0 shape mismatch");
    const int64_t need_bytes = exp_d * static_cast<int64_t>(kN1) * H * W * static_cast<int64_t>(kC0) * 2;
    TORCH_CHECK(static_cast<int64_t>(t.storage().nbytes()) >= need_bytes, name, ": storage undersized");
    return need_bytes;
}

void check_weight_fz3d_c192(const Tensor& w, const at::Device& dev)
{
    TORCH_CHECK(w.defined() && w.device() == dev && w.scalar_type() == at::kBFloat16 && !w.is_neg(),
                "w_fz3d: must be BF16 NPU tensor");
    TORCH_CHECK(w.storage_offset() == 0 && reinterpret_cast<uintptr_t>(w.data_ptr()) % 32u == 0u,
                "w_fz3d: must be 32B aligned with offset 0");
    const int64_t fmt = static_cast<int64_t>(at_npu::native::get_npu_format(w));
    TORCH_CHECK(fmt == kAclFmtFz3d, "w_fz3d: MUST be FRACTAL_Z_3D(33), got fmt=", fmt);
    TORCH_CHECK(w.dim() == 5 && w.size(0) == static_cast<int64_t>(kCout) &&
                w.size(1) == static_cast<int64_t>(kCin) && w.size(2) == static_cast<int64_t>(kKd) &&
                w.size(3) == static_cast<int64_t>(kKh) && w.size(4) == static_cast<int64_t>(kKw),
                "w_fz3d: logical shape must be [192, 192, 3, 3, 3]");
    TORCH_CHECK(static_cast<int64_t>(w.storage().nbytes()) >= static_cast<int64_t>(kWBytes),
                "w_fz3d: storage undersized");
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

using MixLaunchFn = void (*)(V84_C192_LAUNCH_ARGS);

template <MixLaunchFn Fn, uint32_t MODE>
void conv3d_c192_v84_op(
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
    bool uc_out,
    const c10::optional<Tensor>& cache_out_opt,
    int64_t save_t_arg,
    const c10::optional<Tensor>& cache_in_opt,
    int64_t in_pad_t_arg)
{
    TORCH_CHECK(x.defined() && x.device().type() == c10::DeviceType::PrivateUse1, "v84_c192: NPU tensor required");
    const auto dev = x.device();
    const c10::DeviceGuard guard(dev);

    TORCH_CHECK(x.dim() == 5 && x.size(0) == 1 && x.size(1) == static_cast<int64_t>(kCin), "v84_c192: x shape mismatch");
    const int64_t d_x = x.size(2);
    const int64_t H = x.size(3);
    const int64_t W = x.size(4);
    TORCH_CHECK(in_pad_t_arg >= 0 && in_pad_t_arg <= 2, "v84_c192: in_pad_t must be in [0, 2]");
    const int64_t d_in = d_x + in_pad_t_arg;
    TORCH_CHECK(d_x >= 1 && d_in >= static_cast<int64_t>(kKd) && H >= 1 && W >= 1 && W <= 65535 && H <= 65535, "v84_c192: invalid dims");
    const int64_t x_bytes = check_ndc1hwc0_c192(x, dev, d_x, H, W, "x");
    check_weight_fz3d_c192(w_fz3d, dev);

    const bool has_cache_in = cache_in_opt.has_value() && cache_in_opt->defined() && cache_in_opt->numel() > 0;
    int64_t cache_in_t = 0;
    int64_t cache_in_bytes = 0;
    if (has_cache_in) {
        TORCH_CHECK(in_pad_t_arg > 0, "v84_c192: cache_in requires in_pad_t > 0");
        TORCH_CHECK(cache_in_opt->dim() == 5 && cache_in_opt->size(0) == 1 && cache_in_opt->size(1) == static_cast<int64_t>(kCin),
                    "v84_c192: cache_in shape mismatch");
        cache_in_t = cache_in_opt->size(2);
        TORCH_CHECK(cache_in_t >= 1 && cache_in_t <= in_pad_t_arg, "v84_c192: cache_in_t must be in [1, in_pad_t]");
        cache_in_bytes = check_ndc1hwc0_c192(*cache_in_opt, dev, cache_in_t, H, W, "cache_in");
    }

    const int64_t d_out = d_in - static_cast<int64_t>(kKd - 1u);
    TORCH_CHECK(pad_t_left >= 0 && pad_t_left <= 4, "v84_c192: pad_t_left must be in [0, 4]");
    TORCH_CHECK(save_t_arg >= 0 && save_t_arg <= 2, "v84_c192: save_t must be in [0, 2]");

    const bool has_bias = bias_f32_opt.has_value() && bias_f32_opt->defined();
    if (has_bias) {
        TORCH_CHECK(bias_f32_opt->device() == dev && bias_f32_opt->scalar_type() == at::kFloat &&
                    bias_f32_opt->is_contiguous() && bias_f32_opt->numel() == static_cast<int64_t>(kCout) &&
                    reinterpret_cast<uintptr_t>(bias_f32_opt->data_ptr()) % 32u == 0u,
                    "v84_c192: bias_f32 must be 32B-aligned contiguous [192] FP32 NPU tensor");
    }

    constexpr bool kNeedAdd = (MODE == kModeAddRmsSilu || MODE == kModeAddOnly);
    constexpr bool kNeedNorm = (MODE == kModeRmsSilu || MODE == kModeAddRmsSilu);

    int64_t res_bytes = 0, out_bytes = 0, sum_bytes = 0;
    if constexpr (kNeedAdd) {
        TORCH_CHECK(residual_opt.has_value() && residual_opt->defined(), "v84_c192: residual required");
        res_bytes = check_ndc1hwc0_c192(*residual_opt, dev, d_out, H, W, "residual");
    }
    if constexpr (kNeedNorm) {
        TORCH_CHECK(gamma_f32_opt.has_value() && gamma_f32_opt->defined(), "v84_c192: gamma_f32 required");
        TORCH_CHECK(gamma_f32_opt->device() == dev && gamma_f32_opt->scalar_type() == at::kFloat &&
                    gamma_f32_opt->is_contiguous() && gamma_f32_opt->numel() == static_cast<int64_t>(kCout) &&
                    reinterpret_cast<uintptr_t>(gamma_f32_opt->data_ptr()) % 32u == 0u,
                    "v84_c192: gamma_f32 must be 32B-aligned contiguous [192] FP32 NPU tensor");
        TORCH_CHECK(out_pad_opt.has_value() && out_pad_opt->defined(), "v84_c192: out_pad required");
        out_bytes = check_ndc1hwc0_c192(*out_pad_opt, dev, d_out + pad_t_left, H, W, "out_pad");
    }

    const bool write_sum = (MODE == kModeAddOnly) || (MODE == kModeAddRmsSilu && sum_out_opt.has_value() && sum_out_opt->defined());
    if (write_sum) {
        TORCH_CHECK(sum_out_opt.has_value() && sum_out_opt->defined(), "v84_c192: sum_out required");
        sum_bytes = check_ndc1hwc0_c192(*sum_out_opt, dev, d_out, H, W, "sum_out");
    }

    const bool has_cache_tensor = cache_out_opt.has_value() && cache_out_opt->defined();
    const int64_t eff_save_t = (save_t_arg > 0)
        ? save_t_arg
        : (has_cache_tensor ? ((cache_out_opt->dim() == 5) ? cache_out_opt->size(2) : -1) : 0);
    const bool write_cache = (eff_save_t != 0);
    int64_t cache_bytes = 0;
    if (write_cache) {
        TORCH_CHECK(kNeedNorm, "v84_c192: cache_out only supported for RMSNorm+SiLU modes");
        TORCH_CHECK(has_cache_tensor, "v84_c192: cache_out tensor required when save_t > 0");
        TORCH_CHECK(eff_save_t >= 1 && eff_save_t <= 2 && eff_save_t <= d_out,
                    "v84_c192: save_t must be in [1, min(2, d_out)]");
        cache_bytes = check_ndc1hwc0_c192(*cache_out_opt, dev, eff_save_t, H, W, "cache_out");
    }

    const uint32_t cores = resolve_aic(aic_cores_arg, dev.index());
    const int64_t need_ws = static_cast<int64_t>(cores) * static_cast<int64_t>(kRingBytesPerCore);
    TORCH_CHECK(ring_ws.defined() && ring_ws.device() == dev && ring_ws.scalar_type() == at::kByte &&
                ring_ws.is_contiguous() && ring_ws.numel() >= need_ws &&
                reinterpret_cast<uintptr_t>(ring_ws.data_ptr()) % 32u == 0u,
                "v84_c192: ring_ws undersized or misaligned");

    Tensor zero_buf = get_zero_buf(dev);
    const void* p_x = x.data_ptr();
    const void* p_ci = has_cache_in ? cache_in_opt->data_ptr() : zero_buf.data_ptr();
    const void* p_w = w_fz3d.data_ptr();
    const void* p_b = has_bias ? bias_f32_opt->data_ptr() : zero_buf.data_ptr();
    const void* p_z = zero_buf.data_ptr();
    const void* p_res = kNeedAdd ? residual_opt->data_ptr() : p_x;
    const void* p_gam = kNeedNorm ? gamma_f32_opt->data_ptr() : p_b;
    void* p_ws = ring_ws.data_ptr();
    void* p_out_raw = kNeedNorm ? out_pad_opt->data_ptr() : nullptr;
    void* p_sum_raw = write_sum ? sum_out_opt->data_ptr() : nullptr;
    void* p_cache_raw = write_cache ? cache_out_opt->data_ptr() : nullptr;

    // Non-aliasing checks on canonical addresses BEFORE UC offset!
    TORCH_CHECK(!ranges_overlap(p_ws, static_cast<size_t>(need_ws), p_x, static_cast<size_t>(x_bytes)) &&
                !ranges_overlap(p_ws, static_cast<size_t>(need_ws), p_w, static_cast<size_t>(kWBytes)) &&
                (!kNeedAdd || !ranges_overlap(p_ws, static_cast<size_t>(need_ws), p_res, static_cast<size_t>(res_bytes))),
                "v84_c192: workspace aliasing detected");
    if (kNeedNorm) {
        TORCH_CHECK(!ranges_overlap(p_out_raw, static_cast<size_t>(out_bytes), p_x, static_cast<size_t>(x_bytes)) &&
                    !ranges_overlap(p_out_raw, static_cast<size_t>(out_bytes), p_ws, static_cast<size_t>(need_ws)) &&
                    !ranges_overlap(p_out_raw, static_cast<size_t>(out_bytes), p_w, static_cast<size_t>(kWBytes)) &&
                    (!kNeedAdd || !ranges_overlap(p_out_raw, static_cast<size_t>(out_bytes), p_res, static_cast<size_t>(res_bytes))) &&
                    (!write_sum || !ranges_overlap(p_out_raw, static_cast<size_t>(out_bytes), p_sum_raw, static_cast<size_t>(sum_bytes))),
                    "v84_c192: out_pad aliasing detected");
    }
    if (write_sum) {
        TORCH_CHECK(!ranges_overlap(p_sum_raw, static_cast<size_t>(sum_bytes), p_x, static_cast<size_t>(x_bytes)) &&
                    !ranges_overlap(p_sum_raw, static_cast<size_t>(sum_bytes), p_ws, static_cast<size_t>(need_ws)) &&
                    !ranges_overlap(p_sum_raw, static_cast<size_t>(sum_bytes), p_w, static_cast<size_t>(kWBytes)),
                    "v84_c192: sum_out aliasing detected");
    }
    if (write_cache) {
        TORCH_CHECK(!ranges_overlap(p_cache_raw, static_cast<size_t>(cache_bytes), p_x, static_cast<size_t>(x_bytes)) &&
                    !ranges_overlap(p_cache_raw, static_cast<size_t>(cache_bytes), p_ws, static_cast<size_t>(need_ws)) &&
                    !ranges_overlap(p_cache_raw, static_cast<size_t>(cache_bytes), p_w, static_cast<size_t>(kWBytes)) &&
                    (!kNeedAdd || !ranges_overlap(p_cache_raw, static_cast<size_t>(cache_bytes), p_res, static_cast<size_t>(res_bytes))) &&
                    !ranges_overlap(p_cache_raw, static_cast<size_t>(cache_bytes), p_out_raw, static_cast<size_t>(out_bytes)) &&
                    (!write_sum || !ranges_overlap(p_cache_raw, static_cast<size_t>(cache_bytes), p_sum_raw, static_cast<size_t>(sum_bytes))),
                    "v84_c192: cache_out aliasing detected");
    }
    if (has_cache_in) {
        TORCH_CHECK(!ranges_overlap(p_ws, static_cast<size_t>(need_ws), p_ci, static_cast<size_t>(cache_in_bytes)) &&
                    (!kNeedNorm || !ranges_overlap(p_out_raw, static_cast<size_t>(out_bytes), p_ci, static_cast<size_t>(cache_in_bytes))) &&
                    (!write_sum || !ranges_overlap(p_sum_raw, static_cast<size_t>(sum_bytes), p_ci, static_cast<size_t>(cache_in_bytes))) &&
                    (!write_cache || !ranges_overlap(p_cache_raw, static_cast<size_t>(cache_bytes), p_ci, static_cast<size_t>(cache_in_bytes))),
                    "v84_c192: cache_in aliasing detected");
    }

    const uint64_t ctrl = query_ffts_ctrl(dev.index());
    const uint64_t uc_off = uc_out ? query_uc_offset(dev.index()) : 0u;
    void* p_out = kNeedNorm ? ((uc_out && uc_off) ? apply_uc_mut(p_out_raw, uc_off) : p_out_raw) : p_ws;
    void* p_sum = write_sum ? ((uc_out && uc_off) ? apply_uc_mut(p_sum_raw, uc_off) : p_sum_raw) : p_out;
    void* p_cache = write_cache ? ((uc_out && uc_off) ? apply_uc_mut(p_cache_raw, uc_off) : p_cache_raw) : p_out;

    const uint32_t d32 = static_cast<uint32_t>(d_in);
    const uint32_t h32 = static_cast<uint32_t>(H);
    const uint32_t w32 = static_cast<uint32_t>(W);
    const uint32_t pt32 = static_cast<uint32_t>(pad_t_left);
    const uint32_t st32 = write_cache ? static_cast<uint32_t>(eff_save_t) : 0u;
    const float sc_f = static_cast<float>(norm_scale);
    const uint32_t hb32 = has_bias ? 1u : 0u;
    const uint32_t ws32 = write_sum ? 1u : 0u;
    const uint32_t ipt32 = static_cast<uint32_t>(in_pad_t_arg);
    const uint32_t cit32 = static_cast<uint32_t>(cache_in_t);

    void* stream = c10_npu::getCurrentNPUStream(dev.index()).stream();
    auto cmd = [stream, ctrl, p_x, p_w, p_b, p_z, p_res, p_gam, p_ws, p_out, p_sum, p_cache,
                d32, h32, w32, pt32, st32, sc_f, hb32, ws32, cores, p_ci, ipt32, cit32]() -> int {
        Fn(stream, ctrl, p_x, p_w, p_b, p_z, p_res, p_gam, p_ws, p_out, p_sum, p_cache,
           d32, h32, w32, pt32, st32, sc_f, hb32, ws32, cores, p_ci, ipt32, cit32);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("V84Conv3dC192Mix", cmd);
}

int64_t workspace_bytes_op(int64_t aic_cores_arg)
{
    const uint32_t cores = (aic_cores_arg > 0 && aic_cores_arg <= static_cast<int64_t>(kMaxAicCores))
        ? static_cast<uint32_t>(aic_cores_arg)
        : kMaxAicCores;
    return static_cast<int64_t>(cores) * static_cast<int64_t>(kRingBytesPerCore);
}

} // namespace

#define V84_C192_SIG \
    "(Tensor x, Tensor w_fz3d, Tensor? bias_f32, Tensor? residual, Tensor? gamma_f32, " \
    "Tensor(a!) ring_ws, Tensor(b!)? out_pad, Tensor(c!)? sum_out, " \
    "int pad_t_left=0, float norm_scale=13.856406460551018, int aic_cores=0, bool uc_out=True, " \
    "Tensor(d!)? cache_out=None, int save_t=0, Tensor? cache_in=None, int in_pad_t=0) -> ()"

TORCH_LIBRARY(v84_vae_conv3d_c192_mix, m)
{
    m.def("conv3d_c192_rmsnorm_silu" V84_C192_SIG);
    m.def("conv3d_c192_add_rmsnorm_silu" V84_C192_SIG);
    m.def("conv3d_c192_add_only" V84_C192_SIG);
    m.def("conv3d_c192_rmsnorm_silu_ctrl51" V84_C192_SIG);
    m.def("conv3d_c192_add_rmsnorm_silu_ctrl51" V84_C192_SIG);
    m.def("conv3d_c192_add_only_ctrl51" V84_C192_SIG);
    m.def("workspace_bytes(int aic_cores) -> int");
}

TORCH_LIBRARY_IMPL(v84_vae_conv3d_c192_mix, PrivateUse1, m)
{
    m.impl("conv3d_c192_rmsnorm_silu", TORCH_FN((conv3d_c192_v84_op<&launch_v84_c192_rmsnorm_silu, kModeRmsSilu>)));
    m.impl("conv3d_c192_add_rmsnorm_silu", TORCH_FN((conv3d_c192_v84_op<&launch_v84_c192_add_rmsnorm_silu, kModeAddRmsSilu>)));
    m.impl("conv3d_c192_add_only", TORCH_FN((conv3d_c192_v84_op<&launch_v84_c192_add_only, kModeAddOnly>)));
    m.impl("conv3d_c192_rmsnorm_silu_ctrl51", TORCH_FN((conv3d_c192_v84_op<&launch_v84_c192_rmsnorm_silu_ctrl51, kModeRmsSilu>)));
    m.impl("conv3d_c192_add_rmsnorm_silu_ctrl51", TORCH_FN((conv3d_c192_v84_op<&launch_v84_c192_add_rmsnorm_silu_ctrl51, kModeAddRmsSilu>)));
    m.impl("conv3d_c192_add_only_ctrl51", TORCH_FN((conv3d_c192_v84_op<&launch_v84_c192_add_only_ctrl51, kModeAddOnly>)));
}

TORCH_LIBRARY_IMPL(v84_vae_conv3d_c192_mix, CatchAll, m)
{
    m.impl("workspace_bytes", TORCH_FN(workspace_bytes_op));
}

// Weapon #84-C384: Host TORCH_LIBRARY (`v84_vae_c384_vec6144`) for MIX 1:2 Fused
// NDC1HWC0 + strict FRACTAL_Z_3D (33) 384->384 3x3x3 Conv3d + Full-6144 Vec Epilogue + Optional Fused `cache_out`!
// P0-49R4 clean: ZERO default-by-value Tensor capture, CatchAll workspace_bytes, per-device cached ffts_ctrl,
// strict FRACTAL_Z_3D (33) weight enforcement, full non-aliasing range checks, ZERO direct libruntime.so, ZERO RPATH.

#include "v84_c384_launch.h"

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
using namespace v84_c384;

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
    auto fn = reinterpret_cast<GetCtrlFn>(dlsym(RTLD_DEFAULT, "rtGetC2cCtrlAddr"));
    TORCH_CHECK(fn != nullptr, "rtGetC2cCtrlAddr unavailable in RTLD_DEFAULT");
    uint64_t ctrl = 0u;
    uint32_t bytes = 0u;
    const int rc = fn(&ctrl, &bytes);
    TORCH_CHECK(rc == 0 && ctrl != 0u, "rtGetC2cCtrlAddr failed with rc=", rc);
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

bool ptr_ranges_overlap(const void* pa_raw, size_t na, const void* pb_raw, size_t nb)
{
    if (!pa_raw || !pb_raw || na == 0u || nb == 0u) {
        return false;
    }
    const auto pa = reinterpret_cast<uintptr_t>(pa_raw);
    const auto pb = reinterpret_cast<uintptr_t>(pb_raw);
    return (pa < pb) ? ((pb - pa) < na) : ((pa - pb) < nb);
}

void check_ndc1hwc0_c384(const Tensor& t, const at::Device& dev, int64_t exp_d, int64_t H, int64_t W, const char* name)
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
                    name, ": expected NDC1HWC0(32) or raw [D,24,H,W,16] ND tensor (got fmt=", fmt, ")");
    }
}

void check_weight_fz3d_c384(const Tensor& w, const at::Device& dev)
{
    TORCH_CHECK(w.defined() && w.device() == dev && w.scalar_type() == at::kBFloat16 && !w.is_neg(),
                "w_fz3d: must be BF16 NPU tensor");
    TORCH_CHECK(w.storage_offset() == 0 && reinterpret_cast<uintptr_t>(w.data_ptr()) % 32u == 0u,
                "w_fz3d: must be 32B aligned with offset 0");
    const int64_t fmt = static_cast<int64_t>(at_npu::native::get_npu_format(w));
    TORCH_CHECK(fmt == kAclFmtFz3d,
                "w_fz3d: strict FRACTAL_Z_3D (33) required, got format=", fmt);
    TORCH_CHECK(static_cast<int64_t>(w.storage().nbytes()) >= static_cast<int64_t>(kWBytes),
                "w_fz3d: storage undersized");
}

const void* get_zero_ptr(const at::Device& dev)
{
    static std::mutex lock;
    static std::unordered_map<int, Tensor> cache;
    const std::lock_guard<std::mutex> guard(lock);
    auto it = cache.find(dev.index());
    if (it != cache.end()) {
        return it->second.data_ptr();
    }
    Tensor z = at::zeros({static_cast<int64_t>(kZeroGmBytes / 2u)}, at::TensorOptions().dtype(at::kBFloat16).device(dev));
    const void* p = z.data_ptr();
    cache.emplace(dev.index(), std::move(z));
    return p;
}

using MixLaunchFn = void (*)(V84_C384_LAUNCH_ARGS);

template <MixLaunchFn Fn, uint32_t MODE>
void conv3d_c384_v84_op(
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
    TORCH_CHECK(x.defined() && x.device().type() == c10::DeviceType::PrivateUse1, "NPU tensor required");
    const auto dev = x.device();
    const c10::DeviceGuard guard(dev);

    const int64_t fmt_x = static_cast<int64_t>(at_npu::native::get_npu_format(x));
    int64_t d_x = 0, H = 0, W = 0;
    if (fmt_x == kAclFmtNdc1Hwc0) {
        TORCH_CHECK(x.dim() == 5 && x.size(0) == 1 && x.size(1) == static_cast<int64_t>(kCin));
        d_x = x.size(2);
        H = x.size(3);
        W = x.size(4);
    } else {
        TORCH_CHECK(x.dim() == 5 && x.size(1) == static_cast<int64_t>(kC1) && x.size(4) == static_cast<int64_t>(kC0));
        d_x = x.size(0);
        H = x.size(2);
        W = x.size(3);
    }
    TORCH_CHECK(in_pad_t_arg >= 0 && in_pad_t_arg <= 2, "v84_c384: in_pad_t must be in [0, 2]");
    const int64_t d_in = d_x + in_pad_t_arg;
    TORCH_CHECK(d_x >= 1 && d_in >= static_cast<int64_t>(kKd) && H >= 1 && W >= 1, "Invalid input shape");
    check_ndc1hwc0_c384(x, dev, d_x, H, W, "x");
    check_weight_fz3d_c384(w_fz3d, dev);

    const bool has_cache_in = cache_in_opt.has_value() && cache_in_opt->defined() && cache_in_opt->numel() > 0;
    int64_t cache_in_t = 0;
    if (has_cache_in) {
        TORCH_CHECK(in_pad_t_arg > 0, "v84_c384: cache_in requires in_pad_t > 0");
        const int64_t fmt_ci = static_cast<int64_t>(at_npu::native::get_npu_format(*cache_in_opt));
        cache_in_t = (fmt_ci == kAclFmtNdc1Hwc0) ? cache_in_opt->size(2) : cache_in_opt->size(0);
        TORCH_CHECK(cache_in_t >= 1 && cache_in_t <= in_pad_t_arg, "v84_c384: cache_in_t must be in [1, in_pad_t]");
        check_ndc1hwc0_c384(*cache_in_opt, dev, cache_in_t, H, W, "cache_in");
    }

    const int64_t d_out = d_in - static_cast<int64_t>(kKd - 1u);
    TORCH_CHECK(pad_t_left >= 0 && pad_t_left <= 4, "pad_t_left must be in [0, 4]");
    TORCH_CHECK(save_t_arg >= 0 && save_t_arg <= 2, "save_t must be in [0, 2]");

    const size_t x_bytes = static_cast<size_t>(d_x) * kC1 * static_cast<size_t>(H) * static_cast<size_t>(W) * kC0 * 2u;
    const size_t frame_bytes = static_cast<size_t>(kN1) * static_cast<size_t>(H) * static_cast<size_t>(W) * kC0 * 2u;

    const bool has_bias = bias_f32_opt.has_value() && bias_f32_opt->defined();
    const void* p_z = get_zero_ptr(dev);
    const void* p_b = p_z;
    size_t bias_bytes = 0u;
    if (has_bias) {
        const Tensor& b = *bias_f32_opt;
        TORCH_CHECK(b.device() == dev && b.scalar_type() == at::kFloat &&
                    b.is_contiguous() && b.numel() == static_cast<int64_t>(kCout),
                    "bias_f32 must be contiguous 384-elem FP32 NPU tensor");
        p_b = b.data_ptr();
        bias_bytes = static_cast<size_t>(kCout) * sizeof(float);
    }

    constexpr bool kNeedAdd = (MODE == kModeAddRmsSilu || MODE == kModeAddOnly);
    constexpr bool kNeedNorm = (MODE == kModeRmsSilu || MODE == kModeAddRmsSilu);

    const void* p_x = x.data_ptr();
    const void* p_ci = has_cache_in ? cache_in_opt->data_ptr() : p_z;
    const size_t cache_in_bytes = has_cache_in ? (static_cast<size_t>(cache_in_t) * frame_bytes) : 0u;
    const void* p_w = w_fz3d.data_ptr();
    const void* p_res = p_x;
    const void* p_gam = p_b;
    void* p_ws = ring_ws.data_ptr();
    size_t res_bytes = 0u;
    size_t gam_bytes = 0u;

    if constexpr (kNeedAdd) {
        TORCH_CHECK(residual_opt.has_value() && residual_opt->defined(), "residual required for ADD mode");
        check_ndc1hwc0_c384(*residual_opt, dev, d_out, H, W, "residual");
        p_res = residual_opt->data_ptr();
        res_bytes = static_cast<size_t>(d_out) * frame_bytes;
    }

    const uint64_t uc_off = uc_out ? query_uc_offset(dev.index()) : 0u;
    void* p_out_raw = nullptr;
    void* p_out = p_ws;
    size_t out_bytes = 0u;
    if constexpr (kNeedNorm) {
        TORCH_CHECK(gamma_f32_opt.has_value() && gamma_f32_opt->defined(), "gamma_f32 required for RMSNorm mode");
        const Tensor& g = *gamma_f32_opt;
        TORCH_CHECK(g.device() == dev && g.scalar_type() == at::kFloat &&
                    g.is_contiguous() && g.numel() == static_cast<int64_t>(kCout),
                    "gamma_f32 must be contiguous 384-elem FP32 NPU tensor");
        p_gam = g.data_ptr();
        gam_bytes = static_cast<size_t>(kCout) * sizeof(float);
        TORCH_CHECK(out_pad_opt.has_value() && out_pad_opt->defined(), "out_pad required for RMSNorm mode");
        check_ndc1hwc0_c384(*out_pad_opt, dev, d_out + pad_t_left, H, W, "out_pad");
        p_out_raw = out_pad_opt->data_ptr();
        out_bytes = static_cast<size_t>(d_out + pad_t_left) * frame_bytes;
        p_out = (uc_out && uc_off) ? apply_uc_mut(p_out_raw, uc_off) : p_out_raw;
    }

    const bool write_sum = (MODE == kModeAddOnly) || (MODE == kModeAddRmsSilu && sum_out_opt.has_value() && sum_out_opt->defined());
    void* p_sum_raw = nullptr;
    void* p_sum = p_out;
    size_t sum_bytes = 0u;
    if (write_sum) {
        TORCH_CHECK(sum_out_opt.has_value() && sum_out_opt->defined(), "sum_out required");
        check_ndc1hwc0_c384(*sum_out_opt, dev, d_out, H, W, "sum_out");
        p_sum_raw = sum_out_opt->data_ptr();
        sum_bytes = static_cast<size_t>(d_out) * frame_bytes;
        p_sum = (uc_out && uc_off) ? apply_uc_mut(p_sum_raw, uc_off) : p_sum_raw;
    }

    // P0-84-01: strict save_t / cache_out contract unified with #84-C96/C192 R2 (no silent skip!)
    const bool has_cache_out = cache_out_opt.has_value() && cache_out_opt->defined();
    if constexpr (!kNeedNorm) {
        TORCH_CHECK(save_t_arg == 0 && !has_cache_out,
                    "v84_c384 (P0-84-01): cache_out and save_t>0 are forbidden on add_only mode");
    } else if (save_t_arg > 0) {
        TORCH_CHECK(has_cache_out,
                    "v84_c384 (P0-84-01): save_t=", save_t_arg, " requires a defined cache_out tensor");
        TORCH_CHECK(save_t_arg <= d_out, "v84_c384 (P0-84-01): save_t exceeds d_out (", save_t_arg, " > ", d_out, ")");
    } else {
        TORCH_CHECK(!has_cache_out,
                    "v84_c384 (P0-84-01): cache_out must be None when save_t == 0");
    }
    const bool write_cache = kNeedNorm && (save_t_arg > 0);
    void* p_cache_raw = nullptr;
    void* p_cache = p_out;
    size_t cache_bytes = 0u;
    uint32_t save_t32 = 0u;
    if (write_cache) {
        check_ndc1hwc0_c384(*cache_out_opt, dev, save_t_arg, H, W, "cache_out");
        p_cache_raw = cache_out_opt->data_ptr();
        cache_bytes = static_cast<size_t>(save_t_arg) * frame_bytes;
        p_cache = (uc_out && uc_off) ? apply_uc_mut(p_cache_raw, uc_off) : p_cache_raw;
        save_t32 = static_cast<uint32_t>(save_t_arg);
    }

    const uint32_t cores = resolve_aic(aic_cores_arg, dev.index());
    const size_t need_ws = static_cast<size_t>(cores) * kRingBytesPerCore;
    TORCH_CHECK(ring_ws.defined() && ring_ws.device() == dev && ring_ws.scalar_type() == at::kByte &&
                ring_ws.is_contiguous() && static_cast<size_t>(ring_ws.numel()) >= need_ws &&
                reinterpret_cast<uintptr_t>(p_ws) % 32u == 0u,
                "ring_ws undersized or misaligned");

    // Full non-aliasing checks against ALL read & write buffers (raw VA ranges)
    TORCH_CHECK(!ptr_ranges_overlap(p_ws, need_ws, p_x, x_bytes) &&
                !ptr_ranges_overlap(p_ws, need_ws, p_w, kWBytes) &&
                !ptr_ranges_overlap(p_ws, need_ws, p_b, bias_bytes) &&
                !ptr_ranges_overlap(p_ws, need_ws, p_gam, gam_bytes) &&
                !ptr_ranges_overlap(p_ws, need_ws, p_res, res_bytes),
                "ring_ws overlaps input/weight/bias/gamma/residual");
    if (p_out_raw) {
        TORCH_CHECK(!ptr_ranges_overlap(p_out_raw, out_bytes, p_x, x_bytes) &&
                    !ptr_ranges_overlap(p_out_raw, out_bytes, p_w, kWBytes) &&
                    !ptr_ranges_overlap(p_out_raw, out_bytes, p_b, bias_bytes) &&
                    !ptr_ranges_overlap(p_out_raw, out_bytes, p_gam, gam_bytes) &&
                    !ptr_ranges_overlap(p_out_raw, out_bytes, p_ws, need_ws) &&
                    !ptr_ranges_overlap(p_out_raw, out_bytes, p_res, res_bytes),
                    "out_pad aliases input/weight/bias/gamma/ring_ws/residual");
    }
    if (p_sum_raw) {
        TORCH_CHECK(!ptr_ranges_overlap(p_sum_raw, sum_bytes, p_x, x_bytes) &&
                    !ptr_ranges_overlap(p_sum_raw, sum_bytes, p_w, kWBytes) &&
                    !ptr_ranges_overlap(p_sum_raw, sum_bytes, p_b, bias_bytes) &&
                    !ptr_ranges_overlap(p_sum_raw, sum_bytes, p_gam, gam_bytes) &&
                    !ptr_ranges_overlap(p_sum_raw, sum_bytes, p_ws, need_ws) &&
                    !ptr_ranges_overlap(p_sum_raw, sum_bytes, p_out_raw, out_bytes),
                    "sum_out aliases input/weight/bias/gamma/ring_ws/out_pad");
    }
    if (has_cache_in) {
        TORCH_CHECK(!ptr_ranges_overlap(p_ws, need_ws, p_ci, cache_in_bytes) &&
                    (!p_out_raw || !ptr_ranges_overlap(p_out_raw, out_bytes, p_ci, cache_in_bytes)) &&
                    (!p_sum_raw || !ptr_ranges_overlap(p_sum_raw, sum_bytes, p_ci, cache_in_bytes)) &&
                    (!p_cache_raw || !ptr_ranges_overlap(p_cache_raw, cache_bytes, p_ci, cache_in_bytes)),
                    "cache_in aliases output/ring_ws");
    }
    if (p_cache_raw) {
        TORCH_CHECK(!ptr_ranges_overlap(p_cache_raw, cache_bytes, p_x, x_bytes) &&
                    !ptr_ranges_overlap(p_cache_raw, cache_bytes, p_w, kWBytes) &&
                    !ptr_ranges_overlap(p_cache_raw, cache_bytes, p_b, bias_bytes) &&
                    !ptr_ranges_overlap(p_cache_raw, cache_bytes, p_gam, gam_bytes) &&
                    !ptr_ranges_overlap(p_cache_raw, cache_bytes, p_res, res_bytes) &&
                    !ptr_ranges_overlap(p_cache_raw, cache_bytes, p_ws, need_ws) &&
                    !ptr_ranges_overlap(p_cache_raw, cache_bytes, p_out_raw, out_bytes) &&
                    !ptr_ranges_overlap(p_cache_raw, cache_bytes, p_sum_raw, sum_bytes),
                    "cache_out aliases input/weight/bias/gamma/residual/ring_ws/out_pad/sum_out");
    }

    const uint64_t ctrl = query_ffts_ctrl(dev.index());
    const uint32_t d32 = static_cast<uint32_t>(d_in);
    const uint32_t h32 = static_cast<uint32_t>(H);
    const uint32_t w32 = static_cast<uint32_t>(W);
    const uint32_t pt32 = static_cast<uint32_t>(pad_t_left);
    const float sc_f = static_cast<float>(norm_scale);
    const uint32_t hb32 = has_bias ? 1u : 0u;
    const uint32_t ws32 = write_sum ? 1u : 0u;
    const uint32_t ipt32 = static_cast<uint32_t>(in_pad_t_arg);
    const uint32_t cit32 = static_cast<uint32_t>(cache_in_t);

    auto stream = c10_npu::getCurrentNPUStream(dev.index()).stream();
    auto launch = [stream, ctrl, p_x, p_w, p_b, p_z, p_res, p_gam, p_ws, p_out, p_sum, p_cache,
                   d32, h32, w32, pt32, save_t32, sc_f, hb32, ws32, cores, p_ci, ipt32, cit32]() -> int {
        Fn(stream, ctrl, p_x, p_w, p_b, p_z, p_res, p_gam, p_ws, p_out, p_sum, p_cache,
           d32, h32, w32, pt32, save_t32, sc_f, hb32, ws32, cores, p_ci, ipt32, cit32);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("V84Conv3dC384Vec6144", launch);
}

int64_t workspace_bytes_op(int64_t aic_cores_arg)
{
    const uint32_t cores = resolve_aic(aic_cores_arg, -1);
    return static_cast<int64_t>(cores) * static_cast<int64_t>(kRingBytesPerCore);
}

} // namespace

#define V84_C384_SIG \
    "(Tensor x, Tensor w_fz3d, Tensor? bias_f32, Tensor? residual, Tensor? gamma_f32, " \
    "Tensor(a!) ring_ws, Tensor(b!)? out_pad, Tensor(c!)? sum_out, " \
    "int pad_t_left=0, float norm_scale=19.595917942265423, int aic_cores=0, bool uc_out=False, " \
    "Tensor(d!)? cache_out=None, int save_t=0, Tensor? cache_in=None, int in_pad_t=0) -> ()"

TORCH_LIBRARY(v84_vae_c384_vec6144, m)
{
    m.def("conv3d_c384_rmsnorm_silu"                  V84_C384_SIG);
    m.def("conv3d_c384_add_rmsnorm_silu"              V84_C384_SIG);
    m.def("conv3d_c384_add_only"                      V84_C384_SIG);
    m.def("conv3d_c384_rmsnorm_silu_ctrl51"           V84_C384_SIG);
    m.def("conv3d_c384_add_rmsnorm_silu_ctrl51"       V84_C384_SIG);
    m.def("conv3d_c384_add_only_ctrl51"               V84_C384_SIG);
    m.def("conv3d_c384_rmsnorm_silu_dma24"            V84_C384_SIG);
    m.def("conv3d_c384_add_rmsnorm_silu_dma24"        V84_C384_SIG);
    m.def("conv3d_c384_add_only_dma24"                V84_C384_SIG);
    m.def("conv3d_c384_rmsnorm_silu_dma24_ctrl51"     V84_C384_SIG);
    m.def("conv3d_c384_add_rmsnorm_silu_dma24_ctrl51" V84_C384_SIG);
    m.def("conv3d_c384_add_only_dma24_ctrl51"         V84_C384_SIG);
    m.def("workspace_bytes(int aic_cores) -> int");
}

TORCH_LIBRARY_IMPL(v84_vae_c384_vec6144, PrivateUse1, m)
{
    m.impl("conv3d_c384_rmsnorm_silu",                  &conv3d_c384_v84_op<&launch_v84_c384_rmsnorm_silu,                  kModeRmsSilu>);
    m.impl("conv3d_c384_add_rmsnorm_silu",              &conv3d_c384_v84_op<&launch_v84_c384_add_rmsnorm_silu,              kModeAddRmsSilu>);
    m.impl("conv3d_c384_add_only",                      &conv3d_c384_v84_op<&launch_v84_c384_add_only,                      kModeAddOnly>);
    m.impl("conv3d_c384_rmsnorm_silu_ctrl51",           &conv3d_c384_v84_op<&launch_v84_c384_rmsnorm_silu_ctrl51,           kModeRmsSilu>);
    m.impl("conv3d_c384_add_rmsnorm_silu_ctrl51",       &conv3d_c384_v84_op<&launch_v84_c384_add_rmsnorm_silu_ctrl51,       kModeAddRmsSilu>);
    m.impl("conv3d_c384_add_only_ctrl51",               &conv3d_c384_v84_op<&launch_v84_c384_add_only_ctrl51,               kModeAddOnly>);
    m.impl("conv3d_c384_rmsnorm_silu_dma24",            &conv3d_c384_v84_op<&launch_v84_c384_rmsnorm_silu_dma24,            kModeRmsSilu>);
    m.impl("conv3d_c384_add_rmsnorm_silu_dma24",        &conv3d_c384_v84_op<&launch_v84_c384_add_rmsnorm_silu_dma24,        kModeAddRmsSilu>);
    m.impl("conv3d_c384_add_only_dma24",                &conv3d_c384_v84_op<&launch_v84_c384_add_only_dma24,                kModeAddOnly>);
    m.impl("conv3d_c384_rmsnorm_silu_dma24_ctrl51",     &conv3d_c384_v84_op<&launch_v84_c384_rmsnorm_silu_dma24_ctrl51,     kModeRmsSilu>);
    m.impl("conv3d_c384_add_rmsnorm_silu_dma24_ctrl51", &conv3d_c384_v84_op<&launch_v84_c384_add_rmsnorm_silu_dma24_ctrl51, kModeAddRmsSilu>);
    m.impl("conv3d_c384_add_only_dma24_ctrl51",         &conv3d_c384_v84_op<&launch_v84_c384_add_only_dma24_ctrl51,         kModeAddOnly>);
}

TORCH_LIBRARY_IMPL(v84_vae_c384_vec6144, CatchAll, m)
{
    m.impl("workspace_bytes", &workspace_bytes_op);
}

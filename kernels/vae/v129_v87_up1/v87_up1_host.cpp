// Host TORCH_LIBRARY (`v87_vae_up1_2x_mix`) for Weapon #87-VAE-Up1:
//   - Hardened `OpCommand::RunOpApi` (ZERO `at::Tensor` capture!), per-device cached `ffts_ctrl`,
//     strict `FRACTAL_Z_3D (33)` weight enforcement, strict `NDC1HWC0 (32)` input/output check,
//     full canonical non-aliasing checks, 32B alignment checks, and scalar `workspace_bytes` in `CatchAll`!

#include "v87_up1_launch.h"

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
#include <array>
#include <atomic>

namespace {

using at::Tensor;
using namespace v87_up1;

constexpr int64_t kAclFmtNdc1Hwc0 = 32;
constexpr int64_t kAclFmtFz3d = 33;

constexpr int kMaxCachedDevices = 16;
constexpr uint64_t kUcUnset = ~uint64_t(0);
struct UcSlotInit {
    std::array<std::atomic<uint64_t>, kMaxCachedDevices> slots;
    UcSlotInit() { for (auto& s : slots) s.store(kUcUnset, std::memory_order_relaxed); }
};
UcSlotInit g_uc_cache;
std::array<std::atomic<uint64_t>, kMaxCachedDevices> g_ffts_cache{};
std::array<std::atomic<uint32_t>, kMaxCachedDevices> g_aic_cache{};

uint64_t query_uc_offset(int device)
{
    static const bool auto_uc_on = []() -> bool {
        const char* env = std::getenv("AUTO_USE_UC_MEMORY");
        return env && std::strcmp(env, "1") == 0;
    }();
    if (device < 0 || !auto_uc_on) {
        return 0u;
    }
    if (device < kMaxCachedDevices) {
        const uint64_t cached = g_uc_cache.slots[static_cast<size_t>(device)].load(std::memory_order_acquire);
        if (cached != kUcUnset) {
            return cached;
        }
    }
    using QueryFn = int (*)(int32_t, uint64_t*);
    static const auto fn = reinterpret_cast<QueryFn>(dlsym(RTLD_DEFAULT, "rtGetL2CacheOffset"));
    uint64_t off = 0u;
    if (!fn || fn(device, &off) != 0 || off == 0u || (off % 32u) != 0u) {
        off = 0u;
    }
    if (device < kMaxCachedDevices) {
        g_uc_cache.slots[static_cast<size_t>(device)].store(off, std::memory_order_release);
    }
    return off;
}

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
    TORCH_CHECK(fn != nullptr, "v87_up1: rtGetC2cCtrlAddr unavailable");
    uint64_t ctrl = 0u;
    uint32_t bytes = 0u;
    const int rc = fn(&ctrl, &bytes);
    TORCH_CHECK(rc == 0 && ctrl != 0u, "v87_up1: rtGetC2cCtrlAddr failed rc=", rc);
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
    uint32_t hw = 0u;
    using GetAiCoreCntFn = int (*)(uint32_t*);
    static const auto fn = reinterpret_cast<GetAiCoreCntFn>(dlsym(RTLD_DEFAULT, "rtGetAiCoreCount"));
    if (fn != nullptr) {
        uint32_t cnt = 0u;
        if (fn(&cnt) == 0 && cnt >= 1u && cnt <= kMaxAicCores) {
            hw = cnt;
        }
    }
    if (hw > 0u && device >= 0 && device < kMaxCachedDevices) {
        g_aic_cache[static_cast<size_t>(device)].store(hw, std::memory_order_release);
    }
    return hw;
}

uint32_t resolve_aic(int64_t req, int device)
{
    TORCH_CHECK(req >= 0, "v87_up1: aic_cores must be >= 0");
    const uint32_t hw = (device >= 0) ? query_hw_aic_cores(device) : 0u;
    if (req > 0) {
        TORCH_CHECK(req <= static_cast<int64_t>(kMaxAicCores), "v87_up1: aic_cores exceeds limit");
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
    return (a0 < b0) ? ((b0 - a0) < a_bytes) : ((a0 - b0) < b_bytes);
}

void* apply_uc_mut(void* p, uint64_t uc_off)
{
    const auto base = reinterpret_cast<uintptr_t>(p);
    TORCH_CHECK(uc_off <= std::numeric_limits<uintptr_t>::max() - base, "v87_up1: UC ptr overflow");
    return reinterpret_cast<void*>(base + uc_off);
}

int64_t check_ndc1hwc0_5d(const Tensor& t, const at::Device& dev, int64_t exp_c, int64_t exp_t, int64_t H, int64_t W, const char* name)
{
    TORCH_CHECK(t.defined() && t.device() == dev && t.scalar_type() == at::kBFloat16 && !t.is_neg(),
                name, ": must be BF16 NPU tensor");
    TORCH_CHECK(t.storage_offset() == 0 && reinterpret_cast<uintptr_t>(t.data_ptr()) % 32u == 0u,
                name, ": must be 32B aligned with offset 0");
    const int64_t fmt = static_cast<int64_t>(at_npu::native::get_npu_format(t));
    TORCH_CHECK(fmt == kAclFmtNdc1Hwc0, name, ": expected NDC1HWC0(32), got fmt=", fmt);
    TORCH_CHECK(t.dim() == 5 && t.size(0) == 1 && t.size(1) == exp_c &&
                t.size(2) == exp_t && t.size(3) == H && t.size(4) == W,
                name, ": NDC1HWC0 shape mismatch");
    const int64_t need_bytes = exp_t * (exp_c / static_cast<int64_t>(kC0)) * H * W * static_cast<int64_t>(kC0) * 2;
    TORCH_CHECK(static_cast<int64_t>(t.storage().nbytes()) >= need_bytes, name, ": storage undersized");
    return need_bytes;
}

void check_weight_fz3d_up1(const Tensor& w, const at::Device& dev)
{
    TORCH_CHECK(w.defined() && w.device() == dev && w.scalar_type() == at::kBFloat16 && !w.is_neg(),
                "w_fz3d: must be BF16 NPU tensor");
    TORCH_CHECK(w.storage_offset() == 0 && reinterpret_cast<uintptr_t>(w.data_ptr()) % 32u == 0u,
                "w_fz3d: must be 32B aligned with offset 0");
    const int64_t fmt = static_cast<int64_t>(at_npu::native::get_npu_format(w));
    TORCH_CHECK(fmt == kAclFmtFz3d, "w_fz3d: MUST be FRACTAL_Z_3D(33), got fmt=", fmt);
    TORCH_CHECK(w.dim() == 5 && w.size(0) == static_cast<int64_t>(kCout) &&
                w.size(1) == static_cast<int64_t>(kCin) && w.size(2) == 1 &&
                w.size(3) == static_cast<int64_t>(kKh) && w.size(4) == static_cast<int64_t>(kKw),
                "w_fz3d: logical shape must be [192, 384, 1, 3, 3]");
    TORCH_CHECK(static_cast<int64_t>(w.storage().nbytes()) >= static_cast<int64_t>(kWBytes),
                "w_fz3d: storage undersized");
}

using Up1LaunchFn = void (*)(V87_UP1_LAUNCH_ARGS);

template <Up1LaunchFn Fn>
void up1_2x_mix_op(
    const Tensor& x,
    const Tensor& w_fz3d,
    const c10::optional<Tensor>& bias_f32_opt,
    const Tensor& ring_ws,
    const Tensor& out,
    bool is_time_interleaved,
    int64_t aic_cores_arg,
    bool uc_out)
{
    TORCH_CHECK(x.defined() && x.device().type() == c10::DeviceType::PrivateUse1, "v87_up1: NPU tensor required");
    const auto dev = x.device();
    const c10::DeviceGuard guard(dev);

    const int64_t exp_cin = is_time_interleaved ? (2 * static_cast<int64_t>(kCin)) : static_cast<int64_t>(kCin);
    TORCH_CHECK(x.dim() == 5 && x.size(0) == 1 && x.size(1) == exp_cin, "v87_up1: x shape mismatch");
    const int64_t T_in = x.size(2);
    const int64_t H_in = x.size(3);
    const int64_t W_in = x.size(4);
    TORCH_CHECK(T_in >= 1 && H_in >= 1 && W_in >= 1 && H_in <= 8192 && W_in <= 8192, "v87_up1: invalid dims");

    const int64_t T_out = is_time_interleaved ? (2 * T_in) : T_in;
    const int64_t H_out = 2 * H_in;
    const int64_t W_out = 2 * W_in;

    const int64_t x_bytes = check_ndc1hwc0_5d(x, dev, exp_cin, T_in, H_in, W_in, "x");
    check_weight_fz3d_up1(w_fz3d, dev);
    const int64_t out_bytes = check_ndc1hwc0_5d(out, dev, static_cast<int64_t>(kCout), T_out, H_out, W_out, "out");

    const bool has_bias = bias_f32_opt.has_value() && bias_f32_opt->defined();
    if (has_bias) {
        TORCH_CHECK(bias_f32_opt->device() == dev && bias_f32_opt->scalar_type() == at::kFloat &&
                    bias_f32_opt->is_contiguous() && bias_f32_opt->numel() == static_cast<int64_t>(kCout) &&
                    reinterpret_cast<uintptr_t>(bias_f32_opt->data_ptr()) % 32u == 0u,
                    "v87_up1: bias_f32 must be 32B-aligned contiguous [192] FP32 NPU tensor");
    }

    const uint32_t cores = resolve_aic(aic_cores_arg, dev.index());
    const int64_t need_ws = static_cast<int64_t>(cores) * static_cast<int64_t>(kRingBytesPerCore);
    TORCH_CHECK(ring_ws.defined() && ring_ws.device() == dev && ring_ws.scalar_type() == at::kByte &&
                ring_ws.is_contiguous() && ring_ws.numel() >= need_ws &&
                reinterpret_cast<uintptr_t>(ring_ws.data_ptr()) % 32u == 0u,
                "v87_up1: ring_ws undersized or misaligned");

    const void* p_x = x.data_ptr();
    const void* p_w = w_fz3d.data_ptr();
    const void* p_b = has_bias ? bias_f32_opt->data_ptr() : p_w;
    void* p_ws = ring_ws.data_ptr();
    void* p_out_raw = out.data_ptr();

    TORCH_CHECK(!ranges_overlap(p_ws, static_cast<size_t>(need_ws), p_x, static_cast<size_t>(x_bytes)) &&
                !ranges_overlap(p_ws, static_cast<size_t>(need_ws), p_w, static_cast<size_t>(kWBytes)) &&
                !ranges_overlap(p_out_raw, static_cast<size_t>(out_bytes), p_x, static_cast<size_t>(x_bytes)) &&
                !ranges_overlap(p_out_raw, static_cast<size_t>(out_bytes), p_w, static_cast<size_t>(kWBytes)) &&
                !ranges_overlap(p_out_raw, static_cast<size_t>(out_bytes), p_ws, static_cast<size_t>(need_ws)),
                "v87_up1: buffer aliasing detected");

    const uint64_t ctrl = query_ffts_ctrl(dev.index());
    const uint64_t uc_off = uc_out ? query_uc_offset(dev.index()) : 0u;
    void* p_out = (uc_out && uc_off) ? apply_uc_mut(p_out_raw, uc_off) : p_out_raw;

    const uint32_t t32 = static_cast<uint32_t>(T_in);
    const uint32_t h32 = static_cast<uint32_t>(H_in);
    const uint32_t w32 = static_cast<uint32_t>(W_in);
    const uint32_t ti32 = is_time_interleaved ? 1u : 0u;
    const uint32_t hb32 = has_bias ? 1u : 0u;

    void* stream = c10_npu::getCurrentNPUStream(dev.index()).stream();
    auto cmd = [stream, ctrl, p_x, p_w, p_b, p_ws, p_out, t32, h32, w32, ti32, hb32, cores]() -> int {
        Fn(stream, ctrl, p_x, p_w, p_b, p_ws, p_out, t32, h32, w32, ti32, hb32, cores);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("V87VaeUp1Mix", cmd);
}

int64_t workspace_bytes_op(int64_t aic_cores_arg)
{
    const uint32_t cores = (aic_cores_arg > 0 && aic_cores_arg <= static_cast<int64_t>(kMaxAicCores))
        ? static_cast<uint32_t>(aic_cores_arg)
        : kMaxAicCores;
    return static_cast<int64_t>(cores) * static_cast<int64_t>(kRingBytesPerCore);
}

} // namespace

#define V87_UP1_SIG \
    "(Tensor x, Tensor w_fz3d, Tensor? bias_f32, Tensor(a!) ring_ws, Tensor(b!) out, " \
    "bool is_time_interleaved=True, int aic_cores=0, bool uc_out=True) -> ()"

TORCH_LIBRARY(v87_vae_up1_2x_mix, m)
{
    m.def("run_d8"        V87_UP1_SIG);
    m.def("run_d8_c51"    V87_UP1_SIG);
    m.def("run_frame"     V87_UP1_SIG);
    m.def("run_frame_c51" V87_UP1_SIG);
    m.def("workspace_bytes(int aic_cores) -> int");
}

TORCH_LIBRARY_IMPL(v87_vae_up1_2x_mix, PrivateUse1, m)
{
    m.impl("run_d8",        TORCH_FN(up1_2x_mix_op<&launch_v87_up1_d8>));
    m.impl("run_d8_c51",    TORCH_FN(up1_2x_mix_op<&launch_v87_up1_d8_c51>));
    m.impl("run_frame",     TORCH_FN(up1_2x_mix_op<&launch_v87_up1_frame>));
    m.impl("run_frame_c51", TORCH_FN(up1_2x_mix_op<&launch_v87_up1_frame_c51>));
}

TORCH_LIBRARY_IMPL(v87_vae_up1_2x_mix, CatchAll, m)
{
    m.impl("workspace_bytes", TORCH_FN(workspace_bytes_op));
}

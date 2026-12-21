// Weapon #118B (`v118_qkv_bt_turbo`): Lock-Free Host TORCH_LIBRARY (`v118_qkv_bt_turbo`)
//   - 2 clean zero-bloat arms atop live winner `v111_ctrl_k256` + Double-Buffered Cos/Sin DMA:
//       * `run_ctrl_k256_c1` (`V118_USE_CTRL51=1`)
//       * `run_ctrl_k256_c0` (`V118_USE_CTRL51=0`, tests 750W TDP CTRL51=0 win on QKV!)
//   - Eliminates 768x/video `std::getenv` + `std::mutex` + `unordered_map` overhead via lock-free atomics!
//   - Strict 64B-aligned `beta_out` guard, explicit capture ONLY, CatchAll `workspace_bytes`, ZERO RPATH/RUNPATH.

#include "v124_qkv_bt_apex_launch.h"

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <mutex>

namespace {

using at::Tensor;
using namespace v124_qkv_bt_apex;

constexpr int kMaxCachedDevices = 16;
constexpr uint64_t kUcUninit = std::numeric_limits<uint64_t>::max();

std::atomic<uint64_t> g_uc_cache[kMaxCachedDevices];
std::atomic<uint64_t> g_ffts_cache[kMaxCachedDevices];
std::atomic<uint32_t> g_hw_aic_cache[kMaxCachedDevices];
std::atomic<int> g_auto_uc_env{-1};

struct QkvCacheInit {
    QkvCacheInit() noexcept
    {
        for (int i = 0; i < kMaxCachedDevices; ++i) {
            g_uc_cache[i].store(kUcUninit, std::memory_order_relaxed);
            g_ffts_cache[i].store(0u, std::memory_order_relaxed);
            g_hw_aic_cache[i].store(0u, std::memory_order_relaxed);
        }
    }
};
const QkvCacheInit g_qkv_cache_init{};

inline bool is_auto_uc_enabled() noexcept
{
    int v = g_auto_uc_env.load(std::memory_order_relaxed);
    if (v >= 0) {
        return v == 1;
    }
    const char* auto_uc = std::getenv("AUTO_USE_UC_MEMORY");
    const int resolved = (auto_uc && std::strcmp(auto_uc, "1") == 0) ? 1 : 0;
    g_auto_uc_env.store(resolved, std::memory_order_relaxed);
    return resolved == 1;
}

uint64_t query_uc_offset(int device)
{
    if (device < 0 || !is_auto_uc_enabled()) {
        return 0u;
    }
    if (device < kMaxCachedDevices) {
        const uint64_t cached = g_uc_cache[device].load(std::memory_order_acquire);
        if (cached != kUcUninit) {
            return cached;
        }
    }
    static std::mutex lock;
    const std::lock_guard<std::mutex> guard(lock);
    if (device < kMaxCachedDevices) {
        const uint64_t cached = g_uc_cache[device].load(std::memory_order_relaxed);
        if (cached != kUcUninit) {
            return cached;
        }
    }
    using QueryFn = int (*)(int32_t, uint64_t*);
    static const auto fn = reinterpret_cast<QueryFn>(dlsym(RTLD_DEFAULT, "rtGetL2CacheOffset"));
    uint64_t off = 0u;
    if (fn && fn(device, &off) == 0 && off != 0u && (off % 32u) == 0u) {
        if (device < kMaxCachedDevices) {
            g_uc_cache[device].store(off, std::memory_order_release);
        }
        return off;
    }
    if (device < kMaxCachedDevices) {
        g_uc_cache[device].store(0u, std::memory_order_release);
    }
    return 0u;
}

uint64_t query_ffts_ctrl(int device)
{
    if (device >= 0 && device < kMaxCachedDevices) {
        const uint64_t cached = g_ffts_cache[device].load(std::memory_order_acquire);
        if (cached != 0u) {
            return cached;
        }
    }
    static std::mutex lock;
    const std::lock_guard<std::mutex> guard(lock);
    if (device >= 0 && device < kMaxCachedDevices) {
        const uint64_t cached = g_ffts_cache[device].load(std::memory_order_relaxed);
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
    if (device >= 0 && device < kMaxCachedDevices) {
        g_ffts_cache[device].store(ctrl, std::memory_order_release);
    }
    return ctrl;
}

uint32_t query_hw_aic_cores(int device)
{
    if (device < 0) {
        return 0u;
    }
    if (device < kMaxCachedDevices) {
        const uint32_t cached = g_hw_aic_cache[device].load(std::memory_order_acquire);
        if (cached != 0u) {
            return cached;
        }
    }
    static std::mutex lock;
    const std::lock_guard<std::mutex> guard(lock);
    if (device < kMaxCachedDevices) {
        const uint32_t cached = g_hw_aic_cache[device].load(std::memory_order_relaxed);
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
    if (hw_aic > 0u && device < kMaxCachedDevices) {
        g_hw_aic_cache[device].store(hw_aic, std::memory_order_release);
    }
    return hw_aic;
}

uint32_t resolve_aic_cores(int64_t requested, int device)
{
    const uint32_t hw_aic = (device >= 0) ? query_hw_aic_cores(device) : 0u;
    uint32_t cores = 0u;
    if (requested > 0) {
        TORCH_CHECK(requested <= static_cast<int64_t>(kMaxAicCores), "aic_cores exceeds kMaxAicCores");
        cores = static_cast<uint32_t>(requested);
    } else {
        for (const char* env_name : {"V118_QKV_AIC_CORES", "V111_QKV_AIC_CORES", "V108_QKV_AIC_CORES", "T15_AIC_CORES"}) {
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

inline void check_storage(const Tensor& t, const at::Device& dev, at::ScalarType dtype, const char* name)
{
    TORCH_CHECK(t.defined() && t.device() == dev && t.scalar_type() == dtype && !t.is_neg(),
                name, ": device/dtype mismatch");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 32u == 0u, name, ": must be 32B aligned");
}

inline void check_nd(const Tensor& t, const at::Device& dev, at::ScalarType dtype, const char* name)
{
    check_storage(t, dev, dtype, name);
    const auto fmt = at_npu::native::get_npu_format(t);
    TORCH_CHECK(t.is_contiguous() && (fmt == ACL_FORMAT_ND || fmt == ACL_FORMAT_NCHW),
                name, ": must be contiguous dense ND (got format=", fmt, ")");
}

inline void check_bnsd_16(const Tensor& t, const at::Device& dev, const char* name)
{
    TORCH_CHECK(t.defined() && t.device() == dev &&
                    (t.scalar_type() == at::kBFloat16 || t.scalar_type() == at::kHalf) && !t.is_neg(),
                name, ": expected NPU BF16 or FP16 tensor");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 32u == 0u, name, ": must be 32B aligned");
    const auto fmt = at_npu::native::get_npu_format(t);
    TORCH_CHECK(t.is_contiguous() && (fmt == ACL_FORMAT_ND || fmt == ACL_FORMAT_NCHW),
                name, ": must be contiguous dense ND (got format=", fmt, ")");
    TORCH_CHECK(t.dim() == 4 && t.size(0) == 1 && t.size(1) == static_cast<int64_t>(kHeads) &&
                    t.size(3) == static_cast<int64_t>(kD) && t.size(2) > 0,
                name, ": must be [1, 8, S_total>0, 128]");
}

inline bool ranges_overlap(const Tensor& a, const Tensor& b)
{
    const auto pa = reinterpret_cast<uintptr_t>(a.data_ptr());
    const auto pb = reinterpret_cast<uintptr_t>(b.data_ptr());
    return pa <= pb ? (pb - pa) < static_cast<uintptr_t>(a.nbytes())
                    : (pa - pb) < static_cast<uintptr_t>(b.nbytes());
}

inline void* apply_uc_mut(void* p, uint64_t uc_off)
{
    const auto base = reinterpret_cast<uintptr_t>(p);
    TORCH_CHECK(uc_off <= std::numeric_limits<uintptr_t>::max() - base, "UC pointer overflow");
    return reinterpret_cast<void*>(base + uc_off);
}

inline const void* apply_uc_const(const void* p, uint64_t uc_off)
{
    const auto base = reinterpret_cast<uintptr_t>(p);
    TORCH_CHECK(uc_off <= std::numeric_limits<uintptr_t>::max() - base, "UC pointer overflow");
    return reinterpret_cast<const void*>(base + uc_off);
}

using QkvLaunchFn = void (*)(V124_QKV_LAUNCH_PARAMS);

template <QkvLaunchFn Fn>
void qkv_turbo_op(
    const Tensor& x_bf16,
    const Tensor& w_qkv,
    const Tensor& wq_f32,
    const Tensor& wk_f32,
    const Tensor& cos_h,
    const Tensor& sin_h,
    const Tensor& ws,
    const Tensor& q_out,
    const Tensor& k_out,
    const Tensor& v_out,
    int64_t s_offset,
    int64_t zero_tail_end,
    double eps,
    double inv_scale,
    double qk_factor,
    int64_t aic_cores_arg,
    bool uc_x,
    bool uc_q,
    bool uc_kv,
    int64_t kv_cached_heads_arg,
    double v_shift_arg,
    double k_shift_arg,
    double q_shift_arg,
    bool k_sign_split_arg,
    const c10::optional<Tensor>& beta_out_opt,
    int64_t beta_s_offset_arg,
    double k_factor_override,
    double beta_const_arg)
{
    TORCH_CHECK(x_bf16.defined() && x_bf16.device().type() == c10::DeviceType::PrivateUse1, "x must be NPU tensor");
    const auto dev = x_bf16.device();
    const c10::DeviceGuard guard(dev);

    check_nd(x_bf16, dev, at::kBFloat16, "x_bf16");
    TORCH_CHECK(x_bf16.dim() == 2 && x_bf16.size(0) > 0 && x_bf16.size(1) == static_cast<int64_t>(kK),
                "x_bf16 must be [S_part>0, 2048] BF16");
    const int64_t s_part = x_bf16.size(0);

    check_storage(w_qkv, dev, at::kBFloat16, "w_qkv_nz");
    const auto fmt = at_npu::native::get_npu_format(w_qkv);
    TORCH_CHECK(
        w_qkv.dim() == 2 && w_qkv.size(0) == static_cast<int64_t>(kK) &&
            w_qkv.size(1) == static_cast<int64_t>(kQkvN) && w_qkv.storage_offset() == 0 &&
            w_qkv.is_contiguous() && fmt == ACL_FORMAT_FRACTAL_NZ,
        "w_qkv_nz must be [2048, 3072] BF16 FRACTAL_NZ (29), got format=", fmt);

    check_nd(wq_f32, dev, at::kFloat, "wq_f32");
    TORCH_CHECK(wq_f32.dim() == 1 && wq_f32.size(0) == static_cast<int64_t>(kD), "wq_f32 must be [128] FP32");
    check_nd(wk_f32, dev, at::kFloat, "wk_f32");
    TORCH_CHECK(wk_f32.dim() == 1 && wk_f32.size(0) == static_cast<int64_t>(kD), "wk_f32 must be [128] FP32");

    check_bnsd_16(q_out, dev, "q_out");
    check_bnsd_16(k_out, dev, "k_out");
    check_bnsd_16(v_out, dev, "v_out");
    const int64_t s_total = q_out.size(2);
    TORCH_CHECK(k_out.size(2) == s_total && v_out.size(2) == s_total, "q/k/v S_total mismatch");
    TORCH_CHECK(q_out.scalar_type() == k_out.scalar_type(), "q_out and k_out dtype must match");

    check_nd(cos_h, dev, at::kBFloat16, "cos_h");
    check_nd(sin_h, dev, at::kBFloat16, "sin_h");
    TORCH_CHECK(cos_h.dim() == 2 && cos_h.size(0) >= s_total && cos_h.size(1) == static_cast<int64_t>(kHalfD),
                "cos_h must be [>=S_total, 64] BF16");
    TORCH_CHECK(sin_h.dim() == 2 && sin_h.size(0) >= s_total && sin_h.size(1) == static_cast<int64_t>(kHalfD),
                "sin_h must be [>=S_total, 64] BF16");

    TORCH_CHECK(s_offset >= 0 && s_offset + s_part <= s_total, "s_offset + s_part exceeds S_total");
    TORCH_CHECK(zero_tail_end == 0 || (zero_tail_end >= s_offset + s_part && zero_tail_end <= s_total),
                "invalid zero_tail_end");
    TORCH_CHECK(kv_cached_heads_arg >= -1 && kv_cached_heads_arg <= static_cast<int64_t>(kHeads),
                "kv_cached_heads must be in [-1, 8]");
    TORCH_CHECK(std::isfinite(v_shift_arg) && std::isfinite(k_shift_arg) && std::isfinite(q_shift_arg),
                "shifts must be finite");
    TORCH_CHECK(v_shift_arg == 0.0 || v_out.scalar_type() == at::kHalf, "v_shift != 0 requires FP16 v_out");

    void* pbeta = nullptr;
    uint32_t b_stride = 0u;
    uint32_t b_soff = 0u;
    const bool has_beta_tensor = beta_out_opt.has_value() && beta_out_opt->defined() && beta_out_opt->numel() > 0;
    if (has_beta_tensor) {
        const Tensor& beta_out = *beta_out_opt;
        check_nd(beta_out, dev, at::kFloat, "beta_out");
        TORCH_CHECK(reinterpret_cast<uintptr_t>(beta_out.data_ptr()) % 64u == 0u,
                    "beta_out base pointer must be strictly 64B aligned");
        TORCH_CHECK(beta_out.dim() == 3 && beta_out.size(0) == 1 &&
                        beta_out.size(1) == static_cast<int64_t>(kHeads) && beta_out.size(2) > 0,
                    "beta_out must be [1, 8, beta_stride>0] FP32");
        const int64_t stride64 = beta_out.size(2);
        TORCH_CHECK((stride64 % 8) == 0, "beta_out stride must be a multiple of 8 (32B aligned)");
        TORCH_CHECK(beta_s_offset_arg >= 0 && beta_s_offset_arg + s_part <= stride64,
                    "beta_s_offset + s_part exceeds beta_out stride");
        TORCH_CHECK(!ranges_overlap(beta_out, ws) && !ranges_overlap(beta_out, q_out) &&
                        !ranges_overlap(beta_out, k_out) && !ranges_overlap(beta_out, v_out),
                    "beta_out overlaps ws/q/k/v");
        pbeta = beta_out.data_ptr();
        b_stride = static_cast<uint32_t>(stride64);
        b_soff = static_cast<uint32_t>(beta_s_offset_arg);
    }

    const uint32_t kv_cached = (kv_cached_heads_arg < 0)
        ? (uc_kv ? 0u : kHeads)
        : static_cast<uint32_t>(kv_cached_heads_arg);

    const int dev_idx = dev.index();
    const uint32_t cores = resolve_aic_cores(aic_cores_arg, dev_idx);
    const int64_t need_ws = static_cast<int64_t>(cores) * static_cast<int64_t>(kTotalWsBytesPerCoreBf16);
    check_nd(ws, dev, at::kByte, "ws");
    TORCH_CHECK(ws.dim() == 1 && ws.numel() >= need_ws,
                "ws undersized (need ", need_ws, " B, got ", ws.numel(), ")");

    TORCH_CHECK(!ranges_overlap(ws, x_bf16) && !ranges_overlap(ws, w_qkv) && !ranges_overlap(ws, q_out) &&
                    !ranges_overlap(ws, k_out) && !ranges_overlap(ws, v_out),
                "ws overlap");
    TORCH_CHECK(!ranges_overlap(q_out, k_out) && !ranges_overlap(q_out, v_out) && !ranges_overlap(k_out, v_out),
                "q/k/v overlap");

    const uint64_t ctrl = query_ffts_ctrl(dev_idx);
    const bool need_uc_kv = (kv_cached < kHeads);
    const uint64_t uc_off = (uc_x || uc_q || need_uc_kv) ? query_uc_offset(dev_idx) : 0u;
    const void* px = (uc_x && uc_off) ? apply_uc_const(x_bf16.data_ptr(), uc_off) : x_bf16.data_ptr();
    const void* pw = w_qkv.data_ptr();
    const void* pwq = wq_f32.data_ptr();
    const void* pwk = wk_f32.data_ptr();
    const void* pcos = cos_h.data_ptr();
    const void* psin = sin_h.data_ptr();
    void* pws = ws.data_ptr();
    void* pq = (uc_q && uc_off) ? apply_uc_mut(q_out.data_ptr(), uc_off) : q_out.data_ptr();
    void* pk_cached = k_out.data_ptr();
    void* pk_uc = (need_uc_kv && uc_off) ? apply_uc_mut(k_out.data_ptr(), uc_off) : k_out.data_ptr();
    void* pv_cached = v_out.data_ptr();
    void* pv_uc = (need_uc_kv && uc_off) ? apply_uc_mut(v_out.data_ptr(), uc_off) : v_out.data_ptr();

    const uint32_t sp = static_cast<uint32_t>(s_part);
    const uint32_t st = static_cast<uint32_t>(s_total);
    const uint32_t so = static_cast<uint32_t>(s_offset);
    const uint32_t zte = static_cast<uint32_t>(zero_tail_end);
    const float feps = static_cast<float>(eps);
    const float finv = static_cast<float>(inv_scale);
    const float fqkf = static_cast<float>(qk_factor);
    TORCH_CHECK(std::isfinite(k_factor_override) && k_factor_override >= 0.0, "k_factor_override must be finite >= 0");
    TORCH_CHECK(std::isfinite(beta_const_arg), "beta_const must be finite");
    const float fkfo = static_cast<float>(k_factor_override);
    const float fbc = static_cast<float>(beta_const_arg);
    const float fvsh = static_cast<float>(v_shift_arg);
    const float fksh = static_cast<float>(k_shift_arg);
    const float fqsh = static_cast<float>(q_shift_arg);
    const uint32_t vfp16 = (v_out.scalar_type() == at::kHalf) ? 1u : 0u;
    const uint32_t qkfp16 = (q_out.scalar_type() == at::kHalf) ? 1u : 0u;
    const uint32_t ksplit = k_sign_split_arg ? 1u : 0u;

    auto stream = c10_npu::getCurrentNPUStream(dev_idx).stream();
    auto launch = [stream, ctrl, px, pw, pwq, pwk, pcos, psin, pws,
                   pq, pk_cached, pk_uc, pv_cached, pv_uc, pbeta,
                   sp, st, so, zte, b_stride, b_soff, feps, finv, fqkf,
                   vfp16, qkfp16, kv_cached, cores, fvsh, fksh, fqsh, ksplit, fkfo, fbc]() -> int {
        Fn(stream, ctrl, px, pw, pwq, pwk, pcos, psin, pws,
           pq, pk_cached, pk_uc, pv_cached, pv_uc, pbeta,
           sp, st, so, zte, b_stride, b_soff, feps, finv, fqkf,
           vfp16, qkfp16, kv_cached, cores, fvsh, fksh, fqsh, ksplit, fkfo, fbc);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("V124QkvBtApex", launch);
}

int64_t workspace_bytes_op(int64_t aic_cores_arg)
{
    const uint32_t cores = resolve_aic_cores(aic_cores_arg, -1);
    return static_cast<int64_t>(cores) * static_cast<int64_t>(kTotalWsBytesPerCoreBf16);
}

} // namespace

#define V118_QKV_SIG "(Tensor x_bf16, Tensor w_qkv, Tensor wq_f32, Tensor wk_f32, Tensor cos_h, Tensor sin_h, Tensor(a!) ws, Tensor(b!) q_out, Tensor(c!) k_out, Tensor(d!) v_out, int s_offset, int zero_tail_end, float eps, float inv_scale, float qk_factor, int aic_cores, bool uc_x, bool uc_q, bool uc_kv, int kv_cached_heads=-1, float v_shift=0.0, float k_shift=0.0, float q_shift=0.0, bool k_sign_split=False, Tensor(e!)? beta_out=None, int beta_s_offset=0, float k_factor_override=0.0, float beta_const=0.0) -> ()"

TORCH_LIBRARY(v124_qkv_bt_apex, m)
{
    m.def("run_ctrl_k256_c1_bs"      V118_QKV_SIG);
    m.def("run_ctrl_k256_c1_bs_addr" V118_QKV_SIG);
    m.def("run_ctrl_k256_c1_ref"     V118_QKV_SIG);
    m.def("workspace_bytes(int aic_cores) -> int");
}

TORCH_LIBRARY_IMPL(v124_qkv_bt_apex, PrivateUse1, m)
{
    m.impl("run_ctrl_k256_c1_bs",      &qkv_turbo_op<&launch_v124_qkv_ctrl_k256_c1_bs>);
    m.impl("run_ctrl_k256_c1_bs_addr", &qkv_turbo_op<&launch_v124_qkv_ctrl_k256_c1_bs_addr>);
    m.impl("run_ctrl_k256_c1_ref",     &qkv_turbo_op<&launch_v124_qkv_ctrl_k256_c1_ref>);
}

TORCH_LIBRARY_IMPL(v124_qkv_bt_apex, CatchAll, m)
{
    m.impl("workspace_bytes", &workspace_bytes_op);
}

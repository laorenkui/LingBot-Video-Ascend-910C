// Host TORCH_LIBRARY bindings for Weapon #65-QKV (`v65_qkv_dualhead_qknorm`):
//   - run_nz_bf16_tailn_base       : Exact #38 control (Single-Head QKNorm + 2D Tail-N Split)
//   - run_nz_bf16_tailn_dual       : #65-QKV Dual-Head QKNorm + RoPE (15 vs 30 PIPE_V barriers, 0.0 RAW-INT16 EXACT!)
//   - run_cm_bf16_tailn_dual       : CM fallback of #65-QKV Dual-Head
//   - run_nz_bf16_tailn_dual_shufk : Experimental ENABLE_SHUFFLE_K=true ABBA arm (non-bit-exact)
//   - Per-head L2-cached/UC K/V routing (`kv_cached_heads` in -1..8; -1 follows `uc_kv`)
//   - P0-49R4 clean: ZERO default-by-value Tensor capture, CatchAll workspace_bytes, rtGetL2CacheOffset + checked base+off,
//     per-device cached ffts_ctrl, ZERO direct libruntime.so dependency, ZERO RPATH/RUNPATH.

#include "v65_qkv_dualhead_launch.h"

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
using namespace v65_qkv_dual;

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
        for (const char* env_name : {"V65_QKV_AIC_CORES", "V38_QKV_AIC_CORES", "V20_QKV_AIC_CORES", "T15_AIC_CORES"}) {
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

void check_bnsd_16(const Tensor& t, const at::Device& dev, const char* name)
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

using QkvLaunchFn = void (*)(
    void*, uint64_t, const void*, const void*, const void*, const void*, const void*, const void*,
    void*, void*, void*, void*, void*, void*, uint32_t, uint32_t, uint32_t, uint32_t, float, float, float,
    uint32_t, uint32_t, uint32_t, uint32_t);

template <QkvLaunchFn Fn, bool kExpectNz>
void qkv_dual_op(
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
    int64_t kv_cached_heads_arg)
{
    TORCH_CHECK(x_bf16.defined() && x_bf16.device().type() == c10::DeviceType::PrivateUse1, "x must be NPU tensor");
    const auto dev = x_bf16.device();
    const c10::DeviceGuard guard(dev);

    check_nd(x_bf16, dev, at::kBFloat16, "x_bf16");
    TORCH_CHECK(x_bf16.dim() == 2 && x_bf16.size(0) > 0 && x_bf16.size(1) == static_cast<int64_t>(kK),
                "x_bf16 must be [S_part>0, 2048] BF16");
    const int64_t s_part = x_bf16.size(0);

    if constexpr (kExpectNz) {
        check_storage(w_qkv, dev, at::kBFloat16, "w_qkv_nz");
        const auto fmt = at_npu::native::get_npu_format(w_qkv);
        TORCH_CHECK(
            w_qkv.dim() == 2 && w_qkv.size(0) == static_cast<int64_t>(kK) &&
                w_qkv.size(1) == static_cast<int64_t>(kQkvN) && w_qkv.storage_offset() == 0 &&
                w_qkv.is_contiguous() && fmt == ACL_FORMAT_FRACTAL_NZ,
            "w_qkv_nz must be [2048, 3072] BF16 FRACTAL_NZ (29), got format=", fmt);
    } else {
        check_nd(w_qkv, dev, at::kBFloat16, "w_qkv_cm");
        TORCH_CHECK(
            w_qkv.dim() == 2 && w_qkv.size(0) == static_cast<int64_t>(kQkvN) &&
                w_qkv.size(1) == static_cast<int64_t>(kK),
            "w_qkv_cm must be [3072, 2048] ND BF16");
    }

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

    const uint32_t kv_cached = (kv_cached_heads_arg < 0)
        ? (uc_kv ? 0u : kHeads)
        : static_cast<uint32_t>(kv_cached_heads_arg);

    const uint32_t cores = resolve_aic_cores(aic_cores_arg, dev.index());
    const int64_t need_ws = static_cast<int64_t>(cores) * static_cast<int64_t>(kTotalWsBytesPerCoreBf16);
    check_nd(ws, dev, at::kByte, "ws");
    TORCH_CHECK(ws.dim() == 1 && ws.numel() >= need_ws,
                "ws undersized (need ", need_ws, " B, got ", ws.numel(), ")");

    TORCH_CHECK(!ranges_overlap(ws, x_bf16) && !ranges_overlap(ws, w_qkv) && !ranges_overlap(ws, q_out) &&
                    !ranges_overlap(ws, k_out) && !ranges_overlap(ws, v_out),
                "ws overlap");
    TORCH_CHECK(!ranges_overlap(q_out, k_out) && !ranges_overlap(q_out, v_out) && !ranges_overlap(k_out, v_out),
                "q/k/v overlap");

    const uint64_t ctrl = query_ffts_ctrl(dev.index());
    const bool need_uc_kv = (kv_cached < kHeads);
    const uint64_t uc_off = (uc_x || uc_q || need_uc_kv) ? query_uc_offset(dev.index()) : 0u;
    const void* px = uc_x ? apply_uc_const(x_bf16.data_ptr(), uc_off) : x_bf16.data_ptr();
    const void* pw = w_qkv.data_ptr();
    const void* pwq = wq_f32.data_ptr();
    const void* pwk = wk_f32.data_ptr();
    const void* pcos = cos_h.data_ptr();
    const void* psin = sin_h.data_ptr();
    void* pws = ws.data_ptr();
    void* pq = uc_q ? apply_uc_mut(q_out.data_ptr(), uc_off) : q_out.data_ptr();
    void* pk_cached = k_out.data_ptr();
    void* pk_uc = need_uc_kv ? apply_uc_mut(k_out.data_ptr(), uc_off) : k_out.data_ptr();
    void* pv_cached = v_out.data_ptr();
    void* pv_uc = need_uc_kv ? apply_uc_mut(v_out.data_ptr(), uc_off) : v_out.data_ptr();

    const uint32_t sp = static_cast<uint32_t>(s_part);
    const uint32_t st = static_cast<uint32_t>(s_total);
    const uint32_t so = static_cast<uint32_t>(s_offset);
    const uint32_t zte = static_cast<uint32_t>(zero_tail_end);
    const float feps = static_cast<float>(eps);
    const float finv = static_cast<float>(inv_scale);
    const float fqkf = static_cast<float>(qk_factor);
    const uint32_t vfp16 = (v_out.scalar_type() == at::kHalf) ? 1u : 0u;
    const uint32_t qkfp16 = (q_out.scalar_type() == at::kHalf) ? 1u : 0u;

    auto stream = c10_npu::getCurrentNPUStream(dev.index()).stream();
    // Explicit pointer/scalar capture ONLY (P0-49R4: ZERO at::Tensor capture!)
    auto launch = [stream, ctrl, px, pw, pwq, pwk, pcos, psin, pws,
                   pq, pk_cached, pk_uc, pv_cached, pv_uc,
                   sp, st, so, zte, feps, finv, fqkf, vfp16, qkfp16, kv_cached, cores]() -> int {
        Fn(stream, ctrl, px, pw, pwq, pwk, pcos, psin, pws,
           pq, pk_cached, pk_uc, pv_cached, pv_uc,
           sp, st, so, zte, feps, finv, fqkf, vfp16, qkfp16, kv_cached, cores);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("V65QkvDualHead", launch);
}

int64_t workspace_bytes_op(int64_t aic_cores_arg)
{
    const uint32_t cores = resolve_aic_cores(aic_cores_arg, -1);
    return static_cast<int64_t>(cores) * static_cast<int64_t>(kTotalWsBytesPerCoreBf16);
}

} // namespace

#define V65_QKV_SIG "(Tensor x_bf16, Tensor w_qkv, Tensor wq_f32, Tensor wk_f32, Tensor cos_h, Tensor sin_h, Tensor(a!) ws, Tensor(b!) q_out, Tensor(c!) k_out, Tensor(d!) v_out, int s_offset, int zero_tail_end, float eps, float inv_scale, float qk_factor, int aic_cores, bool uc_x, bool uc_q, bool uc_kv, int kv_cached_heads=-1) -> ()"

TORCH_LIBRARY(v65_qkv_dualhead_qknorm, m)
{
    m.def("run_nz_bf16_tailn_base" V65_QKV_SIG);
    m.def("run_nz_bf16_tailn_dual" V65_QKV_SIG);
    m.def("run_cm_bf16_tailn_dual" V65_QKV_SIG);
    m.def("run_nz_bf16_tailn_dual_shufk" V65_QKV_SIG);
    m.def("workspace_bytes(int aic_cores) -> int");
}

TORCH_LIBRARY_IMPL(v65_qkv_dualhead_qknorm, PrivateUse1, m)
{
    m.impl("run_nz_bf16_tailn_base",       &qkv_dual_op<&launch_v65_qkv_nz_bf16_tailn_base,       true>);
    m.impl("run_nz_bf16_tailn_dual",       &qkv_dual_op<&launch_v65_qkv_nz_bf16_tailn_dual,       true>);
    m.impl("run_cm_bf16_tailn_dual",       &qkv_dual_op<&launch_v65_qkv_cm_bf16_tailn_dual,       false>);
    m.impl("run_nz_bf16_tailn_dual_shufk", &qkv_dual_op<&launch_v65_qkv_nz_bf16_tailn_dual_shufk, true>);
}

TORCH_LIBRARY_IMPL(v65_qkv_dualhead_qknorm, CatchAll, m)
{
    m.impl("workspace_bytes", &workspace_bytes_op);
}

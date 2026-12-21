// Host TORCH_LIBRARY bindings for v20_fused_sh_dn_post2_v2:
//   - run_nz_po  : kChunk=4 split-lifecycle AIV + Preload<true,false> Cube + uc_inputs support
//   - run_nz_fla : kChunk=4 split-lifecycle AIV + FullLoadA<true> Cube (8x less Cube A MTE2!) + uc_inputs
//   - run_cm_po  : kChunk=4 split-lifecycle AIV + ColumnMajor Preload Cube + uc_inputs
//   - workspace_bytes : 1 MiB / AIC core (20 MiB @ 20 AIC, 24 MiB @ 24 AIC)
// Zero direct libruntime.so dependency (dlsym RTLD_DEFAULT), zero RPATH/RUNPATH.

#include "v20_fused_sh_dn_post2_v2_launch.h"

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
using namespace v20_shdn_v2;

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

int32_t query_hw_aic_cores(int device)
{
    static std::mutex lock;
    static std::unordered_map<int, int32_t> cache;
    const std::lock_guard<std::mutex> guard(lock);
    auto it = cache.find(device);
    if (it != cache.end()) {
        return it->second;
    }
    int32_t hw_aic = 0;
    using GetAiCoreCntFn = int (*)(uint32_t*);
    auto fn = reinterpret_cast<GetAiCoreCntFn>(dlsym(RTLD_DEFAULT, "rtGetAiCoreCount"));
    if (fn != nullptr) {
        uint32_t aic_cnt = 0u;
        if (fn(&aic_cnt) == 0 && aic_cnt >= 1u && aic_cnt <= kMaxAicCores) {
            hw_aic = static_cast<int32_t>(aic_cnt);
        }
    }
    if (hw_aic > 0) {
        cache.emplace(device, hw_aic);
    }
    return hw_aic;
}

uint32_t resolve_aic_cores(int64_t requested, int device)
{
    const int32_t hw_aic = (device >= 0) ? query_hw_aic_cores(device) : 0;
    uint32_t cores = 0u;
    if (requested > 0) {
        TORCH_CHECK(requested <= static_cast<int64_t>(kMaxAicCores), "aic_cores exceeds kMaxAicCores");
        cores = static_cast<uint32_t>(requested);
    } else {
        for (const char* env_name : {"V20_SHDN_AIC_CORES", "V19_MOE_AIC_CORES", "V18_MOE_AIC_CORES", "T15_AIC_CORES"}) {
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
            cores = (hw_aic > 0) ? static_cast<uint32_t>(hw_aic) : 20u;
        }
    }
    if (hw_aic > 0 && cores > static_cast<uint32_t>(hw_aic)) {
        cores = static_cast<uint32_t>(hw_aic);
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

void check_f32_vec2048(const Tensor& t, const at::Device& dev, const char* name)
{
    check_nd(t, dev, at::kFloat, name);
    TORCH_CHECK(t.numel() == static_cast<int64_t>(kH), name, ": expected numel=2048 FP32");
}

bool ranges_overlap(const Tensor& a, const Tensor& b)
{
    const auto pa = reinterpret_cast<uintptr_t>(a.data_ptr());
    const auto pb = reinterpret_cast<uintptr_t>(b.data_ptr());
    return pa <= pb ? (pb - pa) < static_cast<uintptr_t>(a.nbytes())
                    : (pa - pb) < static_cast<uintptr_t>(b.nbytes());
}

void* apply_uc(const void* p, uint64_t uc_off)
{
    const auto base = reinterpret_cast<uintptr_t>(p);
    TORCH_CHECK(uc_off <= std::numeric_limits<uintptr_t>::max() - base, "UC pointer overflow");
    return reinterpret_cast<void*>(base + uc_off);
}

using ShDnV2LaunchFn = void (*)(
    void*, uint64_t, const void*, const void*, const void*, const void*, const void*,
    const void*, const void*, const void*, const void*, const void*,
    void*, void*, void*, uint32_t, float, uint32_t, uint32_t);

template <ShDnV2LaunchFn Fn, bool IsCm>
void run_shdn_post2_v2_op(
    const Tensor& sh_act,
    const Tensor& w_dn,
    const Tensor& sub1,
    const Tensor& sub2,
    const Tensor& x_local,
    const Tensor& w_post,
    const Tensor& gt_m,
    const c10::optional<Tensor>& w_next_opt,
    const c10::optional<Tensor>& sc_a_opt,
    const c10::optional<Tensor>& sh_a_opt,
    const Tensor& ws,
    const Tensor& x_dst2,
    const c10::optional<Tensor>& in_buf_opt,
    double eps,
    int64_t aic_cores_arg,
    bool uc_inputs,
    bool uc_x_dst2,
    bool uc_in_buf)
{
    TORCH_CHECK(sh_act.defined() && sh_act.device().type() == c10::DeviceType::PrivateUse1, "sh_act must be NPU tensor");
    const auto dev = sh_act.device();
    const c10::DeviceGuard guard(dev);

    check_nd(sh_act, dev, at::kBFloat16, "sh_act");
    TORCH_CHECK(sh_act.dim() == 2 && sh_act.size(0) > 0 && sh_act.size(1) == static_cast<int64_t>(kK),
                "sh_act must be [M>0, 768] BF16");
    const int64_t m_rows = sh_act.size(0);

    if constexpr (IsCm) {
        check_nd(w_dn, dev, at::kBFloat16, "w_dn_cm");
        TORCH_CHECK(w_dn.dim() == 2 && w_dn.size(0) == static_cast<int64_t>(kH) && w_dn.size(1) == static_cast<int64_t>(kK),
                    "w_dn_cm must be [2048, 768] BF16 ND");
    } else {
        check_storage(w_dn, dev, at::kBFloat16, "w_dn_nz");
        const auto fmt = at_npu::native::get_npu_format(w_dn);
        TORCH_CHECK(w_dn.dim() == 2 && w_dn.size(0) == static_cast<int64_t>(kK) && w_dn.size(1) == static_cast<int64_t>(kH) &&
                    w_dn.storage_offset() == 0 && w_dn.is_contiguous() && fmt == ACL_FORMAT_FRACTAL_NZ,
                    "w_dn_nz must be [768, 2048] BF16 FRACTAL_NZ (29), got format=", fmt);
    }

    for (const auto& [t, nm] : std::initializer_list<std::pair<const Tensor*, const char*>>{
             {&sub1, "sub1"}, {&sub2, "sub2"}, {&x_local, "x_local"}, {&x_dst2, "x_dst2"}}) {
        check_nd(*t, dev, at::kBFloat16, nm);
        TORCH_CHECK(t->dim() == 2 && t->size(0) == m_rows && t->size(1) == static_cast<int64_t>(kH),
                    nm, ": shape mismatch (expected [", m_rows, ", 2048])");
    }
    check_f32_vec2048(w_post, dev, "w_post");
    check_f32_vec2048(gt_m, dev, "gt_m");

    const bool has_next = w_next_opt.has_value() && w_next_opt->defined() &&
                          sc_a_opt.has_value() && sc_a_opt->defined() &&
                          sh_a_opt.has_value() && sh_a_opt->defined() &&
                          in_buf_opt.has_value() && in_buf_opt->defined();
    if (has_next) {
        check_f32_vec2048(*w_next_opt, dev, "w_next");
        check_f32_vec2048(*sc_a_opt, dev, "sc_a");
        check_f32_vec2048(*sh_a_opt, dev, "sh_a");
        check_nd(*in_buf_opt, dev, at::kBFloat16, "in_buf");
        TORCH_CHECK(in_buf_opt->dim() == 2 && in_buf_opt->size(0) == m_rows && in_buf_opt->size(1) == static_cast<int64_t>(kH),
                    "in_buf shape mismatch");
    }

    const uint32_t cores = resolve_aic_cores(aic_cores_arg, dev.index());
    const int64_t need_ws = static_cast<int64_t>(cores) * static_cast<int64_t>(kTotalWsBytesPerCore);
    check_nd(ws, dev, at::kByte, "ws");
    TORCH_CHECK(ws.dim() == 1 && ws.numel() >= need_ws, "ws undersized (need 1 MiB * aic_cores)");

    TORCH_CHECK(!ranges_overlap(ws, sh_act) && !ranges_overlap(ws, w_dn) && !ranges_overlap(ws, sub1) &&
                !ranges_overlap(ws, sub2) && !ranges_overlap(ws, x_local) && !ranges_overlap(ws, x_dst2),
                "ws overlap");
    TORCH_CHECK(!ranges_overlap(x_dst2, sh_act) && !ranges_overlap(x_dst2, sub1) && !ranges_overlap(x_dst2, sub2) &&
                !ranges_overlap(x_dst2, x_local), "x_dst2 overlap");
    if (has_next) {
        TORCH_CHECK(!ranges_overlap(ws, *in_buf_opt) && !ranges_overlap(*in_buf_opt, x_dst2) &&
                    !ranges_overlap(*in_buf_opt, sub1) && !ranges_overlap(*in_buf_opt, sub2) &&
                    !ranges_overlap(*in_buf_opt, x_local), "in_buf overlap");
    }

    const uint64_t ctrl = query_ffts_ctrl();
    const uint64_t uc_off = (uc_inputs || uc_x_dst2 || uc_in_buf) ? query_uc_offset(dev.index()) : 0u;
    const void* p_sh = sh_act.data_ptr();
    const void* p_w = w_dn.data_ptr();
    const void* p_s1 = uc_inputs ? apply_uc(sub1.data_ptr(), uc_off) : sub1.data_ptr();
    const void* p_s2 = uc_inputs ? apply_uc(sub2.data_ptr(), uc_off) : sub2.data_ptr();
    const void* p_x = uc_inputs ? apply_uc(x_local.data_ptr(), uc_off) : x_local.data_ptr();
    const void* p_wp = w_post.data_ptr();
    const void* p_gt = gt_m.data_ptr();
    const void* p_wn = has_next ? w_next_opt->data_ptr() : w_post.data_ptr();
    const void* p_sc = has_next ? sc_a_opt->data_ptr() : gt_m.data_ptr();
    const void* p_sha = has_next ? sh_a_opt->data_ptr() : gt_m.data_ptr();
    void* p_ws = ws.data_ptr();
    void* p_xd = uc_x_dst2 ? apply_uc(x_dst2.data_ptr(), uc_off) : x_dst2.data_ptr();
    void* p_ib = has_next ? (uc_in_buf ? apply_uc(in_buf_opt->data_ptr(), uc_off) : in_buf_opt->data_ptr()) : p_xd;

    const uint32_t m32 = static_cast<uint32_t>(m_rows);
    const float eps_f = static_cast<float>(eps);
    const uint32_t hn32 = has_next ? 1u : 0u;

    auto stream = c10_npu::getCurrentNPUStream(dev.index()).stream();
    auto launch = [=]() -> int {
        Fn(stream, ctrl, p_sh, p_w, p_s1, p_s2, p_x, p_wp, p_gt, p_wn, p_sc, p_sha,
           p_ws, p_xd, p_ib, m32, eps_f, hn32, cores);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("V20FusedShDnPost2V2", launch);
}

int64_t workspace_bytes_op(int64_t aic_cores_arg)
{
    const uint32_t cores = resolve_aic_cores(aic_cores_arg, -1);
    return static_cast<int64_t>(cores) * static_cast<int64_t>(kTotalWsBytesPerCore);
}

} // namespace

#define V20_SHDN2_SIG "(Tensor sh_act, Tensor w_dn, Tensor sub1, Tensor sub2, Tensor x_local, Tensor w_post, Tensor gt_m, Tensor? w_next, Tensor? sc_a, Tensor? sh_a, Tensor(a!) ws, Tensor(b!) x_dst2, Tensor(c!)? in_buf, float eps, int aic_cores, bool uc_inputs, bool uc_x_dst2, bool uc_in_buf) -> ()"

TORCH_LIBRARY(v20_fused_sh_dn_post2_v2, m)
{
    m.def("run_nz_po" V20_SHDN2_SIG);
    m.def("run_nz_fla" V20_SHDN2_SIG);
    m.def("run_cm_po" V20_SHDN2_SIG);
    m.def("workspace_bytes(int aic_cores) -> int");
}

TORCH_LIBRARY_IMPL(v20_fused_sh_dn_post2_v2, PrivateUse1, m)
{
    m.impl("run_nz_po", &run_shdn_post2_v2_op<&launch_v20_shdn_post2_v2_nz_po, false>);
    m.impl("run_nz_fla", &run_shdn_post2_v2_op<&launch_v20_shdn_post2_v2_nz_fla, false>);
    m.impl("run_cm_po", &run_shdn_post2_v2_op<&launch_v20_shdn_post2_v2_cm_po, true>);
}

TORCH_LIBRARY_IMPL(v20_fused_sh_dn_post2_v2, CatchAll, m)
{
    m.impl("workspace_bytes", &workspace_bytes_op);
}

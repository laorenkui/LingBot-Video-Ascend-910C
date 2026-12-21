// Host TORCH_LIBRARY bindings for Weapon #20 (`v24_outproj_local_fla`):
//   - run_fla_b2  : Pure-AIC Streaming FullLoadA (256 KiB L1A) + 2-stage L1B + Resident BT FP32 Bias (392 KiB L1)
//   - run_fla_b3  : Pure-AIC Streaming FullLoadA (256 KiB L1A) + 3-stage L1B + Resident BT FP32 Bias (456 KiB L1)
//   - run_po_bias : Control reference (CATLASS PingpongBias / Preload, K_L1=256)
// Zero dynamic workspace, zero direct libruntime.so dependency (dlsym RTLD_DEFAULT), zero RPATH/RUNPATH.

#include "v24_outproj_local_fla_launch.h"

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
using namespace v24_outproj_local;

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
        for (const char* env_name : {"V24_OUTPROJ_LOCAL_AIC_CORES", "V20_OUTP_AIC_CORES", "V19_MOE_AIC_CORES", "T15_AIC_CORES"}) {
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

using OutProjLocalLaunchFn = void (*)(
    void*, const void*, const void*, const void*, void*,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);

template <OutProjLocalLaunchFn Fn>
void outproj_local_op(
    const Tensor& a_bf16,
    const Tensor& w_t_nz,
    const c10::optional<Tensor>& bias_f32_opt,
    const Tensor& c_out,
    int64_t aic_cores_arg,
    bool rev_m,
    bool uc_a,
    bool uc_w,
    bool uc_c)
{
    TORCH_CHECK(a_bf16.defined() && a_bf16.device().type() == c10::DeviceType::PrivateUse1,
                "a_bf16 must be NPU tensor");
    const auto dev = a_bf16.device();
    const c10::DeviceGuard guard(dev);

    check_nd(a_bf16, dev, at::kBFloat16, "a_bf16");
    TORCH_CHECK(a_bf16.dim() == 2 && a_bf16.size(0) > 0, "a_bf16 must be 2D [M>0, K]");
    const int64_t m_rows = a_bf16.size(0);
    const int64_t k_dim = a_bf16.size(1);
    TORCH_CHECK(k_dim >= static_cast<int64_t>(kKA) && k_dim <= static_cast<int64_t>(kMaxK) && (k_dim % static_cast<int64_t>(kKA) == 0),
                "k_dim must be in {256, 512, 768, 1024}, got ", k_dim);

    check_storage(w_t_nz, dev, at::kBFloat16, "w_t_nz");
    TORCH_CHECK(w_t_nz.storage_offset() == 0 && w_t_nz.is_contiguous(),
                "w_t_nz must use a complete contiguous NZ storage");
    TORCH_CHECK(at_npu::native::get_npu_format(w_t_nz) == ACL_FORMAT_FRACTAL_NZ,
                "w_t_nz must be FRACTAL_NZ (format 29)");
    TORCH_CHECK(w_t_nz.dim() == 2 && w_t_nz.size(0) == k_dim,
                "w_t_nz must be [K, N], expected K=", k_dim);
    const int64_t n_cols = w_t_nz.size(1);
    TORCH_CHECK(n_cols >= static_cast<int64_t>(kN) && n_cols <= static_cast<int64_t>(kMaxN) && (n_cols % static_cast<int64_t>(kN) == 0),
                "n_cols must be a multiple of 256 in [256, 2048], got ", n_cols);

    check_nd(c_out, dev, at::kBFloat16, "c_out");
    TORCH_CHECK(c_out.dim() == 2 && c_out.size(0) == m_rows && c_out.size(1) == n_cols,
                "c_out must be [M, N]");
    TORCH_CHECK(!ranges_overlap(a_bf16, c_out) && !ranges_overlap(w_t_nz, c_out),
                "c_out must not alias a_bf16 or w_t_nz");

    Tensor bias_keep;
    const bool has_bias = bias_f32_opt.has_value() && bias_f32_opt->defined();
    if (has_bias) {
        bias_keep = *bias_f32_opt;
        check_nd(bias_keep, dev, at::kFloat, "bias_f32");
        TORCH_CHECK(bias_keep.numel() == n_cols, "bias_f32 must have N=", n_cols, " FP32 elems");
        TORCH_CHECK(!ranges_overlap(bias_keep, c_out), "bias_f32 must not overlap c_out");
    }

    const int dev_idx = dev.index();
    const uint32_t cores = resolve_aic_cores(aic_cores_arg, dev_idx);
    const uint64_t uc_off = (uc_a || uc_w || uc_c) ? query_uc_offset(dev_idx) : 0u;

    const void* a_ptr = uc_a && uc_off ? apply_uc_const(a_bf16.data_ptr(), uc_off) : a_bf16.data_ptr();
    const void* w_ptr = uc_w && uc_off ? apply_uc_const(w_t_nz.data_ptr(), uc_off) : w_t_nz.data_ptr();
    const void* bias_ptr = has_bias ? bias_keep.data_ptr() : nullptr;
    void* c_ptr = uc_c && uc_off ? apply_uc_mut(c_out.data_ptr(), uc_off) : c_out.data_ptr();

    const uint32_t m_u32 = static_cast<uint32_t>(m_rows);
    const uint32_t n_u32 = static_cast<uint32_t>(n_cols);
    const uint32_t k_u32 = static_cast<uint32_t>(k_dim);
    const uint32_t has_b_u32 = has_bias ? 1u : 0u;
    const uint32_t rev_u32 = rev_m ? 1u : 0u;

    Tensor a_keep = a_bf16;
    Tensor w_keep = w_t_nz;
    Tensor c_keep = c_out;

    auto stream = c10_npu::getCurrentNPUStream(dev_idx).stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("v24_outproj_local_fla");
    cmd.SetCustomHandler([=]() -> int {
        Fn(stream, a_ptr, w_ptr, bias_ptr, c_ptr, m_u32, n_u32, k_u32, has_b_u32, rev_u32, cores);
        (void)a_keep;
        (void)w_keep;
        (void)bias_keep;
        (void)c_keep;
        return 0;
    });
    cmd.Run();
}

} // namespace

TORCH_LIBRARY(v24_outproj_local_fla, m)
{
    m.def(
        "run_fla_b2(Tensor a_bf16, Tensor w_t_nz, Tensor? bias_f32, Tensor(a!) c_out, "
        "int aic_cores=0, bool rev_m=False, bool uc_a=True, bool uc_w=False, bool uc_c=False) -> ()");
    m.def(
        "run_fla_b3(Tensor a_bf16, Tensor w_t_nz, Tensor? bias_f32, Tensor(a!) c_out, "
        "int aic_cores=0, bool rev_m=False, bool uc_a=True, bool uc_w=False, bool uc_c=False) -> ()");
    m.def(
        "run_po_bias(Tensor a_bf16, Tensor w_t_nz, Tensor? bias_f32, Tensor(a!) c_out, "
        "int aic_cores=0, bool rev_m=False, bool uc_a=True, bool uc_w=False, bool uc_c=False) -> ()");
}

TORCH_LIBRARY_IMPL(v24_outproj_local_fla, PrivateUse1, m)
{
    m.impl("run_fla_b2", &outproj_local_op<launch_v24_outproj_local_fla_b2>);
    m.impl("run_fla_b3", &outproj_local_op<launch_v24_outproj_local_fla_b3>);
    m.impl("run_po_bias", &outproj_local_op<launch_v24_outproj_local_po_bias>);
}

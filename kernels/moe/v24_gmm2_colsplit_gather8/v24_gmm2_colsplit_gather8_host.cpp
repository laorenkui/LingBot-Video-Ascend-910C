// Host TORCH_LIBRARY bindings for Weapon #17 (`v24_gmm2_colsplit_gather8`):
//   - gmm2_preload_ord_range : Column-range CATLASS GMM2 (MmadAtlasA2Preload<true, false>, L184 nb_begin*kN fix)
//   - gmm2_fullloadA_range   : Column-range CATLASS GMM2 (MmadAtlasA2FullLoadA<true>, nb==nb_begin fix)
//   - gather8_cols           : Column-range EP=2 Gather8 (in-place [N, 2048] strided MTE3, 64B cacheline-isolated)
// Zero direct libruntime.so dependency (dlsym RTLD_DEFAULT), zero RPATH/RUNPATH.

#include "v24_gmm2_colsplit_gather8_launch.h"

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
using namespace v24_g2g8;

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

uint32_t resolve_aic_cores(int64_t requested)
{
    if (requested > 0) {
        TORCH_CHECK(requested <= static_cast<int64_t>(kMaxAicCores), "aic_cores exceeds kMaxAicCores");
        return static_cast<uint32_t>(requested);
    }
    for (const char* env_name : {"V19_MOE_AIC_CORES", "V18_MOE_AIC_CORES", "T15_AIC_CORES", "T14_AIC_CORES"}) {
        const char* val = std::getenv(env_name);
        if (val && val[0] != '\0') {
            long parsed = std::strtol(val, nullptr, 10);
            if (parsed >= 1 && parsed <= static_cast<long>(kMaxAicCores)) {
                return static_cast<uint32_t>(parsed);
            }
        }
    }
    return 20u;
}

int32_t resolve_vec_cores(int64_t requested)
{
    if (requested > 0) {
        TORCH_CHECK(requested <= static_cast<int64_t>(kMaxVecCores), "vec_cores exceeds kMaxVecCores");
        return static_cast<int32_t>(requested);
    }
    for (const char* env_name : {"V20_G8P2_VEC_CORES", "TRITON_VEC_CORES"}) {
        const char* val = std::getenv(env_name);
        if (val && val[0] != '\0') {
            long parsed = std::strtol(val, nullptr, 10);
            if (parsed >= 1 && parsed <= static_cast<long>(kMaxVecCores)) {
                return static_cast<int32_t>(parsed);
            }
        }
    }
    return static_cast<int32_t>(2u * resolve_aic_cores(0));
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

void check_nz_3d(const Tensor& w, const at::Device& dev, int64_t expect_k, int64_t expect_n, const char* name)
{
    check_storage(w, dev, at::kBFloat16, name);
    const auto fmt = at_npu::native::get_npu_format(w);
    TORCH_CHECK(
        w.dim() == 3 && w.size(0) >= 1 && w.size(0) <= static_cast<int64_t>(kMaxExperts) &&
            w.size(1) == expect_k && w.size(2) == expect_n && w.storage_offset() == 0 &&
            w.is_contiguous() && fmt == ACL_FORMAT_FRACTAL_NZ,
        name, ": expected [1..64, ", expect_k, ", ", expect_n, "] BF16 FRACTAL_NZ (29), got format=", fmt);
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

using Gmm2RangeFn = void (*)(
    void*, const void*, const void*, const void*, void*,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);

template <Gmm2RangeFn Fn>
void gmm2_range_op(
    const Tensor& act,
    const Tensor& w2_nz,
    const Tensor& gl,
    const Tensor& dn,
    int64_t e_start,
    int64_t e_end,
    int64_t aic_cores_arg,
    bool reset_act_off,
    bool sort_lpt,
    bool uc_act,
    bool uc_dn,
    int64_t nb_begin,
    int64_t nb_end)
{
    TORCH_CHECK(act.defined() && act.device().type() == c10::DeviceType::PrivateUse1, "act must be NPU tensor");
    const auto dev = act.device();
    const c10::DeviceGuard guard(dev);

    check_nd(act, dev, at::kBFloat16, "act");
    TORCH_CHECK(act.dim() == 2 && act.size(0) > 0 && act.size(1) == static_cast<int64_t>(kK2),
                "act must be [M_act>0, 768] BF16");

    check_nz_3d(w2_nz, dev, kK2, kN2Total, "w2_nz");
    const int64_t num_experts = w2_nz.size(0);

    check_nd(gl, dev, at::kLong, "gl");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(gl.data_ptr()) % 64u == 0u, "gl must be 64B aligned");
    TORCH_CHECK(gl.dim() == 1 && gl.size(0) == num_experts, "gl length mismatch");

    check_nd(dn, dev, at::kBFloat16, "dn");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(dn.data_ptr()) & 63u) == 0u,
                "dn must be 64B cacheline-aligned for column splitting");
    TORCH_CHECK(dn.dim() == 2 && dn.size(0) > 0 && dn.size(1) == static_cast<int64_t>(kN2Total),
                "dn must be [M_cap>0, 2048] BF16");

    TORCH_CHECK(e_start >= 0 && e_end >= e_start && e_end <= num_experts, "invalid expert range");
    TORCH_CHECK(nb_begin >= 0 && nb_begin < nb_end && nb_end <= static_cast<int64_t>(kGmm2Blocks),
                "invalid [nb_begin, nb_end) range (must satisfy 0 <= nb_begin < nb_end <= 8)");
    if (e_start == e_end) {
        return;
    }

    TORCH_CHECK(!ranges_overlap(dn, act) && !ranges_overlap(dn, w2_nz) && !ranges_overlap(dn, gl), "dn overlap");

    const uint32_t cores = resolve_aic_cores(aic_cores_arg);
    const uint64_t uc_off = (uc_act || uc_dn) ? query_uc_offset(dev.index()) : 0u;
    const void* pact = uc_act ? apply_uc(act.data_ptr(), uc_off) : act.data_ptr();
    const void* pw2 = w2_nz.data_ptr();
    const void* pgl = gl.data_ptr();
    void* pdn = uc_dn ? apply_uc(dn.data_ptr(), uc_off) : dn.data_ptr();

    const uint32_t mc = static_cast<uint32_t>(dn.size(0));
    const uint32_t mac = static_cast<uint32_t>(act.size(0));
    const uint32_t ne = static_cast<uint32_t>(num_experts);
    const uint32_t es = static_cast<uint32_t>(e_start);
    const uint32_t ee = static_cast<uint32_t>(e_end);
    const uint32_t rst = reset_act_off ? 1u : 0u;
    const uint32_t lpt = sort_lpt ? 1u : 0u;
    const uint32_t nbb = static_cast<uint32_t>(nb_begin);
    const uint32_t nbe = static_cast<uint32_t>(nb_end);

    auto stream = c10_npu::getCurrentNPUStream(dev.index()).stream();
    auto launch = [=]() -> int {
        Fn(stream, pact, pw2, pgl, pdn, mc, mac, ne, es, ee, cores, rst, lpt, nbb, nbe);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("V24Gmm2ColSplitRange", launch);
}

void gather8_cols_op(
    const Tensor& dn,
    const Tensor& rev,
    const Tensor& probs,
    const Tensor& out,
    int64_t vec_cores_arg,
    bool uc_dn,
    int64_t col_begin,
    int64_t col_end)
{
    TORCH_CHECK(out.defined() && out.device().type() == c10::DeviceType::PrivateUse1, "out must be NPU tensor");
    const auto dev = out.device();
    const c10::DeviceGuard guard(dev);

    check_nd(out, dev, at::kBFloat16, "out");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(out.data_ptr()) & 63u) == 0u,
                "out must be 64B cacheline-aligned for column splitting");
    TORCH_CHECK(out.dim() == 2 && out.size(0) > 0 && out.size(1) == static_cast<int64_t>(kHidden),
                "out must be [N>0, 2048] BF16");
    const int64_t rows = out.size(0);

    check_nd(dn, dev, at::kBFloat16, "dn");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(dn.data_ptr()) & 63u) == 0u,
                "dn must be 64B cacheline-aligned for column splitting");
    TORCH_CHECK(dn.dim() == 2 && dn.size(0) > 0 && dn.size(1) == static_cast<int64_t>(kHidden),
                "dn must be [cap>0, 2048] BF16");
    const int64_t capacity = dn.size(0);

    check_nd(rev, dev, at::kInt, "rev");
    TORCH_CHECK(rev.dim() == 2 && rev.size(0) == rows && rev.size(1) == static_cast<int64_t>(kTopK),
                "rev must be [N, 8] int32");

    check_nd(probs, dev, at::kBFloat16, "probs");
    TORCH_CHECK(probs.dim() == 2 && probs.size(0) == rows && probs.size(1) == static_cast<int64_t>(kTopK),
                "probs must be [N, 8] BF16");

    // Require 64B cacheline alignment (32 BF16 elems) so concurrent column slices have ZERO false sharing!
    TORCH_CHECK(
        col_begin >= 0 && col_begin < col_end && col_end <= static_cast<int64_t>(kHidden) &&
            (col_begin % 32) == 0 && (col_end % 32) == 0,
        "col_begin/col_end must satisfy 0 <= col_begin < col_end <= 2048 and 32-elem (64B) alignment");

    TORCH_CHECK(!ranges_overlap(out, dn) && !ranges_overlap(out, rev) && !ranges_overlap(out, probs), "out overlap");

    const int32_t vcores = resolve_vec_cores(vec_cores_arg);
    const uint64_t uc_off = uc_dn ? query_uc_offset(dev.index()) : 0u;
    const void* p_dn = uc_dn ? apply_uc(dn.data_ptr(), uc_off) : dn.data_ptr();
    const void* p_rev = rev.data_ptr();
    const void* p_probs = probs.data_ptr();
    void* p_out = out.data_ptr();

    const int32_t r32 = static_cast<int32_t>(rows);
    const int32_t cap32 = static_cast<int32_t>(capacity);
    const int32_t cb32 = static_cast<int32_t>(col_begin);
    const int32_t ce32 = static_cast<int32_t>(col_end);

    auto stream = c10_npu::getCurrentNPUStream(dev.index()).stream();
    auto launch = [=]() -> int {
        launch_v24_ep_gather8_cols(stream, p_dn, p_rev, p_probs, p_out, r32, cap32, vcores, cb32, ce32);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("V24EpGather8Cols", launch);
}

} // namespace

#define V24_GMM2_RANGE_SIG "(Tensor act, Tensor w2_nz, Tensor gl, Tensor(a!) dn, int e_start, int e_end, int aic_cores, bool reset_act_off, bool sort_lpt, bool uc_act, bool uc_dn, int nb_begin, int nb_end) -> ()"

TORCH_LIBRARY(v24_gmm2_colsplit_gather8, m)
{
    m.def("gmm2_preload_ord_range" V24_GMM2_RANGE_SIG);
    m.def("gmm2_fullloadA_range" V24_GMM2_RANGE_SIG);
    m.def("gather8_cols(Tensor dn, Tensor rev, Tensor probs, Tensor(a!) out, int vec_cores, bool uc_dn, int col_begin, int col_end) -> ()");
}

TORCH_LIBRARY_IMPL(v24_gmm2_colsplit_gather8, PrivateUse1, m)
{
    m.impl("gmm2_preload_ord_range", &gmm2_range_op<&launch_v24_gmm2_preload_ord_range>);
    m.impl("gmm2_fullloadA_range", &gmm2_range_op<&launch_v24_gmm2_fullloadA_range>);
    m.impl("gather8_cols", &gather8_cols_op);
}

// Host TORCH_LIBRARY bindings for Weapon #82-MoE (`v82_moe_gmm2_token_prefix`):
//   - `gmm2_fullA_prefix`   : Full-Resident-A + Cross-Tile Preload + Wave-Conserving Token-Prefix + Palindrome!
//   - `gmm2_preload_prefix` : Preload Ord + Wave-Conserving Token-Prefix + Palindrome!
//   - `split_tok_for_core`  : Exact RouteEvenSlice token boundary helper (registered in CatchAll)!
//   - Hardened `OpCommand::RunOpApi` (ZERO `at::Tensor` capture), 64B alignment, full non-aliasing, 0-RPATH!

#include "v82_moe_gmm2_launch.h"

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
using namespace v82_g2;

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

uint32_t resolve_aic_cores(int64_t requested, int device)
{
    TORCH_CHECK(requested >= 0, "v82_g2: aic_cores must be >= 0");
    const uint32_t hw = (device >= 0) ? query_hw_aic_cores(device) : 0u;
    if (requested > 0) {
        TORCH_CHECK(requested <= static_cast<int64_t>(kMaxAicCores), "v82_g2: aic_cores exceeds kMaxAicCores");
        uint32_t cores = static_cast<uint32_t>(requested);
        if (hw > 0u && cores > hw) {
            cores = hw;
        }
        return cores;
    }
    if (hw > 0u) {
        return hw;
    }
    for (const char* env_name : {"V19_MOE_AIC_CORES", "T14_AIC_CORES"}) {
        const char* val = std::getenv(env_name);
        if (val && val[0] != '\0') {
            char* endp = nullptr;
            long parsed = std::strtol(val, &endp, 10);
            if (endp && *endp == '\0' && parsed >= 1 && parsed <= static_cast<long>(kMaxAicCores)) {
                return static_cast<uint32_t>(parsed);
            }
        }
    }
    return 20u;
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
    TORCH_CHECK(uc_off <= std::numeric_limits<uintptr_t>::max() - base, "v82_g2: UC pointer overflow");
    return reinterpret_cast<void*>(base + uc_off);
}

int64_t query_uc_offset_op(int64_t device_idx)
{
    return static_cast<int64_t>(query_uc_offset(static_cast<int>(device_idx)));
}

int64_t split_tok_for_core_op(int64_t rows, int64_t split_core_j, int64_t route_cores)
{
    TORCH_CHECK(rows >= 0 && split_core_j >= 0 && route_cores >= 0, "v82_g2: negative split args");
    return static_cast<int64_t>(SplitTokForCore(
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(split_core_j),
        static_cast<uint32_t>(route_cores)));
}

using Gmm2PrefixFn = void (*)(V82_GMM2_PREFIX_ARGS);

template <Gmm2PrefixFn Fn, const char* OpTag>
void gmm2_prefix_op(
    const Tensor& act,
    const Tensor& w2_nz,
    const Tensor& gl,
    const c10::optional<Tensor>& route_scr_opt,
    const Tensor& dn,
    int64_t e_start,
    int64_t e_end,
    int64_t aic_cores_arg,
    int64_t route_cores_arg,
    int64_t counts_elem_off_arg,
    int64_t split_core_j_arg,
    int64_t part_arg,
    bool reset_act_off,
    bool sort_lpt,
    bool rev_experts,
    bool uc_act,
    bool uc_dn,
    int64_t nb_begin,
    int64_t nb_end,
    bool use_offset_diff)
{
    TORCH_CHECK(act.defined() && act.device().type() == c10::DeviceType::PrivateUse1, "v82_g2: NPU tensor required");
    const auto dev = act.device();
    const c10::DeviceGuard guard(dev);

    check_nd(act, dev, at::kBFloat16, "act");
    TORCH_CHECK(act.dim() == 2 && act.size(0) > 0 && act.size(1) == static_cast<int64_t>(kK2),
                "v82_g2: act must be [M_act>0, 768] BF16");
    TORCH_CHECK(act.size(0) <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()), "v82_g2: act rows overflow");

    check_nz_3d(w2_nz, dev, kK2, kN2Total, "w2_nz");
    const int64_t num_experts = w2_nz.size(0);

    check_nd(gl, dev, at::kLong, "gl");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(gl.data_ptr()) & 63u) == 0u, "v82_g2: gl must be 64B aligned");
    TORCH_CHECK(gl.dim() == 1 && gl.size(0) == num_experts, "v82_g2: gl length mismatch");

    check_nd(dn, dev, at::kBFloat16, "dn");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(dn.data_ptr()) & 63u) == 0u, "v82_g2: dn must be 64B cacheline-aligned");
    TORCH_CHECK(dn.dim() == 2 && dn.size(0) > 0 && dn.size(1) == static_cast<int64_t>(kN2Total),
                "v82_g2: dn must be [M_cap>0, 2048] BF16");
    TORCH_CHECK(dn.size(0) <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()), "v82_g2: dn rows overflow");

    TORCH_CHECK(e_start >= 0 && e_end >= e_start && e_end <= num_experts, "v82_g2: invalid expert range");
    TORCH_CHECK(nb_begin >= 0 && nb_begin < nb_end && nb_end <= static_cast<int64_t>(kGmm2Blocks),
                "v82_g2: invalid [nb_begin, nb_end)");
    TORCH_CHECK(part_arg >= 0 && part_arg <= static_cast<int64_t>(kPartFull), "v82_g2: part must be 0/1/2");
    if (e_start == e_end) {
        return;
    }

    const void* pscr = nullptr;
    uint32_t rc_u = 0u;
    uint32_t coff_u = 0u;
    uint32_t sj_u = 0u;
    if (part_arg != static_cast<int64_t>(kPartFull)) {
        TORCH_CHECK(route_scr_opt.has_value() && route_scr_opt->defined(),
                    "v82_g2: route_scr is required when part is prefix(0) or suffix(1)");
        const Tensor& scr = *route_scr_opt;
        check_nd(scr, dev, at::kInt, "route_scr");
        TORCH_CHECK((reinterpret_cast<uintptr_t>(scr.data_ptr()) & 63u) == 0u, "v82_g2: route_scr must be 64B aligned");
        TORCH_CHECK(route_cores_arg >= 1 && route_cores_arg <= static_cast<int64_t>(kMaxRouteCores),
                    "v82_g2: route_cores out of range [1..96]");
        TORCH_CHECK(counts_elem_off_arg >= 0 && (counts_elem_off_arg % 16) == 0,
                    "v82_g2: counts_elem_off must be 16-int32 (64B) aligned");
        TORCH_CHECK(split_core_j_arg >= 0 && split_core_j_arg <= route_cores_arg,
                    "v82_g2: split_core_j out of range [0..route_cores]");
        if (use_offset_diff) {
            TORCH_CHECK(counts_elem_off_arg == route_cores_arg * static_cast<int64_t>(kMaxExperts),
                        "v82_g2: use_offset_diff=True requires v3.3 layout (counts_elem_off == route_cores * 64)");
        }
        const int64_t need_scr_elems = counts_elem_off_arg + route_cores_arg * static_cast<int64_t>(kMaxExperts);
        TORCH_CHECK(scr.numel() >= need_scr_elems, "v82_g2: route_scr undersized (need >= ", need_scr_elems, ")");
        TORCH_CHECK(!ranges_overlap(dn, scr), "v82_g2: dn overlaps route_scr");
        pscr = scr.data_ptr();
        rc_u = static_cast<uint32_t>(route_cores_arg);
        coff_u = static_cast<uint32_t>(counts_elem_off_arg);
        sj_u = static_cast<uint32_t>(split_core_j_arg);
    }

    TORCH_CHECK(!ranges_overlap(dn, act) && !ranges_overlap(dn, w2_nz) && !ranges_overlap(dn, gl), "v82_g2: dn overlap");

    const uint32_t cores = resolve_aic_cores(aic_cores_arg, dev.index());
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
    const uint32_t part_u = static_cast<uint32_t>(part_arg);
    const uint32_t rst = reset_act_off ? 1u : 0u;
    const uint32_t lpt = sort_lpt ? 1u : 0u;
    const uint32_t rev = rev_experts ? 1u : 0u;
    const uint32_t nbb = static_cast<uint32_t>(nb_begin);
    const uint32_t nbe = static_cast<uint32_t>(nb_end);
    const uint32_t uod = use_offset_diff ? 1u : 0u;

    void* stream = c10_npu::getCurrentNPUStream(dev.index()).stream();
    auto launch = [stream, pact, pw2, pgl, pscr, pdn, mc, mac, ne, es, ee, cores,
                   rc_u, coff_u, sj_u, part_u, rst, lpt, rev, nbb, nbe, uod]() -> int {
        Fn(stream, pact, pw2, pgl, pscr, pdn, mc, mac, ne, es, ee, cores,
           rc_u, coff_u, sj_u, part_u, rst, lpt, rev, nbb, nbe, uod);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi(OpTag, launch);
}

constexpr char kTagFullAPrefix[] = "V82Gmm2FullAPrefix";
constexpr char kTagPreloadPrefix[] = "V82Gmm2PreloadPrefix";

} // namespace

#define V82_GMM2_PREFIX_SIG \
    "(Tensor act, Tensor w2_nz, Tensor gl, Tensor? route_scr, Tensor(a!) dn, " \
    "int e_start, int e_end, int aic_cores, int route_cores, int counts_elem_off, int split_core_j, int part, " \
    "bool reset_act_off, bool sort_lpt, bool rev_experts, bool uc_act, bool uc_dn, int nb_begin, int nb_end, " \
    "bool use_offset_diff=False) -> ()"

TORCH_LIBRARY(v82_moe_gmm2_token_prefix, m)
{
    m.def("gmm2_fullA_prefix" V82_GMM2_PREFIX_SIG);
    m.def("gmm2_preload_prefix" V82_GMM2_PREFIX_SIG);
    m.def("query_uc_offset(int device_idx) -> int");
    m.def("split_tok_for_core(int rows, int split_core_j, int route_cores) -> int");
}

TORCH_LIBRARY_IMPL(v82_moe_gmm2_token_prefix, PrivateUse1, m)
{
    m.impl("gmm2_fullA_prefix", TORCH_FN((gmm2_prefix_op<&launch_v82_gmm2_fullA_prefix, kTagFullAPrefix>)));
    m.impl("gmm2_preload_prefix", TORCH_FN((gmm2_prefix_op<&launch_v82_gmm2_preload_prefix, kTagPreloadPrefix>)));
}

TORCH_LIBRARY_IMPL(v82_moe_gmm2_token_prefix, CatchAll, m)
{
    m.impl("query_uc_offset", TORCH_FN(query_uc_offset_op));
    m.impl("split_tok_for_core", TORCH_FN(split_tok_for_core_op));
}

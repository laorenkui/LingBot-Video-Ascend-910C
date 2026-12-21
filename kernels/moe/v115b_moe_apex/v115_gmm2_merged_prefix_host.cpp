// Host TORCH_LIBRARY bindings for Weapon #115B (`v115_gmm2_merged_prefix` Apex):
//   - `gmm2_merged_fullA`: Dual-Source Merged-M Wave-Aligned Token-Prefix Full-N Palindrome GMM2 (`AIC_ONLY`)
//   - `split_tok_for_core`: Exact RouteEvenSlice token boundary helper (CatchAll)
//   - `query_uc_offset`: L2 UC memory offset query (CatchAll)
//
// Upgrades over #115:
//   1. Lock-free `std::atomic` per-device cache for `query_uc_offset` and `query_hw_aic_cores`
//      (eliminates 1,152x/vid `getenv + mutex + unordered_map` overhead on 8-core CFS).
//   2. `kPartSuffixMeta = 4` & `kPartFullMeta = 5` + `bool wave_align = False` (100% backwards-compatible).
//   3. `int uc_dn_a_mode = -1` (`-1`: inherit `uc_dn`; `0`: cached `dn_a`; `1`: UC `dn_a`).
//   4. Hardened `OpCommand::RunOpApi` (explicit value capture of raw pointers & scalars only — ZERO `at::Tensor`),
//      64B cacheline alignment guards, full non-aliasing checks, ZERO RPATH/RUNPATH.

#include "v115_gmm2_merged_prefix_launch.h"

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <c10/util/Optional.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <mutex>

namespace {

using at::Tensor;
using namespace v115_g2;

constexpr int kMaxCachedDevices = 16;
constexpr uint64_t kUcUninit = ~uint64_t{0};

struct UcCacheArray {
    std::array<std::atomic<uint64_t>, kMaxCachedDevices> slots;
    UcCacheArray() noexcept {
        for (int i = 0; i < kMaxCachedDevices; ++i) {
            slots[i].store(kUcUninit, std::memory_order_relaxed);
        }
    }
};
UcCacheArray g_uc_cache_obj;
auto& g_uc_cache = g_uc_cache_obj.slots;

std::array<std::atomic<uint32_t>, kMaxCachedDevices> g_hw_aic_cache{};

inline bool is_auto_uc_enabled()
{
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("AUTO_USE_UC_MEMORY");
        return (v != nullptr && std::strcmp(v, "1") == 0);
    }();
    return enabled;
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
    static std::mutex init_lock;
    const std::lock_guard<std::mutex> guard(init_lock);
    if (device < kMaxCachedDevices) {
        const uint64_t cached = g_uc_cache[device].load(std::memory_order_relaxed);
        if (cached != kUcUninit) {
            return cached;
        }
    }
    using QueryFn = int (*)(int32_t, uint64_t*);
    static const auto fn = reinterpret_cast<QueryFn>(dlsym(RTLD_DEFAULT, "rtGetL2CacheOffset"));
    uint64_t off = 0u;
    if (fn != nullptr && fn(device, &off) == 0 && off != 0u && (off % 32u) == 0u) {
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
    static std::mutex init_lock;
    const std::lock_guard<std::mutex> guard(init_lock);
    if (device < kMaxCachedDevices) {
        const uint32_t cached = g_hw_aic_cache[device].load(std::memory_order_relaxed);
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
    if (hw > 0u && device < kMaxCachedDevices) {
        g_hw_aic_cache[device].store(hw, std::memory_order_release);
    }
    return hw;
}

uint32_t resolve_aic_cores(int64_t requested, int device)
{
    TORCH_CHECK(requested >= 0, "v115_g2: aic_cores must be >= 0");
    const uint32_t hw = (device >= 0) ? query_hw_aic_cores(device) : 0u;
    if (requested > 0) {
        TORCH_CHECK(requested <= static_cast<int64_t>(kMaxAicCores), "v115_g2: aic_cores exceeds kMaxAicCores");
        uint32_t cores = static_cast<uint32_t>(requested);
        if (hw > 0u && cores > hw) {
            cores = hw;
        }
        return cores;
    }
    if (hw > 0u) {
        return hw;
    }
    static const uint32_t env_cores = []() -> uint32_t {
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
    }();
    return env_cores;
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

inline void check_nz_3d(const Tensor& w, const at::Device& dev, int64_t expect_k, int64_t expect_n, const char* name)
{
    check_storage(w, dev, at::kBFloat16, name);
    const auto fmt = at_npu::native::get_npu_format(w);
    TORCH_CHECK(
        w.dim() == 3 && w.size(0) >= 1 && w.size(0) <= static_cast<int64_t>(kMaxExperts) &&
            w.size(1) == expect_k && w.size(2) == expect_n && w.storage_offset() == 0 &&
            w.is_contiguous() && fmt == ACL_FORMAT_FRACTAL_NZ,
        name, ": expected [1..64, ", expect_k, ", ", expect_n, "] BF16 FRACTAL_NZ (29), got format=", fmt);
}

inline bool ranges_overlap(const Tensor& a, const Tensor& b)
{
    const auto pa = reinterpret_cast<uintptr_t>(a.data_ptr());
    const auto pb = reinterpret_cast<uintptr_t>(b.data_ptr());
    return pa <= pb ? (pb - pa) < static_cast<uintptr_t>(a.nbytes())
                    : (pa - pb) < static_cast<uintptr_t>(b.nbytes());
}

inline void* apply_uc(const void* p, uint64_t uc_off)
{
    if (p == nullptr || uc_off == 0u) {
        return const_cast<void*>(p);
    }
    const auto base = reinterpret_cast<uintptr_t>(p);
    TORCH_CHECK(uc_off <= std::numeric_limits<uintptr_t>::max() - base, "v115_g2: UC pointer overflow");
    return reinterpret_cast<void*>(base + uc_off);
}

int64_t query_uc_offset_op(int64_t device_idx)
{
    return static_cast<int64_t>(query_uc_offset(static_cast<int>(device_idx)));
}

int64_t split_tok_for_core_op(int64_t rows, int64_t split_core_j, int64_t route_cores)
{
    TORCH_CHECK(rows >= 0 && split_core_j >= 0 && route_cores >= 0, "v115_g2: negative split args");
    return static_cast<int64_t>(SplitTokForCore(
        static_cast<uint32_t>(rows),
        static_cast<uint32_t>(split_core_j),
        static_cast<uint32_t>(route_cores)));
}

struct ValidatedSource {
    bool active = false;
    bool is_meta = false;
    bool need_scr = false;
    const Tensor* act = nullptr;
    const Tensor* gl = nullptr;
    const Tensor* scr = nullptr;
    const Tensor* dn = nullptr;
    const void* pact = nullptr;
    const void* pgl = nullptr;
    const void* pscr = nullptr;
    void* pdn = nullptr;
    uint32_t m_cap = 0u;
    uint32_t m_act_cap = 0u;
    uint32_t part = kPartNone;
    uint32_t split_j = 0u;
};

ValidatedSource validate_source(
    const c10::optional<Tensor>& act_opt,
    const c10::optional<Tensor>& gl_opt,
    const c10::optional<Tensor>& scr_opt,
    const c10::optional<Tensor>& dn_opt,
    const Tensor& w2_nz,
    const at::Device& dev,
    int64_t num_experts,
    int64_t part_arg,
    int64_t split_j_arg,
    int64_t route_cores_arg,
    int64_t counts_elem_off_arg,
    bool use_offset_diff,
    uint64_t uc_off,
    bool uc_act,
    bool uc_dn,
    bool allow_meta,
    const char* tag)
{
    ValidatedSource s;
    const int64_t max_part = allow_meta ? static_cast<int64_t>(kPartFullMeta) : static_cast<int64_t>(kPartNone);
    TORCH_CHECK(part_arg >= 0 && part_arg <= max_part,
                tag, ": invalid part=", part_arg, " (max=", max_part, ")");
    s.part = static_cast<uint32_t>(part_arg);
    if (s.part == kPartNone) {
        return s;
    }

    const bool meta_only = (s.part == kPartSuffixMeta || s.part == kPartFullMeta);
    TORCH_CHECK(gl_opt.has_value() && gl_opt->defined(), tag, ": gl required when part != NONE");
    const Tensor& gl = *gl_opt;
    check_nd(gl, dev, at::kLong, tag);
    TORCH_CHECK((reinterpret_cast<uintptr_t>(gl.data_ptr()) & 63u) == 0u, tag, ": gl must be 64B aligned");
    TORCH_CHECK(gl.dim() == 1 && gl.size(0) == num_experts, tag, ": gl length mismatch");

    if (s.part == kPartPrefix || s.part == kPartSuffix || s.part == kPartSuffixMeta) {
        TORCH_CHECK(scr_opt.has_value() && scr_opt->defined(),
                    tag, ": route_scr required for PREFIX/SUFFIX/SUFFIX_META part");
        const Tensor& scr = *scr_opt;
        check_nd(scr, dev, at::kInt, tag);
        TORCH_CHECK((reinterpret_cast<uintptr_t>(scr.data_ptr()) & 63u) == 0u, tag, ": route_scr must be 64B aligned");
        TORCH_CHECK(route_cores_arg >= 1 && route_cores_arg <= static_cast<int64_t>(kMaxRouteCores),
                    tag, ": route_cores out of range [1..96]");
        TORCH_CHECK(counts_elem_off_arg >= 0 && (counts_elem_off_arg % 16) == 0,
                    tag, ": counts_elem_off must be 16-int32 (64B) aligned");
        TORCH_CHECK(split_j_arg >= 0 && split_j_arg <= route_cores_arg,
                    tag, ": split_j out of range [0..route_cores]");
        if (use_offset_diff) {
            TORCH_CHECK(counts_elem_off_arg == route_cores_arg * static_cast<int64_t>(kMaxExperts),
                        tag, ": use_offset_diff=True requires v3.3 layout (counts_elem_off == route_cores * 64)");
        }
        const int64_t need_scr_elems = counts_elem_off_arg + route_cores_arg * static_cast<int64_t>(kMaxExperts);
        TORCH_CHECK(scr.numel() >= need_scr_elems, tag, ": route_scr undersized (need >= ", need_scr_elems, ")");
        s.need_scr = true;
        s.scr = &scr;
        s.pscr = scr.data_ptr();
        s.split_j = static_cast<uint32_t>(split_j_arg);
    }

    if (meta_only) {
        s.is_meta = true;
        s.gl = &gl;
        s.pgl = gl.data_ptr();
        // Optional dn_b serves strictly as a read-only m_cap shape hint (pdn remains nullptr -> never touched on device!)
        if (dn_opt.has_value() && dn_opt->defined()) {
            const Tensor& dn_hint = *dn_opt;
            TORCH_CHECK(dn_hint.dim() == 2 && dn_hint.size(0) > 0 &&
                            dn_hint.size(0) <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
                        tag, ": dn_b shape hint invalid");
            s.m_cap = static_cast<uint32_t>(dn_hint.size(0));
        } else {
            s.m_cap = std::numeric_limits<uint32_t>::max();
        }
        s.m_act_cap = 0u;
        return s;
    }

    TORCH_CHECK(act_opt.has_value() && act_opt->defined(), tag, ": act required when part is active");
    TORCH_CHECK(dn_opt.has_value() && dn_opt->defined(), tag, ": dn required when part is active");

    const Tensor& act = *act_opt;
    const Tensor& dn = *dn_opt;

    check_nd(act, dev, at::kBFloat16, tag);
    TORCH_CHECK(act.dim() == 2 && act.size(0) > 0 && act.size(1) == static_cast<int64_t>(kK2),
                tag, ": act must be [M_act>0, 768] BF16");
    TORCH_CHECK(act.size(0) <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()), tag, ": act rows overflow");

    check_nd(dn, dev, at::kBFloat16, tag);
    TORCH_CHECK((reinterpret_cast<uintptr_t>(dn.data_ptr()) & 63u) == 0u, tag, ": dn must be 64B aligned");
    TORCH_CHECK(dn.dim() == 2 && dn.size(0) > 0 && dn.size(1) == static_cast<int64_t>(kN2Total),
                tag, ": dn must be [M_cap>0, 2048] BF16");
    TORCH_CHECK(dn.size(0) <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()), tag, ": dn rows overflow");

    TORCH_CHECK(!ranges_overlap(dn, act) && !ranges_overlap(dn, w2_nz) && !ranges_overlap(dn, gl),
                tag, ": dn overlaps input");
    if (s.need_scr) {
        TORCH_CHECK(!ranges_overlap(dn, *s.scr), tag, ": dn overlaps route_scr");
    }

    s.active = true;
    s.act = &act;
    s.gl = &gl;
    s.dn = &dn;
    s.pact = uc_act ? apply_uc(act.data_ptr(), uc_off) : act.data_ptr();
    s.pgl = gl.data_ptr();
    s.pdn = uc_dn ? apply_uc(dn.data_ptr(), uc_off) : dn.data_ptr();
    s.m_cap = static_cast<uint32_t>(dn.size(0));
    s.m_act_cap = static_cast<uint32_t>(act.size(0));
    return s;
}

void gmm2_merged_fullA_op(
    const c10::optional<Tensor>& act_b_opt,
    const c10::optional<Tensor>& gl_b_opt,
    const c10::optional<Tensor>& scr_b_opt,
    const c10::optional<Tensor>& dn_b_opt,
    const c10::optional<Tensor>& act_a_opt,
    const c10::optional<Tensor>& gl_a_opt,
    const c10::optional<Tensor>& scr_a_opt,
    const c10::optional<Tensor>& dn_a_opt,
    const Tensor& w2_nz,
    int64_t part_b_arg,
    int64_t split_j_b_arg,
    int64_t part_a_arg,
    int64_t split_j_a_arg,
    int64_t aic_cores_arg,
    int64_t route_cores_arg,
    int64_t counts_elem_off_arg,
    bool use_offset_diff,
    bool rev_experts,
    bool uc_act,
    bool uc_dn,
    bool wave_align,
    int64_t uc_dn_a_mode)
{
    TORCH_CHECK(w2_nz.defined() && w2_nz.device().type() == c10::DeviceType::PrivateUse1,
                "v115_g2: NPU w2_nz required");
    TORCH_CHECK(uc_dn_a_mode == -1 || uc_dn_a_mode == 0 || uc_dn_a_mode == 1,
                "v115_g2: uc_dn_a_mode must be -1 (inherit), 0 (cached), or 1 (UC)");
    const auto dev = w2_nz.device();
    const c10::DeviceGuard guard(dev);

    check_nz_3d(w2_nz, dev, kK2, kN2Total, "w2_nz");
    const int64_t num_experts = w2_nz.size(0);

    if (part_b_arg == static_cast<int64_t>(kPartNone) && part_a_arg == static_cast<int64_t>(kPartNone)) {
        return;
    }

    const bool eff_uc_dn_a = (uc_dn_a_mode < 0) ? uc_dn : (uc_dn_a_mode != 0);
    const uint64_t uc_off = (uc_act || uc_dn || eff_uc_dn_a) ? query_uc_offset(dev.index()) : 0u;
    const ValidatedSource sb = validate_source(
        act_b_opt, gl_b_opt, scr_b_opt, dn_b_opt, w2_nz, dev, num_experts,
        part_b_arg, split_j_b_arg, route_cores_arg, counts_elem_off_arg,
        use_offset_diff, uc_off, uc_act, uc_dn, true, "v115_g2[B]");
    const ValidatedSource sa = validate_source(
        act_a_opt, gl_a_opt, scr_a_opt, dn_a_opt, w2_nz, dev, num_experts,
        part_a_arg, split_j_a_arg, route_cores_arg, counts_elem_off_arg,
        use_offset_diff, uc_off, uc_act, eff_uc_dn_a, false, "v115_g2[A]");

    if (sb.is_meta) {
        TORCH_CHECK(wave_align && sa.active && sa.part == kPartSuffix,
                    "v115_g2: kPartSuffixMeta/kPartFullMeta on B requires wave_align=True and part_a=SUFFIX");
    }

    if (sb.active && sa.active) {
        TORCH_CHECK(!ranges_overlap(*sb.dn, *sa.dn), "v115_g2: dn_b overlaps dn_a");
        TORCH_CHECK(!ranges_overlap(*sb.dn, *sa.act) && !ranges_overlap(*sb.dn, *sa.gl), "v115_g2: dn_b overlaps A");
        TORCH_CHECK(!ranges_overlap(*sa.dn, *sb.act) && !ranges_overlap(*sa.dn, *sb.gl), "v115_g2: dn_a overlaps B");
        if (sa.need_scr) {
            TORCH_CHECK(!ranges_overlap(*sb.dn, *sa.scr), "v115_g2: dn_b overlaps scr_a");
        }
        if (sb.need_scr) {
            TORCH_CHECK(!ranges_overlap(*sa.dn, *sb.scr), "v115_g2: dn_a overlaps scr_b");
        }
    } else if (sb.is_meta && sa.active) {
        TORCH_CHECK(!ranges_overlap(*sa.dn, *sb.gl), "v115_g2: dn_a overlaps gl_b");
        if (sb.need_scr) {
            TORCH_CHECK(!ranges_overlap(*sa.dn, *sb.scr), "v115_g2: dn_a overlaps scr_b");
        }
    }

    const uint32_t cores = resolve_aic_cores(aic_cores_arg, dev.index());
    const uint32_t ne = static_cast<uint32_t>(num_experts);
    const uint32_t rc_u = (sb.need_scr || sa.need_scr) ? static_cast<uint32_t>(route_cores_arg) : 0u;
    const uint32_t coff_u = (sb.need_scr || sa.need_scr) ? static_cast<uint32_t>(counts_elem_off_arg) : 0u;
    const uint32_t uod = use_offset_diff ? 1u : 0u;
    const uint32_t rev = rev_experts ? 1u : 0u;
    const uint32_t wa = wave_align ? 1u : 0u;

    const void* pw2 = w2_nz.data_ptr();
    const void* pact_b = sb.pact;
    const void* pgl_b = sb.pgl;
    const void* pscr_b = sb.pscr;
    void* pdn_b = sb.pdn;
    const uint32_t mcb = sb.m_cap;
    const uint32_t macb = sb.m_act_cap;
    const uint32_t pb = sb.part;
    const uint32_t sjb = sb.split_j;

    const void* pact_a = sa.pact;
    const void* pgl_a = sa.pgl;
    const void* pscr_a = sa.pscr;
    void* pdn_a = sa.pdn;
    const uint32_t mca = sa.m_cap;
    const uint32_t maca = sa.m_act_cap;
    const uint32_t pa = sa.part;
    const uint32_t sja = sa.split_j;

    void* stream = c10_npu::getCurrentNPUStream(dev.index()).stream();
    auto launch = [stream,
                   pact_b, pgl_b, pscr_b, pdn_b,
                   pact_a, pgl_a, pscr_a, pdn_a,
                   pw2,
                   mcb, macb, pb, sjb,
                   mca, maca, pa, sja,
                   ne, cores, rc_u, coff_u, uod, rev, wa]() -> int {
        launch_v115_gmm2_merged_fullA(
            stream,
            pact_b, pgl_b, pscr_b, pdn_b,
            pact_a, pgl_a, pscr_a, pdn_a,
            pw2,
            mcb, macb, pb, sjb,
            mca, maca, pa, sja,
            ne, cores, rc_u, coff_u, uod, rev, wa);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("V115BGmm2MergedFullA", launch);
}

} // namespace

#define V115_GMM2_MERGED_SIG \
    "(Tensor? act_b, Tensor? gl_b, Tensor? scr_b, Tensor(a!)? dn_b, " \
    "Tensor? act_a, Tensor? gl_a, Tensor? scr_a, Tensor(b!)? dn_a, " \
    "Tensor w2_nz, " \
    "int part_b, int split_j_b, " \
    "int part_a, int split_j_a, " \
    "int aic_cores, int route_cores, int counts_elem_off, " \
    "bool use_offset_diff=True, bool rev_experts=False, bool uc_act=True, bool uc_dn=True, " \
    "bool wave_align=False, int uc_dn_a_mode=-1) -> ()"

TORCH_LIBRARY(v115_gmm2_merged_prefix, m)
{
    m.def("gmm2_merged_fullA" V115_GMM2_MERGED_SIG);
    m.def("query_uc_offset(int device_idx) -> int");
    m.def("split_tok_for_core(int rows, int split_core_j, int route_cores) -> int");
}

TORCH_LIBRARY_IMPL(v115_gmm2_merged_prefix, PrivateUse1, m)
{
    m.impl("gmm2_merged_fullA", TORCH_FN(gmm2_merged_fullA_op));
}

TORCH_LIBRARY_IMPL(v115_gmm2_merged_prefix, CatchAll, m)
{
    m.impl("query_uc_offset", TORCH_FN(query_uc_offset_op));
    m.impl("split_tok_for_core", TORCH_FN(split_tok_for_core_op));
}

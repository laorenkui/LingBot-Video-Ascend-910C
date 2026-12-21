// Host TORCH_LIBRARY bindings for Weapon #16 (`v24_gmm1_partial_a_l1`):
//   - index_route           : Zero-exp_x EP=2 routing (drop-in from v19_moe_index_gmm1)
//   - index_route_v33       : Fallback non-FFTS routing
//   - gmm1_idx_preload_ord  : Reference K_L1=256 MmadAtlasA2Preload<true, false>
//   - gmm1_idx_part_a_6     : Ordered Partial-A L1-Resident (K_L1=128, 6 resident panels, 384 KiB L1)
//   - gmm1_idx_part_a_8     : Ordered Partial-A L1-Resident (K_L1=128, 8 resident panels, 448 KiB L1)
//   - gmm1_idx_part_a_10    : Ordered Partial-A L1-Resident (K_L1=128, 10 resident panels, 512 KiB L1)
//   - workspace_bytes       : 1.5 MiB / AIC core (30 MiB @ 20 AIC, 36 MiB @ 24 AIC)
// Zero direct libruntime.so dependency (dlsym RTLD_DEFAULT), zero RPATH/RUNPATH.

#include "v19_moe_index_gmm1_launch.h"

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
using namespace v19_moe_idx;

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

int32_t query_hw_vec_cores(int device)
{
    static std::mutex lock;
    static std::unordered_map<int, int32_t> cache;
    const std::lock_guard<std::mutex> guard(lock);
    auto it = cache.find(device);
    if (it != cache.end()) {
        return it->second;
    }
    int32_t hw_vc = 0;
    using GetAiCoreCntFn = int (*)(uint32_t*);
    auto fn = reinterpret_cast<GetAiCoreCntFn>(dlsym(RTLD_DEFAULT, "rtGetAiCoreCount"));
    if (fn != nullptr) {
        uint32_t aic_cnt = 0u;
        if (fn(&aic_cnt) == 0 && aic_cnt >= 1u && aic_cnt <= 48u) {
            hw_vc = static_cast<int32_t>(2u * aic_cnt);
        }
    }
    if (hw_vc > 0) {
        cache.emplace(device, hw_vc);
    }
    return hw_vc;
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

void index_route_common(
    const Tensor& idx, const Tensor& src_tok, const Tensor& reverse,
    const Tensor& gl, const Tensor& scratch, int64_t lo, int64_t vec_cores_arg, bool use_v34)
{
    TORCH_CHECK(idx.defined() && idx.device().type() == c10::DeviceType::PrivateUse1, "idx must be NPU tensor");
    const auto dev = idx.device();
    const c10::DeviceGuard guard(dev);

    check_nd(idx, dev, at::kInt, "idx");
    TORCH_CHECK(idx.dim() == 2 && idx.size(1) == 8 && idx.size(0) > 0, "idx must be [N>0, 8] int32");
    const int64_t rows = idx.size(0);

    check_nd(src_tok, dev, at::kInt, "src_tok");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(src_tok.data_ptr()) % 64u == 0u, "src_tok must be 64B aligned");
    TORCH_CHECK(src_tok.dim() == 1 && src_tok.numel() >= rows * 8 + static_cast<int64_t>(kSrcTokPad),
                "src_tok must be 1D int32 with length >= 8*N + 72");

    check_nd(reverse, dev, at::kInt, "reverse");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(reverse.data_ptr()) % 64u == 0u, "reverse must be 64B aligned");
    TORCH_CHECK(reverse.dim() == 2 && reverse.size(0) == rows && reverse.size(1) == 8, "reverse shape mismatch");

    check_nd(gl, dev, at::kLong, "gl");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(gl.data_ptr()) % 64u == 0u, "gl must be 64B aligned");
    TORCH_CHECK(gl.dim() == 1 && gl.size(0) == 64, "gl must be [64] int64");

    const int32_t hw_vc = query_hw_vec_cores(dev.index());
    int32_t vcores = (vec_cores_arg > 0)
        ? static_cast<int32_t>(vec_cores_arg)
        : (hw_vc > 0 ? hw_vc : static_cast<int32_t>(2u * resolve_aic_cores(0)));
    TORCH_CHECK(vcores >= 1 && vcores <= static_cast<int32_t>(kMaxVecCores), "invalid vec_cores");
    if (use_v34 && hw_vc > 0 && vcores > hw_vc) {
        vcores = hw_vc;
    }

    check_nd(scratch, dev, at::kInt, "scratch");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(scratch.data_ptr()) % 64u == 0u, "scratch must be 64B aligned");
    const int64_t need_scr = static_cast<int64_t>(vcores) * static_cast<int64_t>(kRouteScratchElemsPerCore);
    TORCH_CHECK(scratch.numel() >= need_scr, "scratch undersized");

    TORCH_CHECK(!ranges_overlap(src_tok, idx) && !ranges_overlap(src_tok, reverse) &&
                !ranges_overlap(src_tok, gl) && !ranges_overlap(src_tok, scratch), "src_tok overlap");
    TORCH_CHECK(!ranges_overlap(reverse, idx) && !ranges_overlap(reverse, gl) && !ranges_overlap(reverse, scratch),
                "reverse overlap");
    TORCH_CHECK(!ranges_overlap(gl, idx) && !ranges_overlap(gl, scratch) && !ranges_overlap(scratch, idx),
                "route metadata buffers overlap");

    const void* pidx = idx.data_ptr();
    void* ptok = src_tok.data_ptr();
    void* prev = reverse.data_ptr();
    void* pgl = gl.data_ptr();
    void* pscr = scratch.data_ptr();
    const int32_t r32 = static_cast<int32_t>(rows);
    const int32_t lo32 = static_cast<int32_t>(lo);
    const uint64_t ctrl = use_v34 ? query_ffts_ctrl() : 0u;

    auto stream = c10_npu::getCurrentNPUStream(dev.index()).stream();
    auto launch = [=]() -> int {
        if (use_v34) {
            launch_v19_ep2_index_routing_v34(stream, ctrl, pidx, ptok, prev, pgl, pscr, r32, lo32, vcores);
        } else {
            launch_v19_ep2_index_routing(stream, pidx, ptok, prev, pgl, pscr, r32, lo32, vcores);
        }
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi(use_v34 ? "V24Ep2IndexRoutingV34" : "V24Ep2IndexRoutingV33", launch);
}

void index_route_op(const Tensor& idx, const Tensor& src_tok, const Tensor& reverse,
                    const Tensor& gl, const Tensor& scratch, int64_t lo, int64_t vec_cores_arg)
{
    index_route_common(idx, src_tok, reverse, gl, scratch, lo, vec_cores_arg, true);
}

void index_route_v33_op(const Tensor& idx, const Tensor& src_tok, const Tensor& reverse,
                        const Tensor& gl, const Tensor& scratch, int64_t lo, int64_t vec_cores_arg)
{
    index_route_common(idx, src_tok, reverse, gl, scratch, lo, vec_cores_arg, false);
}

using Gmm1IdxLaunchFn = void (*)(
    void*, uint64_t, const void*, const void*, const void*, const void*, void*, void*,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);

template <Gmm1IdxLaunchFn Fn>
void gmm1_idx_op(
    const Tensor& x_tok, const Tensor& src_tok, const Tensor& w13_nz, const Tensor& gl,
    const Tensor& ws, const Tensor& act, int64_t e_start, int64_t e_end, int64_t aic_cores_arg,
    bool reset_act_off, bool uc_x_tok, bool uc_act)
{
    TORCH_CHECK(x_tok.defined() && x_tok.device().type() == c10::DeviceType::PrivateUse1, "x_tok must be NPU tensor");
    const auto dev = x_tok.device();
    const c10::DeviceGuard guard(dev);

    check_nd(x_tok, dev, at::kBFloat16, "x_tok");
    TORCH_CHECK(x_tok.dim() == 2 && x_tok.size(1) == static_cast<int64_t>(kK1) && x_tok.size(0) > 0,
                "x_tok must be [N>0, 2048] BF16");

    const int64_t n_tok = x_tok.size(0);
    const int64_t m_cap = n_tok * 8;

    check_nd(src_tok, dev, at::kInt, "src_tok");
    TORCH_CHECK(src_tok.dim() == 1 && src_tok.numel() >= m_cap + static_cast<int64_t>(kSrcTokPad),
                "src_tok must be 1D int32 with length >= 8*N + 72");

    check_nz_3d(w13_nz, dev, kK1, kN1Total, "w13_nz");
    const int64_t num_experts = w13_nz.size(0);

    check_nd(gl, dev, at::kLong, "gl");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(gl.data_ptr()) % 64u == 0u, "gl must be 64B aligned");
    TORCH_CHECK(gl.dim() == 1 && gl.size(0) == num_experts, "gl length mismatch");

    const uint32_t cores = resolve_aic_cores(aic_cores_arg);
    const int64_t need_ws = static_cast<int64_t>(cores) * static_cast<int64_t>(kTotalWsBytesPerCore);
    check_nd(ws, dev, at::kByte, "ws");
    TORCH_CHECK(ws.dim() == 1 && ws.numel() >= need_ws, "ws undersized (need 1.5 MiB * aic_cores)");

    check_nd(act, dev, at::kBFloat16, "act");
    TORCH_CHECK(act.dim() == 2 && act.size(1) == static_cast<int64_t>(kHidden) && act.size(0) > 0, "act shape mismatch");
    TORCH_CHECK(e_start >= 0 && e_end >= e_start && e_end <= num_experts, "invalid expert range");
    if (e_start == 0 && e_end == num_experts && !reset_act_off) {
        TORCH_CHECK(act.size(0) >= m_cap, "Full-range GMM1 requires act.size(0) >= 8*N (", m_cap, ")");
    }
    if (e_start == e_end) {
        return;
    }

    TORCH_CHECK(!ranges_overlap(ws, x_tok) && !ranges_overlap(ws, src_tok) && !ranges_overlap(ws, w13_nz) &&
                !ranges_overlap(ws, gl) && !ranges_overlap(ws, act), "ws overlap");
    TORCH_CHECK(!ranges_overlap(act, x_tok) && !ranges_overlap(act, src_tok) && !ranges_overlap(act, w13_nz) &&
                !ranges_overlap(act, gl), "act overlap");

    const uint64_t ctrl = query_ffts_ctrl();
    const uint64_t uc_off = (uc_x_tok || uc_act) ? query_uc_offset(dev.index()) : 0u;
    const void* px = uc_x_tok ? apply_uc(x_tok.data_ptr(), uc_off) : x_tok.data_ptr();
    const void* ptok = src_tok.data_ptr();
    const void* pw = w13_nz.data_ptr();
    const void* pgl = gl.data_ptr();
    void* pws = ws.data_ptr();
    void* pact = uc_act ? apply_uc(act.data_ptr(), uc_off) : act.data_ptr();

    const uint32_t nt = static_cast<uint32_t>(n_tok);
    const uint32_t mc = static_cast<uint32_t>(m_cap);
    const uint32_t mac = static_cast<uint32_t>(act.size(0));
    const uint32_t ne = static_cast<uint32_t>(num_experts);
    const uint32_t es = static_cast<uint32_t>(e_start);
    const uint32_t ee = static_cast<uint32_t>(e_end);
    const uint32_t rst = reset_act_off ? 1u : 0u;

    auto stream = c10_npu::getCurrentNPUStream(dev.index()).stream();
    auto launch = [=]() -> int {
        Fn(stream, ctrl, px, ptok, pw, pgl, pws, pact, nt, mc, mac, ne, es, ee, cores, rst);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("V24MoeIdxGmm1PartA", launch);
}

int64_t workspace_bytes_op(int64_t aic_cores_arg)
{
    const uint32_t cores = resolve_aic_cores(aic_cores_arg);
    return static_cast<int64_t>(cores) * static_cast<int64_t>(kTotalWsBytesPerCore);
}

int64_t index_route_scratch_elems_op(int64_t vec_cores_arg)
{
    const int32_t vcores = (vec_cores_arg > 0)
        ? static_cast<int32_t>(vec_cores_arg)
        : static_cast<int32_t>(2u * resolve_aic_cores(0));
    TORCH_CHECK(vcores >= 1 && vcores <= static_cast<int32_t>(kMaxVecCores), "invalid vec_cores");
    return static_cast<int64_t>(vcores) * static_cast<int64_t>(kRouteScratchElemsPerCore);
}

} // namespace

#define V24_IDX_GMM1_SIG "(Tensor x_tok, Tensor src_tok, Tensor w13_nz, Tensor gl, Tensor(a!) ws, Tensor(b!) act, int e_start, int e_end, int aic_cores, bool reset_act_off, bool uc_x_tok, bool uc_act) -> ()"

TORCH_LIBRARY(v24_gmm1_partial_a_l1, m)
{
    m.def("index_route(Tensor idx, Tensor(a!) src_tok, Tensor(b!) reverse, Tensor(c!) gl, Tensor(d!) scratch, int lo, int vec_cores) -> ()");
    m.def("index_route_v33(Tensor idx, Tensor(a!) src_tok, Tensor(b!) reverse, Tensor(c!) gl, Tensor(d!) scratch, int lo, int vec_cores) -> ()");
    m.def("index_route_scratch_elems(int vec_cores) -> int");
    m.def("gmm1_idx_preload_ord" V24_IDX_GMM1_SIG);
    m.def("gmm1_idx_part_a_6" V24_IDX_GMM1_SIG);
    m.def("gmm1_idx_part_a_8" V24_IDX_GMM1_SIG);
    m.def("gmm1_idx_part_a_10" V24_IDX_GMM1_SIG);
    m.def("workspace_bytes(int aic_cores) -> int");
}

TORCH_LIBRARY_IMPL(v24_gmm1_partial_a_l1, PrivateUse1, m)
{
    m.impl("index_route", &index_route_op);
    m.impl("index_route_v33", &index_route_v33_op);
    m.impl("gmm1_idx_preload_ord", &gmm1_idx_op<&launch_v24_gmm1_idx_preload_ord>);
    m.impl("gmm1_idx_part_a_6", &gmm1_idx_op<&launch_v24_gmm1_idx_part_a_6>);
    m.impl("gmm1_idx_part_a_8", &gmm1_idx_op<&launch_v24_gmm1_idx_part_a_8>);
    m.impl("gmm1_idx_part_a_10", &gmm1_idx_op<&launch_v24_gmm1_idx_part_a_10>);
}

TORCH_LIBRARY_IMPL(v24_gmm1_partial_a_l1, CatchAll, m)
{
    m.impl("workspace_bytes", &workspace_bytes_op);
    m.impl("index_route_scratch_elems", &index_route_scratch_elems_op);
}

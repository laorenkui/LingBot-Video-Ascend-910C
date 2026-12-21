// Host TORCH_LIBRARY bindings for v20_fused_outproj_post1_v2:
//   - run_nz_po       : Fused Peer OutProj (FRACTAL_NZ + Preload<true,false>) + Turbo kChunk=4 Post1
//   - run_nz_fla      : Fused Peer OutProj (FRACTAL_NZ + FullLoadA<true>, 128x1024=256KiB L1A) + Turbo kChunk=4 Post1
//   - run_cm_po       : Fused Peer OutProj (pure ND [2048, 1024] ColumnMajor + Preload) + Turbo kChunk=4 Post1
//   - workspace_bytes : 1.0 MiB / AIC core (20.0 MiB @ 20 AIC, 24.0 MiB @ 24 AIC)
// Granular UC controls: uc_peer, uc_sub1, uc_x_local, uc_x_dst, uc_in_buf, uc_rtr_f32!
// Zero direct libruntime.so dependency (dlsym RTLD_DEFAULT), zero RPATH/RUNPATH.

#include "v20_fused_outproj_post1_v2_launch.h"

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
using namespace v20_outp_v2;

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
        for (const char* env_name : {"V20_OUTP_AIC_CORES", "V19_MOE_AIC_CORES", "V18_MOE_AIC_CORES", "T15_AIC_CORES"}) {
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

void check_vec2048_f32(const Tensor& t, const at::Device& dev, const char* name)
{
    check_nd(t, dev, at::kFloat, name);
    TORCH_CHECK(t.numel() == static_cast<int64_t>(kH), name, ": must have 2048 FP32 elems");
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

using OutpV2LaunchFn = void (*)(
    void*, uint64_t, const void*, const void*, const void*, const void*, const void*, const void*,
    const void*, const void*, const void*, void*, void*, void*, void*, uint32_t, float, uint32_t, uint32_t);

template <OutpV2LaunchFn Fn, bool kExpectNz>
void outproj_post1_v2_op(
    const Tensor& peer_recv,
    const Tensor& w_out_peer,
    const Tensor& attn_sub1,
    const Tensor& x_local,
    const Tensor& w_post_f32,
    const Tensor& gt_a_f32,
    const Tensor& w_next_f32,
    const Tensor& sc_m_f32,
    const Tensor& sh_m_f32,
    const Tensor& ws,
    const Tensor& x_dst,
    const Tensor& in_buf,
    const c10::optional<Tensor>& router_f32_opt,
    double eps,
    int64_t aic_cores_arg,
    bool uc_peer,
    bool uc_sub1,
    bool uc_x_local,
    bool uc_x_dst,
    bool uc_in_buf,
    bool uc_rtr_f32)
{
    TORCH_CHECK(peer_recv.defined() && peer_recv.device().type() == c10::DeviceType::PrivateUse1,
                "peer_recv must be NPU tensor");
    const auto dev = peer_recv.device();
    const c10::DeviceGuard guard(dev);

    check_nd(peer_recv, dev, at::kBFloat16, "peer_recv");
    TORCH_CHECK(peer_recv.dim() == 2 && peer_recv.size(0) > 0 && peer_recv.size(1) == static_cast<int64_t>(kK),
                "peer_recv must be [M>0, 1024] BF16");
    const int64_t m_rows = peer_recv.size(0);

    if constexpr (kExpectNz) {
        check_storage(w_out_peer, dev, at::kBFloat16, "w_out_peer_nz");
        const auto fmt = at_npu::native::get_npu_format(w_out_peer);
        TORCH_CHECK(
            w_out_peer.dim() == 2 && w_out_peer.size(0) == static_cast<int64_t>(kK) &&
                w_out_peer.size(1) == static_cast<int64_t>(kH) && w_out_peer.storage_offset() == 0 &&
                w_out_peer.is_contiguous() && fmt == ACL_FORMAT_FRACTAL_NZ,
            "w_out_peer_nz must be [1024, 2048] BF16 FRACTAL_NZ (29), got format=", fmt);
    } else {
        check_nd(w_out_peer, dev, at::kBFloat16, "w_out_peer_cm");
        TORCH_CHECK(
            w_out_peer.dim() == 2 && w_out_peer.size(0) == static_cast<int64_t>(kH) &&
                w_out_peer.size(1) == static_cast<int64_t>(kK),
            "w_out_peer_cm must be [2048, 1024] ND BF16");
    }

    check_nd(attn_sub1, dev, at::kBFloat16, "attn_sub1");
    check_nd(x_local, dev, at::kBFloat16, "x_local");
    check_nd(x_dst, dev, at::kBFloat16, "x_dst");
    check_nd(in_buf, dev, at::kBFloat16, "in_buf");
    for (const auto& t : {attn_sub1, x_local, x_dst, in_buf}) {
        TORCH_CHECK(t.dim() == 2 && t.size(0) == m_rows && t.size(1) == static_cast<int64_t>(kH),
                    "attn_sub1/x_local/x_dst/in_buf must be [M, 2048] BF16");
    }

    check_vec2048_f32(w_post_f32, dev, "w_post_f32");
    check_vec2048_f32(gt_a_f32, dev, "gt_a_f32");
    check_vec2048_f32(w_next_f32, dev, "w_next_f32");
    check_vec2048_f32(sc_m_f32, dev, "sc_m_f32");
    check_vec2048_f32(sh_m_f32, dev, "sh_m_f32");

    const bool write_rtr = router_f32_opt.has_value() && router_f32_opt.value().defined();
    void* prtr = nullptr;
    if (write_rtr) {
        const Tensor& rtr = router_f32_opt.value();
        check_nd(rtr, dev, at::kFloat, "router_f32");
        TORCH_CHECK(rtr.dim() == 2 && rtr.size(0) == m_rows && rtr.size(1) == static_cast<int64_t>(kH),
                    "router_f32 must be [M, 2048] FP32");
        TORCH_CHECK(!ranges_overlap(ws, rtr) && !ranges_overlap(x_dst, rtr) && !ranges_overlap(in_buf, rtr),
                    "router_f32 overlap");
        prtr = rtr.data_ptr();
    }

    const uint32_t cores = resolve_aic_cores(aic_cores_arg, dev.index());
    const int64_t need_ws = static_cast<int64_t>(cores) * static_cast<int64_t>(kTotalWsBytesPerCore);
    check_nd(ws, dev, at::kByte, "ws");
    TORCH_CHECK(ws.dim() == 1 && ws.numel() >= need_ws,
                "ws undersized (need ", need_ws, " B = 1 MiB * aic_cores, got ", ws.numel(), ")");

    TORCH_CHECK(!ranges_overlap(ws, peer_recv) && !ranges_overlap(ws, w_out_peer) &&
                    !ranges_overlap(ws, attn_sub1) && !ranges_overlap(ws, x_local) &&
                    !ranges_overlap(ws, x_dst) && !ranges_overlap(ws, in_buf),
                "ws overlap");
    TORCH_CHECK(!ranges_overlap(x_dst, in_buf) && !ranges_overlap(x_dst, x_local) && !ranges_overlap(in_buf, x_local),
                "output overlap");

    const uint64_t ctrl = query_ffts_ctrl();
    const bool any_uc = uc_peer || uc_sub1 || uc_x_local || uc_x_dst || uc_in_buf || (write_rtr && uc_rtr_f32);
    const uint64_t uc_off = any_uc ? query_uc_offset(dev.index()) : 0u;

    const void* ppr = uc_peer ? apply_uc_const(peer_recv.data_ptr(), uc_off) : peer_recv.data_ptr();
    const void* pw = w_out_peer.data_ptr();
    const void* ps1 = uc_sub1 ? apply_uc_const(attn_sub1.data_ptr(), uc_off) : attn_sub1.data_ptr();
    const void* pxl = uc_x_local ? apply_uc_const(x_local.data_ptr(), uc_off) : x_local.data_ptr();
    const void* pwp = w_post_f32.data_ptr();
    const void* pgt = gt_a_f32.data_ptr();
    const void* pwn = w_next_f32.data_ptr();
    const void* psc = sc_m_f32.data_ptr();
    const void* psh = sh_m_f32.data_ptr();
    void* pws = ws.data_ptr();
    void* pxd = uc_x_dst ? apply_uc_mut(x_dst.data_ptr(), uc_off) : x_dst.data_ptr();
    void* pin = uc_in_buf ? apply_uc_mut(in_buf.data_ptr(), uc_off) : in_buf.data_ptr();
    if (write_rtr && uc_rtr_f32) {
        prtr = apply_uc_mut(prtr, uc_off);
    }

    const uint32_t m_u32 = static_cast<uint32_t>(m_rows);
    const float feps = static_cast<float>(eps);
    const uint32_t wrtr = write_rtr ? 1u : 0u;

    auto stream = c10_npu::getCurrentNPUStream(dev.index()).stream();
    auto launch = [=]() -> int {
        Fn(stream, ctrl, ppr, pw, ps1, pxl, pwp, pgt, pwn, psc, psh, pws, pxd, pin, prtr, m_u32, feps, wrtr, cores);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("V20FusedOutProjPost1V2Mix", launch);
}

int64_t workspace_bytes_op(int64_t aic_cores_arg)
{
    const uint32_t cores = resolve_aic_cores(aic_cores_arg, -1);
    return static_cast<int64_t>(cores) * static_cast<int64_t>(kTotalWsBytesPerCore);
}

} // namespace

#define V20_OUTP2_SIG "(Tensor peer_recv, Tensor w_out_peer, Tensor attn_sub1, Tensor x_local, Tensor w_post_f32, Tensor gt_a_f32, Tensor w_next_f32, Tensor sc_m_f32, Tensor sh_m_f32, Tensor(a!) ws, Tensor(b!) x_dst, Tensor(c!) in_buf, Tensor(d!)? router_f32, float eps, int aic_cores, bool uc_peer, bool uc_sub1, bool uc_x_local, bool uc_x_dst, bool uc_in_buf, bool uc_rtr_f32) -> ()"

TORCH_LIBRARY(v20_fused_outproj_post1_v2, m)
{
    m.def("run_nz_po" V20_OUTP2_SIG);
    m.def("run_nz_fla" V20_OUTP2_SIG);
    m.def("run_cm_po" V20_OUTP2_SIG);
    m.def("workspace_bytes(int aic_cores) -> int");
}

TORCH_LIBRARY_IMPL(v20_fused_outproj_post1_v2, PrivateUse1, m)
{
    m.impl("run_nz_po", &outproj_post1_v2_op<&launch_v20_outp_post1_v2_nz_po, true>);
    m.impl("run_nz_fla", &outproj_post1_v2_op<&launch_v20_outp_post1_v2_nz_fla, true>);
    m.impl("run_cm_po", &outproj_post1_v2_op<&launch_v20_outp_post1_v2_cm_po, false>);
}

TORCH_LIBRARY_IMPL(v20_fused_outproj_post1_v2, CatchAll, m)
{
    m.impl("workspace_bytes", &workspace_bytes_op);
}

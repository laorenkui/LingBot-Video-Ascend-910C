// Weapon #118B (`v118_v86_dense_lockfree`): Drop-in Lock-Free Host for `v86_dense_full_res_a`
// Fixes 3 hot-path 8-Core Kunpeng CPU bottlenecks in `v86_dense_host.cpp`:
//   1. `query_ffts_ctrl()` previously called `rtGetC2cCtrlAddr()` UNCACHED 768x/video!
//      -> Now cached lock-free in `std::atomic<uint64_t> g_ffts_ctrl[kMaxDevices]`.
//   2. `query_uc_offset()` previously called `std::getenv` + `std::mutex` + `unordered_map` 1,152x/video!
//      -> Now cached lock-free in `std::atomic<uint64_t> g_uc_off[kMaxDevices]` + cached env bool.
//   3. `query_hw_aic_cores()` previously locked `std::mutex` + `unordered_map` 1,152x/video!
//      -> Now cached lock-free in `std::atomic<uint32_t> g_hw_aic[kMaxDevices]`.
// 100% ABI-identical (`TORCH_LIBRARY(v86_dense_full_res_a)`), zero direct libruntime.so dep, zero RPATH/RUNPATH.

#include "v86_dense_desc.h"

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <c10/util/Optional.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <mutex>

namespace {

using at::Tensor;
using namespace v86_dense;

constexpr int kMaxCachedDevices = 16;
constexpr uint64_t kUcUninit = std::numeric_limits<uint64_t>::max();

std::atomic<uint64_t> g_uc_cache[kMaxCachedDevices];
std::atomic<uint64_t> g_ffts_cache[kMaxCachedDevices];
std::atomic<uint32_t> g_hw_aic_cache[kMaxCachedDevices];
std::atomic<int> g_auto_uc_env{-1}; // -1=uninit, 0=off, 1=on

struct LockFreeCacheInit {
    LockFreeCacheInit() noexcept
    {
        for (int i = 0; i < kMaxCachedDevices; ++i) {
            g_uc_cache[i].store(kUcUninit, std::memory_order_relaxed);
            g_ffts_cache[i].store(0u, std::memory_order_relaxed);
            g_hw_aic_cache[i].store(0u, std::memory_order_relaxed);
        }
    }
};
const LockFreeCacheInit g_cache_init{};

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
    static std::mutex init_lock;
    const std::lock_guard<std::mutex> guard(init_lock);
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
    static std::mutex init_lock;
    const std::lock_guard<std::mutex> guard(init_lock);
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
        for (const char* env_name : {"V86_DENSE_AIC_CORES", "V45_MTAIL_AIC_CORES", "V20_OUTP_AIC_CORES", "T14_AIC_CORES"}) {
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

uint32_t validate_quantum(int64_t q)
{
    TORCH_CHECK(q == 0 || q == 16 || q == 32 || q == 64,
                "tail_quantum must be in {0, 16, 32, 64}, got ", q);
    return static_cast<uint32_t>(q);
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

inline void check_vec2048_f32(const Tensor& t, const at::Device& dev, const char* name)
{
    check_nd(t, dev, at::kFloat, name);
    TORCH_CHECK(t.numel() == static_cast<int64_t>(kH), name, ": must have 2048 FP32 elems");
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

// ---------------------------------------------------------------------------
// 1. OutP_v2 + Post1 (ctrl vs resa)
// ---------------------------------------------------------------------------
using OutpLaunchFn = void (*)(
    void*, uint64_t, const void*, const void*, const void*, const void*, const void*, const void*,
    const void*, const void*, const void*, void*, void*, void*, void*, uint32_t, float, uint32_t, uint32_t, uint32_t);

template <OutpLaunchFn Fn>
void outp_op(
    const Tensor& peer_recv, const Tensor& w_out_peer, const Tensor& attn_sub1, const Tensor& x_local,
    const Tensor& w_post_f32, const Tensor& gt_a_f32, const Tensor& w_next_f32, const Tensor& sc_m_f32,
    const Tensor& sh_m_f32, const Tensor& ws, const Tensor& x_dst, const Tensor& in_buf,
    const c10::optional<Tensor>& router_f32_opt, double eps, int64_t aic_cores_arg, int64_t tail_quantum,
    bool uc_peer, bool uc_sub1, bool uc_x_local, bool uc_x_dst, bool uc_in_buf, bool uc_rtr_f32)
{
    TORCH_CHECK(peer_recv.defined() && peer_recv.device().type() == c10::DeviceType::PrivateUse1, "NPU tensor required");
    const auto dev = peer_recv.device();
    const c10::DeviceGuard guard(dev);
    const uint32_t q = validate_quantum(tail_quantum);

    check_nd(peer_recv, dev, at::kBFloat16, "peer_recv");
    TORCH_CHECK(peer_recv.dim() == 2 && peer_recv.size(0) > 0 && peer_recv.size(1) == static_cast<int64_t>(kOutpK));
    const int64_t m_rows = peer_recv.size(0);

    check_storage(w_out_peer, dev, at::kBFloat16, "w_out_peer_nz");
    TORCH_CHECK(w_out_peer.dim() == 2 && w_out_peer.size(0) == static_cast<int64_t>(kOutpK) &&
                w_out_peer.size(1) == static_cast<int64_t>(kH) && w_out_peer.storage_offset() == 0 &&
                w_out_peer.is_contiguous() && at_npu::native::get_npu_format(w_out_peer) == ACL_FORMAT_FRACTAL_NZ);

    for (const auto& t : {attn_sub1, x_local, x_dst, in_buf}) {
        check_nd(t, dev, at::kBFloat16, "outp_mat");
        TORCH_CHECK(t.dim() == 2 && t.size(0) == m_rows && t.size(1) == static_cast<int64_t>(kH));
    }
    check_vec2048_f32(w_post_f32, dev, "w_post_f32");
    check_vec2048_f32(gt_a_f32, dev, "gt_a_f32");
    check_vec2048_f32(w_next_f32, dev, "w_next_f32");
    check_vec2048_f32(sc_m_f32, dev, "sc_m_f32");
    check_vec2048_f32(sh_m_f32, dev, "sh_m_f32");

    const bool write_rtr = router_f32_opt.has_value() && router_f32_opt->defined();
    void* prtr = nullptr;
    if (write_rtr) {
        const Tensor& rtr = *router_f32_opt;
        check_nd(rtr, dev, at::kFloat, "router_f32");
        TORCH_CHECK(rtr.dim() == 2 && rtr.size(0) == m_rows && rtr.size(1) == static_cast<int64_t>(kH));
        TORCH_CHECK(!ranges_overlap(ws, rtr) && !ranges_overlap(x_dst, rtr) && !ranges_overlap(in_buf, rtr) &&
                    !ranges_overlap(peer_recv, rtr) && !ranges_overlap(attn_sub1, rtr) && !ranges_overlap(x_local, rtr));
        prtr = rtr.data_ptr();
    }

    const int dev_idx = dev.index();
    const uint32_t cores = resolve_aic_cores(aic_cores_arg, dev_idx);
    const int64_t need_ws = static_cast<int64_t>(cores) * static_cast<int64_t>(kTotalWsBytesPerCore);
    check_nd(ws, dev, at::kByte, "ws");
    TORCH_CHECK(ws.dim() == 1 && ws.numel() >= need_ws, "ws undersized");
    TORCH_CHECK(!ranges_overlap(ws, peer_recv) && !ranges_overlap(ws, w_out_peer) &&
                !ranges_overlap(ws, attn_sub1) && !ranges_overlap(ws, x_local) &&
                !ranges_overlap(ws, x_dst) && !ranges_overlap(ws, in_buf));
    TORCH_CHECK(!ranges_overlap(x_dst, in_buf) && !ranges_overlap(x_dst, x_local) && !ranges_overlap(in_buf, x_local) &&
                !ranges_overlap(x_dst, peer_recv) && !ranges_overlap(in_buf, peer_recv) &&
                !ranges_overlap(x_dst, attn_sub1) && !ranges_overlap(in_buf, attn_sub1));

    const uint64_t ctrl = query_ffts_ctrl(dev_idx);
    const bool any_uc = uc_peer || uc_sub1 || uc_x_local || uc_x_dst || uc_in_buf || (write_rtr && uc_rtr_f32);
    const uint64_t uc_off = any_uc ? query_uc_offset(dev_idx) : 0u;

    const void* ppr = (uc_peer && uc_off) ? apply_uc_const(peer_recv.data_ptr(), uc_off) : peer_recv.data_ptr();
    const void* pw = w_out_peer.data_ptr();
    const void* ps1 = (uc_sub1 && uc_off) ? apply_uc_const(attn_sub1.data_ptr(), uc_off) : attn_sub1.data_ptr();
    const void* pxl = (uc_x_local && uc_off) ? apply_uc_const(x_local.data_ptr(), uc_off) : x_local.data_ptr();
    const void* pwp = w_post_f32.data_ptr();
    const void* pgt = gt_a_f32.data_ptr();
    const void* pwn = w_next_f32.data_ptr();
    const void* psc = sc_m_f32.data_ptr();
    const void* psh = sh_m_f32.data_ptr();
    void* pws = ws.data_ptr();
    void* pxd = (uc_x_dst && uc_off) ? apply_uc_mut(x_dst.data_ptr(), uc_off) : x_dst.data_ptr();
    void* pin = (uc_in_buf && uc_off) ? apply_uc_mut(in_buf.data_ptr(), uc_off) : in_buf.data_ptr();
    if (write_rtr && uc_rtr_f32 && uc_off) {
        prtr = apply_uc_mut(prtr, uc_off);
    }

    const uint32_t m32 = static_cast<uint32_t>(m_rows);
    const float feps = static_cast<float>(eps);
    const uint32_t wrtr = write_rtr ? 1u : 0u;
    auto stream = c10_npu::getCurrentNPUStream(dev_idx).stream();
    auto launch = [stream, ctrl, ppr, pw, ps1, pxl, pwp, pgt, pwn, psc, psh, pws, pxd, pin, prtr, m32, feps, wrtr, cores, q]() -> int {
        Fn(stream, ctrl, ppr, pw, ps1, pxl, pwp, pgt, pwn, psc, psh, pws, pxd, pin, prtr, m32, feps, wrtr, cores, q);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("V86OutProjPost1", launch);
}

// ---------------------------------------------------------------------------
// 2. ShDn_v2 + Post2 (ctrl vs resa)
// ---------------------------------------------------------------------------
using ShdnLaunchFn = void (*)(
    void*, uint64_t, const void*, const void*, const void*, const void*, const void*,
    const void*, const void*, const void*, const void*, const void*,
    void*, void*, void*, uint32_t, float, uint32_t, uint32_t, uint32_t);

template <ShdnLaunchFn Fn>
void shdn_op(
    const Tensor& sh_act, const Tensor& w_dn, const Tensor& sub1, const Tensor& sub2, const Tensor& x_local,
    const Tensor& w_post, const Tensor& gt_m, const c10::optional<Tensor>& w_next_opt,
    const c10::optional<Tensor>& sc_a_opt, const c10::optional<Tensor>& sh_a_opt,
    const Tensor& ws, const Tensor& x_dst2, const c10::optional<Tensor>& in_buf_opt,
    double eps, int64_t aic_cores_arg, int64_t tail_quantum,
    bool uc_inputs, bool uc_x_dst2, bool uc_in_buf)
{
    TORCH_CHECK(sh_act.defined() && sh_act.device().type() == c10::DeviceType::PrivateUse1, "NPU tensor required");
    const auto dev = sh_act.device();
    const c10::DeviceGuard guard(dev);
    const uint32_t q = validate_quantum(tail_quantum);

    check_nd(sh_act, dev, at::kBFloat16, "sh_act");
    TORCH_CHECK(sh_act.dim() == 2 && sh_act.size(0) > 0 && sh_act.size(1) == static_cast<int64_t>(kShdnK));
    const int64_t m_rows = sh_act.size(0);

    check_storage(w_dn, dev, at::kBFloat16, "w_dn_nz");
    TORCH_CHECK(w_dn.dim() == 2 && w_dn.size(0) == static_cast<int64_t>(kShdnK) &&
                w_dn.size(1) == static_cast<int64_t>(kH) && w_dn.storage_offset() == 0 &&
                w_dn.is_contiguous() && at_npu::native::get_npu_format(w_dn) == ACL_FORMAT_FRACTAL_NZ);

    for (const auto& t : {sub1, sub2, x_local, x_dst2}) {
        check_nd(t, dev, at::kBFloat16, "shdn_mat");
        TORCH_CHECK(t.dim() == 2 && t.size(0) == m_rows && t.size(1) == static_cast<int64_t>(kH));
    }
    check_vec2048_f32(w_post, dev, "w_post");
    check_vec2048_f32(gt_m, dev, "gt_m");

    const int n_next_present =
        static_cast<int>(w_next_opt.has_value() && w_next_opt->defined()) +
        static_cast<int>(sc_a_opt.has_value() && sc_a_opt->defined()) +
        static_cast<int>(sh_a_opt.has_value() && sh_a_opt->defined()) +
        static_cast<int>(in_buf_opt.has_value() && in_buf_opt->defined());
    TORCH_CHECK(
        n_next_present == 0 || n_next_present == 4,
        "v86 shdn_op (P0-86-01): next AdaLN args (w_next, sc_a, sh_a, in_buf) must be all-present or all-None, got ",
        n_next_present);
    const bool has_next = (n_next_present == 4);
    if (has_next) {
        check_vec2048_f32(*w_next_opt, dev, "w_next");
        check_vec2048_f32(*sc_a_opt, dev, "sc_a");
        check_vec2048_f32(*sh_a_opt, dev, "sh_a");
        check_nd(*in_buf_opt, dev, at::kBFloat16, "in_buf");
        TORCH_CHECK(in_buf_opt->dim() == 2 && in_buf_opt->size(0) == m_rows && in_buf_opt->size(1) == static_cast<int64_t>(kH));
    }

    const int dev_idx = dev.index();
    const uint32_t cores = resolve_aic_cores(aic_cores_arg, dev_idx);
    const int64_t need_ws = static_cast<int64_t>(cores) * static_cast<int64_t>(kTotalWsBytesPerCore);
    check_nd(ws, dev, at::kByte, "ws");
    TORCH_CHECK(ws.dim() == 1 && ws.numel() >= need_ws, "ws undersized");
    TORCH_CHECK(!ranges_overlap(ws, sh_act) && !ranges_overlap(ws, w_dn) && !ranges_overlap(ws, sub1) &&
                !ranges_overlap(ws, sub2) && !ranges_overlap(ws, x_local) && !ranges_overlap(ws, x_dst2));
    TORCH_CHECK(!ranges_overlap(x_dst2, sh_act) && !ranges_overlap(x_dst2, sub1) && !ranges_overlap(x_dst2, sub2) &&
                !ranges_overlap(x_dst2, x_local));
    if (has_next) {
        TORCH_CHECK(!ranges_overlap(ws, *in_buf_opt) && !ranges_overlap(*in_buf_opt, x_dst2) &&
                    !ranges_overlap(*in_buf_opt, sh_act) &&
                    !ranges_overlap(*in_buf_opt, sub1) && !ranges_overlap(*in_buf_opt, sub2) &&
                    !ranges_overlap(*in_buf_opt, x_local));
    }

    const uint64_t ctrl = query_ffts_ctrl(dev_idx);
    const uint64_t uc_off = (uc_inputs || uc_x_dst2 || uc_in_buf) ? query_uc_offset(dev_idx) : 0u;
    const void* p_sh = sh_act.data_ptr();
    const void* p_w = w_dn.data_ptr();
    const void* p_s1 = (uc_inputs && uc_off) ? apply_uc_const(sub1.data_ptr(), uc_off) : sub1.data_ptr();
    const void* p_s2 = (uc_inputs && uc_off) ? apply_uc_const(sub2.data_ptr(), uc_off) : sub2.data_ptr();
    const void* p_x = (uc_inputs && uc_off) ? apply_uc_const(x_local.data_ptr(), uc_off) : x_local.data_ptr();
    const void* p_wp = w_post.data_ptr();
    const void* p_gt = gt_m.data_ptr();
    const void* p_wn = has_next ? w_next_opt->data_ptr() : w_post.data_ptr();
    const void* p_sc = has_next ? sc_a_opt->data_ptr() : gt_m.data_ptr();
    const void* p_sha = has_next ? sh_a_opt->data_ptr() : gt_m.data_ptr();
    void* p_ws = ws.data_ptr();
    void* p_xd = (uc_x_dst2 && uc_off) ? apply_uc_mut(x_dst2.data_ptr(), uc_off) : x_dst2.data_ptr();
    void* p_ib = has_next ? ((uc_in_buf && uc_off) ? apply_uc_mut(in_buf_opt->data_ptr(), uc_off) : in_buf_opt->data_ptr()) : p_xd;

    const uint32_t m32 = static_cast<uint32_t>(m_rows);
    const float eps_f = static_cast<float>(eps);
    const uint32_t hn32 = has_next ? 1u : 0u;
    auto stream = c10_npu::getCurrentNPUStream(dev_idx).stream();
    auto launch = [stream, ctrl, p_sh, p_w, p_s1, p_s2, p_x, p_wp, p_gt, p_wn, p_sc, p_sha, p_ws, p_xd, p_ib, m32, eps_f, hn32, cores, q]() -> int {
        Fn(stream, ctrl, p_sh, p_w, p_s1, p_s2, p_x, p_wp, p_gt, p_wn, p_sc, p_sha,
           p_ws, p_xd, p_ib, m32, eps_f, hn32, cores, q);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("V86ShDnPost2", launch);
}

// ---------------------------------------------------------------------------
// 3. OutProj_local Streaming FLA + BT Bias (L1B_STAGES=2 vs 3)
// ---------------------------------------------------------------------------
using OlLaunchFn = void (*)(
    void*, const void*, const void*, const void*, void*,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);

template <OlLaunchFn Fn>
void outproj_local_op(
    const Tensor& a_bf16, const Tensor& w_t_nz, const c10::optional<Tensor>& bias_f32_opt, const Tensor& c_out,
    int64_t aic_cores_arg, int64_t tail_quantum, bool rev_m, bool uc_a, bool uc_w, bool uc_c)
{
    TORCH_CHECK(a_bf16.defined() && a_bf16.device().type() == c10::DeviceType::PrivateUse1, "NPU tensor required");
    const auto dev = a_bf16.device();
    const c10::DeviceGuard guard(dev);
    const uint32_t q = validate_quantum(tail_quantum);

    check_nd(a_bf16, dev, at::kBFloat16, "a_bf16");
    TORCH_CHECK(a_bf16.dim() == 2 && a_bf16.size(0) > 0);
    const int64_t m_rows = a_bf16.size(0);
    const int64_t k_dim = a_bf16.size(1);
    TORCH_CHECK(k_dim >= static_cast<int64_t>(kOlKA) && k_dim <= static_cast<int64_t>(kOlMaxK) && (k_dim % static_cast<int64_t>(kOlKA) == 0));

    check_storage(w_t_nz, dev, at::kBFloat16, "w_t_nz");
    TORCH_CHECK(w_t_nz.storage_offset() == 0 && w_t_nz.is_contiguous() &&
                at_npu::native::get_npu_format(w_t_nz) == ACL_FORMAT_FRACTAL_NZ &&
                w_t_nz.dim() == 2 && w_t_nz.size(0) == k_dim);
    const int64_t n_cols = w_t_nz.size(1);
    TORCH_CHECK(n_cols >= static_cast<int64_t>(kN) && n_cols <= static_cast<int64_t>(kOlMaxN) && (n_cols % static_cast<int64_t>(kN) == 0));

    check_nd(c_out, dev, at::kBFloat16, "c_out");
    TORCH_CHECK(c_out.dim() == 2 && c_out.size(0) == m_rows && c_out.size(1) == n_cols);
    TORCH_CHECK(!ranges_overlap(a_bf16, c_out) && !ranges_overlap(w_t_nz, c_out));

    const bool has_bias = bias_f32_opt.has_value() && bias_f32_opt->defined();
    const void* bias_ptr = nullptr;
    if (has_bias) {
        const Tensor& bias_ref = *bias_f32_opt;
        check_nd(bias_ref, dev, at::kFloat, "bias_f32");
        TORCH_CHECK(bias_ref.numel() == n_cols && !ranges_overlap(bias_ref, c_out));
        bias_ptr = bias_ref.data_ptr();
    }

    const int dev_idx = dev.index();
    const uint32_t cores = resolve_aic_cores(aic_cores_arg, dev_idx);
    const uint64_t uc_off = (uc_a || uc_w || uc_c) ? query_uc_offset(dev_idx) : 0u;
    const void* a_ptr = (uc_a && uc_off) ? apply_uc_const(a_bf16.data_ptr(), uc_off) : a_bf16.data_ptr();
    const void* w_ptr = (uc_w && uc_off) ? apply_uc_const(w_t_nz.data_ptr(), uc_off) : w_t_nz.data_ptr();
    void* c_ptr = (uc_c && uc_off) ? apply_uc_mut(c_out.data_ptr(), uc_off) : c_out.data_ptr();

    const uint32_t m_u32 = static_cast<uint32_t>(m_rows);
    const uint32_t n_u32 = static_cast<uint32_t>(n_cols);
    const uint32_t k_u32 = static_cast<uint32_t>(k_dim);
    const uint32_t hb_u32 = has_bias ? 1u : 0u;
    const uint32_t rev_u32 = rev_m ? 1u : 0u;

    auto stream = c10_npu::getCurrentNPUStream(dev_idx).stream();
    auto launch = [stream, a_ptr, w_ptr, bias_ptr, c_ptr, m_u32, n_u32, k_u32, hb_u32, rev_u32, cores, q]() -> int {
        Fn(stream, a_ptr, w_ptr, bias_ptr, c_ptr, m_u32, n_u32, k_u32, hb_u32, rev_u32, cores, q);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("V86OutProjLocal", launch);
}

int64_t workspace_bytes_op(int64_t aic_cores_arg)
{
    const uint32_t cores = resolve_aic_cores(aic_cores_arg, -1);
    return static_cast<int64_t>(cores) * static_cast<int64_t>(kTotalWsBytesPerCore);
}

} // namespace

#define V86_OUTP_SIG "(Tensor peer_recv, Tensor w_out_peer, Tensor attn_sub1, Tensor x_local, Tensor w_post_f32, Tensor gt_a_f32, Tensor w_next_f32, Tensor sc_m_f32, Tensor sh_m_f32, Tensor(a!) ws, Tensor(b!) x_dst, Tensor(c!) in_buf, Tensor(d!)? router_f32, float eps, int aic_cores, int tail_quantum, bool uc_peer, bool uc_sub1, bool uc_x_local, bool uc_x_dst, bool uc_in_buf, bool uc_rtr_f32) -> ()"
#define V86_SHDN_SIG "(Tensor sh_act, Tensor w_dn, Tensor sub1, Tensor sub2, Tensor x_local, Tensor w_post, Tensor gt_m, Tensor? w_next, Tensor? sc_a, Tensor? sh_a, Tensor(a!) ws, Tensor(b!) x_dst2, Tensor(c!)? in_buf, float eps, int aic_cores, int tail_quantum, bool uc_inputs, bool uc_x_dst2, bool uc_in_buf) -> ()"
#define V86_OL_SIG   "(Tensor a_bf16, Tensor w_t_nz, Tensor? bias_f32, Tensor(a!) c_out, int aic_cores=0, int tail_quantum=0, bool rev_m=False, bool uc_a=True, bool uc_w=False, bool uc_c=False) -> ()"

TORCH_LIBRARY(v86_dense_full_res_a, m)
{
    m.def("outp_nz_ctrl" V86_OUTP_SIG);
    m.def("outp_nz_cube" V86_OUTP_SIG);
    m.def("outp_nz_aiv"  V86_OUTP_SIG);
    m.def("outp_nz_resa" V86_OUTP_SIG);
    m.def("outp_nz_bs" V86_OUTP_SIG);
    m.def("outp_nz_bs_noaddr" V86_OUTP_SIG);
    m.def("outp_nz_resa_noaddr" V86_OUTP_SIG);
    m.def("shdn_nz_ctrl" V86_SHDN_SIG);
    m.def("shdn_nz_cube" V86_SHDN_SIG);
    m.def("shdn_nz_aiv"  V86_SHDN_SIG);
    m.def("shdn_nz_resa" V86_SHDN_SIG);
    m.def("shdn_nz_bs" V86_SHDN_SIG);
    m.def("shdn_nz_bs_noaddr" V86_SHDN_SIG);
    m.def("shdn_nz_resa_noaddr" V86_SHDN_SIG);
    m.def("outproj_local_fla_b2" V86_OL_SIG);
    m.def("outproj_local_fla_b3" V86_OL_SIG);
    m.def("outproj_local_fla_b3_noaddr" V86_OL_SIG);
    m.def("workspace_bytes(int aic_cores) -> int");
}

TORCH_LIBRARY_IMPL(v86_dense_full_res_a, PrivateUse1, m)
{
    m.impl("outp_nz_ctrl", &outp_op<&launch_v86_outp_post1_ctrl>);
    m.impl("outp_nz_cube", &outp_op<&launch_v86_outp_post1_cube>);
    m.impl("outp_nz_aiv",  &outp_op<&launch_v86_outp_post1_aiv>);
    m.impl("outp_nz_resa", &outp_op<&launch_v86_outp_post1_resa>);
    m.impl("outp_nz_bs", &outp_op<&launch_v86_outp_post1_bs>);
    m.impl("outp_nz_bs_noaddr", &outp_op<&launch_v86_outp_post1_bs_noaddr>);
    m.impl("outp_nz_resa_noaddr", &outp_op<&launch_v86_outp_post1_resa_noaddr>);
    m.impl("shdn_nz_ctrl", &shdn_op<&launch_v86_shdn_post2_ctrl>);
    m.impl("shdn_nz_cube", &shdn_op<&launch_v86_shdn_post2_cube>);
    m.impl("shdn_nz_aiv",  &shdn_op<&launch_v86_shdn_post2_aiv>);
    m.impl("shdn_nz_resa", &shdn_op<&launch_v86_shdn_post2_resa>);
    m.impl("shdn_nz_bs", &shdn_op<&launch_v86_shdn_post2_bs>);
    m.impl("shdn_nz_bs_noaddr", &shdn_op<&launch_v86_shdn_post2_bs_noaddr>);
    m.impl("shdn_nz_resa_noaddr", &shdn_op<&launch_v86_shdn_post2_resa_noaddr>);
    m.impl("outproj_local_fla_b2", &outproj_local_op<&launch_v86_outproj_local_fla_b2>);
    m.impl("outproj_local_fla_b3", &outproj_local_op<&launch_v86_outproj_local_fla_b3>);
    m.impl("outproj_local_fla_b3_noaddr", &outproj_local_op<&launch_v86_outproj_local_fla_b3_noaddr>);
}

TORCH_LIBRARY_IMPL(v86_dense_full_res_a, CatchAll, m)
{
    m.impl("workspace_bytes", &workspace_bytes_op);
}

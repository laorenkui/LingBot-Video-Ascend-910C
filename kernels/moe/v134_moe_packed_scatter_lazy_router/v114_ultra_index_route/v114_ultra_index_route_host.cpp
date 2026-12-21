// Host TORCH_LIBRARY bindings for Weapon #114 (`v114_ultra_index_route`):
//   - `route_3k`      : 3-kernel zero-FFTS ultra-fast EP=2 routing (drop-in v3.3 ABI!)
//   - `route_1k_ffts` : 1-kernel fused FFTS routing with caller-selected `flag_base` (0..8) + v3.3 offsets write-back!
//   - Explicit capture ONLY (no implicit captures), CatchAll scratch_elems, ZERO RPATH/RUNPATH.

#include "v114_ultra_index_route_launch.h"

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <cstdint>
#include <dlfcn.h>
#include <mutex>
#include <unordered_map>

namespace {

using at::Tensor;
using namespace v114_route;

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

uint32_t query_hw_vec_cores(int device)
{
    static std::mutex lock;
    static std::unordered_map<int, uint32_t> cache;
    const std::lock_guard<std::mutex> guard(lock);
    auto it = cache.find(device);
    if (it != cache.end()) {
        return it->second;
    }
    uint32_t hw_vec = 0u;
    using GetCntFn = int (*)(uint32_t*);
    auto fn = reinterpret_cast<GetCntFn>(dlsym(RTLD_DEFAULT, "rtGetAiCoreCount"));
    if (fn != nullptr) {
        uint32_t cnt = 0u;
        if (fn(&cnt) == 0 && cnt >= 1u && cnt * 2u <= kMaxVecCores) {
            hw_vec = cnt * 2u;
        }
    }
    if (hw_vec > 0u) {
        cache.emplace(device, hw_vec);
    }
    return hw_vec;
}

void check_nd(const Tensor& t, const at::Device& dev, at::ScalarType dtype, const char* name)
{
    TORCH_CHECK(t.defined() && t.device() == dev && t.scalar_type() == dtype && !t.is_neg(),
                name, ": device/dtype mismatch");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 32u == 0u, name, ": must be 32B aligned");
    const auto fmt = at_npu::native::get_npu_format(t);
    TORCH_CHECK(t.is_contiguous() && (fmt == ACL_FORMAT_ND || fmt == ACL_FORMAT_NCHW),
                name, ": must be contiguous dense ND (got format=", fmt, ")");
}

void validate_route_args(
    const Tensor& idx, const Tensor& src_tok, const Tensor& reverse,
    const Tensor& gl, const Tensor& scratch, int64_t lo, int64_t vec_cores_arg,
    int32_t& rows_out, int32_t& cores_out, bool clamp_hw_vec)
{
    TORCH_CHECK(idx.defined() && idx.device().type() == c10::DeviceType::PrivateUse1, "idx must be NPU tensor");
    const auto dev = idx.device();
    check_nd(idx, dev, at::kInt, "idx");
    check_nd(src_tok, dev, at::kInt, "src_tok");
    check_nd(reverse, dev, at::kInt, "reverse");
    check_nd(gl, dev, at::kLong, "gl");
    check_nd(scratch, dev, at::kInt, "scratch");

    TORCH_CHECK(idx.dim() == 2 && idx.size(0) > 0 && idx.size(1) == 8, "idx must be [N>0, 8] int32");
    const int64_t rows = idx.size(0);
    TORCH_CHECK(reverse.dim() == 2 && reverse.size(0) == rows && reverse.size(1) == 8, "reverse must be [N, 8] int32");
    TORCH_CHECK(gl.dim() == 1 && gl.size(0) == static_cast<int64_t>(kMaxExperts), "gl must be [64] int64");
    TORCH_CHECK(src_tok.dim() == 1 && src_tok.numel() >= rows * 8 + static_cast<int64_t>(kSrcTokPad),
                "src_tok undersized");
    TORCH_CHECK(lo == 0 || lo == 64, "lo must be 0 or 64");

    uint32_t cores = (vec_cores_arg > 0) ? static_cast<uint32_t>(vec_cores_arg) : 40u;
    TORCH_CHECK(cores >= 1u && cores <= kMaxVecCores, "vec_cores out of [1, 96]");
    if (clamp_hw_vec) {
        const uint32_t hw_vec = query_hw_vec_cores(dev.index());
        if (hw_vec > 0u && cores > hw_vec) {
            cores = hw_vec;
        }
    }
    const int64_t need_scr = static_cast<int64_t>(cores) * static_cast<int64_t>(kRouteScratchElemsPerCore);
    TORCH_CHECK(scratch.dim() == 1 && scratch.numel() >= need_scr,
                "scratch undersized (need ", need_scr, ", got ", scratch.numel(), ")");

    rows_out = static_cast<int32_t>(rows);
    cores_out = static_cast<int32_t>(cores);
}

void route_3k_op(
    const Tensor& idx, const Tensor& src_tok, const Tensor& reverse,
    const Tensor& gl, const Tensor& scratch, int64_t lo, int64_t vec_cores_arg)
{
    int32_t rows = 0, cores = 0;
    validate_route_args(idx, src_tok, reverse, gl, scratch, lo, vec_cores_arg, rows, cores, false);
    const auto dev = idx.device();
    const c10::DeviceGuard guard(dev);

    const void* pidx = idx.data_ptr();
    void* ptok = src_tok.data_ptr();
    void* prev = reverse.data_ptr();
    void* pgl  = gl.data_ptr();
    void* pscr = scratch.data_ptr();
    const int32_t lo32 = static_cast<int32_t>(lo);
    auto stream = c10_npu::getCurrentNPUStream(dev.index()).stream();

    auto launch = [stream, pidx, ptok, prev, pgl, pscr, rows, lo32, cores]() -> int {
        launch_v114_route_3k(stream, pidx, ptok, prev, pgl, pscr, rows, lo32, cores);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("V114Route3K", launch);
}

void route_1k_ffts_op(
    const Tensor& idx, const Tensor& src_tok, const Tensor& reverse,
    const Tensor& gl, const Tensor& scratch, int64_t lo, int64_t vec_cores_arg, int64_t flag_base_arg)
{
    TORCH_CHECK(flag_base_arg >= 0 && flag_base_arg <= 8, "flag_base must be in [0, 8] (uses flag_base, flag_base+1 <= 9)");
    int32_t rows = 0, cores = 0;
    validate_route_args(idx, src_tok, reverse, gl, scratch, lo, vec_cores_arg, rows, cores, true);
    const auto dev = idx.device();
    const c10::DeviceGuard guard(dev);

    const uint64_t ctrl = query_ffts_ctrl(dev.index());
    const void* pidx = idx.data_ptr();
    void* ptok = src_tok.data_ptr();
    void* prev = reverse.data_ptr();
    void* pgl  = gl.data_ptr();
    void* pscr = scratch.data_ptr();
    const int32_t lo32 = static_cast<int32_t>(lo);
    const uint32_t fb32 = static_cast<uint32_t>(flag_base_arg);
    auto stream = c10_npu::getCurrentNPUStream(dev.index()).stream();

    auto launch = [stream, ctrl, pidx, ptok, prev, pgl, pscr, rows, lo32, cores, fb32]() -> int {
        launch_v114_route_1k_ffts(stream, ctrl, pidx, ptok, prev, pgl, pscr, rows, lo32, cores, fb32);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("V114Route1KFfts", launch);
}

void route_3k_packed_op(
    const Tensor& idx, const Tensor& src_tok, const Tensor& reverse,
    const Tensor& gl, const Tensor& scratch, int64_t lo, int64_t vec_cores_arg)
{
    int32_t rows = 0, cores = 0;
    validate_route_args(idx, src_tok, reverse, gl, scratch, lo, vec_cores_arg, rows, cores, false);
    const auto dev = idx.device();
    const c10::DeviceGuard guard(dev);

    const void* pidx = idx.data_ptr();
    void* ptok = src_tok.data_ptr();
    void* prev = reverse.data_ptr();
    void* pgl  = gl.data_ptr();
    void* pscr = scratch.data_ptr();
    const int32_t lo32 = static_cast<int32_t>(lo);
    auto stream = c10_npu::getCurrentNPUStream(dev.index()).stream();

    auto launch = [stream, pidx, ptok, prev, pgl, pscr, rows, lo32, cores]() -> int {
        launch_v114_route_3k_packed(stream, pidx, ptok, prev, pgl, pscr, rows, lo32, cores);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("V114Route3KPacked", launch);
}

void route_1k_ffts_packed_op(
    const Tensor& idx, const Tensor& src_tok, const Tensor& reverse,
    const Tensor& gl, const Tensor& scratch, int64_t lo, int64_t vec_cores_arg, int64_t flag_base_arg)
{
    TORCH_CHECK(flag_base_arg >= 0 && flag_base_arg <= 8, "flag_base must be in [0, 8] (uses flag_base, flag_base+1 <= 9)");
    int32_t rows = 0, cores = 0;
    validate_route_args(idx, src_tok, reverse, gl, scratch, lo, vec_cores_arg, rows, cores, true);
    const auto dev = idx.device();
    const c10::DeviceGuard guard(dev);

    const uint64_t ctrl = query_ffts_ctrl(dev.index());
    const void* pidx = idx.data_ptr();
    void* ptok = src_tok.data_ptr();
    void* prev = reverse.data_ptr();
    void* pgl  = gl.data_ptr();
    void* pscr = scratch.data_ptr();
    const int32_t lo32 = static_cast<int32_t>(lo);
    const uint32_t fb32 = static_cast<uint32_t>(flag_base_arg);
    auto stream = c10_npu::getCurrentNPUStream(dev.index()).stream();

    auto launch = [stream, ctrl, pidx, ptok, prev, pgl, pscr, rows, lo32, cores, fb32]() -> int {
        launch_v114_route_1k_ffts_packed(stream, ctrl, pidx, ptok, prev, pgl, pscr, rows, lo32, cores, fb32);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("V114Route1KFftsPacked", launch);
}

int64_t scratch_elems_op(int64_t vec_cores_arg)
{
    const int64_t c = (vec_cores_arg > 0 && vec_cores_arg <= static_cast<int64_t>(kMaxVecCores)) ? vec_cores_arg : 48;
    return c * static_cast<int64_t>(kRouteScratchElemsPerCore);
}

} // namespace

TORCH_LIBRARY(v114_ultra_index_route, m)
{
    m.def("route_3k(Tensor idx, Tensor(a!) src_tok, Tensor(b!) reverse, Tensor(c!) gl, Tensor(d!) scratch, int lo, int vec_cores) -> ()");
    m.def("route_1k_ffts(Tensor idx, Tensor(a!) src_tok, Tensor(b!) reverse, Tensor(c!) gl, Tensor(d!) scratch, int lo, int vec_cores, int flag_base=0) -> ()");
    m.def("route_3k_packed(Tensor idx, Tensor(a!) src_tok, Tensor(b!) reverse, Tensor(c!) gl, Tensor(d!) scratch, int lo, int vec_cores) -> ()");
    m.def("route_1k_ffts_packed(Tensor idx, Tensor(a!) src_tok, Tensor(b!) reverse, Tensor(c!) gl, Tensor(d!) scratch, int lo, int vec_cores, int flag_base=0) -> ()");
    m.def("scratch_elems(int vec_cores) -> int");
}

TORCH_LIBRARY_IMPL(v114_ultra_index_route, PrivateUse1, m)
{
    m.impl("route_3k",      &route_3k_op);
    m.impl("route_1k_ffts",        &route_1k_ffts_op);
    m.impl("route_3k_packed",      &route_3k_packed_op);
    m.impl("route_1k_ffts_packed", &route_1k_ffts_packed_op);
}

TORCH_LIBRARY_IMPL(v114_ultra_index_route, CatchAll, m)
{
    m.impl("scratch_elems", &scratch_elems_op);
}

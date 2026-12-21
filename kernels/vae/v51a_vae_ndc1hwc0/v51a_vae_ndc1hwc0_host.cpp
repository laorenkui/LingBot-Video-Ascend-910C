// Host TORCH_LIBRARY bindings for Weapon #51A (`v51a_vae_ndc1hwc0_ops`):
// Native NDC1HWC0 (acl_format=32) Ascend-C Vector ops for Wan 3D VAE.
// Zero RPATH/RUNPATH, dynamic 40/48 AIV cores, zero TransData.

#include "v51a_vae_ndc1hwc0_launch.h"

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <cstdint>
#include <cstdlib>

namespace {

using at::Tensor;
using namespace v51a_ndc;

constexpr int64_t kAclFmtNdc1hwc0 = 32;

int32_t resolve_vec_cores(int64_t requested)
{
    if (requested > 0) {
        TORCH_CHECK(requested <= kMaxVecCores, "vec_cores exceeds kMaxVecCores");
        return static_cast<int32_t>(requested);
    }
    for (const char* env_name : {"TRITON_WAN_RMS_PROGS", "TRITON_VEC_CORES"}) {
        const char* val = std::getenv(env_name);
        if (val && val[0] != '\0') {
            char* endp = nullptr;
            long parsed = std::strtol(val, &endp, 10);
            if (endp && *endp == '\0' && parsed >= 1 && parsed <= kMaxVecCores) {
                return static_cast<int32_t>(parsed);
            }
        }
    }
    return 40;
}

void check_ndc(const Tensor& t, const at::Device& dev, const char* name)
{
    TORCH_CHECK(t.defined() && t.device() == dev && t.scalar_type() == at::kBFloat16,
                name, ": must be BF16 on NPU device");
    TORCH_CHECK(t.dim() == 5 && t.size(0) == 1, name, ": must be 5D with B=1");
    const auto fmt = static_cast<int64_t>(at_npu::native::get_npu_format(t));
    TORCH_CHECK(fmt == kAclFmtNdc1hwc0, name, ": expected NDC1HWC0(32), got format=", fmt);
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 32u == 0u, name, ": must be 32B aligned");
    const int64_t c1 = (t.size(1) + 15) / 16;
    const int64_t need_bytes = t.size(2) * c1 * t.size(3) * t.size(4) * 16 * 2;
    TORCH_CHECK(static_cast<int64_t>(t.storage().nbytes()) >= need_bytes,
                name, ": storage bytes ", t.storage().nbytes(), " < required ", need_bytes);
}

void ndc_rmsnorm_op(
    const Tensor& x,
    const Tensor& h,
    const Tensor& gamma,
    const Tensor& out,
    const Tensor& sum_out,
    const Tensor& cache_in,
    const Tensor& cache_out,
    double scale,
    int64_t pad_t_left,
    bool has_add,
    bool write_sum,
    bool do_silu,
    int64_t vec_cores_arg)
{
    TORCH_CHECK(x.defined() && x.device().type() == c10::DeviceType::PrivateUse1, "x must be NPU");
    const auto dev = x.device();
    const c10::DeviceGuard guard(dev);

    check_ndc(x, dev, "x");
    check_ndc(out, dev, "out");
    const int64_t C = x.size(1);
    const int64_t D = x.size(2);
    const int64_t H = x.size(3);
    const int64_t W = x.size(4);
    TORCH_CHECK(C == 96 || C == 192 || C == 384, "C must be 96, 192, or 384 (got ", C, ")");
    TORCH_CHECK(out.size(1) == C && out.size(2) == D + pad_t_left && out.size(3) == H && out.size(4) == W,
                "out shape mismatch");
    TORCH_CHECK(gamma.defined() && gamma.device() == dev && gamma.scalar_type() == at::kBFloat16 &&
                gamma.is_contiguous() && gamma.numel() == C, "gamma mismatch");

    if (has_add) {
        check_ndc(h, dev, "h");
        TORCH_CHECK(h.sizes() == x.sizes(), "h shape mismatch");
        if (write_sum) {
            check_ndc(sum_out, dev, "sum_out");
            TORCH_CHECK(sum_out.sizes() == x.sizes(), "sum_out shape mismatch");
        }
    }

    int32_t ct_in = 0;
    const void* p_ci = x.data_ptr();
    if (cache_in.defined() && cache_in.numel() > 0) {
        check_ndc(cache_in, dev, "cache_in");
        TORCH_CHECK(cache_in.size(1) == C && cache_in.size(3) == H && cache_in.size(4) == W, "cache_in shape mismatch");
        ct_in = static_cast<int32_t>(cache_in.size(2));
        p_ci = cache_in.data_ptr();
    }

    int32_t ct_out = 0;
    void* p_co = out.data_ptr();
    if (cache_out.defined() && cache_out.numel() > 0) {
        check_ndc(cache_out, dev, "cache_out");
        TORCH_CHECK(cache_out.size(1) == C && cache_out.size(3) == H && cache_out.size(4) == W, "cache_out shape mismatch");
        ct_out = static_cast<int32_t>(cache_out.size(2));
        TORCH_CHECK(ct_out <= D + pad_t_left, "ct_out exceeds D_out");
        p_co = cache_out.data_ptr();
    }

    const int32_t c1 = static_cast<int32_t>(C / 16);
    const int32_t d32 = static_cast<int32_t>(D);
    const int32_t hw32 = static_cast<int32_t>(H * W);
    const int32_t pt32 = static_cast<int32_t>(pad_t_left);
    const float sc = static_cast<float>(scale);
    const int32_t flags = (has_add ? 1 : 0) | ((has_add && write_sum) ? 2 : 0) | (do_silu ? 4 : 0);
    const int32_t vcores = resolve_vec_cores(vec_cores_arg);

    const void* p_x = x.data_ptr();
    const void* p_h = has_add ? h.data_ptr() : p_x;
    const void* p_g = gamma.data_ptr();
    void* p_out = out.data_ptr();
    void* p_sum = (has_add && write_sum) ? sum_out.data_ptr() : p_out;

    auto stream = c10_npu::getCurrentNPUStream(dev.index()).stream();
    auto launch = [=]() -> int {
        launch_v51a_ndc_rmsnorm(stream, p_x, p_h, p_g, p_out, p_sum, p_ci, p_co,
                                c1, d32, hw32, pt32, ct_in, ct_out, sc, flags, vcores);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("V51ANdcRmsNorm", launch);
}

void ndc_upsample2x_crop_op(
    const Tensor& x,
    const Tensor& h,
    const Tensor& out,
    int64_t w_start,
    int64_t w_crop,
    bool has_add,
    int64_t vec_cores_arg)
{
    const auto dev = x.device();
    const c10::DeviceGuard guard(dev);
    check_ndc(x, dev, "x");
    check_ndc(out, dev, "out");
    if (has_add) {
        check_ndc(h, dev, "h");
        TORCH_CHECK(h.sizes() == x.sizes(), "h shape mismatch");
    }
    const int64_t C = x.size(1);
    const int64_t D = x.size(2);
    const int64_t H = x.size(3);
    const int64_t W_in = x.size(4);
    TORCH_CHECK((C % 16) == 0 && w_crop > 0 && w_crop <= 256 && w_start >= 0 && w_start + w_crop <= W_in,
                "invalid up2x_crop geometry");
    TORCH_CHECK(out.size(1) == C && out.size(2) == D && out.size(3) == H * 2 && out.size(4) == w_crop * 2,
                "out shape mismatch");

    const int32_t vcores = resolve_vec_cores(vec_cores_arg);
    const void* px = x.data_ptr();
    const void* ph = has_add ? h.data_ptr() : px;
    void* po = out.data_ptr();
    const int32_t d32 = static_cast<int32_t>(D);
    const int32_t c1 = static_cast<int32_t>(C / 16);
    const int32_t h32 = static_cast<int32_t>(H);
    const int32_t wi32 = static_cast<int32_t>(W_in);
    const int32_t wc32 = static_cast<int32_t>(w_crop);
    const int32_t ws32 = static_cast<int32_t>(w_start);
    const int32_t ha32 = has_add ? 1 : 0;

    auto stream = c10_npu::getCurrentNPUStream(dev.index()).stream();
    auto launch = [=]() -> int {
        launch_v51a_ndc_upsample2x_crop(stream, px, ph, po, d32, c1, h32, wi32, wc32, ws32, ha32, vcores);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("V51ANdcUp2xCrop", launch);
}

void ndc_ti_upsample2x_op(
    const Tensor& x,
    const Tensor& out,
    int64_t vec_cores_arg)
{
    const auto dev = x.device();
    const c10::DeviceGuard guard(dev);
    check_ndc(x, dev, "x");
    check_ndc(out, dev, "out");
    const int64_t C_in = x.size(1);
    const int64_t D = x.size(2);
    const int64_t H = x.size(3);
    const int64_t W = x.size(4);
    TORCH_CHECK((C_in % 32) == 0 && W > 0 && W <= 256, "invalid ti_up2x geometry");
    const int64_t C_out = C_in / 2;
    TORCH_CHECK(out.size(1) == C_out && out.size(2) == D * 2 && out.size(3) == H * 2 && out.size(4) == W * 2,
                "out shape mismatch");

    const int32_t vcores = resolve_vec_cores(vec_cores_arg);
    const void* px = x.data_ptr();
    void* po = out.data_ptr();
    const int32_t d32 = static_cast<int32_t>(D);
    const int32_t c1_out = static_cast<int32_t>(C_out / 16);
    const int32_t h32 = static_cast<int32_t>(H);
    const int32_t w32 = static_cast<int32_t>(W);

    auto stream = c10_npu::getCurrentNPUStream(dev.index()).stream();
    auto launch = [=]() -> int {
        launch_v51a_ndc_ti_upsample2x(stream, px, po, d32, c1_out, h32, w32, vcores);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("V51ANdcTiUp2x", launch);
}

void ndc_add_inplace_op(
    const Tensor& x,
    const Tensor& h,
    int64_t vec_cores_arg)
{
    const auto dev = x.device();
    const c10::DeviceGuard guard(dev);
    check_ndc(x, dev, "x");
    check_ndc(h, dev, "h");
    TORCH_CHECK(x.sizes() == h.sizes(), "shape mismatch");
    const int64_t c1 = (x.size(1) + 15) / 16;
    const int64_t total_elems = x.size(2) * c1 * x.size(3) * x.size(4) * 16;
    const int32_t vcores = resolve_vec_cores(vec_cores_arg);
    void* px = x.data_ptr();
    const void* ph = h.data_ptr();

    auto stream = c10_npu::getCurrentNPUStream(dev.index()).stream();
    auto launch = [=]() -> int {
        launch_v51a_ndc_add_inplace(stream, px, ph, total_elems, vcores);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("V51ANdcAddInplace", launch);
}

void ndc_tpad_cache_op(
    const Tensor& x,
    const Tensor& cache_in,
    const Tensor& out,
    const Tensor& cache_out,
    int64_t pad_t_left,
    int64_t vec_cores_arg)
{
    const auto dev = x.device();
    const c10::DeviceGuard guard(dev);
    check_ndc(x, dev, "x");
    check_ndc(out, dev, "out");
    const int64_t C = x.size(1);
    const int64_t D = x.size(2);
    const int64_t H = x.size(3);
    const int64_t W = x.size(4);
    TORCH_CHECK(out.size(1) == C && out.size(2) == D + pad_t_left && out.size(3) == H && out.size(4) == W,
                "out shape mismatch");

    int32_t ct_in = 0;
    const void* p_ci = x.data_ptr();
    if (cache_in.defined() && cache_in.numel() > 0) {
        check_ndc(cache_in, dev, "cache_in");
        ct_in = static_cast<int32_t>(cache_in.size(2));
        p_ci = cache_in.data_ptr();
    }
    int32_t ct_out = 0;
    void* p_co = out.data_ptr();
    if (cache_out.defined() && cache_out.numel() > 0) {
        check_ndc(cache_out, dev, "cache_out");
        ct_out = static_cast<int32_t>(cache_out.size(2));
        p_co = cache_out.data_ptr();
    }
    const int64_t c1 = (C + 15) / 16;
    const int32_t frame_elems = static_cast<int32_t>(c1 * H * W * 16);
    const int32_t d32 = static_cast<int32_t>(D);
    const int32_t pt32 = static_cast<int32_t>(pad_t_left);
    const int32_t vcores = resolve_vec_cores(vec_cores_arg);
    const void* px = x.data_ptr();
    void* po = out.data_ptr();

    auto stream = c10_npu::getCurrentNPUStream(dev.index()).stream();
    auto launch = [=]() -> int {
        launch_v51a_ndc_tpad_cache(stream, px, p_ci, po, p_co, d32, frame_elems, pt32, ct_in, ct_out, vcores);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("V51ANdcTpadCache", launch);
}

void ndc_fill_prefix_op(
    const Tensor& out_pad,
    const Tensor& cache_in,
    int64_t pad_t_left,
    int64_t vec_cores_arg)
{
    if (pad_t_left <= 0) {
        return;
    }
    const auto dev = out_pad.device();
    const c10::DeviceGuard guard(dev);
    check_ndc(out_pad, dev, "out_pad");
    const int64_t C = out_pad.size(1);
    const int64_t D_tot = out_pad.size(2);
    const int64_t H = out_pad.size(3);
    const int64_t W = out_pad.size(4);
    TORCH_CHECK(pad_t_left <= D_tot, "pad_t_left exceeds out_pad D");

    int32_t ct_in = 0;
    const void* p_ci = out_pad.data_ptr();
    if (cache_in.defined() && cache_in.numel() > 0) {
        check_ndc(cache_in, dev, "cache_in");
        TORCH_CHECK(cache_in.size(1) == C && cache_in.size(3) == H && cache_in.size(4) == W,
                    "cache_in shape mismatch");
        ct_in = static_cast<int32_t>(cache_in.size(2));
        p_ci = cache_in.data_ptr();
    }
    const int64_t c1 = (C + 15) / 16;
    const int32_t frame_elems = static_cast<int32_t>(c1 * H * W * 16);
    const int32_t pt32 = static_cast<int32_t>(pad_t_left);
    const int32_t vcores = resolve_vec_cores(vec_cores_arg);
    void* po = out_pad.data_ptr();

    auto stream = c10_npu::getCurrentNPUStream(dev.index()).stream();
    auto launch = [stream, po, p_ci, frame_elems, pt32, ct_in, vcores]() -> int {
        launch_v51a_ndc_tpad_cache(stream, po, p_ci, po, po, 0, frame_elems, pt32, ct_in, 0, vcores);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("V51ANdcFillPrefix", launch);
}

void ndc_copy_tail_op(
    const Tensor& src,
    const Tensor& cache_out,
    int64_t vec_cores_arg)
{
    const auto dev = src.device();
    const c10::DeviceGuard guard(dev);
    check_ndc(src, dev, "src");
    check_ndc(cache_out, dev, "cache_out");
    const int64_t C = src.size(1);
    const int64_t D_tot = src.size(2);
    const int64_t H = src.size(3);
    const int64_t W = src.size(4);
    const int64_t ct_out = cache_out.size(2);
    if (ct_out <= 0) {
        return;
    }
    TORCH_CHECK(cache_out.size(1) == C && cache_out.size(3) == H && cache_out.size(4) == W && ct_out <= D_tot,
                "cache_out shape mismatch");
    const int64_t c1 = (C + 15) / 16;
    const int32_t frame_elems = static_cast<int32_t>(c1 * H * W * 16);
    const size_t byte_off = static_cast<size_t>(D_tot - ct_out) * static_cast<size_t>(frame_elems) * sizeof(uint16_t);
    const void* p_tail = reinterpret_cast<const uint8_t*>(src.data_ptr()) + byte_off;
    void* p_co = cache_out.data_ptr();
    const int32_t ct32 = static_cast<int32_t>(ct_out);
    const int32_t vcores = resolve_vec_cores(vec_cores_arg);

    auto stream = c10_npu::getCurrentNPUStream(dev.index()).stream();
    auto launch = [stream, p_tail, p_co, ct32, frame_elems, vcores]() -> int {
        launch_v51a_ndc_tpad_cache(stream, p_tail, p_tail, p_co, p_co, ct32, frame_elems, 0, 0, 0, vcores);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("V51ANdcCopyTail", launch);
}

void ndc_rgb_crop_u8_op(
    const Tensor& dec_ndc,
    const Tensor& out_u8,
    int64_t w_start,
    int64_t w_out,
    int64_t vec_cores_arg)
{
    const auto dev = dec_ndc.device();
    const c10::DeviceGuard guard(dev);
    check_ndc(dec_ndc, dev, "dec_ndc");
    TORCH_CHECK(dec_ndc.size(1) == 3, "dec_ndc must have C=3");
    const int64_t T = dec_ndc.size(2);
    const int64_t H = dec_ndc.size(3);
    const int64_t W_in = dec_ndc.size(4);
    TORCH_CHECK(w_out > 0 && w_out <= 512 && w_start >= 0 && w_start + w_out <= W_in, "invalid crop");
    TORCH_CHECK(out_u8.defined() && out_u8.device() == dev && out_u8.scalar_type() == at::kByte &&
                out_u8.is_contiguous() && out_u8.dim() == 4 &&
                out_u8.size(0) == T && out_u8.size(1) == H && out_u8.size(2) == w_out && out_u8.size(3) == 3,
                "out_u8 must be contiguous [T, H, W_out, 3] uint8");

    const int32_t vcores = resolve_vec_cores(vec_cores_arg);
    const void* pd = dec_ndc.data_ptr();
    void* po = out_u8.data_ptr();
    const int32_t th32 = static_cast<int32_t>(T * H);
    const int32_t wi32 = static_cast<int32_t>(W_in);
    const int32_t wo32 = static_cast<int32_t>(w_out);
    const int32_t ws32 = static_cast<int32_t>(w_start);

    auto stream = c10_npu::getCurrentNPUStream(dev.index()).stream();
    auto launch = [=]() -> int {
        launch_v51a_ndc_rgb_crop_u8(stream, pd, po, th32, wi32, wo32, ws32, vcores);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("V51ANdcRgbCropU8", launch);
}

} // namespace

TORCH_LIBRARY(v51a_vae_ndc1hwc0_ops, m)
{
    m.def("ndc_rmsnorm(Tensor x, Tensor h, Tensor gamma, Tensor(a!) out, Tensor(b!) sum_out, Tensor cache_in, Tensor(c!) cache_out, float scale, int pad_t_left, bool has_add, bool write_sum, bool do_silu, int vec_cores) -> ()");
    m.def("ndc_upsample2x_crop(Tensor x, Tensor h, Tensor(a!) out, int w_start, int w_crop, bool has_add, int vec_cores) -> ()");
    m.def("ndc_ti_upsample2x(Tensor x, Tensor(a!) out, int vec_cores) -> ()");
    m.def("ndc_add_inplace(Tensor(a!) x, Tensor h, int vec_cores) -> ()");
    m.def("ndc_tpad_cache(Tensor x, Tensor cache_in, Tensor(a!) out, Tensor(b!) cache_out, int pad_t_left, int vec_cores) -> ()");
    m.def("ndc_fill_prefix(Tensor(a!) out_pad, Tensor cache_in, int pad_t_left, int vec_cores) -> ()");
    m.def("ndc_copy_tail(Tensor src, Tensor(a!) cache_out, int vec_cores) -> ()");
    m.def("ndc_rgb_crop_u8(Tensor dec_ndc, Tensor(a!) out_u8, int w_start, int w_out, int vec_cores) -> ()");
}

TORCH_LIBRARY_IMPL(v51a_vae_ndc1hwc0_ops, PrivateUse1, m)
{
    m.impl("ndc_rmsnorm", &ndc_rmsnorm_op);
    m.impl("ndc_upsample2x_crop", &ndc_upsample2x_crop_op);
    m.impl("ndc_ti_upsample2x", &ndc_ti_upsample2x_op);
    m.impl("ndc_add_inplace", &ndc_add_inplace_op);
    m.impl("ndc_tpad_cache", &ndc_tpad_cache_op);
    m.impl("ndc_fill_prefix", &ndc_fill_prefix_op);
    m.impl("ndc_copy_tail", &ndc_copy_tail_op);
    m.impl("ndc_rgb_crop_u8", &ndc_rgb_crop_u8_op);
}

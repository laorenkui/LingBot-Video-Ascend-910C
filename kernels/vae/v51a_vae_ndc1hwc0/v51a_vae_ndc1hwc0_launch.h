#pragma once

#include <cstdint>

namespace v51a_ndc {

constexpr int32_t kMaxVecCores = 48;

} // namespace v51a_ndc

extern "C" void launch_v51a_ndc_rmsnorm(
    void* stream,
    const void* x_bf16,
    const void* h_bf16,
    const void* gamma_bf16,
    void* out_bf16,
    void* sum_out_bf16,
    const void* cache_in_bf16,
    void* cache_out_bf16,
    int32_t C1,
    int32_t D,
    int32_t HW,
    int32_t pad_t_left,
    int32_t ct_in,
    int32_t ct_out,
    float scale,
    int32_t flags, // bit 0: has_add, bit 1: write_sum, bit 2: do_silu
    int32_t vec_cores);

extern "C" void launch_v51a_ndc_upsample2x_crop(
    void* stream,
    const void* x_bf16,
    const void* h_bf16,
    void* out_bf16,
    int32_t D,
    int32_t C1,
    int32_t H,
    int32_t W_in,
    int32_t W_crop,
    int32_t w_start,
    int32_t has_add,
    int32_t vec_cores);

extern "C" void launch_v51a_ndc_ti_upsample2x(
    void* stream,
    const void* x_bf16,
    void* out_bf16,
    int32_t D,
    int32_t C1_out,
    int32_t H,
    int32_t W,
    int32_t vec_cores);

extern "C" void launch_v51a_ndc_add_inplace(
    void* stream,
    void* x_bf16,
    const void* h_bf16,
    int64_t total_elems,
    int32_t vec_cores);

extern "C" void launch_v51a_ndc_tpad_cache(
    void* stream,
    const void* x_bf16,
    const void* cache_in_bf16,
    void* out_bf16,
    void* cache_out_bf16,
    int32_t D,
    int32_t frame_elems,
    int32_t pad_t_left,
    int32_t ct_in,
    int32_t ct_out,
    int32_t vec_cores);

extern "C" void launch_v51a_ndc_rgb_crop_u8(
    void* stream,
    const void* dec_ndc_bf16,
    void* out_u8_nhwc,
    int32_t TH,
    int32_t W_in,
    int32_t W_out,
    int32_t w_start,
    int32_t vec_cores);

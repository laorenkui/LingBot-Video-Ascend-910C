#pragma once

#include <cstdint>

namespace v24_outproj_local {

constexpr uint32_t kM = 128u;
constexpr uint32_t kN = 256u;
constexpr uint32_t kKA = 256u;
constexpr uint32_t kKB = 128u;
constexpr uint32_t kMaxK = 1024u;
constexpr uint32_t kMaxN = 2048u;
constexpr uint32_t kMaxAicCores = 32u;

} // namespace v24_outproj_local

extern "C" {

void launch_v24_outproj_local_fla_b2(
    void* stream,
    const void* a_bf16,
    const void* w_t_nz,
    const void* bias_f32,
    void* c_bf16,
    uint32_t m_rows,
    uint32_t n_cols,
    uint32_t k_dim,
    uint32_t has_bias,
    uint32_t rev_m,
    uint32_t aic_cores);

void launch_v24_outproj_local_fla_b3(
    void* stream,
    const void* a_bf16,
    const void* w_t_nz,
    const void* bias_f32,
    void* c_bf16,
    uint32_t m_rows,
    uint32_t n_cols,
    uint32_t k_dim,
    uint32_t has_bias,
    uint32_t rev_m,
    uint32_t aic_cores);

void launch_v24_outproj_local_po_bias(
    void* stream,
    const void* a_bf16,
    const void* w_t_nz,
    const void* bias_f32,
    void* c_bf16,
    uint32_t m_rows,
    uint32_t n_cols,
    uint32_t k_dim,
    uint32_t has_bias,
    uint32_t rev_m,
    uint32_t aic_cores);

} // extern "C"

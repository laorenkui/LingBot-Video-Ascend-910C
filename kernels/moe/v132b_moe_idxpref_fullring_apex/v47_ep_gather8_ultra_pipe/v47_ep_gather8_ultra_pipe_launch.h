#pragma once

#include <cstdint>

namespace v47_g8 {

constexpr int32_t kHidden = 2048;
constexpr int32_t kTopK = 8;
constexpr int32_t kMaxAicCores = 48;
constexpr int32_t kMaxVecCores = 48;

} // namespace v47_g8

#define V47_GATHER8_LAUNCH_ARGS \
    void* stream, const void* dn_bf16, const void* rev_i32, const void* probs_bf16, \
    void* out_bf16, int32_t rows, int32_t capacity, int32_t vec_cores, \
    int32_t col_begin, int32_t col_end

extern "C" void launch_v47_gather8_w4_b3_pipe(V47_GATHER8_LAUNCH_ARGS);
extern "C" void launch_v47_gather8_w4_b4_pipe(V47_GATHER8_LAUNCH_ARGS);
extern "C" void launch_v47_gather8_w4_b5_rb6_pipe(V47_GATHER8_LAUNCH_ARGS);
extern "C" void launch_v47_gather8_w6_b2_pipe(V47_GATHER8_LAUNCH_ARGS);
extern "C" void launch_v47_gather8_w4_b3_lvl(V47_GATHER8_LAUNCH_ARGS);
extern "C" void launch_v47_gather8_w4_b3_full_pipe(V47_GATHER8_LAUNCH_ARGS);
extern "C" void launch_v47_gather8_w4_b4_full_pipe(V47_GATHER8_LAUNCH_ARGS);

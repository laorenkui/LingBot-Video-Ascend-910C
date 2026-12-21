#ifndef V114_ULTRA_INDEX_ROUTE_LAUNCH_H
#define V114_ULTRA_INDEX_ROUTE_LAUNCH_H

#include <cstdint>

namespace v114_route {

constexpr uint32_t kMaxExperts = 64u;
constexpr uint32_t kMaxVecCores = 96u;
constexpr uint32_t kSrcTokPad = 72u;
constexpr uint32_t kRouteLineElems = 16u;       // 64B dav-2201 cacheline = 16 x int32
constexpr uint32_t kRouteBndSlotElems = 32u;    // 128B per (core, expert): [0..15] left/case2, [16..31] right
constexpr uint32_t kRouteScratchElemsPerCore =
    kMaxExperts + kMaxExperts + kMaxExperts * kRouteBndSlotElems; // 2176 int32/core (identical to v3.3!)

#ifdef __CCE__
#define V114_RT_HD __aicore__ inline
#else
#define V114_RT_HD inline
#endif

V114_RT_HD void RouteEvenSlice(int32_t rows, int32_t core, int32_t cores, int32_t& start, int32_t& stop)
{
    const int64_t pairs = (static_cast<int64_t>(rows) + 1) / 2;
    const int32_t p0 = static_cast<int32_t>((pairs * core) / cores);
    const int32_t p1 = static_cast<int32_t>((pairs * (core + 1)) / cores);
    const int32_t s0 = p0 * 2;
    const int32_t s1 = p1 * 2;
    start = s0 < rows ? s0 : rows;
    stop = s1 < rows ? s1 : rows;
}

} // namespace v114_route

extern "C" void launch_v114_route_3k(
    void* stream,
    const void* idx_i32,
    void* src_tok_i32,
    void* reverse_i32,
    void* gl_i64,
    void* scratch_i32,
    int32_t rows,
    int32_t lo,
    int32_t vec_cores);

extern "C" void launch_v114_route_1k_ffts(
    void* stream,
    uint64_t ffts_addr,
    const void* idx_i32,
    void* src_tok_i32,
    void* reverse_i32,
    void* gl_i64,
    void* scratch_i32,
    int32_t rows,
    int32_t lo,
    int32_t vec_cores,
    uint32_t flag_base);


extern "C" void launch_v114_route_3k_packed(
    void* stream,
    const void* idx_i32,
    void* src_tok_i32,
    void* reverse_i32,
    void* gl_i64,
    void* scratch_i32,
    int32_t rows,
    int32_t lo,
    int32_t vec_cores);

extern "C" void launch_v114_route_1k_ffts_packed(
    void* stream,
    uint64_t ffts_addr,
    const void* idx_i32,
    void* src_tok_i32,
    void* reverse_i32,
    void* gl_i64,
    void* scratch_i32,
    int32_t rows,
    int32_t lo,
    int32_t vec_cores,
    uint32_t flag_base);

#endif // V114_ULTRA_INDEX_ROUTE_LAUNCH_H

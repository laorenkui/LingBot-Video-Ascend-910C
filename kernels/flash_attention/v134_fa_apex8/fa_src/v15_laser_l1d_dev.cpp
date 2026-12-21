#include "kernel_operator.h"

#define V15_DEVICE 1
#include "v15_config.h"

#include "CubeForward_l1d.h"
#include "VectorForward_l1d.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void lingbot_l1d(
    uint64_t ctrl,
    GM_ADDR q,
    GM_ADDR k,
    GM_ADDR v,
    GM_ADDR out,
    GM_ADDR ws,
    int32_t seq,
    int32_t pad,
    float scale,
    float outScale,
    int32_t layout,
    int32_t cores, int32_t heads, int32_t mode,
    GM_ADDR os, GM_ADDR ms, GM_ADDR ls,
    GM_ADDR tile_map, int32_t wave_begin, int32_t wave_end,
    GM_ADDR hit_buf,
    float outBias,
    GM_ADDR beta
) {
#if defined(__DAV_C220_CUBE__) || defined(__DAV_C220_VEC__)
    AscendC::SetSyncBaseAddr(ctrl);

    // Both address mappers use offsets relative to the same workspace.
    auto partial = reinterpret_cast<__gm__ float *>(ws);
    auto tmap = reinterpret_cast<const __gm__ int16_t *>(tile_map);

#ifdef __DAV_C220_CUBE__
    (void)hit_buf;
    (void)outBias;
#if defined(V78_FA_CTRL51) && V78_FA_CTRL51
    AscendC::SetMMLayoutTransform(true);
#endif
    CUBE_FORWARD_ONLINE::CubeForward<
        bfloat16_t,
        true,
        half,
        128
    > op;

    op.Init(
        q,
        k,
        v,
        ws,
        partial,
        seq,
        pad,
        cores, heads,
        tmap, wave_begin, wave_end,
        beta
    );

    op.Run();
#if defined(V78_FA_CTRL51) && V78_FA_CTRL51
    pipe_barrier(PIPE_ALL);
    AscendC::SetMMLayoutTransform(false);
#endif
#elif defined(__DAV_C220_VEC__)
    (void)beta;
    VectorForward<half, false, half> op;

    op.Init(
        ws,
        partial,
        out,
        seq,
        pad,
        scale,
        outScale,
        cores, heads, mode, os, ms, ls,
        tmap, wave_begin, wave_end, hit_buf,
        outBias
    );

    if (layout) {
        op.Run<true>();
    } else {
        op.Run<false>();
    }
#endif
#endif
}

extern "C" void v15_l1d_launch(
    void *stream,
    uint64_t ctrl,
    uint8_t *q,
    uint8_t *k,
    uint8_t *v,
    uint8_t *out,
    uint8_t *ws,
    int32_t seq,
    int32_t pad,
    float scale,
    float outScale,
    int32_t layout,
    int32_t cores, int32_t heads, int32_t mode,
    uint8_t *os, uint8_t *ms, uint8_t *ls,
    uint8_t *tile_map, int32_t wave_begin, int32_t wave_end,
    uint8_t *hit_buf,
    float outBias,
    uint8_t *beta
) {
    lingbot_l1d<<<cores, nullptr, stream>>>(
        ctrl,
        q,
        k,
        v,
        out,
        ws,
        seq,
        pad,
        scale,
        outScale,
        layout,
        cores, heads, mode, os, ms, ls,
        tile_map, wave_begin, wave_end,
        hit_buf,
        outBias,
        beta
    );
}

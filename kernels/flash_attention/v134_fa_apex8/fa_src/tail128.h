#pragma once
#include "v15_config.h"

#if V5_TAIL128
namespace V15 {
// rows counts 128-row blocks across all heads. Only the last, partial
// wave can profit from KY=1. Its K section boundaries match the KY=2 path.
__aicore__ inline bool splitTail(int rows) {
    const int remainder = rows % (2 * cores);
    return remainder > 0 && remainder <= cores;
}

__aicore__ inline bool tailActive(int round, int core, int rows, int blocks) {
    const int pairedWaves = rows / (2 * cores);
    const int extra = core < rows % (2 * cores);
    return round * kx < (pairedWaves + extra) * blocks;
}

template<typename Fragment>
__aicore__ inline void setFragment(Fragment &f, int row, int col, int width,
                                   int height, int blocks) {
    f.b = 0;
    f.n = row / blocks;
    f.iR = row % blocks;
    f.iC = col;
    f.kx = width;
    f.ky = height;
    f.k = width * height;
}

template<typename Fragment>
__aicore__ inline bool tailMap(Fragment *out, int64_t &count, int round, int core,
                               int rows, int blocks) {
    if (!splitTail(rows)) return false;
    const int waves = rows / (2 * cores);
    const int start = round * kx - waves * blocks;
    if (start + kx <= 0) return false;
    count = 0;
    if (start < 0) {
        // Finish both rows before slot 2 may reuse the first carry bank.
        const int row = 2 * ((waves - 1) * cores + core);
        setFragment(out[0], row, blocks + start, -start, 2, blocks);
        count = 1;
    }
    if (core < rows % (2 * cores)) {
        const int col = start < 0 ? 0 : start;
        const int end = start + kx < blocks ? start + kx : blocks;
        setFragment(out[count], 2 * waves * cores + core, col, end - col, 1, blocks);
        ++count;
    }
    return true;
}
} // namespace V15
#endif

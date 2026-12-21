#pragma once
#include "v15_config.h"

namespace V15 {
// Concatenate all eight heads before partitioning the stream of Q pairs.
// The baseline phase for global pair i is floor(i/cores)*blocks mod 32.
// Keep this invariant even on a round crossing a head boundary.
#if T14_CONT_HEAD
static_assert((kx==32 || kx==24) && height==2);
struct HeadRange { int start, stop; };

#if V50_LIVE_Q
struct QJob {
    int tile;
    int row_offset;
    int height;
};
struct LivePlan {
    int blocks;
    int pairs;
    int cores;
    int full_waves;
    int rem;
    int split_count;
    int dead_q;
    bool active;
};
__aicore__ inline LivePlan v50MakePlan(int blocks, int cores, int pad) {
    const bool active = (blocks >= 64) && ((blocks & 1) == 0);
    const int pairs = blocks / 2;
    const int total_pairs = 8 * pairs;
    const int full_waves = total_pairs / cores;
    const int rem = total_pairs % cores;
    const int dead_q = (pad >= 128) ? 1 : 0;
    const int need_split = (rem > 0 && rem > 8 * dead_q) ? (rem - 8 * dead_q) : 0;
    const int split_count = (active && rem > 0 && need_split <= cores - rem) ? need_split : 0;
    return {blocks, pairs, cores, full_waves, rem, split_count, dead_q, active};
}
__aicore__ inline QJob v50BaseFullJob(const LivePlan &plan, int c) {
    const int base = plan.full_waves * plan.cores;
    if (plan.dead_q && plan.rem > 0) {
        const int tail_c = plan.rem - 1;
        const int target = 7 % plan.rem;
        if (c == target) {
            return {base + tail_c, 0, 1};
        }
        if (c == tail_c) {
            return {base + target, 0, 2};
        }
    }
    return {base + c, 0, 2};
}
__aicore__ inline QJob v50MapLiveJob(const LivePlan &plan, int wave, int core) {
    if (wave < plan.full_waves) {
        const int w_lo = wave * plan.cores;
        const int w_hi = w_lo + plan.cores - 1;
        if (plan.dead_q) {
            const int cand_h = w_lo / plan.pairs;
            const int cand_pair = (cand_h + 1) * plan.pairs - 1;
            if (cand_h < 8 && cand_pair <= w_hi) {
                const int tail_c = cand_pair - w_lo;
                if (plan.rem == 0) {
                    if (core == tail_c) {
                        return {cand_pair, 0, 1};
                    }
                    return {w_lo + core, 0, 2};
                }
                const int target = cand_h % plan.rem;
                if (core == target) {
                    return {cand_pair, 0, 1};
                }
                if (core == tail_c) {
                    return {w_lo + target, 0, 2};
                }
                return {w_lo + core, 0, 2};
            }
        }
        return {w_lo + core, 0, 2};
    }
    if (core < plan.rem) {
        QJob j = v50BaseFullJob(plan, core);
        if (plan.split_count > 0 && core >= 8 * plan.dead_q && core < 8 * plan.dead_q + plan.split_count) {
            j.row_offset = 0;
            j.height = 1;
        }
        return j;
    }
    const int src = 8 * plan.dead_q + (core - plan.rem);
    QJob j = v50BaseFullJob(plan, src);
    j.row_offset = 1;
    j.height = 1;
    return j;
}
#endif

struct Tail16Slice {
    int head;
    int row_begin;
    int m_rows;
};

__aicore__ inline bool v90Tail16Active(int blocks, int cores, const __gm__ int16_t *tile_map = nullptr) {
#if V90_TAIL_QROW16
    if (tile_map != nullptr || blocks <= 0 || (blocks & 1) != 0 || cores <= 0) {
        return false;
    }
    const int pairs = blocks >> 1;
    const int total_pairs = 8 * pairs;
    const int full_waves = total_pairs / cores;
    const int rem = total_pairs % cores;
    if (rem <= 0) {
        return false;
    }
    const int base_pair = full_waves * cores;
    return (base_pair / pairs) == ((total_pairs - 1) / pairs);
#else
    (void)blocks; (void)cores; (void)tile_map;
    return false;
#endif
}

__aicore__ inline Tail16Slice v90Tail16Slice(int blocks, int cores, int c) {
    const int pairs = blocks >> 1;
    const int total_pairs = 8 * pairs;
    const int full_waves = total_pairs / cores;
    const int rem = total_pairs % cores;
    const int base_pair = full_waves * cores;
    const int head = base_pair / pairs;
    const int base_row = (base_pair % pairs) * 256;
    const int total_q16 = rem * 16;
    const int q0 = (c * total_q16) / cores;
    const int q1 = ((c + 1) * total_q16) / cores;
    return {head, base_row + q0 * 16, (q1 - q0) * 16};
}

__aicore__ inline int totalWaves(int blocks, int cores) {
    return (8 * (blocks / 2) + cores - 1) / cores;
}
__aicore__ inline int coreTotalWaves(int blocks, int cores, int c, const __gm__ int16_t *tile_map = nullptr) {
    const int total_pairs = 8 * (blocks / 2);
    const int full_waves = total_pairs / cores;
    const int rem = total_pairs % cores;
#if V90_TAIL_QROW16
    if (v90Tail16Active(blocks, cores, tile_map)) {
        const Tail16Slice sl = v90Tail16Slice(blocks, cores, c);
        return full_waves + ((sl.m_rows > 0) ? 1 : 0);
    }
#else
    (void)tile_map;
#endif
#if V79_H1_LAST_WAVE
    if (rem != 0 && 2 * rem <= cores) {
        return full_waves + ((c < 2 * rem) ? 1 : 0);
    }
#endif
    return full_waves + ((c < rem) ? 1 : 0);
}
__aicore__ inline int coreSegWaves(int blocks, int cores, int c, int wave_begin = 0, int wave_end = 0,
                                   const __gm__ int16_t *tile_map = nullptr) {
    const int cw = coreTotalWaves(blocks, cores, c, tile_map);
    const int hi = (wave_end > 0 && wave_end < cw) ? wave_end : cw;
    return (hi > wave_begin) ? (hi - wave_begin) : 0;
}
__aicore__ inline int spanPhase(int blocks, int wave_begin) {
    return (wave_begin > 0 && blocks > 0) ? ((wave_begin * blocks) % kx) : 0;
}
#if V132_PHASE20_MODE == 24
// Ultra-lean static-24c Phase20: ZERO /20 division (* 52429 >> 20 exact for 0..8191), ZERO %32, ZERO while-loop!
__aicore__ inline int phase20Orig24(int wave, int core, int blocks, int delta) {
    const uint32_t x = static_cast<uint32_t>((wave << 2) + core);
    const int q20 = static_cast<int>((x * 52429u) >> 20);
    return wave * blocks + q20 * delta;
}
__aicore__ inline HeadRange phase20HeadRange24(int r, int c, int blocks, int waves) {
    const int delta = blocks & 31;
    if (delta == 0) {
        const int length = waves * blocks;
        const int start = r * kx;
        const int stop = (start + kx < length) ? (start + kx) : length;
        return (start < stop) ? HeadRange{start, stop} : HeadRange{0, 0};
    }
    const int t0 = r * kx;
    const int last_end = phase20Orig24(waves - 1, c, blocks, delta) + blocks;
    if (t0 >= last_end) {
        return {0, 0};
    }
    const int t1 = t0 + kx;
    const int o_first = phase20Orig24(0, c, blocks, delta);
    int begin = 0;
    int w0 = 0;
    if (t0 > o_first) {
        w0 = t0 / blocks;
        if (w0 >= waves) {
            w0 = waves - 1;
        }
        // For cores=24 and all even blocks in [64..416], cumulative virtual gap < 2*blocks -> at most 2 steps!
        if (w0 > 0 && t0 < phase20Orig24(w0, c, blocks, delta)) {
            --w0;
            if (w0 > 0 && t0 < phase20Orig24(w0, c, blocks, delta)) {
                --w0;
            }
        }
        const int d0 = t0 - phase20Orig24(w0, c, blocks, delta);
        begin = w0 * blocks + ((d0 < blocks) ? d0 : blocks);
    }
    int end;
    if (t1 >= last_end) {
        end = waves * blocks;
    } else if (t1 <= o_first) {
        end = 0;
    } else {
        const int o0 = phase20Orig24(w0, c, blocks, delta);
        if (w0 + 1 < waves) {
            const int o1 = phase20Orig24(w0 + 1, c, blocks, delta);
            if (t1 >= o1) {
                const int d1 = t1 - o1;
                end = (w0 + 1) * blocks + ((d1 < blocks) ? d1 : blocks);
            } else {
                const int d1 = t1 - o0;
                end = w0 * blocks + ((d1 < blocks) ? d1 : blocks);
            }
        } else {
            const int d1 = t1 - o0;
            end = w0 * blocks + ((d1 < blocks) ? d1 : blocks);
        }
    }
    return (begin < end) ? HeadRange{begin, end} : HeadRange{0, 0};
}
#elif V132_PHASE20_MODE == 16
__aicore__ inline int phase20Orig16(int wave, int core, int blocks, int bar_delta) {
    const uint32_t q = static_cast<uint32_t>((wave << 4) + core);
    const int q20 = static_cast<int>((q * 52429u) >> 20);
    return wave * blocks + (wave - q20) * bar_delta;
}
__aicore__ inline int phase20Pos16(int t, int core, int blocks, int waves, int bar_delta) {
    if (waves <= 0 || t <= phase20Orig16(0, core, blocks, bar_delta)) {
        return 0;
    }
    const int end = phase20Orig16(waves - 1, core, blocks, bar_delta) + blocks;
    if (t >= end) {
        return waves * blocks;
    }
    int wave = t / blocks;
    if (wave >= waves) {
        wave = waves - 1;
    }
    while (wave > 0 && t < phase20Orig16(wave, core, blocks, bar_delta)) {
        --wave;
    }
    const int offset = t - phase20Orig16(wave, core, blocks, bar_delta);
    return wave * blocks + ((offset < blocks) ? offset : blocks);
}
#endif
__aicore__ inline int headRounds(int blocks, int cores, int wave_begin = 0, int wave_end = 0) {
    const int tw = totalWaves(blocks, cores);
    const int hi = (wave_end > 0 && wave_end < tw) ? wave_end : tw;
    const int waves = (hi > wave_begin) ? (hi - wave_begin) : 0;
    if (waves <= 0) {
        return 0;
    }
#if V132_PHASE20_MODE == 24
    if (cores == 24 && blocks >= 64 && (blocks & 1) == 0 && wave_begin == 0 && wave_end == 0) {
        const int delta = blocks & 31;
        const int last_pair = 8 * (blocks / 2) - 1;
        const int max_w = last_pair / 24;
        const int max_c = last_pair % 24;
        const int end_last = phase20Orig24(max_w, max_c, blocks, delta) + blocks;
        const int end_tail = (max_w > 0) ? (phase20Orig24(max_w - 1, 23, blocks, delta) + blocks) : 0;
        const int max_end = (end_last >= end_tail) ? end_last : end_tail;
        return (max_end + kx - 1) / kx;
    }
#elif V132_PHASE20_MODE == 16
    if (cores == 16 && blocks >= 64 && (blocks & 1) == 0 && wave_begin == 0 && wave_end == 0) {
        const int delta = blocks & 31;
        const int bar_delta = (delta == 0) ? 0 : (kx - delta);
        const int last_pair = 8 * (blocks / 2) - 1;
        const int max_w = last_pair / 16;
        const int max_c = last_pair % 16;
        const int end_last = phase20Orig16(max_w, 0, blocks, bar_delta) + blocks;
        const int c_tail = (max_c + 1 < 16) ? (max_c + 1) : 0;
        const int end_tail = (max_w > 0) ? (phase20Orig16(max_w - 1, c_tail, blocks, bar_delta) + blocks) : 0;
        const int max_end = (end_last >= end_tail) ? end_last : end_tail;
        return (max_end + kx - 1) / kx;
    }
#endif
    const int phase = spanPhase(blocks, wave_begin);
    return (phase + waves * blocks + kx - 1) / kx;
}
__aicore__ inline HeadRange headRange(int r, int c, int blocks, int cores, int pad = 0,
                                      int wave_begin = 0, int wave_end = 0,
                                      const __gm__ int16_t *tile_map = nullptr) {
#if V50_LIVE_Q
    (void)wave_begin; (void)wave_end; (void)tile_map;
    const LivePlan plan = v50MakePlan(blocks, cores, pad);
    if (plan.active) {
        const int extra = (c < plan.rem + plan.split_count) ? 1 : 0;
        const int length = (plan.full_waves + extra) * blocks;
        const int end = (r + 1) * kx;
        return {r * kx, end < length ? end : length};
    }
#else
    (void)pad;
#endif
    const int sw = coreSegWaves(blocks, cores, c, wave_begin, wave_end, tile_map);
    const int length = sw * blocks;
    if (length <= 0) {
        return {0, 0};
    }
#if V132_PHASE20_MODE == 24
    if (cores == 24 && blocks >= 64 && (blocks & 1) == 0 && wave_begin == 0 && wave_end == 0 && tile_map == nullptr) {
        return phase20HeadRange24(r, c, blocks, sw);
    }
#elif V132_PHASE20_MODE == 16
    if (cores == 16 && blocks >= 64 && (blocks & 1) == 0 && wave_begin == 0 && wave_end == 0 && tile_map == nullptr) {
        const int delta = blocks & 31;
        const int bar_delta = (delta == 0) ? 0 : (kx - delta);
        const int begin = phase20Pos16(r * kx, c, blocks, sw, bar_delta);
        const int end = phase20Pos16((r + 1) * kx, c, blocks, sw, bar_delta);
        return (begin < end) ? HeadRange{begin, end} : HeadRange{0, 0};
    }
#endif
    const int phase = spanPhase(blocks, wave_begin);
    const int rawBegin = r * kx - phase;
    const int rawEnd = (r + 1) * kx - phase;
    const int start = rawBegin > 0 ? rawBegin : 0;
    const int stop = rawEnd < length ? rawEnd : length;
    return (start < stop) ? HeadRange{start, stop} : HeadRange{0, 0};
}
__aicore__ inline bool isFullRound(int r, int c, int blocks, int cores, int pad = 0,
                                   int wave_begin = 0, int wave_end = 0,
                                   const __gm__ int16_t *tile_map = nullptr) {
    if (r < 0 || blocks <= 0) {
        return false;
    }
    auto range = headRange(r, c, blocks, cores, pad, wave_begin, wave_end, tile_map);
    if (range.stop - range.start != kx) {
        return false;
    }
    const int col = range.start % blocks;
    return (col + kx <= blocks);
}
__aicore__ inline bool canHalfReady(int r, int rounds, int c, int blocks, int cores, int pad = 0,
                                    int wave_begin = 0, int wave_end = 0,
                                    const __gm__ int16_t *tile_map = nullptr) {
    return (r >= 0) && (r + 1 < rounds) &&
           isFullRound(r, c, blocks, cores, pad, wave_begin, wave_end, tile_map) &&
           isFullRound(r + 1, c, blocks, cores, pad, wave_begin, wave_end, tile_map);
}
#if V31_HEAD_PHASE_SWAP > 0
__aicore__ inline int phaseMappedWave(int w, int c, int blocks, int cores) {
    const int fullWaves = (4 * blocks) / cores;
    if (w >= fullWaves || (c & 1) == 0) {
        return w;
    }
    const int lowbit = blocks & -blocks;
    const int divisor = lowbit < 32 ? lowbit : 32;
    const int period = (32 / divisor) * V31_HEAD_PHASE_SWAP;
    if (period <= 0 || period >= fullWaves) {
        return w;
    }
    const int peer = ((w / period) & 1) ? (w - period) : (w + period);
    return (peer >= 0 && peer < fullWaves) ? peer : w;
}
#endif
template<typename Fragment>
__aicore__ inline void mapHead(Fragment *out, int64_t &count, int r, int c, int blocks, int cores, int pad = 0,
                               const __gm__ int16_t *tile_map = nullptr, int wave_begin = 0, int wave_end = 0) {
    auto range = headRange(r, c, blocks, cores, pad, wave_begin, wave_end, tile_map);
    count = 0;
#if V50_LIVE_Q
    (void)tile_map;
    const LivePlan plan = v50MakePlan(blocks, cores, pad);
    if (plan.active) {
        for (int pos = range.start; pos < range.stop;) {
            const int wave = pos / blocks;
            const int col = pos % blocks;
            int width = range.stop - pos;
            if (width > blocks - col) width = blocks - col;
            const QJob job = v50MapLiveJob(plan, wave, c);
            auto &part = out[count++];
            part.b = 0;
            part.n = job.tile / plan.pairs;
            part.iR = 2 * (job.tile % plan.pairs) + job.row_offset;
            part.qRowOff = part.iR * 128;
            part.mRows = job.height * 128;
            part.iC = col;
            part.ky = job.height;
            part.kx = width;
            // Physical S/P stride preserves 2 row slots per fragment so UB/partial indexing stays untouched.
            part.k = 2 * width;
            pos += width;
        }
        return;
    }
#endif
#if V90_TAIL_QROW16
    const bool tail16_on = v90Tail16Active(blocks, cores, tile_map);
    const int full_waves_t16 = (8 * (blocks / 2)) / cores;
    const Tail16Slice tail16_sl = tail16_on ? v90Tail16Slice(blocks, cores, c) : Tail16Slice{0, 0, 0};
#endif
#if V79_H1_LAST_WAVE
    const int total_pairs_h1 = 8 * (blocks / 2);
    const int full_waves_h1 = total_pairs_h1 / cores;
    const int rem_h1 = total_pairs_h1 % cores;
    const bool split_last_h1 = (rem_h1 != 0) && (2 * rem_h1 <= cores);
#endif
    for (int pos = range.start; pos < range.stop;) {
        int wave = wave_begin + (pos / blocks);
#if V90_TAIL_QROW16
        if (tail16_on && wave == full_waves_t16) {
            const int col = pos % blocks;
            int width = range.stop - pos;
            if (width > blocks - col) width = blocks - col;
            auto &part = out[count++];
            part.b = 0;
            part.n = tail16_sl.head;
            part.iR = tail16_sl.row_begin / 128;
            part.qRowOff = tail16_sl.row_begin;
            part.mRows = tail16_sl.m_rows;
            part.iC = col;
            part.ky = (tail16_sl.m_rows > 128) ? 2 : 1;
            part.kx = width;
            // Preserve the physical 2-row S/P workspace pitch so UB/partial indexing stays identical!
            part.k = 2 * width;
            pos += width;
            continue;
        }
#endif
#if V79_H1_LAST_WAVE
        if (split_last_h1 && wave == full_waves_h1) {
            const int raw_pair = full_waves_h1 * cores + (c >> 1);
            const int pair = (tile_map != nullptr) ? static_cast<int>(tile_map[raw_pair]) : raw_pair;
            const int col = pos % blocks;
            int width = range.stop - pos;
            if (width > blocks - col) width = blocks - col;
            auto &part = out[count++];
            part.b = 0;
            part.n = pair / (blocks / 2);
            part.iR = 2 * (pair % (blocks / 2)) + (c & 1);
            part.qRowOff = part.iR * 128;
            part.mRows = 128;
            part.iC = col;
            part.ky = 1;
            part.kx = width;
            // Preserve the physical 2-row S/P workspace pitch so UB/partial indexing stays identical!
            part.k = 2 * width;
            pos += width;
            continue;
        }
#endif
#if V31_HEAD_PHASE_SWAP > 0
        wave = phaseMappedWave(wave, c, blocks, cores);
#endif
        const int raw_tile = wave * cores + c;
        const int tile = (tile_map != nullptr) ? static_cast<int>(tile_map[raw_tile]) : raw_tile;
        const int col = pos % blocks;
        int width = range.stop - pos;
        if (width > blocks - col) width = blocks - col;
        auto &part = out[count++];
        part.b = 0;
        part.n = tile / (blocks / 2);
        part.iR = (tile % (blocks / 2)) * 2;
        part.qRowOff = part.iR * 128;
        part.mRows = 256;
        part.iC = col;
        part.ky = 2;
        part.kx = width;
        part.k = 2 * width;
        pos += width;
    }
}

struct CompactFrag {
    int32_t n;
    int32_t iR;
    int32_t iC;
    int32_t kx;
    int32_t ky;
    int32_t qRowOff;
    int32_t mRows;
};

struct HeadCursor {
    int32_t core = 0;
    int32_t blocks = 0;
    int32_t pairs = 0;
    int32_t cores = 1;
    int32_t length = 0;
    int32_t phase = 0;
    int32_t wave_begin = 0;
    int32_t wave_end = 0;
    const __gm__ int16_t *tile_map = nullptr;

    int32_t cur_pos = 0;
    int32_t cur_wave = 0;
    int32_t cur_col = 0;
    int32_t cur_raw_tile = 0;
    int32_t cur_head = 0;
    int32_t cur_pair = 0;
    bool valid = false;
#if V90_TAIL_QROW16
    int32_t full_waves = 0;
    bool tail16_on = false;
    Tail16Slice tail16_sl{0, 0, 0};
#endif

    __aicore__ inline void init(int c, int blks, int ncores,
                                const __gm__ int16_t *tmap = nullptr,
                                int wb = 0, int we = 0) {
        core = c;
        blocks = blks;
        pairs = blks >> 1;
        cores = ncores;
        wave_begin = wb;
        wave_end = we;
        tile_map = tmap;
        const int sw = coreSegWaves(blks, ncores, c, wb, we, tmap);
        length = sw * blks;
        phase = spanPhase(blks, wb);
        cur_pos = 0;
        cur_wave = wb;
        cur_col = 0;
        cur_raw_tile = wb * ncores + c;
        if (pairs > 0) {
            cur_head = cur_raw_tile / pairs;
            cur_pair = cur_raw_tile % pairs;
        } else {
            cur_head = 0;
            cur_pair = 0;
        }
#if V90_TAIL_QROW16
        tail16_on = v90Tail16Active(blks, ncores, tmap);
        full_waves = (ncores > 0) ? ((8 * pairs) / ncores) : 0;
        tail16_sl = tail16_on ? v90Tail16Slice(blks, ncores, c) : Tail16Slice{0, 0, 0};
#endif
        valid = (length > 0 && blks > 0 && pairs > 0);
    }

    __aicore__ inline HeadRange fastRange(int r) const {
        if (length <= 0) {
            return {0, 0};
        }
        const int rawBegin = r * kx - phase;
        const int rawEnd = rawBegin + kx;
        const int start = rawBegin > 0 ? rawBegin : 0;
        const int stop = rawEnd < length ? rawEnd : length;
        return (start < stop) ? HeadRange{start, stop} : HeadRange{0, 0};
    }

    __aicore__ inline bool isRunning(int r) const {
        const auto range = fastRange(r);
        return range.start < range.stop;
    }

    template<typename Fragment>
    __aicore__ inline void mapRound(Fragment *out, int64_t &count, int r, int pad = 0) {
        const auto range = fastRange(r);
        count = 0;
        if (range.start >= range.stop) {
            return;
        }
        if (range.start != cur_pos || !valid) {
#ifdef V81_DEBUG_COUNTERS
            v81_debug_on_cursor_fallback();
#endif
            mapHead(out, count, r, core, blocks, cores, pad, tile_map, wave_begin, wave_end);
            return;
        }
#ifdef V81_DEBUG_COUNTERS
        v81_debug_on_cursor_step();
#endif
        int rem = range.stop - range.start;
        while (rem > 0) {
            int width = blocks - cur_col;
            if (width > rem) {
                width = rem;
            }
            auto &part = out[count++];
            part.b = 0;
#if V90_TAIL_QROW16
            if (tail16_on && cur_wave == full_waves) {
                part.n = tail16_sl.head;
                part.iR = tail16_sl.row_begin / 128;
                part.qRowOff = tail16_sl.row_begin;
                part.mRows = tail16_sl.m_rows;
                part.iC = cur_col;
                part.ky = (tail16_sl.m_rows > 128) ? 2 : 1;
                part.kx = width;
                part.k = width << 1;
            } else
#endif
            {
                if (tile_map == nullptr) {
                    part.n = cur_head;
                    part.iR = cur_pair << 1;
                } else {
                    const int tile = static_cast<int>(tile_map[cur_raw_tile]);
                    part.n = tile / pairs;
                    part.iR = (tile % pairs) << 1;
                }
                part.qRowOff = part.iR * 128;
                part.mRows = 256;
                part.iC = cur_col;
                part.ky = 2;
                part.kx = width;
                part.k = width << 1;
            }
            cur_pos += width;
            cur_col += width;
            rem -= width;
            if (cur_col == blocks) {
                cur_col = 0;
                ++cur_wave;
                cur_raw_tile += cores;
                if (tile_map == nullptr) {
                    cur_pair += cores;
                    while (cur_pair >= pairs) {
                        cur_pair -= pairs;
                        ++cur_head;
                    }
                }
            }
        }
    }
};
#else
__aicore__ inline int tileCount(int blocks) { return (blocks+1)/2; }
__aicore__ inline int gridSpan(int blocks) { return T13_RING ? blocks+(blocks&1) : blocks; }
__aicore__ inline bool fixedPhase(int blocks) { return T13_RING && blocks%4==1; }
static_assert((53248/256+19)/20 < 16 && kx==32);

__aicore__ inline int headRounds(int blocks, int cores) {
    int waves = (tileCount(blocks) + cores - 1)/cores;
    int phaseBound = fixedPhase(blocks) ? 2 : kx-2;
    return (waves*gridSpan(blocks) + phaseBound + kx-1)/kx;
}

struct HeadRange {
    int head, slot, start, stop;
};

__aicore__ inline HeadRange headRange(int r, int c, int blocks, int cores) {
    int stride = headRounds(blocks,cores);
    int head = r/stride;
    int tiles = tileCount(blocks);
    int slot = (c + head*tiles)%cores;
    int span = gridSpan(blocks);
    int step = kx;
    int phase = fixedPhase(blocks) ? 2 : ((head*tiles+slot)/cores*span)%step;
    int start = (r%stride)*step - phase;
    int length = ((tiles + cores-1-slot)/cores)*span;
    int stop = start+step;
    return {head,slot,start<0 ? 0 : start,stop<length ? stop : length};
}

template<typename Fragment>
__aicore__ inline void mapHead(Fragment *out, int64_t &count, int r, int c, int blocks, int cores) {
    auto range = headRange(r,c,blocks,cores);
    count = 0;
    for (int pos = range.start; pos < range.stop;) {
        auto &part = out[count++];
        int span = gridSpan(blocks);
        int col = pos%span;
        int width = range.stop-pos;
        if (width > span-col) width = span-col;
        int row = (range.slot+(pos/span)*cores)*height;
        part.b = 0;
        part.n = range.head;
        part.iR = row;
        part.iC = col;
        part.ky = blocks-row < height ? blocks-row : height;
        part.kx = width - (T13_RING && col+width == span ? blocks&1 : 0);
        part.k = part.ky*part.kx;
        pos += width;
    }
}

#endif
// Logical first/last control the online state. Only physical K/V addresses
// and the location of the padding mask depend on traversal direction.
__aicore__ inline int physicalK(int row, int col, int width, int blocks, int cores) {
#if T9_SNAKE
    if ((row/(2*cores)) & 1) return blocks-col-width;
#endif
    return col;
}
}

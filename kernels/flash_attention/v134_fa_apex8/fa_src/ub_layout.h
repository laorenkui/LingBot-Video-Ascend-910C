#pragma once
#include "v15_config.h"

namespace V15 {
namespace UB {
constexpr int fold = 512;
constexpr int bankBytes = rows*kx*128*2;
#if V71_UB_BG_STAGGER
// DaVinci v2 (dav-c220) UB has 16 Bank Groups (BG = (addr >> 5) & 0xF, wrapping every 512B).
// Stagger concurrent vector operands onto disjoint BGs while keeping all 32B alignments inside 192 KiB.
constexpr int bankStride = bankBytes + 64;   // 32,832 B (+2 BGs per bank: BG 4, 6, 8)
constexpr int broadcast = fold + bankBytes/2 + 64; // 16,960 (BG 2) vs fold (BG 0)
constexpr int ones = 19200;                  // BG 8
constexpr int gapLimit = ones + 256;         // 19,456 (BG 0)
constexpr int gap = gapLimit + 32;           // 19,488 (BG 1)
constexpr int raw = 19968 + 128;             // 20,096 (BG 4) vs fold (BG 0), broadcast (BG 2)
constexpr int temp = raw;                    // 20,096 (BG 4)
constexpr int pack = temp + 32768 + 128;     // 52,992 (BG 8) vs temp (BG 4)
constexpr int peak = raw + banks * bankStride + 64; // 118,656 (BG 12)
constexpr int record = (64/rows)*32;         // 512 B
constexpr int prev = peak + record + 32;     // 119,200 (BG 13) vs peak (BG 12)
constexpr int diff = prev + height*record + 32; // 120,256 (BG 14) vs peak/prev
constexpr int sum = diff + record + 32;      // 120,800 (BG 15)
constexpr int sum32 = sum + 256 + 32;        // 121,088 (BG 8)
constexpr int oldSum = sum32 + 256 + 32;     // 121,376 (BG 1)
constexpr int stateEnd = oldSum + height*256; // 121,888
constexpr int carry = 121920;                // BG 2 (32B aligned, >= stateEnd)
constexpr int factors = 2*slots*64*4;        // 2,048 B
constexpr int alpha = carry + height*32768 + 64; // 187,520 (BG 4) vs carry (BG 2)
constexpr int inv = alpha + factors + 32;    // 189,600 (BG 5)
constexpr int brc = inv + factors + 32;      // 191,680 (BG 6) vs carry (BG 2) in vmul(carry, carry, brc)
constexpr int limit = 192*1024;              // 196,608 B (brc+2048 = 193,728 B -> 2,880 B headroom)
static_assert(gap+32<=raw);
static_assert(broadcast+256<=ones && ones+256<=raw);
static_assert(raw+banks*bankStride<=peak && temp+32768<=pack && pack+16384<=peak);
static_assert(stateEnd<=carry && carry+height*32768<=alpha && brc+2048<=limit);
static_assert(((fold >> 5) & 15) != ((raw >> 5) & 15) &&
              ((fold >> 5) & 15) != ((broadcast >> 5) & 15) &&
              ((raw >> 5) & 15) != ((broadcast >> 5) & 15) &&
              ((temp >> 5) & 15) != ((pack >> 5) & 15) &&
              ((peak >> 5) & 15) != ((prev >> 5) & 15) &&
              ((prev >> 5) & 15) != ((diff >> 5) & 15) &&
              ((carry >> 5) & 15) != ((brc >> 5) & 15),
              "UB Bank Group stagger invariant violated");
#else
constexpr int bankStride = bankBytes;
constexpr int broadcast = fold + bankBytes/2;
constexpr int ones = height==4 ? 8960 : 19200;
constexpr int gapLimit = ones+256;
constexpr int gap = gapLimit+32;
constexpr int raw = height==4 ? 9216 : 19968;
// Merge runs between sections, after both producers of every bank drain.
// H4 reuses its merge temp for BF16 pack after the vadd / row_scale barriers.
constexpr int temp = height==4 ? fold : raw;
constexpr int pack = height==4 ? temp : temp+32768;
constexpr int peak = height==4 ? 43008 : 118272;
constexpr int record = (64/rows)*32;
constexpr int prev = peak+record;
constexpr int diff = prev+height*record;
constexpr int sum = diff+record;
constexpr int sum32 = sum+256;
constexpr int oldSum = sum32+256;
constexpr int stateEnd = oldSum+height*256;
constexpr int carry = height==4 ? 65536 : (rows==4 ? 121600 : stateEnd);
constexpr int factors = 2*slots*64*4;
constexpr int alpha = height==4 ? 51200 : carry+height*32768;
constexpr int inv = alpha+factors;
constexpr int brc = inv+factors;
constexpr int limit = 192*1024;
static_assert(gap+32<=raw);
static_assert(broadcast+256<=ones && ones+256<=raw);
static_assert(raw+banks*bankBytes<=peak && temp+32768<=peak && pack+16384<=peak);
static_assert(stateEnd<=carry && carry+height*32768<=limit);
static_assert(height==4 ? (stateEnd<=alpha && brc+2048<=carry) :
                          (carry+height*32768<=alpha && brc+2048<=limit));
static_assert(height!=2 || rows!=4 || (prev==118784 && diff==119808 && carry==121600));
#endif
}
}

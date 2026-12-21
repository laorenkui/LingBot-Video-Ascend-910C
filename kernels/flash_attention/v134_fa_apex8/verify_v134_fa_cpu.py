"""Real-g++ Exhaustive CPU Verification for Weapon `#134-FA` (`v134_fa_apex8`):
  1. Static hygiene (zero implicit [=]/[&] in RunOpApi, dual specialization for all 11 arms).
  2. Real g++ -std=c++17 compile & run of ALL 11 arms x MODE={0, 24}:
     - All v15_config.h static_asserts (used<=required, non-overlap, UB/ones/sum0/merge_flow guards).
     - Exact S/P slot non-overlap on BOTH 20c and 24c across both parities (zero byte overlap, inside [0, 2*C*pitchS)).
     - Simplified address-bucket coverage check confirming P54-D12-O1 and P58-D8-O1 achieve 40/32/32/32 (20c) and 48/32/32/32 (24c).
     - Exhaustive MODE=24 177 even shapes (blocks=64..416, 1,642,628 fragments) qpair_diffs==0 on p54_d12_o1!
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_v134_fa_apex8 as bld  # noqa: E402

CPP_HARNESS = r"""
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <utility>
#include <vector>

#define __aicore__
#define __gm__
#define V15_DEVICE 1
#include "v15_config.h"
#include "head_schedule.h"

struct SlotRange {
    int64_t lo, hi;
    int core, parity;
};

static void check_sp_layout(int cores, bool expect_full_buckets) {
    const int seq = 49408;
    const int64_t limit = static_cast<int64_t>(2 * cores) * static_cast<int64_t>(V15::pitchS);
    std::vector<SlotRange> slots;
    std::set<int64_t> b512, b1k, b2k, b4k;
    for (int p = 0; p < 2; ++p) {
        for (int c = 0; c < cores; ++c) {
            const int64_t off_bytes =
                static_cast<int64_t>(V15::scoreCoreBaseHalf(seq, c, cores)) * 2LL +
                static_cast<int64_t>(p) * static_cast<int64_t>(V15::scoreParityHalf(seq, cores)) * 2LL;
            const int64_t hi = off_bytes + static_cast<int64_t>(V15::score);
            if (off_bytes < 0 || hi > limit || (off_bytes % 512) != 0) {
                std::fprintf(stderr, "FAIL bounds/align: cores=%d p=%d c=%d off=%lld hi=%lld limit=%lld\n",
                             cores, p, c, (long long)off_bytes, (long long)hi, (long long)limit);
                std::exit(2);
            }
            slots.push_back({off_bytes, hi, c, p});
            b512.insert((off_bytes / 512) % 64);
            b1k.insert((off_bytes / 1024) % 32);
            b2k.insert((off_bytes / 2048) % 32);
            b4k.insert((off_bytes / 4096) % 32);
        }
    }
    std::sort(slots.begin(), slots.end(), [](const SlotRange& a, const SlotRange& b) { return a.lo < b.lo; });
    int64_t min_gap = 1LL << 60;
    for (size_t i = 1; i < slots.size(); ++i) {
        const int64_t gap = slots[i].lo - slots[i - 1].hi;
        if (gap < 0) {
            std::fprintf(stderr, "FAIL OVERLAP cores=%d: (%d,%d)[%lld,%lld) vs (%d,%d)[%lld,%lld)\n",
                         cores, slots[i-1].core, slots[i-1].parity, (long long)slots[i-1].lo, (long long)slots[i-1].hi,
                         slots[i].core, slots[i].parity, (long long)slots[i].lo, (long long)slots[i].hi);
            std::exit(3);
        }
        if (gap < min_gap) min_gap = gap;
    }
    if (expect_full_buckets) {
        const int exp512 = 2 * cores;
        if ((int)b512.size() != exp512 || (int)b1k.size() != 32 || (int)b2k.size() != 32 || (int)b4k.size() != 32) {
            std::fprintf(stderr, "FAIL bucket expectation cores=%d: got %zu/%zu/%zu/%zu\n",
                         cores, b512.size(), b1k.size(), b2k.size(), b4k.size());
            std::exit(4);
        }
    }
    std::printf("  [LAYOUT %dc] min_gap=%lldB used=%.3fMiB buckets=%zu/%zu/%zu/%zu\n",
                cores, (long long)min_gap,
                (double(V15::used) / double(V15::baseCores) * double(cores)) / 1048576.0,
                b512.size(), b1k.size(), b2k.size(), b4k.size());
}

#if V132_PHASE20_MODE == 24
static void check_phase20_24c_all177() {
    uint64_t total_frags = 0;
    for (int B = 64; B <= 416; B += 2) {
        const int total_pairs = 4 * B;
        const int rounds = V15::headRounds(B, 24);
        std::vector<std::vector<std::pair<int, int>>> segs(total_pairs);
        for (int c = 0; c < 24; ++c) {
            const int cw = V15::coreTotalWaves(B, 24, c);
            int cur_pos = 0;
            for (int r = 0; r < rounds; ++r) {
                const V15::HeadRange hr = V15::headRange(r, c, B, 24);
                if (hr.start == hr.stop) continue;
                if (hr.start != cur_pos || hr.stop > cw * B || (hr.stop - hr.start) > 32) {
                    std::fprintf(stderr, "FAIL 24c monotonicity B=%d c=%d r=%d\n", B, c, r);
                    std::exit(5);
                }
                cur_pos = hr.stop;
                int p = hr.start;
                while (p < hr.stop) {
                    const int w = p / B;
                    const int k0 = p % B;
                    const int k1 = std::min(B, k0 + (hr.stop - p));
                    const int qpair = w * 24 + c;
                    segs[qpair].push_back({k0, k1});
                    p += (k1 - k0);
                    ++total_frags;
                }
            }
            if (cur_pos != cw * B) {
                std::fprintf(stderr, "FAIL 24c coverage B=%d c=%d\n", B, c);
                std::exit(6);
            }
        }
        for (int q = 0; q < total_pairs; ++q) {
            const int ph20 = ((q / 20) * B) & 31;
            int k = 0;
            size_t si = 0;
            if (ph20 != 0) {
                const int first_len = std::min(B, 32 - ph20);
                if (si >= segs[q].size() || segs[q][si].first != 0 || segs[q][si].second != first_len) {
                    std::fprintf(stderr, "FAIL 24c seg0 B=%d q=%d\n", B, q);
                    std::exit(7);
                }
                k = first_len;
                ++si;
            }
            while (k < B) {
                const int k1 = std::min(B, k + 32);
                if (si >= segs[q].size() || segs[q][si].first != k || segs[q][si].second != k1) {
                    std::fprintf(stderr, "FAIL 24c seg B=%d q=%d k=%d\n", B, q, k);
                    std::exit(8);
                }
                k = k1;
                ++si;
            }
            if (si != segs[q].size()) {
                std::fprintf(stderr, "FAIL 24c extra seg B=%d q=%d\n", B, q);
                std::exit(9);
            }
        }
    }
    std::printf("  [MODE=24 EXHAUSTIVE 177 SHAPES OK] total_frags=%llu qpair_diffs=0\n",
                (unsigned long long)total_frags);
}
#endif

int main(int argc, char** argv) {
    const bool expect_full = (argc > 1 && argv[1][0] == '1');
    check_sp_layout(20, expect_full);
    check_sp_layout(24, expect_full);
#if V132_PHASE20_MODE == 24
    if (argc > 2 && argv[2][0] == '1') {
        check_phase20_24c_all177();
    }
#endif
    return 0;
}
"""


def main() -> int:
    fa_src = bld.resolve_fa_src_dir()
    dev_t = (fa_src / "v15_laser_l1d_dev.cpp").read_text(encoding="utf-8")
    api_t = (fa_src / "v15_laser_l1d_api.cpp").read_text(encoding="utf-8")
    if "[=]" in api_t or "[&]" in api_t:
        raise RuntimeError("Implicit lambda capture [=]/[&] found in v15_laser_l1d_api.cpp!")
    for name in bld.ARMS:
        bld.specialize_dev_source(dev_t, name)
        bld.specialize_dev_source(dev_t, f"{name}_p20_24c")
        bld.specialize_dev_source(dev_t, f"{name}_p20_16c")
        bld.specialize_api_source(api_t, name)
    print(f"[PASS] Static hygiene & specialization ({len(bld.ARMS)}/{len(bld.ARMS)} arms) OK!")

    gxx = shutil.which("g++")
    if not gxx:
        raise RuntimeError("g++ not found on PATH!")

    with tempfile.TemporaryDirectory(prefix="v134_fa_verify_") as td:
        tmp = Path(td)
        cpp = tmp / "harness.cpp"
        cpp.write_text(CPP_HARNESS, encoding="utf-8")
        for idx, (name, arm) in enumerate(bld.ARMS.items()):
            expect_full = "1" if name in ("d134_p54_d12_o1", "d134_p58_d8_o1", "d134_p54_v16", "d134_p54_sum0", "d134_p54_v16_sum0") else "0"
            for pmode in (0, 24):
                exe = tmp / f"t_{idx}_{pmode}.exe"
                cmd = [
                    gxx, "-O2", "-std=c++17", "-Wno-unused-parameter",
                    *arm.compile_flags(phase20_mode=pmode, dual_dispatch=1),
                    f"-I{fa_src}", str(cpp), "-o", str(exe),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if proc.returncode != 0:
                    raise RuntimeError(f"Compile FAILED for {name} mode={pmode}:\n{proc.stderr}")
                run_177 = "1" if (pmode == 24 and name in ("d134_ctrl_d8_el1_bt3", "d134_p54_d12_o1")) else "0"
                r = subprocess.run([str(exe), expect_full, run_177], capture_output=True, text=True, check=False)
                if r.returncode != 0:
                    raise RuntimeError(f"Run FAILED for {name} mode={pmode}:\n{r.stdout}\n{r.stderr}")
                if pmode == 0 or run_177 == "1":
                    print(f"[PASS] {name:<22s} mode={pmode:2d}\n{r.stdout.strip()}")

    print("ALL_V134_FA_APEX8_VERIFICATIONS_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

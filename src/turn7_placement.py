"""Scratch placement only. No attention results or model inputs are retained."""
import statistics

MIB = 1 << 20
POLICIES = ("raw", "phase", "relative", "odd")
# Three rows of a four-treatment Williams design. No adjacent repeats.
SCHEDULE = (0, 1, 3, 2, 1, 2, 0, 3, 2, 3, 1, 0)


def displacement(policy, seq, base, key):
    if base % 32 or key % 32:
        raise ValueError("unaligned L1d pointer")
    if policy == "raw" or seq < 8192:
        return 0
    if policy == "odd":
        # Same low 21 bits as adding 3 MiB + 33 * 512 B at any origin.
        return MIB + 0x4200
    if policy == "phase":
        target = 0x4200
    elif policy == "relative":
        target = key + 0x84200
    else:
        raise ValueError(policy)
    return (target - base) % MIB


def choose_index(scores, margin=0.08):
    best = min(range(len(scores)), key=scores.__getitem__)
    return best if scores[0] - scores[best] > margin else 0


def select(rows):
    """Compare simultaneous per-layer durations. Keep raw on near ties."""
    if len(rows) != 2 or any(len(r) != len(SCHEDULE) for r in rows):
        raise ValueError("two complete sets of timing events required")
    if any(not (0 < x < 10000) for row in rows for x in row):
        raise ValueError("invalid FA timing")
    scores = [statistics.median(max(a, b) for i, (a, b) in enumerate(zip(*rows))
                                if SCHEDULE[i] == j) for j in range(len(POLICIES))]
    return choose_index(scores), scores


class RequestPlacement:
    """Instantiate once per request on both ranks, outside the timed layer loop.

    For auto, call on every real FA (same rank order). The thirteenth call fences
    once for a 12-float all-gather. Views never outlive the request workspace.
    """
    def __init__(self, op, policy, group):
        self.op = op
        self.policy = policy
        self.group = group
        self.timing = []
        self.chosen = None
        self.report = {}
        self.calls = 0
        self.address = None

    def __call__(self, q, k, v, out, ws, pad, scale, out_scale, layout):
        import torch
        import torch.distributed as dist
        seq = q.size(2)
        key = (seq, q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(), ws.data_ptr())
        if self.address is None:
            self.address = key
            self.report["ws"] = hex(key[-1])
            self.offsets = [displacement(p, seq, key[-1], key[2]) for p in POLICIES]
            self.report["offsets_B"] = dict(zip(POLICIES, self.offsets))
            if seq < 8192:
                self.chosen = 0
            elif self.policy != "auto":
                self.chosen = POLICIES.index(self.policy)
        elif key != self.address:
            raise RuntimeError("attention buffers changed within a request")
        if self.chosen is None and len(self.timing) == len(SCHEDULE):
            self.timing[-1][1].synchronize()
            times = [a.elapsed_time(b) for a, b in self.timing]
            local = torch.tensor(times, dtype=torch.float32, device=ws.device)
            both = [torch.empty_like(local) for _ in range(2)]
            dist.all_gather(both, local, group=self.group)
            rows = torch.stack(both).cpu().tolist()
            self.chosen, scores = select(rows)
            self.report.update(die_ms=rows, paired_medians_ms=dict(zip(POLICIES, scores)))
            self.timing.clear()
        index = SCHEDULE[len(self.timing)] if self.chosen is None else self.chosen
        scratch = ws[self.offsets[index]:]
        if self.chosen is None:
            a = torch.npu.Event(enable_timing=True)
            b = torch.npu.Event(enable_timing=True)
            a.record()
            self.op(q, k, v, out, scratch, pad, scale, out_scale, layout)
            b.record()
            self.timing.append((a, b))
        else:
            self.op(q, k, v, out, scratch, pad, scale, out_scale, layout)
            if "selected" not in self.report:
                self.report.update(selected=POLICIES[index], effective_ws=hex(scratch.data_ptr()))
        self.calls += 1

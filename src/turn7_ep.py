"""Weight-only, deterministic EP2 placements. No runtime routing inputs."""
import json
from pathlib import Path

import torch
from safetensors import safe_open

MODES = ("bias_snake", "no_snake", "alt_bias_snake", "norm_snake", "gaussian", "v142_intrinsic")
BIAS = ".ffn.router.e_score_correction_bias"
WEIGHT = ".ffn.router.weight"


def routers(folder, need_weight):
    folder = Path(folder)
    config = json.loads((folder/"config.json").read_text())
    if int(config.get("n_group") or 4) != 4 or int(config.get("topk_group") or 2) != 2:
        raise ValueError("expected 4 groups, top 2")
    score_func = config.get("score_func", "sigmoid")
    index = folder/"diffusion_pytorch_model.safetensors.index.json"
    if index.is_file():
        mapping = json.loads(index.read_text())["weight_map"]
    else:
        single = folder/"diffusion_pytorch_model.safetensors"
        with safe_open(str(single), framework="pt", device="cpu") as f:
            mapping = {name:single.name for name in f.keys()}
    tensors = {}
    suffixes = (BIAS, WEIGHT) if need_weight else (BIAS,)
    files = {}
    for name, shard in mapping.items():
        if name.endswith(suffixes):
            files.setdefault(shard, []).append(name)
    for shard, names in sorted(files.items()):
        with safe_open(str(folder/shard), framework="pt", device="cpu") as f:
            for name in names:
                tensors[name] = f.get_tensor(name).float()
    prefixes = [k[:-len(BIAS)] for k in tensors if k.endswith(BIAS)]
    for prefix in sorted(prefixes, key=lambda s:int(s.rsplit(".",1)[1])):
        bias = tensors[prefix+BIAS].flatten()
        w = tensors[prefix+WEIGHT] if need_weight else None
        if bias.numel()!=128 or (w is not None and w.shape != (128,2048)):
            raise ValueError(f"wrong router shape at {prefix}")
        yield prefix, bias, w, score_func


def gaussian_counts(weight, bias, score_func, seed):
    # Antithetic samples with unit RMS. Only used offline or at load time.
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(256, weight.size(1), generator=gen, device="cpu", dtype=torch.float32)
    x = x * torch.rsqrt(x.square().mean(1,keepdim=True))
    logits = x @ weight.T
    logits = torch.cat((logits,-logits))
    if score_func == "sigmoid":
        scores = logits.sigmoid()
    elif score_func == "softmax":
        scores = logits.softmax(dim=-1)
    else:
        raise ValueError(score_func)
    scores = (scores + bias).reshape(-1,4,32)
    top_groups = scores.topk(2,dim=-1).values.sum(-1).topk(2,dim=-1).indices
    mask = torch.zeros_like(scores[:,:,0],dtype=torch.bool).scatter_(1,top_groups,True)
    chosen = scores.masked_fill(~mask[:,:,None],-torch.inf).flatten(1).topk(8,dim=-1).indices
    return torch.bincount(chosen.flatten(), minlength=128)


def permutation(mode, depth, bias, weight=None, counts=None):
    if mode not in MODES:
        raise ValueError(mode)
    if mode == "no_snake":
        return list(range(128))
    score = bias
    if mode == "norm_snake":
        score = weight.norm(dim=1)
    elif mode == "gaussian":
        score = counts
    order = torch.argsort(score.reshape(4,32), dim=1, descending=True, stable=True)
    result = []
    balance = 0
    for group, indices in enumerate(order.tolist()):
        for j in range(0,32,2):
            a, b = (group*32+i for i in indices[j:j+2])
            swap = bool((j//2) % 2)
            if mode == "alt_bias_snake":
                swap ^= bool(depth % 2)
            if mode == "gaussian":
                # Give the larger member of each pair to the lighter rank.
                if balance:
                    swap = balance > 0
                if swap:
                    a,b = b,a
                balance += int(counts[a])-int(counts[b])
            elif swap:
                a,b = b,a
            result.extend((a,b))
    for start in range(0,128,32):
        if sorted(result[start:start+32]) != list(range(start,start+32)):
            raise RuntimeError("cross-group or nonbijective placement")
    return result


def expert_plan(folder, mode):
    if mode == "v142_intrinsic":
        from .v142_ep2_intrinsic_plan import build_model_plan
        with torch.device("cpu"):
            plan, _meta = build_model_plan(Path(folder), n_pairs=8192, seed=142001)
        return plan
    result = {}
    with torch.device("cpu"):
        for prefix, bias, weight, score in routers(folder, mode in ("norm_snake","gaussian")):
            depth = int(prefix.rsplit(".",1)[1])
            counts = gaussian_counts(weight,bias,score,73001+depth) if mode=="gaussian" else None
            result[prefix] = permutation(mode,depth,bias,weight,counts)
    return result

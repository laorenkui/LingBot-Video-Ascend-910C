"""Single-stream EP dispatch. Native reverse indices can use either physical layout."""
import os
import torch
try:
    import torch_npu
except ImportError:
    torch_npu = None

from .triton_ascend_kernels import (
    triton_ep2_router_prep, triton_ep2_ridx_probs_mask, triton_ep2_dyn_swiglu,
)


def native_route(x, idx, lo):
    expanded, reverse, sizes, _ = torch_npu.npu_moe_init_routing_v2(
        x, idx, active_num=x.size(0)*8, expert_capacity=0, expert_num=128,
        drop_pad_mode=0, expert_tokens_num_type=1, expert_tokens_num_flag=True,
        active_expert_range=[lo,lo+64], quant_mode=-1, row_idx_type=0)
    return expanded, reverse, sizes.to(torch.int64)


def native_gate(logits, bias, renorm, scale, idx, prob):
    scores, experts, _ = torch_npu.npu_moe_gating_top_k(
        logits, k=8, bias=bias, k_group=2, group_count=4, group_select_mode=1,
        renorm=renorm, norm_type=1, out_flag=False, routed_scaling_factor=scale, eps=1e-20)
    return triton_ep2_router_prep(experts,scores,half_e=64,idx_out=idx,sc_out=prob)


def route_buffers(x):
    rows = x.size(0)
    return (x.new_empty((rows*8,2048)), x.new_empty((rows,8),dtype=torch.int32),
            x.new_empty((64,),dtype=torch.int64), x.new_empty((48,64),dtype=torch.int32))


def token_major(reverse, km):
    if km:
        return reverse.view(8,-1).t().contiguous()
    return reverse.view(-1,8)


class Dispatch:
    def __init__(self, enabled=(), native_km=False, shared_mode=None, gate_batch=16, act_batch=8):
        self.shared_mode = shared_mode or os.getenv("V15_SHARED_MODE","split")
        if self.shared_mode not in ("split","after_gmm2","early_all","mid"):
            raise ValueError("unknown V15_SHARED_MODE")
        self.gate_batch = gate_batch
        self.act_batch = act_batch
        self.native_km = native_km
        self.gate = torch.ops.v15_ep2_gating_topk_prep.run if "gating" in enabled else None
        self.init = torch.ops.v15_ep2_init_routing.run if "routing" in enabled else None
        self.peer = torch.ops.v15_ep2_unpermute_peer.run if "unpermute" in enabled else None
        self.post = torch.ops.v15_ep2_unpermute_post2_adaln.run if "unpermute" in enabled else None
        self.swiglu = torch.ops.v15_ep2_dyn_swiglu.run if "swiglu" in enabled else None
        self.calls = 0

    def prepare(self, logits, ffn, ctx):
        self.calls += 1
        router = ffn.router
        idx, prob = ctx["idx_loc_buf"],ctx["sc_loc_buf"]
        bias = router.e_score_correction_bias.float()
        scale = float(router.route_scale)
        if self.gate:
            self.gate(logits,bias,idx,prob,scale,self.gate_batch)
            return idx,prob
        return native_gate(logits,bias,ffn._ascend_renorm_val,scale,idx,prob)

    def activate(self,gu,gl,out):
        if self.swiglu:
            return self.swiglu(gu,gl,out,self.act_batch)
        return triton_ep2_dyn_swiglu(gu,gl,out)

    def reserve_routes(self,rows,device):
        if self.init is None:
            return None,None
        # This zero-width prototype carries shape, device and dtype only.
        proto = torch.empty((rows,0),device=device,dtype=torch.bfloat16)
        return route_buffers(proto),route_buffers(proto)

    def route(self,x,idx,lo,buffers):
        if self.init is None:
            return native_route(x,idx,lo)
        expanded,reverse,sizes,scratch = buffers
        self.init(x,idx,expanded,reverse,sizes,scratch,lo)
        return expanded,reverse,sizes

    def metadata(self, reverse, idx, prob, lo, ridx_buf, prob_buf):
        if self.post:
            return token_major(reverse,self.init is None and self.native_km),prob
        if self.init:
            if self.native_km:
                reverse = reverse.t().contiguous()
            reverse = reverse.flatten()
        return triton_ep2_ridx_probs_mask(reverse,idx,prob,lo,lo+64,
                                          ridx_out=ridx_buf,probs_out=prob_buf)

    def peer_out(self,dn,rc,prob,idx,lo):
        if not self.peer:
            return torch_npu.npu_moe_token_unpermute(dn,rc,probs=prob,padded_mode=False)
        out = dn.new_empty((idx.size(0),2048))
        self.peer(dn,rc,prob,idx,out,-1 if self.init else lo)
        return out

    def finish(self,dn,rc,prob,idx,lo,x,peer,shared,post,gate,next_blk,scale,shift,out,next_in):
        has = next_blk is not None
        wn = next_blk.norm1.weight if has else post.weight
        self.post(dn,rc,prob,idx,out,x,peer,shared,post.weight,gate,wn,
                  scale if has else gate,shift if has else gate,next_in,
                  -1 if self.init else lo,float(post._eps),int(has))
        return out,next_in if has else None

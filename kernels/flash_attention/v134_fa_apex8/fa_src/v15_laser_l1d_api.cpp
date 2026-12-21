#include <ATen/core/Tensor.h>
#include <torch/library.h>
#include <c10/core/DeviceGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include "v15_config.h"
#include "core_config.h"
#include <dlfcn.h>
#include <limits>
#include "uc_offset.h"

extern "C" uint64_t lingbot_l1d_uc(int device) {
#if T13_UC_L2_BYPASS
    return uc_offset(device);
#else
    return 0;
#endif
}

extern "C" int64_t lingbot_l1d_ws_bytes(int cores) {
    if (cores != 20 && cores != 24) {
        cores = turn9::aic_count();
    }
    return static_cast<int64_t>(V15::required / V15::baseCores) * static_cast<int64_t>(cores);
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
);
#if V132_DUAL_KERNEL_DISPATCH
extern "C" void v15_l1d_p20_24c_launch(
    void *stream, uint64_t ctrl, uint8_t *q, uint8_t *k, uint8_t *v, uint8_t *out, uint8_t *ws,
    int32_t seq, int32_t pad, float scale, float outScale, int32_t layout,
    int32_t cores, int32_t heads, int32_t mode,
    uint8_t *os, uint8_t *ms, uint8_t *ls,
    uint8_t *tile_map, int32_t wave_begin, int32_t wave_end,
    uint8_t *hit_buf, float outBias, uint8_t *beta
);
#if V132_ENABLE_TEST_CORES
extern "C" void v15_l1d_p20_16c_launch(
    void *stream, uint64_t ctrl, uint8_t *q, uint8_t *k, uint8_t *v, uint8_t *out, uint8_t *ws,
    int32_t seq, int32_t pad, float scale, float outScale, int32_t layout,
    int32_t cores, int32_t heads, int32_t mode,
    uint8_t *os, uint8_t *ms, uint8_t *ls,
    uint8_t *tile_map, int32_t wave_begin, int32_t wave_end,
    uint8_t *hit_buf, float outBias, uint8_t *beta
);
#endif
#endif

static bool v41_out_uc_enabled(const char **raw_out = nullptr) {
    const char *v = std::getenv("V41_FA_OUT_UC");
    if (raw_out) *raw_out = (v && v[0]) ? v : "1(default)";
    if (!v || !v[0]) return true;
    TORCH_CHECK((v[0] == '0' || v[0] == '1') && v[1] == '\0',
                "V41_FA_OUT_UC must be exactly '0' or '1', got: ", v);
    return v[0] == '1';
}

static bool v41_uc_log_enabled() {
    const char *v = std::getenv("V41_FA_UC_LOG");
    return v && v[0] == '1' && v[1] == '\0';
}

static uint8_t *ptr(const at::Tensor &tensor) {
    return static_cast<uint8_t *>(tensor.data_ptr());
}

static void dispatch(
    const at::Tensor &q,
    const at::Tensor &k,
    const at::Tensor &v,
    const at::Tensor &out,
    const at::Tensor &ws,
    int64_t pad,
    double scale,
    double out_scale,
    bool layout, int64_t mode, const at::Tensor &os,
    const at::Tensor &ms, const at::Tensor &ls,
    const at::Tensor &tile_map = at::Tensor(),
    int64_t wave_begin = 0,
    int64_t wave_end = 0,
    bool allow_span_phase = false,
    const at::Tensor &hit_buf = at::Tensor(),
    double v_shift = 0.0,
    const at::Tensor &k_bias = at::Tensor()
) {
    TORCH_CHECK(q.device().type() == c10::DeviceType::PrivateUse1, "NPU tensor required");
    c10::DeviceGuard guard(q.device());

    TORCH_CHECK(q.dim() == 4 && q.size(0) == 1 && (q.size(1)==8 || (T13_RING && q.size(1)==16)) && q.size(3) == 128);
    const int64_t seq = q.size(2);
    TORCH_CHECK(seq >= 4096 && seq <= 53248 && seq % (T13_RING ? 128 : 256) == 0);
    TORCH_CHECK(pad >= 0 && pad <= 255 && std::isfinite(scale) && scale > 0);
    TORCH_CHECK(std::isfinite(out_scale) && out_scale > 0.0, "out_scale must be finite and > 0");
    TORCH_CHECK(std::isfinite(v_shift), "v_shift must be finite");
    TORCH_CHECK(k.sizes() == q.sizes() && v.sizes() == q.sizes());
    TORCH_CHECK(q.scalar_type() == at::kBFloat16 && k.scalar_type() == at::kBFloat16);
    TORCH_CHECK(v.scalar_type()==at::kHalf);
    TORCH_CHECK(out.scalar_type() == at::kBFloat16);
    const int32_t detected = turn9::aic_count();
    TORCH_CHECK(detected == 20 || detected == 24, "unexpected AIC core count: ", detected);
    const int64_t need = (V15::required / V15::baseCores) * detected;
    TORCH_CHECK(ws.scalar_type() == at::kByte && ws.numel() >= need,
                "undersized L1d workspace for detected AIC cores: got ", ws.numel(),
                ", need ", need, " (cores=", detected, ")");
    int32_t cores = detected;
#if V132_ENABLE_TEST_CORES
    if (const char *tc = std::getenv("V132_TEST_CORES"); tc && std::strcmp(tc, "16") == 0) {
        cores = 16;
    }
#endif

    if (layout) {
        TORCH_CHECK(out.dim() == 2 && out.size(0) == seq && out.size(1) == q.size(1)*128);
    } else {
        TORCH_CHECK(out.sizes() == q.sizes());
    }

    for (const auto &tensor : {q, k, v, out, ws}) {
        TORCH_CHECK(tensor.device() == q.device() && tensor.is_contiguous());
        TORCH_CHECK(reinterpret_cast<uintptr_t>(ptr(tensor)) % 32 == 0);
    }
    for (const auto &tensor : {q, k, v}) {
        TORCH_CHECK(!out.is_alias_of(tensor));
        TORCH_CHECK(!ws.is_alias_of(tensor));
    }
    TORCH_CHECK(!out.is_alias_of(ws));

    const int32_t heads = q.size(1);
    TORCH_CHECK(mode==0 || (T13_RING && (mode==1 || mode==2)));
    if (mode) {
        TORCH_CHECK(os.dim()==2 && os.size(0)==seq && os.size(1)==heads*128);
        TORCH_CHECK(ms.dim()==2 && ms.size(0)==heads && ms.size(1)==seq && ls.sizes()==ms.sizes());
        TORCH_CHECK(os.scalar_type()==at::kFloat && ms.scalar_type()==at::kHalf && ls.scalar_type()==at::kFloat);
        for (const auto &state : {os,ms,ls}) {
            TORCH_CHECK(state.device()==q.device() && state.is_contiguous() && uintptr_t(ptr(state))%32==0);
            for (const auto &tensor : {q,k,v,out,ws}) TORCH_CHECK(!state.is_alias_of(tensor));
        }
        TORCH_CHECK(!os.is_alias_of(ms) && !os.is_alias_of(ls) && !ls.is_alias_of(ms));
    }
    uint8_t *tile_map_ptr = nullptr;
    int32_t wb_i32 = 0;
    int32_t we_i32 = 0;
    const bool seg_active = allow_span_phase || tile_map.defined() || wave_begin != 0 || wave_end != 0;
    if (seg_active) {
        TORCH_CHECK(T14_CONT_HEAD && !T13_RING && !V50_LIVE_Q && !V31_HEAD_PHASE_SWAP,
                    "run_seg/run_span requires T14_CONT_HEAD=1, T13_RING=0, V50_LIVE_Q=0, V31_HEAD_PHASE_SWAP=0");
        const int64_t blocks = seq / 128;
        const int64_t total_pairs = 4 * blocks;
        const int64_t total_waves = (total_pairs + cores - 1) / cores;
        TORCH_CHECK(wave_begin >= 0 && wave_begin < wave_end && wave_end <= total_waves,
                    "invalid wave range [", wave_begin, ", ", wave_end, ") for total_waves=", total_waves);
        if (allow_span_phase) {
            TORCH_CHECK(!tile_map.defined(), "run_span does not accept tile_map");
            TORCH_CHECK(!V21_SPLIT_READY || V49_SAFE_PROB_LOCKSTEP,
                        "run_span with V21_SPLIT_READY requires V49_SAFE_PROB_LOCKSTEP=1");
        } else {
            TORCH_CHECK(((wave_begin * blocks) % V15::kx) == 0,
                        "wave_begin must satisfy (wave_begin * blocks) % 32 == 0");
            TORCH_CHECK(wave_end == total_waves || ((wave_end * blocks) % V15::kx) == 0,
                        "wave_end must be total_waves or satisfy (wave_end * blocks) % 32 == 0");
            if (tile_map.defined()) {
                TORCH_CHECK(tile_map.device() == q.device() && tile_map.scalar_type() == at::kShort &&
                            tile_map.is_contiguous() && tile_map.dim() == 1 && tile_map.numel() == total_pairs,
                            "tile_map must be 1D contiguous int16[", total_pairs, "] on same NPU");
                TORCH_CHECK(reinterpret_cast<uintptr_t>(ptr(tile_map)) % 32 == 0, "tile_map must be 32B aligned");
                TORCH_CHECK(!out.is_alias_of(tile_map) && !ws.is_alias_of(tile_map), "tile_map aliases out/ws");
                tile_map_ptr = ptr(tile_map);
            }
        }
        wb_i32 = static_cast<int32_t>(wave_begin);
        we_i32 = static_cast<int32_t>(wave_end);
    }

    auto stream = c10_npu::getCurrentNPUStream(q.get_device()).stream();
    static std::atomic<uint64_t> g_fa_c2c_ctrl_cache[16]{};
    const int c2c_dev = static_cast<int>(q.get_device());
    uint64_t ctrl = (c2c_dev >= 0 && c2c_dev < 16) ? g_fa_c2c_ctrl_cache[c2c_dev].load(std::memory_order_acquire) : 0ULL;
    if (ctrl == 0ULL) {
        uint32_t bytes = 0;
        using GetCtrl = int (*)(uint64_t *,uint32_t *);
        static const auto getCtrl = reinterpret_cast<GetCtrl>(dlsym(RTLD_DEFAULT,"rtGetC2cCtrlAddr"));
        TORCH_CHECK(getCtrl, "rtGetC2cCtrlAddr is unavailable in the global loader scope");
        auto rc = getCtrl(&ctrl, &bytes);
        TORCH_CHECK(rc == 0 && ctrl != 0, "rtGetC2cCtrlAddr failed: ", rc);
        if (c2c_dev >= 0 && c2c_dev < 16) {
            g_fa_c2c_ctrl_cache[c2c_dev].store(ctrl, std::memory_order_release);
        }
    }

    const auto q_offset = lingbot_l1d_uc(q.get_device());
    const char *req_out_uc = nullptr;
    const bool req_o_en = v41_out_uc_enabled(&req_out_uc);
    const uint64_t o_offset = req_o_en ? q_offset : 0;
    if (v41_uc_log_enabled()) {
        static std::atomic<uint32_t> logged_mask{0u};
        const int dev_id = static_cast<int>(q.get_device());
        const uint32_t bit = (dev_id >= 0 && dev_id < 32) ? (1u << dev_id) : (1u << 31);
        if ((logged_mask.fetch_or(bit, std::memory_order_relaxed) & bit) == 0u) {
            std::fprintf(stderr,
                         "[V61_FA_UC] dev=%d cores=%d req_out_uc=%s eff_q_uc=%d eff_o_uc=%d q_off=%llu o_off=%llu\n",
                         dev_id, static_cast<int>(cores), req_out_uc,
                         q_offset != 0 ? 1 : 0, o_offset != 0 ? 1 : 0,
                         static_cast<unsigned long long>(q_offset),
                         static_cast<unsigned long long>(o_offset));
        }
    }
    TORCH_CHECK(q_offset <= UINTPTR_MAX - uintptr_t(ptr(q)) &&
                o_offset <= UINTPTR_MAX - uintptr_t(ptr(out)));
    // Capture ONLY raw pointers & scalars (NEVER capture at::Tensor by value into TaskQueue lambda!).
    uint8_t *q_ptr = reinterpret_cast<uint8_t *>(uintptr_t(ptr(q)) + q_offset);
    uint8_t *k_ptr = ptr(k);
    uint8_t *v_ptr = ptr(v);
    uint8_t *out_ptr = reinterpret_cast<uint8_t *>(uintptr_t(ptr(out)) + o_offset);
    uint8_t *ws_ptr = ptr(ws);
    uint8_t *os_ptr = mode ? ptr(os) : nullptr;
    uint8_t *ms_ptr = mode ? ptr(ms) : nullptr;
    uint8_t *ls_ptr = mode ? ptr(ls) : nullptr;
    uint8_t *hit_ptr = nullptr;
    if (hit_buf.defined()) {
        TORCH_CHECK(V73_HIT_PROBE == 1, "hit_buf requires V73_HIT_PROBE=1 arm");
        TORCH_CHECK(hit_buf.device() == q.device() && hit_buf.scalar_type() == at::kFloat &&
                    hit_buf.is_contiguous() && hit_buf.numel() >= static_cast<int64_t>(cores) * 2 * 8,
                    "hit_buf must be contiguous float32[>= 2*cores*8] on same NPU");
        TORCH_CHECK(reinterpret_cast<uintptr_t>(ptr(hit_buf)) % 32 == 0, "hit_buf must be 32B aligned");
        hit_ptr = ptr(hit_buf);
    }
    uint8_t *beta_ptr = nullptr;
    if (k_bias.defined() && k_bias.numel() > 0) {
        TORCH_CHECK(V108_BT_BIAS == 1, "k_bias requires V108_BT_BIAS=1 arm");
        TORCH_CHECK(k_bias.device() == q.device() && k_bias.scalar_type() == at::kFloat && k_bias.is_contiguous(),
                    "k_bias must be contiguous FP32 on same NPU");
        TORCH_CHECK(
            (k_bias.dim() == 3 && k_bias.size(0) == 1 && k_bias.size(1) == heads && k_bias.size(2) == seq) ||
                (k_bias.dim() == 2 && k_bias.size(0) == heads && k_bias.size(1) == seq),
            "k_bias must have shape [1, heads, seq] or [heads, seq]");
        TORCH_CHECK(reinterpret_cast<uintptr_t>(ptr(k_bias)) % 32 == 0, "k_bias must be 32B aligned");
        TORCH_CHECK(!out.is_alias_of(k_bias) && !ws.is_alias_of(k_bias), "k_bias aliases out/ws");
        beta_ptr = ptr(k_bias);
    }
    const int32_t seq_i32 = static_cast<int32_t>(seq);
    const int32_t pad_i32 = static_cast<int32_t>(pad);
    const float scale_f = static_cast<float>(scale);
    const float out_scale_f = static_cast<float>(out_scale);
    const float out_bias_f = (v_shift == 0.0) ? 0.0f : static_cast<float>(-out_scale * v_shift);
    const int32_t layout_i32 = static_cast<int32_t>(layout);
    const int32_t mode_i32 = static_cast<int32_t>(mode);
#if V132_DUAL_KERNEL_DISPATCH
    const bool use_p20_24 = (cores == 24) && !seg_active && (seq >= 8192);
#if V132_ENABLE_TEST_CORES
    const bool use_p20_16 = (cores == 16) && !seg_active && (seq >= 8192);
#else
    const bool use_p20_16 = false;
#endif
    auto launch = [stream, ctrl, q_ptr, k_ptr, v_ptr, out_ptr, ws_ptr,
                   seq_i32, pad_i32, scale_f, out_scale_f, out_bias_f, layout_i32,
                   cores, heads, mode_i32, os_ptr, ms_ptr, ls_ptr,
                   tile_map_ptr, wb_i32, we_i32, hit_ptr, beta_ptr,
                   use_p20_24, use_p20_16]() -> int {
        if (use_p20_24) {
            v15_l1d_p20_24c_launch(
                stream, ctrl, q_ptr, k_ptr, v_ptr, out_ptr, ws_ptr,
                seq_i32, pad_i32, scale_f, out_scale_f,
                layout_i32, cores, heads, mode_i32,
                os_ptr, ms_ptr, ls_ptr,
                tile_map_ptr, wb_i32, we_i32, hit_ptr,
                out_bias_f, beta_ptr
            );
#if V132_ENABLE_TEST_CORES
        } else if (use_p20_16) {
            v15_l1d_p20_16c_launch(
                stream, ctrl, q_ptr, k_ptr, v_ptr, out_ptr, ws_ptr,
                seq_i32, pad_i32, scale_f, out_scale_f,
                layout_i32, cores, heads, mode_i32,
                os_ptr, ms_ptr, ls_ptr,
                tile_map_ptr, wb_i32, we_i32, hit_ptr,
                out_bias_f, beta_ptr
            );
#else
            (void)use_p20_16;
#endif
        } else {
            v15_l1d_launch(
                stream, ctrl, q_ptr, k_ptr, v_ptr, out_ptr, ws_ptr,
                seq_i32, pad_i32, scale_f, out_scale_f,
                layout_i32, cores, heads, mode_i32,
                os_ptr, ms_ptr, ls_ptr,
                tile_map_ptr, wb_i32, we_i32, hit_ptr,
                out_bias_f, beta_ptr
            );
        }
        return 0;
    };
#else
    auto launch = [stream, ctrl, q_ptr, k_ptr, v_ptr, out_ptr, ws_ptr,
                   seq_i32, pad_i32, scale_f, out_scale_f, out_bias_f, layout_i32,
                   cores, heads, mode_i32, os_ptr, ms_ptr, ls_ptr,
                   tile_map_ptr, wb_i32, we_i32, hit_ptr, beta_ptr]() -> int {
        v15_l1d_launch(
            stream, ctrl, q_ptr, k_ptr, v_ptr, out_ptr, ws_ptr,
            seq_i32, pad_i32, scale_f, out_scale_f,
            layout_i32, cores, heads, mode_i32,
            os_ptr, ms_ptr, ls_ptr,
            tile_map_ptr, wb_i32, we_i32, hit_ptr,
            out_bias_f, beta_ptr
        );
        return 0;
    };
#endif

    at_npu::native::OpCommand::RunOpApi("LingBotV15LaserL1d", launch);
}

static void run_l1d(const at::Tensor &q,const at::Tensor &k,const at::Tensor &v,
                    const at::Tensor &out,const at::Tensor &ws,int64_t pad,
                    double scale,double output,bool layout) {
    dispatch(q,k,v,out,ws,pad,scale,output,layout,0,{},{},{});
}

static void run_l1d_seg(const at::Tensor &q,const at::Tensor &k,const at::Tensor &v,
                        const at::Tensor &out,const at::Tensor &ws,int64_t pad,
                        double scale,double output,bool layout,
                        const at::Tensor &tile_map,int64_t wave_begin,int64_t wave_end) {
    dispatch(q,k,v,out,ws,pad,scale,output,layout,0,{},{},{},tile_map,wave_begin,wave_end,false);
}

static void run_l1d_span(const at::Tensor &q,const at::Tensor &k,const at::Tensor &v,
                         const at::Tensor &out,const at::Tensor &ws,int64_t pad,
                         double scale,double output,bool layout,
                         int64_t wave_begin,int64_t wave_end) {
    dispatch(q,k,v,out,ws,pad,scale,output,layout,0,{},{},{},at::Tensor(),wave_begin,wave_end,true);
}

static void run_l1d_affine(const at::Tensor &q,const at::Tensor &k,const at::Tensor &v,
                           const at::Tensor &out,const at::Tensor &ws,int64_t pad,
                           double scale,double output,bool layout,double v_shift) {
    dispatch(q,k,v,out,ws,pad,scale,output,layout,0,{},{},{},at::Tensor(),0,0,false,at::Tensor(),v_shift);
}

static void run_l1d_seg_affine(const at::Tensor &q,const at::Tensor &k,const at::Tensor &v,
                               const at::Tensor &out,const at::Tensor &ws,int64_t pad,
                               double scale,double output,bool layout,
                               const at::Tensor &tile_map,int64_t wave_begin,int64_t wave_end,
                               double v_shift) {
    dispatch(q,k,v,out,ws,pad,scale,output,layout,0,{},{},{},tile_map,wave_begin,wave_end,false,at::Tensor(),v_shift);
}

static void run_l1d_span_affine(const at::Tensor &q,const at::Tensor &k,const at::Tensor &v,
                                const at::Tensor &out,const at::Tensor &ws,int64_t pad,
                                double scale,double output,bool layout,
                                int64_t wave_begin,int64_t wave_end,double v_shift) {
    dispatch(q,k,v,out,ws,pad,scale,output,layout,0,{},{},{},at::Tensor(),wave_begin,wave_end,true,at::Tensor(),v_shift);
}

static void run_l1d_bt(const at::Tensor &q,const at::Tensor &k,const at::Tensor &v,
                       const at::Tensor &out,const at::Tensor &ws,int64_t pad,
                       double scale,double output,bool layout,double v_shift,
                       const at::Tensor &k_bias) {
    dispatch(q,k,v,out,ws,pad,scale,output,layout,0,{},{},{},at::Tensor(),0,0,false,at::Tensor(),v_shift,k_bias);
}

static void run_l1d_seg_bt(const at::Tensor &q,const at::Tensor &k,const at::Tensor &v,
                           const at::Tensor &out,const at::Tensor &ws,int64_t pad,
                           double scale,double output,bool layout,
                           const at::Tensor &tile_map,int64_t wave_begin,int64_t wave_end,
                           double v_shift,const at::Tensor &k_bias) {
    dispatch(q,k,v,out,ws,pad,scale,output,layout,0,{},{},{},tile_map,wave_begin,wave_end,false,at::Tensor(),v_shift,k_bias);
}

static void run_l1d_span_bt(const at::Tensor &q,const at::Tensor &k,const at::Tensor &v,
                            const at::Tensor &out,const at::Tensor &ws,int64_t pad,
                            double scale,double output,bool layout,
                            int64_t wave_begin,int64_t wave_end,double v_shift,
                            const at::Tensor &k_bias) {
    dispatch(q,k,v,out,ws,pad,scale,output,layout,0,{},{},{},at::Tensor(),wave_begin,wave_end,true,at::Tensor(),v_shift,k_bias);
}

static int64_t ws_bytes_l1d(int64_t cores) {
    return lingbot_l1d_ws_bytes(static_cast<int>(cores));
}

#if V73_HIT_PROBE
static void run_l1d_probe_hits(const at::Tensor &q,const at::Tensor &k,const at::Tensor &v,
                               const at::Tensor &out,const at::Tensor &ws,int64_t pad,
                               double scale,double output,bool layout,
                               const at::Tensor &hit_buf) {
    dispatch(q,k,v,out,ws,pad,scale,output,layout,0,{},{},{},at::Tensor(),0,0,false,hit_buf);
}
static void run_l1d_bt_probe_hits(const at::Tensor &q,const at::Tensor &k,const at::Tensor &v,
                                  const at::Tensor &out,const at::Tensor &ws,int64_t pad,
                                  double scale,double output,bool layout,double v_shift,
                                  const at::Tensor &k_bias,const at::Tensor &hit_buf) {
    dispatch(q,k,v,out,ws,pad,scale,output,layout,0,{},{},{},at::Tensor(),0,0,false,hit_buf,v_shift,k_bias);
}
#endif

TORCH_LIBRARY(lingbot_l1d, m) {
#if T13_RING
    m.def("stateful(Tensor q, Tensor k, Tensor v, Tensor(a!) out, Tensor(b!) ws, "
          "int kv_pad, float scale, float out_scale, bool layout, int pass_mode, "
          "Tensor(c!) o_state, Tensor(d!) m_state, Tensor(e!) l_state) -> ()");
#endif
    m.def(
        "run(Tensor q, Tensor k, Tensor v, "
        "Tensor(a!) out, Tensor(b!) ws, "
        "int pad, float scale, "
        "float out_scale, bool layout) -> ()"
    );
    m.def(
        "run_seg(Tensor q, Tensor k, Tensor v, "
        "Tensor(a!) out, Tensor(b!) ws, "
        "int pad, float scale, float out_scale, bool layout, "
        "Tensor tile_map, int wave_begin, int wave_end) -> ()"
    );
    m.def(
        "run_span(Tensor q, Tensor k, Tensor v, "
        "Tensor(a!) out, Tensor(b!) ws, "
        "int pad, float scale, float out_scale, bool layout, "
        "int wave_begin, int wave_end) -> ()"
    );
    m.def(
        "run_affine(Tensor q, Tensor k, Tensor v, "
        "Tensor(a!) out, Tensor(b!) ws, "
        "int pad, float scale, float out_scale, bool layout, "
        "float v_shift) -> ()"
    );
    m.def(
        "run_seg_affine(Tensor q, Tensor k, Tensor v, "
        "Tensor(a!) out, Tensor(b!) ws, "
        "int pad, float scale, float out_scale, bool layout, "
        "Tensor tile_map, int wave_begin, int wave_end, "
        "float v_shift) -> ()"
    );
    m.def(
        "run_span_affine(Tensor q, Tensor k, Tensor v, "
        "Tensor(a!) out, Tensor(b!) ws, "
        "int pad, float scale, float out_scale, bool layout, "
        "int wave_begin, int wave_end, float v_shift) -> ()"
    );
    m.def(
        "run_bt(Tensor q, Tensor k, Tensor v, "
        "Tensor(a!) out, Tensor(b!) ws, "
        "int pad, float scale, float out_scale, bool layout, "
        "float v_shift, Tensor k_bias) -> ()"
    );
    m.def(
        "run_seg_bt(Tensor q, Tensor k, Tensor v, "
        "Tensor(a!) out, Tensor(b!) ws, "
        "int pad, float scale, float out_scale, bool layout, "
        "Tensor tile_map, int wave_begin, int wave_end, "
        "float v_shift, Tensor k_bias) -> ()"
    );
    m.def(
        "run_span_bt(Tensor q, Tensor k, Tensor v, "
        "Tensor(a!) out, Tensor(b!) ws, "
        "int pad, float scale, float out_scale, bool layout, "
        "int wave_begin, int wave_end, float v_shift, Tensor k_bias) -> ()"
    );
    m.def("ws_bytes(int cores) -> int");
#if V73_HIT_PROBE
    m.def(
        "run_probe_hits(Tensor q, Tensor k, Tensor v, "
        "Tensor(a!) out, Tensor(b!) ws, "
        "int pad, float scale, float out_scale, bool layout, "
        "Tensor(c!) hit_buf) -> ()"
    );
    m.def(
        "run_bt_probe_hits(Tensor q, Tensor k, Tensor v, "
        "Tensor(a!) out, Tensor(b!) ws, "
        "int pad, float scale, float out_scale, bool layout, "
        "float v_shift, Tensor k_bias, Tensor(c!) hit_buf) -> ()"
    );
#endif
}

TORCH_LIBRARY_IMPL(lingbot_l1d, PrivateUse1, m) {
#if T13_RING
    m.impl("stateful", TORCH_FN(dispatch));
#endif
    m.impl("run", TORCH_FN(run_l1d));
    m.impl("run_seg", TORCH_FN(run_l1d_seg));
    m.impl("run_span", TORCH_FN(run_l1d_span));
    m.impl("run_affine", TORCH_FN(run_l1d_affine));
    m.impl("run_seg_affine", TORCH_FN(run_l1d_seg_affine));
    m.impl("run_span_affine", TORCH_FN(run_l1d_span_affine));
    m.impl("run_bt", TORCH_FN(run_l1d_bt));
    m.impl("run_seg_bt", TORCH_FN(run_l1d_seg_bt));
    m.impl("run_span_bt", TORCH_FN(run_l1d_span_bt));
#if V73_HIT_PROBE
    m.impl("run_probe_hits", TORCH_FN(run_l1d_probe_hits));
    m.impl("run_bt_probe_hits", TORCH_FN(run_l1d_bt_probe_hits));
#endif
}

TORCH_LIBRARY_IMPL(lingbot_l1d, CatchAll, m) {
    m.impl("ws_bytes", TORCH_FN(ws_bytes_l1d));
}

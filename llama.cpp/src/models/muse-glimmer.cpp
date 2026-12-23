#include "models.h"
#include "llama-continual.h"

void llama_model_muse_glimmer::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,    hparams.n_swa);
    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     hparams.f_final_logit_softcapping, false);
    ml.get_key(LLM_KV_LOGIT_SCALE,                 hparams.f_logit_scale);

    hparams.rope_freq_base_train_swa = hparams.rope_freq_base_train;
    ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA, hparams.rope_freq_base_train_swa, false);

    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    load_swa_pattern(ml, 4);
    hparams.rope_pattern = hparams.is_swa_impl;

    switch (hparams.n_layer()) {
        case 52: type = LLM_TYPE_30B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_muse_glimmer::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,  "weight"), {n_embd, n_vocab}, 0);
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, 0);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        // Pre/post-attention norms (Muse Glimmer's `weight + 1` applied at conversion time).
        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", i), {n_embd}, 0);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", i), {n_embd}, 0);

        // Q/K/V/O projections (optional fused attn_qkv packing [wq; wqkv_gate; wk] in one IQ2_XS tensor).
        const int64_t n_embd_q = n_embd_head_k * n_head;
        layer.wqkv = create_tensor(tn(LLM_TENSOR_ATTN_QKV, "weight", i), {n_embd, 2 * n_embd_q + n_embd_k_gqa}, TENSOR_NOT_REQUIRED);
        if (layer.wqkv) {
            layer.wv = create_tensor(tn(LLM_TENSOR_ATTN_V, "weight", i), {n_embd, n_embd_v_gqa}, 0);
        } else {
            create_tensor_qkv(layer, i, n_embd, n_embd_q, n_embd_k_gqa, n_embd_v_gqa, 0);
            layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", i), {n_embd, n_embd_q}, 0);
        }
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_q, n_embd}, 0);

        // QK-norm. Weights are synthesized at conversion time to absorb `qk_scale_factor` (attn_k_norm is optional identity ones).
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd_head_k}, 0);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd_head_k}, TENSOR_NOT_REQUIRED);

        // Pre/post-FFN norms (FFN_PRE_NORM is aliased to LLM_TENSOR_FFN_NORM).
        layer.ffn_norm      = create_tensor(tn(LLM_TENSOR_FFN_NORM,      "weight", i), {n_embd}, 0);
        layer.ffn_post_norm = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM, "weight", i), {n_embd}, 0);

        // Dense FFN (optional fused ffn_up packing [ffn_gate; ffn_up] when ffn_gate is omitted; supports per-layer n_ff).
        const int64_t n_ff_i = hparams.n_ff(i);
        layer.ffn_gate   = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd, n_ff_i}, TENSOR_NOT_REQUIRED);
        layer.ffn_down   = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff_i, n_embd}, 0);
        layer.ffn_down_b = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "bias",   i), {n_embd}, TENSOR_NOT_REQUIRED);
        if (layer.ffn_gate) {
            layer.ffn_up = create_tensor(tn(LLM_TENSOR_FFN_UP, "weight", i), {n_embd, n_ff_i}, 0);
        } else {
            layer.ffn_up = create_tensor(tn(LLM_TENSOR_FFN_UP, "weight", i), {n_embd, 2 * n_ff_i}, 0);
        }
    }
}

llama_model_muse_glimmer::graph::graph(const llm_graph_params & params)
    : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // Different to f_norm_rms_eps for post-attn / post-FFN norms
    const float post_norm_eps = 1e-8f;

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);
    inpL = build_norm(inpL, nullptr, nullptr, LLM_NORM_RMS, -1);
    cb(inpL, "embd_norm", -1);

    ggml_tensor * inp_pos = build_inp_pos();
    auto * inp_attn = build_attn_inp_kv_iswa();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const float kq_scale = 1.0f / sqrtf(float(n_embd_head));

    for (int il = 0; il < n_layer; ++il) {
        // expose per-layer residual for speculative drafts (see LLM_KV_TARGET_LAYERS).
        res->t_layer_inp[il] = inpL;

        ggml_tensor * inpSA = inpL;

        // pre-attention norm (weight+1 folded at conversion time)
        cur = build_norm(inpL, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // self-attention: attention output gate around SDPA (afmoe.cpp:147-191)
        {
            ggml_tensor * attn_inp = cur;  // save input for gate computation
            ggml_tensor * Qcur = nullptr;
            ggml_tensor * Kcur = nullptr;
            ggml_tensor * Vcur = nullptr;
            ggml_tensor * gate = nullptr;

            if (model.layers[il].wqkv) {
                // Fused [wq; wqkv_gate; wk] in one IQ2_XS matmul
                const int64_t n_embd_q = n_embd_head * n_head;
                ggml_tensor * qgk = build_lora_mm(model.layers[il].wqkv, cur);
                cb(qgk, "attn_qgk", il);

                Qcur = ggml_view_3d(ctx0, qgk, n_embd_head, n_head, n_tokens,
                        ggml_row_size(qgk->type, n_embd_head), qgk->nb[1], 0);
                gate = ggml_view_2d(ctx0, qgk, n_embd_q, n_tokens,
                        qgk->nb[1], ggml_row_size(qgk->type, n_embd_q));
                Kcur = ggml_view_3d(ctx0, qgk, n_embd_head, n_head_kv, n_tokens,
                        ggml_row_size(qgk->type, n_embd_head), qgk->nb[1],
                        ggml_row_size(qgk->type, 2 * n_embd_q));

                Vcur = build_lora_mm(model.layers[il].wv, cur);
                Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);
                cb(Vcur, "Vcur", il);
            } else {
                if (il < n_layer - 1 || !inp_out_ids) {
                    gate = build_lora_mm(model.layers[il].wqkv_gate, attn_inp);
                    cb(gate, "attn_gate_proj", il);
                }
                auto [q, k, v] = build_qkv(model.layers[il], cur,
                        n_embd_head, n_head, n_head_kv, il);
                Qcur = q; Kcur = k; Vcur = v;
            }

            // QK-norm. attn_q_norm weight was synthesized at conversion to broadcast
            // qk_scale_factor across head_dim; attn_k_norm is identity (ones).
            Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, NULL, LLM_NORM_RMS, il);
            Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, NULL, LLM_NORM_RMS, il);
            cb(Qcur, "Qcur_normed", il);
            cb(Kcur, "Kcur_normed", il);

            Qcur = build_rope(Qcur, inp_pos, il);
            cb(Qcur, "Qcur_rope", il);

            Kcur = build_rope(Kcur, inp_pos, il);
            cb(Kcur, "Kcur_rope", il);

            // SDPA. wo is deferred; the gate goes between attn_out and o_proj.
            cur = build_attn(inp_attn,
                    NULL, NULL,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
            cb(cur, "attn_out", il);

            if (il == n_layer - 1 && inp_out_ids) {
                cur      = ggml_get_rows(ctx0, cur,      inp_out_ids);
                attn_inp = ggml_get_rows(ctx0, attn_inp, inp_out_ids);
                inpSA    = ggml_get_rows(ctx0, inpSA,    inp_out_ids);
                if (model.layers[il].wqkv) {
                    gate = ggml_get_rows(ctx0, ggml_cont(ctx0, gate), inp_out_ids);
                } else {
                    gate = build_lora_mm(model.layers[il].wqkv_gate, attn_inp);
                    cb(gate, "attn_gate_proj", il);
                }
            }

            gate = ggml_sigmoid(ctx0, gate);
            cb(gate, "attn_gate_sig", il);
            cur = ggml_mul(ctx0, cur, gate);
            cb(cur, "attn_gated", il);

            cur = build_lora_mm(model.layers[il].wo, cur);
            cb(cur, "attn_o_proj", il);
        }

        cur = ggml_rms_norm(ctx0, cur, post_norm_eps);
        cur = ggml_mul(ctx0, cur, model.layers[il].attn_post_norm);
        cb(cur, "attn_post_norm", il);

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        // pre-FFN norm
        cur = build_norm(ffn_inp, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        // SwiGLU dense FFN (fused [gate; up] when ffn_gate is null)
        if (!model.layers[il].ffn_gate) {
            cur = build_lora_mm(model.layers[il].ffn_up, cur);
            cb(cur, "ffn_gate_up", il);
            cur = ggml_swiglu(ctx0, cur);
            cb(cur, "ffn_swiglu", il);
            cur = build_lora_mm(model.layers[il].ffn_down, cur);
            if (model.layers[il].ffn_down_b) {
                cur = ggml_add(ctx0, cur, model.layers[il].ffn_down_b);
            }
        } else {
            cur = build_ffn(cur,
                    model.layers[il].ffn_up,   NULL,
                    model.layers[il].ffn_gate, NULL,
                    model.layers[il].ffn_down, model.layers[il].ffn_down_b,
                    NULL,
                    LLM_FFN_SILU, LLM_FFN_PAR, il);
        }
        cb(cur, "ffn_out", il);

        cur = ggml_rms_norm(ctx0, cur, post_norm_eps);
        cur = ggml_mul(ctx0, cur, model.layers[il].ffn_post_norm);
        cb(cur, "ffn_post_norm", il);

        cur = ggml_add(ctx0, cur, ffn_inp);
        cur = build_cvec(cur, il);
        if (cl_state && cl_enabled) {
            const int32_t cl_k = cl_state->layer_slot(il);
            if (cl_k >= 0) {
                if (cl_capture) {
                    if (res->t_cl_inp.size() < cl_state->adapters.size()) {
                        res->t_cl_inp.resize(cl_state->adapters.size(), nullptr);
                    }
                    res->t_cl_inp[cl_k] = cur;
                }
                const auto & ad = cl_state->adapters[cl_k];
                ggml_tensor * h_a = ggml_mul_mat(ctx0, ad.A_dev, cur);
                h_a = ggml_silu(ctx0, h_a);
                ggml_tensor * h_b = ggml_mul_mat(ctx0, ad.B_dev, h_a);
                cur = ggml_add(ctx0, cur, h_b);
            }
        }
        cb(cur, "l_out", il);

        inpL = cur;
    }

    cur = inpL;

    // final norm
    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    if (cl_state && cl_enabled) {
        const int32_t cl_k = cl_state->res_mem_slot();
        if (cl_k >= 0) {
            if (cl_capture) {
                if (res->t_cl_inp.size() < cl_state->adapters.size()) {
                    res->t_cl_inp.resize(cl_state->adapters.size(), nullptr);
                }
                res->t_cl_inp[cl_k] = cur;
            }
            const auto & ad = cl_state->adapters[cl_k];
            ggml_tensor * h_a = ggml_mul_mat(ctx0, ad.A_dev, cur);
            h_a = ggml_silu(ctx0, h_a);
            ggml_tensor * h_b = ggml_mul_mat(ctx0, ad.B_dev, h_a);
            cur = ggml_add(ctx0, cur, h_b);
        }
        // Fixed-address GPU episodic associative memory (CUDA-graph safe; zeroed when disabled)
        if (cl_state->ep_keys_dev && cl_state->ep_vals_dev) {
            ggml_tensor * h_norm   = ggml_l2_norm(ctx0, cur, 1e-6f);
            ggml_tensor * sim      = ggml_mul_mat(ctx0, cl_state->ep_keys_dev, h_norm);
            ggml_tensor * w        = ggml_relu(ctx0, ggml_scale_bias(ctx0, sim, 1.0f, -llama_continual_state::EP_GPU_SIM_THRESHOLD));
            ggml_tensor * delta_ep = ggml_mul_mat(ctx0, cl_state->ep_vals_dev, w);
            cur = ggml_add(ctx0, cur, delta_ep);
        }
    }
    res->t_embd = cur;

    // lm_head, followed by output multiplier + tanh softcap (combined pre-scale so ggml_cuda_op_softcap fuses all 4 ops)
    cur = build_lora_mm(model.output, cur);
    if (hparams.f_final_logit_softcapping) {
        cur = ggml_scale(ctx0, cur, hparams.f_logit_scale / hparams.f_final_logit_softcapping);
        cur = ggml_tanh(ctx0, cur);
        cur = ggml_scale(ctx0, cur, hparams.f_final_logit_softcapping);
    } else if (hparams.f_logit_scale != 1.0f) {
        cur = ggml_scale(ctx0, cur, hparams.f_logit_scale);
    }

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

std::unique_ptr<llm_graph_context> llama_model_muse_glimmer::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

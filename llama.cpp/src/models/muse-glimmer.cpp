#include "models.h"

#include "../llama-kv-cache-iswa.h"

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

    // optional QSA heads on the global layers (KVQSA)
    if (ml.get_key_or_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS, hparams.dsv4_compress_ratios, hparams.n_layer_all, false)) {
        ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
        ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
        ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);

        for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
            const uint32_t r = hparams.dsv4_compress_ratios[il];
            if (r == 0) {
                continue;
            }
            if (r < 2 || hparams.is_swa(il) || (hparams.indexer_kpool != 0 && r != hparams.indexer_kpool)) {
                throw std::runtime_error(format("QSA needs one compress ratio above 1 on global layers, layer %u has %u", il, r));
            }
            hparams.indexer_kpool = r;
        }
        if (hparams.indexer_kpool > 0 && (hparams.indexer_n_head == 0 || hparams.indexer_head_size == 0)) {
            throw std::runtime_error("QSA needs the head count and the key length of the indexer");
        }
    }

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

        if (hparams.dsv4_compress_ratios[i] > 0) {
            const int64_t n_embd_idx = hparams.indexer_head_size;
            layer.index_q_proj = create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", i), {n_embd, n_embd_idx*hparams.indexer_n_head}, 0);
            layer.index_k_proj = create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", i), {n_embd, n_embd_idx}, 0);
            layer.index_q_norm = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM, "weight", i), {n_embd_idx}, 0);
            layer.index_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", i), {n_embd_idx}, 0);
        }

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

// the QSA selection, shared by the global layers, see llama_kv_qsa
class llama_model_muse_glimmer::llm_graph_input_qsa : public llm_graph_input_i {
public:
    llm_graph_input_qsa(const llama_kv_cache_iswa_context * mctx, bool causal) : mctx(mctx), causal(causal) {}

    void set_input(const llama_ubatch * ubatch) override {
        mctx->set_input_qsa(*ubatch, causal, raw_rows, pool_rows, pool_idxs, pool_mask, new_idxs, new_rows, near_rows, near_mask);
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_kv_cache_iswa_context *>(params.mctx);

        const auto * plan = mctx->get_qsa_plan();

        return plan &&
            n_tokens         == params.ubatch.n_tokens &&
            n_kv             == mctx->get_base()->get_n_kv() &&
            n_group          == plan->n_group &&
            pool_rows->ne[0] == plan->n_pool &&
            new_rows->ne[0]  == plan->n_new &&
            near_rows->ne[0] == plan->n_near &&
            causal           == params.cparams.causal_attn;
    }

    ggml_tensor * raw_rows  = nullptr; // I64 [n_tokens]          index row of the raw key
    ggml_tensor * pool_rows = nullptr; // I32 [n_pool]            index row of the pooled key
    ggml_tensor * pool_idxs = nullptr; // I32 [kpool, n_pool]     cells of the pool
    ggml_tensor * pool_mask = nullptr; // F16 [n_pool, n_tokens]
    ggml_tensor * new_idxs  = nullptr; // I32 [kpool*n_new]       index rows of the raw keys of the pools to compute
    ggml_tensor * new_rows  = nullptr; // I64 [n_new]             index rows of these pools
    ggml_tensor * near_rows = nullptr; // I32 [n_near, n_lists]
    ggml_tensor * near_mask = nullptr; // F16 [n_near, n_lists*n_group]

    const llama_kv_cache_iswa_context * mctx;
    const bool causal;

    uint32_t n_tokens = 0;
    uint32_t n_group  = 0;
    uint32_t n_kv     = 0;
};

llama_model_muse_glimmer::llm_graph_input_qsa * llama_model_muse_glimmer::graph::build_inp_qsa() {
    const auto * mctx_cur = static_cast<const llama_kv_cache_iswa_context *>(mctx);
    if (!mctx_cur->get_qsa() || !cparams.flash_attn || !cparams.fused_kv_rows) {
        return nullptr;
    }

    const auto plan_max = mctx_cur->get_qsa_max(ubatch);
    const auto & plan   = mctx_cur->get_qsa_plan() ? *mctx_cur->get_qsa_plan() : plan_max;

    const int64_t kpool   = hparams.indexer_kpool;
    const int64_t n_lists = (n_tokens + plan.n_group - 1)/plan.n_group;

    auto inp = std::make_unique<llm_graph_input_qsa>(mctx_cur, cparams.causal_attn);

    inp->raw_rows  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_tokens);
    inp->pool_rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, plan.n_pool);
    inp->pool_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, plan.n_pool);
    inp->pool_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, plan.n_pool, n_tokens);
    inp->new_idxs  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, kpool*plan.n_new);
    inp->new_rows  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, plan.n_new);
    inp->near_rows = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, plan.n_near, n_lists);
    inp->near_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, plan.n_near, n_lists*plan.n_group);
    for (ggml_tensor * t : { inp->raw_rows, inp->pool_rows, inp->pool_idxs, inp->pool_mask, inp->new_idxs, inp->new_rows, inp->near_rows, inp->near_mask }) {
        ggml_set_input(t);
    }

    inp->n_tokens = n_tokens;
    inp->n_group  = plan.n_group;
    inp->n_kv     = mctx_cur->get_base()->get_n_kv();

    return (llm_graph_input_qsa *) res->add_input(std::move(inp));
}

ggml_tensor * llama_model_muse_glimmer::graph::build_attn_qsa(
        llm_graph_input_attn_kv_iswa * inp_attn,
        llm_graph_input_qsa *          inp,
        ggml_tensor *                  cur,
        ggml_tensor *                  q_cur,
        ggml_tensor *                  k_cur,
        ggml_tensor *                  v_cur,
        float                          kq_scale,
        int                            il) {
    const auto & layer = model.layers[il];
    const auto * qsa   = inp->mctx->get_qsa();

    const int64_t n_embd_idx = hparams.indexer_head_size;
    const int64_t n_head_idx = hparams.indexer_n_head;
    const int64_t kpool      = hparams.indexer_kpool;
    const int64_t n_pool     = inp->pool_rows->ne[0];
    const int64_t n_new      = inp->new_rows->ne[0];
    const int64_t n_group    = inp->n_group;
    const int64_t n_lists    = inp->near_rows->ne[1];

    // store the raw keys of the ubatch. no pool of this ubatch reads them
    ggml_tensor * keys  = qsa->get_keys(ctx0, il);
    ggml_tensor * k_raw = build_lora_mm(layer.index_k_proj, cur);
    cb(k_raw, "indexer_k_raw", il);
    ggml_build_forward_expand(gf, ggml_set_rows(ctx0, keys, k_raw, inp->raw_rows));

    // a pooled key is the normed mean of the raw keys
    ggml_tensor * rows = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, keys, inp->new_idxs), n_embd_idx, kpool, n_new);
    ggml_tensor * k_new = nullptr;
    for (int64_t i = 0; i < kpool; ++i) {
        ggml_tensor * member = ggml_view_2d(ctx0, rows, n_embd_idx, n_new, rows->nb[2], i*rows->nb[1]);
        k_new = k_new ? ggml_add(ctx0, k_new, member) : ggml_cont(ctx0, member);
    }
    k_new = ggml_scale(ctx0, k_new, 1.0f/kpool);
    k_new = build_norm(k_new, layer.index_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(k_new, "indexer_k_new", il);

    ggml_build_forward_expand(gf, ggml_set_rows(ctx0, keys, k_new, inp->new_rows));

    ggml_tensor * k = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, keys, inp->pool_rows), n_embd_idx, 1, n_pool);
    cb(k, "indexer_k", il);

    ggml_tensor * q = build_lora_mm(layer.index_q_proj, cur);
    q = ggml_reshape_3d(ctx0, q, n_embd_idx, n_head_idx, n_tokens);
    q = build_norm(q, layer.index_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(q, "indexer_q", il);

    // the score is the sum of the rectified head scores, its scale does not change the order
    ggml_tensor * weights = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_head_idx, n_tokens), 1.0f/sqrtf(float(n_embd_idx)));
    ggml_tensor * score   = ggml_lightning_indexer(ctx0, q, k, weights, inp->pool_mask); // [n_pool, n_tokens]
    cb(score, "indexer_score", il);

    const int64_t n_top = std::min<int64_t>(n_pool, qsa->get_top_k()/kpool);
    ggml_tensor * top_k = ggml_top_k(ctx0, score, n_top);
    cb(top_k, "indexer_top_k", il);

    // the cells of the best pools, then the near cells
    const int64_t n_far = GGML_PAD(std::min(n_pool, n_group*n_top)*kpool, 256);
    ggml_tensor * far_rows = qsa_top_k_rows(ctx0, top_k, score, inp->pool_idxs, nullptr, inp->n_kv, n_far, n_group, GGML_TYPE_I32);
    ggml_tensor * far_mask = qsa_top_k_rows(ctx0, top_k, score, inp->pool_idxs, nullptr, inp->n_kv, n_far, n_group, GGML_TYPE_F16);
    cb(far_rows, "indexer_far_rows", il);
    cb(far_mask, "indexer_far_mask", il);
    res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN_KV_ROWS, far_rows, il});
    res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN_KV_ROWS, far_mask, il});

    // free the scores before the lists are joined, else the lists end up behind them and the attention cannot reuse that memory
    ggml_build_forward_expand(gf, far_rows);
    ggml_build_forward_expand(gf, far_mask);

    ggml_tensor * kv_rows = ggml_concat(ctx0, far_rows, inp->near_rows, 0);
    ggml_tensor * kq_mask = ggml_concat(ctx0, far_mask, inp->near_mask, 0);
    kq_mask = ggml_reshape_4d(ctx0, kq_mask, kq_mask->ne[0], n_group, 1, n_lists);

    // the padding queries see no cells and are dropped
    q_cur = ggml_pad(ctx0, q_cur, 0, 0, n_group*n_lists - n_tokens, 0);
    cur = build_attn_rows(inp_attn, q_cur, k_cur, v_cur, kq_mask, kv_rows, kq_scale, il);
    return ggml_view_2d(ctx0, cur, cur->ne[0], n_tokens, cur->nb[1], 0);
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
    auto * inp_qsa  = build_inp_qsa();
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
            if (inp_qsa && hparams.dsv4_compress_ratios[il] > 0) {
                cur = build_attn_qsa(inp_attn, inp_qsa, attn_inp, Qcur, Kcur, Vcur, kq_scale, il);
            } else {
                cur = build_attn(inp_attn,
                        NULL, NULL,
                        Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
            }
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
        cb(cur, "l_out", il);

        inpL = cur;
    }

    cur = inpL;

    // final norm
    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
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

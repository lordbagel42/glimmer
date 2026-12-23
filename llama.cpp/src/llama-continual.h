#pragma once

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstdint>
#include <vector>

struct llama_context;
struct llama_model;
class llm_graph_result;

// Internal continual-learning adapter state owned by llama_context.
// All GPU weight tensors (A_dev, B_dev) are allocated ONCE in a dedicated
// ggml_backend_buffer_t at fixed device addresses so CUDA graphs never break.
struct llama_cl_adapter {
    int32_t layer_idx = -1; // transformer layer index, or -1 for post-output_norm res_mem
    int32_t rank      = 0;
    float   trace_decay = 0.5f;
    float   credit_scale = 1.0f;

    // Fixed-address GPU tensors (never reallocated after init)
    ggml_tensor * A_dev = nullptr; // F32 [n_embd, rank]
    ggml_tensor * B_dev = nullptr; // F32 [rank, n_embd]

    // Host mirrors & optimizer state
    std::vector<float> A_host;   // [rank * n_embd], row j is [n_embd]
    std::vector<float> B_host;   // [n_embd * rank], row i is [rank]

    std::vector<float> A_slow;   // consolidated slow anchor
    std::vector<float> B_slow;

    std::vector<float> A_m;      // EMA mean
    std::vector<float> B_m;

    std::vector<float> A_v;      // EMA second moment
    std::vector<float> B_v;

    std::vector<float> A_trace;  // eligibility trace
    std::vector<float> B_trace;
};

struct llama_cl_episode_meta {
    llama_token target_token = 0;
    float       surprise     = 0.0f;
    float       utility      = 0.0f;
    uint32_t    hits         = 0;
    uint64_t    step         = 0;
};

struct llama_cl_neuron_stat {
    uint64_t count     = 0;
    double   mean_norm = 0.0;
    double   m2_norm   = 0.0;
    double   zero_frac = 0.0;
};

struct llama_continual_state {
    llama_cl_params params = {};

    int32_t n_embd  = 0;
    int32_t n_vocab = 0;
    int32_t n_layer = 0;
    int32_t first_plastic_layer = 0;

    bool enabled            = false;
    bool capture_layer_inps = false; // only true when auto_learn or learn_tokens wants capture
    bool in_explicit_learn  = false; // only true inside llama_context::cl_learn_tokens()

    // Dedicated GPU context & buffer for A_dev / B_dev tensors
    ggml_context_ptr        ctx_dev;
    ggml_backend_buffer_ptr buf_dev;
    ggml_backend_dev_t      dev = nullptr;
    uint64_t                gpu_bytes = 0;

    // [0..n_plastic_layers-1] are transformer layers, [n_plastic_layers] is res_mem
    std::vector<llama_cl_adapter> adapters;

    // CPU mirror of model.output for fast sparse row dequantization
    const uint8_t * output_ptr       = nullptr; // points to model.output->data if host, else output_mirror.data()
    size_t          output_row_bytes = 0;
    ggml_type       output_type      = GGML_TYPE_COUNT;
    std::vector<uint8_t> output_mirror;

    float logit_scale = 1.0f;
    float softcap     = 0.0f;

    // Telemetry
    uint64_t total_steps          = 0;
    uint64_t total_tokens_seen    = 0;
    uint64_t total_tokens_learned = 0;
    uint64_t total_tokens_skipped = 0;
    uint64_t opt_step             = 0;
    double   mean_surprise        = 0.0;
    double   last_surprise        = 0.0;
    double   snr_pass_rate        = 0.0;

    // Phase 3: Utility-gated episodic memory
    static constexpr int32_t N_EP_GPU = 256;
    static constexpr float   EP_GPU_SIM_THRESHOLD = 0.85f;
    static constexpr float   EP_GPU_VAL_SCALE     = 1.5f;

    std::vector<float>                 proj_matrix; // [proj_dim * n_embd]
    std::vector<float>                 ep_keys;     // [n_episodes * proj_dim], L2-normalized
    std::vector<llama_cl_episode_meta> ep_meta;
    uint64_t episodic_hits      = 0;
    uint64_t episodic_rewards   = 0;
    uint64_t episodic_penalties = 0;

    // Fixed-address GPU episodic associative memory bank (allocated once inside buf_dev)
    ggml_tensor * ep_keys_dev = nullptr; // F16 [n_embd, N_EP_GPU]
    ggml_tensor * ep_vals_dev = nullptr; // F16 [N_EP_GPU, n_embd]
    std::vector<ggml_fp16_t> ep_keys_host_f16; // [N_EP_GPU * n_embd], row s is key s
    std::vector<ggml_fp16_t> ep_vals_host_f16; // [n_embd * N_EP_GPU], row i has slot s at i * N_EP_GPU + s
    std::vector<llama_token> ep_gpu_tokens;    // [N_EP_GPU], -1 if empty
    std::vector<float>       ep_gpu_utility;   // [N_EP_GPU]
    std::vector<uint64_t>    ep_gpu_step;      // [N_EP_GPU]
    int32_t                  ep_gpu_count = 0;
    bool                     ep_gpu_dirty = false;
    bool                     ep_gpu_vals_zeroed = false;

    // Phase 4: TD value forecast head
    std::vector<float> w_v;     // [n_embd]
    float              b_v            = 0.0f;
    float              prev_value     = 0.5f;
    float              last_value     = 0.5f;
    float              last_td_credit = 0.0f;
    bool               has_prev_value = false;
    bool               has_last_h     = false;
    std::vector<float> last_h;  // [n_embd]
    uint64_t           feedback_count = 0;

    // Neuron activation statistics per transformer layer
    std::vector<llama_cl_neuron_stat> neuron_stats;

    // Scratch buffers for CPU gradient computation (reused across tokens)
    std::vector<float> tmp_row;      // [n_embd]
    std::vector<float> tmp_g_h;      // [n_embd]
    std::vector<float> tmp_z;        // [max_rank]
    std::vector<float> tmp_s;        // [max_rank]
    std::vector<float> tmp_ds;       // [max_rank]
    std::vector<float> tmp_dz;       // [max_rank]
    std::vector<float> tmp_g_A;      // [max_rank * n_embd]
    std::vector<float> tmp_g_B;      // [n_embd * max_rank]
    std::vector<float> tmp_proj;     // [proj_dim]
    std::vector<float> tmp_probs;    // [n_vocab]
    std::vector<std::vector<float>> tmp_layer_inps; // [n_adapters][max_rows * n_embd]

    // Pending observation for auto_learn inside llama_context::decode
    bool               pending_valid = false;
    llama_seq_id       pending_seq   = -1;
    int32_t            pending_pos   = -1;
    std::vector<float> pending_logits;              // [n_vocab]
    std::vector<std::vector<float>> pending_inps;   // [n_adapters][n_embd]

    // Map transformer layer index -> adapter slot index, or -1 if not plastic
    int32_t layer_slot(int32_t il) const {
        if (il < 0 || il < first_plastic_layer || il >= n_layer) {
            return -1;
        }
        const int32_t idx = il - first_plastic_layer;
        if (idx >= 0 && idx < (int32_t) adapters.size() - 1) {
            return idx;
        }
        return -1;
    }

    int32_t res_mem_slot() const {
        return (int32_t) adapters.size() - 1;
    }

    bool init(const llama_model & model, const llama_cl_params & p);
    void sync_weights_to_device();
    void sync_adapter_to_device(size_t k);
    void sync_episodic_to_device(bool force = false);
    bool dequant_output_row(int32_t row, float * out) const;
    void project_normalize(const float * h, float * out) const;
    void apply_episodic(const float * h, float * logits);
    void update_episodic(const float * h_proj, llama_token target, float surprise);
    void upsert_gpu_episode(const float * h_res, llama_token target, float surprise);
    float predict_value(const float * h) const;
    void observe_step(
            const float * const * layer_inps,
            const float * logits,
            llama_token   target,
            float         weight_scale,
            bool          sync_gpu);
    float apply_feedback(float goal_met);
    void profile_layer(int32_t il, const float * act, int64_t n_elems);
    void consolidate();
    void reset_plastic();
    void reset_episodic();
    void reset_all();
    void get_status(llama_cl_status * status) const;
    bool save(const char * dir) const;
    bool load(const char * dir);
    uint64_t estimate_cpu_bytes() const;
};

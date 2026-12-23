#include "llama-continual.h"

#include "llama-context.h"
#include "llama-impl.h"
#include "llama-model.h"

#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <queue>
#include <random>
#include <string>

namespace {

constexpr uint32_t CL_MAGIC_PLASTIC      = 0x474C4350u; // "GLCP"
constexpr uint32_t CL_MAGIC_EPISODIC     = 0x474C4345u; // "GLCE"
constexpr uint32_t CL_MAGIC_EPISODIC_GPU = 0x474C4347u; // "GLCG"
constexpr uint32_t CL_MAGIC_VALUE        = 0x474C4356u; // "GLCV"
constexpr uint32_t CL_MAGIC_NEURONS      = 0x474C434Eu; // "GLCN"
constexpr uint32_t CL_FILE_VERSION       = 1u;

inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

inline float sigmoidf(float x) {
    if (x >= 0.0f) {
        const float z = expf(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = expf(x);
    return z / (1.0f + z);
}

inline float dotf(const float * a, const float * b, int32_t n) {
    float acc = 0.0f;
    for (int32_t i = 0; i < n; ++i) {
        acc += a[i] * b[i];
    }
    return acc;
}

template <typename T>
bool write_pod(std::ofstream & os, const T & v) {
    os.write(reinterpret_cast<const char *>(&v), sizeof(T));
    return os.good();
}

template <typename T>
bool read_pod(std::ifstream & is, T & v) {
    is.read(reinterpret_cast<char *>(&v), sizeof(T));
    return is.good();
}

template <typename T>
bool write_vec(std::ofstream & os, const std::vector<T> & v) {
    if (v.empty()) {
        return true;
    }
    os.write(reinterpret_cast<const char *>(v.data()), v.size() * sizeof(T));
    return os.good();
}

template <typename T>
bool read_vec(std::ifstream & is, std::vector<T> & v) {
    if (v.empty()) {
        return true;
    }
    is.read(reinterpret_cast<char *>(v.data()), v.size() * sizeof(T));
    return is.good();
}

inline void clamp_a_rows(std::vector<float> & A, int32_t r, int32_t n_embd, float max_row_norm) {
    if (max_row_norm <= 0.0f) {
        return;
    }
    const double max_sq = (double) max_row_norm * (double) max_row_norm;
    for (int32_t j = 0; j < r; ++j) {
        float * row = A.data() + (size_t) j * (size_t) n_embd;
        double norm_sq = 0.0;
        for (int32_t i = 0; i < n_embd; ++i) {
            norm_sq += (double) row[i] * (double) row[i];
        }
        if (norm_sq > max_sq) {
            const float s = max_row_norm / (float) std::sqrt(norm_sq);
            for (int32_t i = 0; i < n_embd; ++i) {
                row[i] *= s;
            }
        }
    }
}

inline void clamp_b_cols(std::vector<float> & B, int32_t r, int32_t n_embd, float max_col_norm) {
    if (max_col_norm <= 0.0f) {
        return;
    }
    const double max_sq = (double) max_col_norm * (double) max_col_norm;
    for (int32_t j = 0; j < r; ++j) {
        double norm_sq = 0.0;
        for (int32_t i = 0; i < n_embd; ++i) {
            const float v = B[(size_t) i * (size_t) r + (size_t) j];
            norm_sq += (double) v * (double) v;
        }
        if (norm_sq > max_sq) {
            const float s = max_col_norm / (float) std::sqrt(norm_sq);
            for (int32_t i = 0; i < n_embd; ++i) {
                B[(size_t) i * (size_t) r + (size_t) j] *= s;
            }
        }
    }
}

} // namespace

//
// C API defaults
//

llama_cl_params llama_cl_default_params(void) {
    llama_cl_params p = {};
    p.n_plastic_layers       = 0;
    p.rank_layer             = 32;
    p.rank_top_layer         = 64;
    p.rank_res_mem           = 128;
    p.lr                     = 2e-5f;
    p.surprise_threshold     = 0.5f;
    p.snr_threshold          = 0.55f;
    p.snr_ramp               = 0.5f;
    p.anchor_decay           = 5e-4f;
    p.consolidate_snr        = 1.5f;
    p.consolidate_alpha      = 0.05f;
    p.ema_beta1              = 0.80f;
    p.ema_beta2              = 0.98f;
    p.trace_decay_min        = 0.50f;
    p.trace_decay_max        = 0.92f;
    p.grad_clip              = 1.0f;
    p.topk_logits            = 64;
    p.seed                   = 42u;
    p.auto_learn             = false;
    p.episodic_enabled       = true;
    p.max_episodes           = 8192;
    p.episodic_proj_dim      = 256;
    p.episodic_sim_threshold = 0.82f;
    p.episodic_scale         = 2.0f;
    p.value_head_enabled     = true;
    p.value_lr               = 1e-2f;
    p.profile_neurons        = false;
    p.mirror_output_weights  = true;
    p.enabled                = true;
    return p;
}

//
// llama_continual_state methods
//

bool llama_continual_state::init(const llama_model & model, const llama_cl_params & p) {
    params = p;

    n_embd  = (int32_t) model.hparams.n_embd;
    n_vocab = (int32_t) model.vocab.n_tokens();
    n_layer = (int32_t) model.hparams.n_layer();

    if (n_embd <= 0 || n_vocab <= 0 || n_layer <= 0) {
        LLAMA_LOG_ERROR("%s: invalid model dims (n_embd=%d, n_vocab=%d, n_layer=%d)\n",
                __func__, n_embd, n_vocab, n_layer);
        return false;
    }

    if (params.n_plastic_layers < 0) {
        params.n_plastic_layers = 0;
    }
    if (params.n_plastic_layers > n_layer) {
        params.n_plastic_layers = n_layer;
    }
    if (params.rank_layer < 1)     params.rank_layer = 32;
    if (params.rank_top_layer < 1) params.rank_top_layer = 64;
    if (params.rank_res_mem < 1)   params.rank_res_mem = 128;
    if (params.topk_logits < 1)    params.topk_logits = 64;
    if (params.topk_logits > n_vocab) params.topk_logits = n_vocab;
    if (params.episodic_proj_dim < 16) params.episodic_proj_dim = 256;
    if (params.max_episodes < 1) params.max_episodes = 1;

    first_plastic_layer = n_layer - params.n_plastic_layers;
    enabled = params.enabled;
    capture_layer_inps = params.auto_learn;

    logit_scale = model.hparams.f_logit_scale != 0.0f ? model.hparams.f_logit_scale : 1.0f;
    softcap     = model.hparams.f_final_logit_softcapping;

    const int32_t n_adapters = params.n_plastic_layers + 1;
    adapters.clear();
    adapters.resize(n_adapters);

    // Create dedicated ggml context for fixed-address GPU tensors (adapters + episodic bank)
    ggml_init_params gparams = {
        /*.mem_size   =*/ (size_t) ggml_tensor_overhead() * (2 * (size_t) n_adapters + 2),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_dev.reset(ggml_init(gparams));
    if (!ctx_dev) {
        LLAMA_LOG_ERROR("%s: failed to create ggml_context for CL tensors\n", __func__);
        return false;
    }

    int32_t max_rank = 0;
    for (int32_t k = 0; k < n_adapters; ++k) {
        auto & ad = adapters[k];
        if (k < params.n_plastic_layers) {
            const int32_t il = first_plastic_layer + k;
            ad.layer_idx = il;
            ad.rank = (il == n_layer - 1) ? params.rank_top_layer : params.rank_layer;
        } else {
            ad.layer_idx = -1; // res_mem post-output_norm
            ad.rank = params.rank_res_mem;
        }
        if (ad.rank > max_rank) {
            max_rank = ad.rank;
        }

        const float frac = (n_adapters > 1) ? (float) k / (float) (n_adapters - 1) : 1.0f;
        ad.trace_decay  = params.trace_decay_min + frac * (params.trace_decay_max - params.trace_decay_min);
        ad.credit_scale = std::pow(0.85f, float(n_adapters - 1 - k));

        ad.A_dev = ggml_new_tensor_2d(ctx_dev.get(), GGML_TYPE_F32, n_embd, ad.rank);
        ad.B_dev = ggml_new_tensor_2d(ctx_dev.get(), GGML_TYPE_F32, ad.rank, n_embd);

        char name_a[64], name_b[64];
        std::snprintf(name_a, sizeof(name_a), "cl_A_%d", k);
        std::snprintf(name_b, sizeof(name_b), "cl_B_%d", k);
        ggml_set_name(ad.A_dev, name_a);
        ggml_set_name(ad.B_dev, name_b);
    }

    // Fixed-address GPU episodic associative memory tensors (F16)
    ep_keys_dev = ggml_new_tensor_2d(ctx_dev.get(), GGML_TYPE_F16, n_embd, N_EP_GPU);
    ep_vals_dev = ggml_new_tensor_2d(ctx_dev.get(), GGML_TYPE_F16, N_EP_GPU, n_embd);
    ggml_set_name(ep_keys_dev, "cl_ep_keys");
    ggml_set_name(ep_vals_dev, "cl_ep_vals");

    // Allocate all A_dev / B_dev / episodic bank tensors in one dedicated backend buffer on model's output device
    dev = model.dev_output();
    ggml_backend_buffer_type_t buft = dev ? ggml_backend_dev_buffer_type(dev) : ggml_backend_cpu_buffer_type();
    buf_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_dev.get(), buft));
    if (!buf_dev) {
        LLAMA_LOG_ERROR("%s: failed to allocate CL device buffer on %s\n", __func__,
                ggml_backend_buft_name(buft));
        return false;
    }
    gpu_bytes = ggml_backend_buffer_get_size(buf_dev.get());

    // Initialize host weights: A ~ N(0, 1/sqrt(n_embd)), B = exact 0.0f
    const float a_std = 1.0f / std::sqrt(float(n_embd));
    for (int32_t k = 0; k < n_adapters; ++k) {
        auto & ad = adapters[k];
        const size_t n_elems = (size_t) n_embd * (size_t) ad.rank;

        ad.A_host.resize(n_elems);
        ad.B_host.assign(n_elems, 0.0f);

        std::mt19937 rng(params.seed + (uint32_t) k * 1009u);
        std::normal_distribution<float> dist(0.0f, a_std);
        for (size_t i = 0; i < n_elems; ++i) {
            ad.A_host[i] = dist(rng);
        }

        ad.A_slow = ad.A_host;
        ad.B_slow = ad.B_host;

        ad.A_m.assign(n_elems, 0.0f);
        ad.B_m.assign(n_elems, 0.0f);
        ad.A_v.assign(n_elems, 0.0f);
        ad.B_v.assign(n_elems, 0.0f);
        ad.A_trace.assign(n_elems, 0.0f);
        ad.B_trace.assign(n_elems, 0.0f);
    }

    sync_weights_to_device();

    // Mirror model.output for fast sparse row dequantization
    output_ptr = nullptr;
    output_mirror.clear();
    if (params.mirror_output_weights && model.output != nullptr) {
        output_type      = model.output->type;
        output_row_bytes = model.output->nb[1];
        const size_t nbytes = ggml_nbytes(model.output);
        if (model.output->buffer != nullptr && ggml_backend_buffer_is_host(model.output->buffer)) {
            output_ptr = static_cast<const uint8_t *>(model.output->data);
        } else if (model.output->buffer != nullptr && nbytes > 0) {
            output_mirror.resize(nbytes);
            ggml_backend_tensor_get(model.output, output_mirror.data(), 0, nbytes);
            output_ptr = output_mirror.data();
        }
        LLAMA_LOG_INFO("%s: output weight mirror ready (%s, %.2f MiB, %s)\n",
                __func__, ggml_type_name(output_type), nbytes / (1024.0 * 1024.0),
                output_mirror.empty() ? "host-direct" : "cpu-copy");
    }

    // Phase 3: random projection matrix for episodic memory keys
    {
        const size_t proj_elems = (size_t) params.episodic_proj_dim * (size_t) n_embd;
        proj_matrix.resize(proj_elems);
        std::mt19937 rng(params.seed + 7919u);
        const float p_std = 1.0f / std::sqrt(float(params.episodic_proj_dim));
        std::normal_distribution<float> dist(0.0f, p_std);
        for (size_t i = 0; i < proj_elems; ++i) {
            proj_matrix[i] = dist(rng);
        }
        ep_keys.clear();
        ep_meta.clear();

        ep_keys_host_f16.assign((size_t) N_EP_GPU * (size_t) n_embd, 0);
        ep_vals_host_f16.assign((size_t) n_embd * (size_t) N_EP_GPU, 0);
        ep_gpu_tokens.assign(N_EP_GPU, -1);
        ep_gpu_utility.assign(N_EP_GPU, 0.0f);
        ep_gpu_step.assign(N_EP_GPU, 0);
        ep_gpu_count = 0;
        ep_gpu_dirty = false;
        ep_gpu_vals_zeroed = false;
        sync_episodic_to_device(true);
    }

    // Phase 4: linear value forecast head
    w_v.assign(n_embd, 0.0f);
    b_v = 0.0f;
    prev_value = 0.5f;
    last_value = 0.5f;
    last_td_credit = 0.0f;
    has_prev_value = false;
    has_last_h = false;
    last_h.assign(n_embd, 0.0f);
    feedback_count = 0;

    // Neuron profiler stats
    neuron_stats.assign(n_layer, llama_cl_neuron_stat{});

    // Scratch buffers
    tmp_row.resize(n_embd);
    tmp_g_h.resize(n_embd);
    tmp_z.resize(max_rank);
    tmp_s.resize(max_rank);
    tmp_ds.resize(max_rank);
    tmp_dz.resize(max_rank);
    tmp_g_A.resize((size_t) max_rank * (size_t) n_embd);
    tmp_g_B.resize((size_t) n_embd * (size_t) max_rank);
    tmp_proj.resize(params.episodic_proj_dim);
    tmp_probs.resize(n_vocab);
    tmp_layer_inps.resize(n_adapters);

    LLAMA_LOG_INFO("%s: initialized Glimmer-CL: %d plastic layers (%d..%d) + res_mem, ranks=[%d/%d/%d], gpu=%.2f MiB (%s), cpu=%.2f MiB\n",
            __func__, params.n_plastic_layers, first_plastic_layer, n_layer - 1,
            params.rank_layer, params.rank_top_layer, params.rank_res_mem,
            gpu_bytes / (1024.0 * 1024.0), ggml_backend_buffer_name(buf_dev.get()),
            estimate_cpu_bytes() / (1024.0 * 1024.0));

    return true;
}

void llama_continual_state::sync_adapter_to_device(size_t k) {
    if (k >= adapters.size()) {
        return;
    }
    auto & ad = adapters[k];
    if (ad.A_dev && !ad.A_host.empty()) {
        ggml_backend_tensor_set(ad.A_dev, ad.A_host.data(), 0, ad.A_host.size() * sizeof(float));
    }
    if (ad.B_dev && !ad.B_host.empty()) {
        ggml_backend_tensor_set(ad.B_dev, ad.B_host.data(), 0, ad.B_host.size() * sizeof(float));
    }
}

void llama_continual_state::sync_weights_to_device() {
    for (size_t k = 0; k < adapters.size(); ++k) {
        sync_adapter_to_device(k);
    }
}

void llama_continual_state::sync_episodic_to_device(bool force) {
    if (!ep_keys_dev || !ep_vals_dev) {
        return;
    }
    if (params.episodic_enabled) {
        if (force || ep_gpu_dirty || ep_gpu_vals_zeroed) {
            if (!ep_keys_host_f16.empty()) {
                ggml_backend_tensor_set(ep_keys_dev, ep_keys_host_f16.data(), 0,
                        ep_keys_host_f16.size() * sizeof(ggml_fp16_t));
            }
            if (!ep_vals_host_f16.empty()) {
                ggml_backend_tensor_set(ep_vals_dev, ep_vals_host_f16.data(), 0,
                        ep_vals_host_f16.size() * sizeof(ggml_fp16_t));
            }
            ep_gpu_dirty = false;
            ep_gpu_vals_zeroed = false;
        }
    } else {
        if (force || !ep_gpu_vals_zeroed) {
            if (force && !ep_keys_host_f16.empty()) {
                ggml_backend_tensor_set(ep_keys_dev, ep_keys_host_f16.data(), 0,
                        ep_keys_host_f16.size() * sizeof(ggml_fp16_t));
            }
            if (!ep_vals_host_f16.empty()) {
                std::vector<ggml_fp16_t> zeros(ep_vals_host_f16.size(), 0);
                ggml_backend_tensor_set(ep_vals_dev, zeros.data(), 0,
                        zeros.size() * sizeof(ggml_fp16_t));
            }
            ep_gpu_vals_zeroed = true;
        }
    }
}

void llama_continual_state::upsert_gpu_episode(const float * h_res, llama_token target, float surprise) {
    if (!params.episodic_enabled || !h_res || !ep_keys_dev || !ep_vals_dev || target < 0 || target >= n_vocab) {
        return;
    }
    double norm_sq = 0.0;
    for (int32_t i = 0; i < n_embd; ++i) {
        norm_sq += (double) h_res[i] * (double) h_res[i];
    }
    if (norm_sq <= 1e-12) {
        return;
    }
    const float inv_norm = (float) (1.0 / std::sqrt(norm_sq));

    std::vector<float> key(n_embd);
    for (int32_t i = 0; i < n_embd; ++i) {
        key[i] = h_res[i] * inv_norm;
    }

    int32_t best_match_same = -1;
    float   best_sim_same   = -1.0f;

    for (int32_t s = 0; s < ep_gpu_count; ++s) {
        const ggml_fp16_t * krow = ep_keys_host_f16.data() + (size_t) s * (size_t) n_embd;
        float sim = 0.0f;
        for (int32_t i = 0; i < n_embd; ++i) {
            sim += key[i] * ggml_fp16_to_fp32(krow[i]);
        }
        if (sim > EP_GPU_SIM_THRESHOLD) {
            if (ep_gpu_tokens[s] == target) {
                ep_gpu_utility[s] = std::min(ep_gpu_utility[s] + 1.0f, 100.0f);
                episodic_hits++;
                if (sim > best_sim_same) {
                    best_sim_same = sim;
                    best_match_same = s;
                }
            } else {
                ep_gpu_utility[s] = std::max(ep_gpu_utility[s] - 0.3f, -10.0f);
            }
        }
    }

    if (surprise < params.surprise_threshold || !output_ptr) {
        return;
    }
    if (best_match_same >= 0 && best_sim_same > 0.96f) {
        ep_gpu_step[best_match_same] = total_steps;
        return;
    }

    if (!dequant_output_row(target, tmp_row.data())) {
        return;
    }
    double val_norm_sq = 0.0;
    for (int32_t i = 0; i < n_embd; ++i) {
        val_norm_sq += (double) tmp_row[i] * (double) tmp_row[i];
    }
    if (val_norm_sq <= 1e-12) {
        return;
    }
    const float val_scale = EP_GPU_VAL_SCALE * (float) (1.0 / std::sqrt(val_norm_sq));

    int32_t slot = -1;
    if (ep_gpu_count < N_EP_GPU) {
        slot = ep_gpu_count++;
    } else {
        slot = 0;
        for (int32_t s = 1; s < N_EP_GPU; ++s) {
            if (ep_gpu_utility[s] < ep_gpu_utility[slot] ||
               (ep_gpu_utility[s] == ep_gpu_utility[slot] && ep_gpu_step[s] < ep_gpu_step[slot])) {
                slot = s;
            }
        }
    }

    ggml_fp16_t * krow = ep_keys_host_f16.data() + (size_t) slot * (size_t) n_embd;
    for (int32_t i = 0; i < n_embd; ++i) {
        krow[i] = ggml_fp32_to_fp16(key[i]);
        ep_vals_host_f16[(size_t) i * (size_t) N_EP_GPU + (size_t) slot] = ggml_fp32_to_fp16(tmp_row[i] * val_scale);
    }
    ep_gpu_tokens[slot]  = target;
    ep_gpu_utility[slot] = 1.0f;
    ep_gpu_step[slot]    = total_steps;
    ep_gpu_dirty         = true;
}

bool llama_continual_state::dequant_output_row(int32_t row, float * out) const {
    if (!output_ptr || row < 0 || row >= n_vocab) {
        return false;
    }
    const uint8_t * src = output_ptr + (size_t) row * output_row_bytes;
    if (output_type == GGML_TYPE_F32) {
        std::memcpy(out, src, (size_t) n_embd * sizeof(float));
        return true;
    }
    const auto * traits = ggml_get_type_traits(output_type);
    if (traits && traits->to_float) {
        traits->to_float(src, out, n_embd);
        return true;
    }
    return false;
}

void llama_continual_state::project_normalize(const float * h, float * out) const {
    const int32_t d = params.episodic_proj_dim;
    float norm_sq = 0.0f;
    for (int32_t i = 0; i < d; ++i) {
        const float * row = proj_matrix.data() + (size_t) i * (size_t) n_embd;
        const float v = dotf(row, h, n_embd);
        out[i] = v;
        norm_sq += v * v;
    }
    const float inv_norm = norm_sq > 1e-12f ? (1.0f / std::sqrt(norm_sq)) : 0.0f;
    for (int32_t i = 0; i < d; ++i) {
        out[i] *= inv_norm;
    }
}

void llama_continual_state::apply_episodic(const float * h, float * logits) {
    if (!params.episodic_enabled || ep_meta.empty() || !h || !logits) {
        return;
    }
    const int32_t d = params.episodic_proj_dim;
    const size_t n_ep = ep_meta.size();

    project_normalize(h, tmp_proj.data());

    const float thresh = params.episodic_sim_threshold;
    float max_sim = -1.0f;
    std::vector<std::pair<size_t, float>> matches;
    matches.reserve(16);

    for (size_t i = 0; i < n_ep; ++i) {
        const float * key = ep_keys.data() + i * (size_t) d;
        const float sim = dotf(tmp_proj.data(), key, d);
        if (sim > thresh) {
            matches.emplace_back(i, sim);
            if (sim > max_sim) {
                max_sim = sim;
            }
        }
    }

    if (matches.empty()) {
        return;
    }

    // Sharp softmax weighting across matching episodes
    float sum_w = 0.0f;
    for (auto & m : matches) {
        m.second = std::exp((m.second - max_sim) * 10.0f);
        sum_w += m.second;
    }
    const float inv_sum = sum_w > 1e-12f ? (1.0f / sum_w) : 0.0f;

    for (const auto & m : matches) {
        const auto & meta = ep_meta[m.first];
        if (meta.target_token >= 0 && meta.target_token < n_vocab) {
            const float util_w = clampf(0.5f + 0.25f * meta.utility, 0.1f, 2.0f);
            const float w = m.second * inv_sum;
            logits[meta.target_token] += params.episodic_scale * w * max_sim * util_w;
        }
    }
    episodic_hits++;
}

void llama_continual_state::update_episodic(const float * h_proj, llama_token target, float surprise) {
    if (!params.episodic_enabled) {
        return;
    }
    const int32_t d = params.episodic_proj_dim;
    const float thresh = params.episodic_sim_threshold;

    int64_t best_match_same = -1;
    float   best_sim_same   = -1.0f;

    // Reward matching episodes that predicted target; penalize misfires
    for (size_t i = 0; i < ep_meta.size(); ++i) {
        const float * key = ep_keys.data() + i * (size_t) d;
        const float sim = dotf(h_proj, key, d);
        if (sim > thresh) {
            if (ep_meta[i].target_token == target) {
                ep_meta[i].utility = std::min(ep_meta[i].utility + 1.0f, 100.0f);
                ep_meta[i].hits++;
                episodic_rewards++;
                if (sim > best_sim_same) {
                    best_sim_same = sim;
                    best_match_same = (int64_t) i;
                }
            } else {
                ep_meta[i].utility = std::max(ep_meta[i].utility - 0.3f, -10.0f);
                episodic_penalties++;
            }
        }
    }

    if (surprise < params.surprise_threshold) {
        return;
    }

    // Reinforce very close duplicate instead of adding a redundant slot
    if (best_match_same >= 0 && best_sim_same > 0.96f) {
        auto & meta = ep_meta[best_match_same];
        meta.surprise = 0.5f * meta.surprise + 0.5f * surprise;
        meta.step     = total_steps;
        return;
    }

    // Evict lowest-utility entry when full (ties broken by oldest step)
    if ((int32_t) ep_meta.size() >= params.max_episodes) {
        size_t victim = 0;
        for (size_t i = 1; i < ep_meta.size(); ++i) {
            if (ep_meta[i].utility < ep_meta[victim].utility ||
               (ep_meta[i].utility == ep_meta[victim].utility && ep_meta[i].step < ep_meta[victim].step)) {
                victim = i;
            }
        }
        std::memcpy(ep_keys.data() + victim * (size_t) d, h_proj, (size_t) d * sizeof(float));
        ep_meta[victim] = llama_cl_episode_meta{ target, surprise, 1.0f, 0, total_steps };
    } else {
        ep_keys.insert(ep_keys.end(), h_proj, h_proj + d);
        ep_meta.push_back(llama_cl_episode_meta{ target, surprise, 1.0f, 0, total_steps });
    }
}

float llama_continual_state::predict_value(const float * h) const {
    if (!params.value_head_enabled || !h || w_v.size() != (size_t) n_embd) {
        return 0.5f;
    }
    return sigmoidf(dotf(w_v.data(), h, n_embd) + b_v);
}

void llama_continual_state::observe_step(
        const float * const * layer_inps,
        const float * logits,
        llama_token   target,
        float         weight_scale,
        bool          sync_gpu) {
    if (!logits || target < 0 || target >= n_vocab) {
        return;
    }
    const int32_t n_adapters = (int32_t) adapters.size();
    const int32_t res_slot   = res_mem_slot();
    const float * h_res      = (layer_inps && res_slot >= 0) ? layer_inps[res_slot] : nullptr;

    total_steps++;
    total_tokens_seen++;

    // Exact full-vocab log-sum-exp softmax probability for target token
    float max_l = logits[0];
    for (int32_t v = 1; v < n_vocab; ++v) {
        if (logits[v] > max_l) {
            max_l = logits[v];
        }
    }
    double sum_exp = 0.0;
    for (int32_t v = 0; v < n_vocab; ++v) {
        const float e = std::exp(logits[v] - max_l);
        tmp_probs[v] = e;
        sum_exp += (double) e;
    }
    const float inv_sum = (sum_exp > 0.0) ? (float) (1.0 / sum_exp) : 0.0f;
    const float p_target = tmp_probs[target] * inv_sum;
    const float surprise = -std::log(std::max(p_target, 1e-12f));

    last_surprise = surprise;
    if (total_tokens_seen == 1) {
        mean_surprise = surprise;
    } else {
        mean_surprise = 0.98 * mean_surprise + 0.02 * surprise;
    }

    // Phase 4: Value forecast update (TD credit tracking)
    if (params.value_head_enabled && h_res) {
        const float v_cur = predict_value(h_res);
        if (has_prev_value) {
            last_td_credit = v_cur - prev_value;
        }
        prev_value = last_value;
        last_value = v_cur;
        has_prev_value = true;
        std::memcpy(last_h.data(), h_res, (size_t) n_embd * sizeof(float));
        has_last_h = true;
    }

    // Phase 3: Episodic memory reward/penalty + gated insertion (CPU projected + GPU associative bank)
    if (params.episodic_enabled && h_res) {
        project_normalize(h_res, tmp_proj.data());
        update_episodic(tmp_proj.data(), target, surprise);
        upsert_gpu_episode(h_res, target, surprise);
    }

    // Surprise pacing: skip weight updates on predictable tokens
    if (surprise < params.surprise_threshold || !output_ptr) {
        total_tokens_skipped++;
        if (sync_gpu) {
            sync_episodic_to_device();
        }
        return;
    }

    const bool trace_only = (weight_scale == 0.0f);

    // Top-K sparse exact logit gradient:
    //   g_h = sum_{k in TopK(logits, K) U {target}} (p_k - 1_{k==target}) * scale_k * W_out[k]
    const int32_t K = std::min(params.topk_logits, n_vocab);
    using pair_t = std::pair<float, int32_t>;
    std::priority_queue<pair_t, std::vector<pair_t>, std::greater<pair_t>> min_heap;
    for (int32_t v = 0; v < n_vocab; ++v) {
        const float lv = logits[v];
        if ((int32_t) min_heap.size() < K) {
            min_heap.emplace(lv, v);
        } else if (lv > min_heap.top().first) {
            min_heap.pop();
            min_heap.emplace(lv, v);
        }
    }

    std::fill(tmp_g_h.begin(), tmp_g_h.end(), 0.0f);
    bool target_seen = false;

    auto accum_tok = [&](int32_t tok, float p_k, bool is_target) {
        float coeff = p_k - (is_target ? 1.0f : 0.0f);
        float scale_k = logit_scale;
        if (softcap > 0.0f) {
            const float t = logits[tok] / softcap;
            scale_k *= std::max(0.0f, 1.0f - t * t);
        }
        coeff *= scale_k;
        if (std::fabs(coeff) < 1e-10f) {
            return;
        }
        if (dequant_output_row(tok, tmp_row.data())) {
            for (int32_t i = 0; i < n_embd; ++i) {
                tmp_g_h[i] += coeff * tmp_row[i];
            }
        }
    };

    while (!min_heap.empty()) {
        const int32_t tok = min_heap.top().second;
        min_heap.pop();
        const bool is_target = (tok == target);
        if (is_target) {
            target_seen = true;
        }
        accum_tok(tok, tmp_probs[tok] * inv_sum, is_target);
    }
    if (!target_seen) {
        accum_tok(target, p_target, true);
    }

    // Surprise scaling (higher surprise takes slightly stronger step, bounded)
    const float surprise_scale = clampf(surprise / std::max(params.surprise_threshold, 1e-3f), 0.5f, 2.0f);
    const float lr = params.lr;
    const float b1 = params.ema_beta1;
    const float b2 = params.ema_beta2;
    const float one_m_b1 = 1.0f - b1;
    const float one_m_b2 = 1.0f - b2;
    const float snr_th   = params.snr_threshold;
    const float snr_ramp = std::max(params.snr_ramp, 1e-4f);
    const float anc_dec  = params.anchor_decay;
    const float con_snr  = params.consolidate_snr;
    const float con_a    = params.consolidate_alpha;

    if (!trace_only) {
        opt_step++;
    }
    const float bc1 = 1.0f - std::pow(b1, (float) std::max<uint64_t>(opt_step, 1));
    const float bc2 = 1.0f - std::pow(b2, (float) std::max<uint64_t>(opt_step, 1));
    const float abs_ws = std::fabs(weight_scale);
    const float dir    = (weight_scale < 0.0f) ? -1.0f : 1.0f;

    uint64_t total_params_checked = 0;
    uint64_t total_params_passed  = 0;

    for (int32_t k = 0; k < n_adapters; ++k) {
        const float * x = layer_inps ? layer_inps[k] : nullptr;
        if (!x) {
            continue;
        }
        auto & ad = adapters[k];
        const int32_t r = ad.rank;
        const size_t n_elems = (size_t) n_embd * (size_t) r;
        const float c_scale = ad.credit_scale;

        // Forward through adapter k: z = A^T x, s = silu(z), ds = d(silu)/dz
        for (int32_t j = 0; j < r; ++j) {
            const float * a_row = ad.A_host.data() + (size_t) j * (size_t) n_embd;
            const float z = dotf(a_row, x, n_embd);
            const float sig = sigmoidf(z);
            tmp_z[j]  = z;
            tmp_s[j]  = z * sig;
            tmp_ds[j] = sig * (1.0f + z * (1.0f - sig));
        }

        // Exact backward through B, SiLU, and A
        double g_norm_sq = 0.0;
        for (int32_t j = 0; j < r; ++j) {
            tmp_dz[j] = 0.0f;
        }

        for (int32_t i = 0; i < n_embd; ++i) {
            const float gi = tmp_g_h[i] * c_scale;
            const float * b_row = ad.B_host.data() + (size_t) i * (size_t) r;
            float * gb_row = tmp_g_B.data() + (size_t) i * (size_t) r;
            for (int32_t j = 0; j < r; ++j) {
                const float gbj = gi * tmp_s[j];
                gb_row[j] = gbj;
                g_norm_sq += (double) gbj * (double) gbj;
                tmp_dz[j] += gi * b_row[j];
            }
        }
        for (int32_t j = 0; j < r; ++j) {
            const float dzj = tmp_dz[j] * tmp_ds[j];
            tmp_dz[j] = dzj;
            float * ga_row = tmp_g_A.data() + (size_t) j * (size_t) n_embd;
            for (int32_t i = 0; i < n_embd; ++i) {
                const float gai = dzj * x[i];
                ga_row[i] = gai;
                g_norm_sq += (double) gai * (double) gai;
            }
        }

        // Per-adapter L2 gradient clip
        float clip_scale = 1.0f;
        const float g_norm = (float) std::sqrt(g_norm_sq);
        if (params.grad_clip > 0.0f && g_norm > params.grad_clip) {
            clip_scale = params.grad_clip / g_norm;
        }

        const float lam = ad.trace_decay;
        const float layer_lr = (k == res_slot) ? lr : (lr * 0.02f * c_scale);
        const float eff_lr   = layer_lr * abs_ws;

        auto update_param_array = [&](
                std::vector<float> & theta,
                std::vector<float> & theta_slow,
                std::vector<float> & m_arr,
                std::vector<float> & v_arr,
                std::vector<float> & e_arr,
                const float * g_arr) {
            for (size_t idx = 0; idx < n_elems; ++idx) {
                const float g = g_arr[idx] * clip_scale;
                // Eligibility trace for delayed TD credit (kept separate from supervised Adam m/v)
                e_arr[idx] = lam * e_arr[idx] + g;

                if (trace_only) {
                    continue;
                }

                const float m = b1 * m_arr[idx] + one_m_b1 * g;
                const float v = b2 * v_arr[idx] + one_m_b2 * (g * g);
                m_arr[idx] = m;
                v_arr[idx] = v;

                const float m_hat = m / bc1;
                const float v_hat = v / bc2;
                const float var = std::max(v_hat - m_hat * m_hat, 0.0f);
                const float sigma = std::sqrt(var + 1e-8f);
                const float snr = std::fabs(m_hat) / sigma;

                const float gate = clampf((snr - snr_th) / snr_ramp, 0.0f, 1.0f);
                total_params_checked++;
                if (gate > 0.0f) {
                    total_params_passed++;
                }

                const float step = m_hat / (std::sqrt(v_hat) + 1e-8f);
                const float th = theta[idx] - (eff_lr * surprise_scale * gate * dir * step + anc_dec * (theta[idx] - theta_slow[idx]));
                theta[idx] = th;

                if (snr > con_snr) {
                    theta_slow[idx] += con_a * (th - theta_slow[idx]);
                }
            }
        };

        update_param_array(ad.A_host, ad.A_slow, ad.A_m, ad.A_v, ad.A_trace, tmp_g_A.data());
        update_param_array(ad.B_host, ad.B_slow, ad.B_m, ad.B_v, ad.B_trace, tmp_g_B.data());

        if (!trace_only) {
            const float max_b_col_norm = (k == res_slot) ? 0.08f : 0.025f;
            const float max_a_row_norm = 1.5f;
            clamp_a_rows(ad.A_host, r, n_embd, max_a_row_norm);
            clamp_b_cols(ad.B_host, r, n_embd, max_b_col_norm);
            if (sync_gpu) {
                sync_adapter_to_device(k);
            }
        }
    }

    if (sync_gpu) {
        sync_episodic_to_device();
    }

    if (trace_only) {
        total_tokens_skipped++;
        return;
    }

    total_tokens_learned++;
    if (total_params_checked > 0) {
        const double pass_frac = (double) total_params_passed / (double) total_params_checked;
        snr_pass_rate = (total_tokens_learned == 1) ? pass_frac : (0.95 * snr_pass_rate + 0.05 * pass_frac);
    }
}

float llama_continual_state::apply_feedback(float goal_met) {
    goal_met = clampf(goal_met, 0.0f, 1.0f);
    const float v = has_last_h ? predict_value(last_h.data()) : last_value;
    const float td_error = goal_met - v;

    // Update linear value head toward goal_met (normalized step for stability)
    if (params.value_head_enabled && has_last_h) {
        float h_norm_sq = 0.0f;
        for (int32_t i = 0; i < n_embd; ++i) {
            h_norm_sq += last_h[i] * last_h[i];
        }
        const float denom = 1.0f + h_norm_sq;
        const float step_lr = params.value_lr * td_error / denom;
        for (int32_t i = 0; i < n_embd; ++i) {
            w_v[i] += step_lr * last_h[i];
        }
        b_v += params.value_lr * 0.25f * td_error;
        last_value = predict_value(last_h.data());
    }

    // Apply td_error-weighted eligibility traces into plastic weights
    // (traces accumulate dNLL/dtheta, so td_error > 0 descends NLL via '-=' and td_error < 0 ascends via '+=')
    if (std::fabs(td_error) > 1e-6f) {
        const float fb_lr = params.lr * 0.5f * td_error;
        const int32_t res_slot = res_mem_slot();
        for (size_t k = 0; k < adapters.size(); ++k) {
            auto & ad = adapters[k];
            const size_t n_elems = ad.A_host.size();
            for (size_t i = 0; i < n_elems; ++i) {
                ad.A_host[i] -= fb_lr * ad.A_trace[i];
                ad.B_host[i] -= fb_lr * ad.B_trace[i];
                // Decay trace slightly after consumption
                ad.A_trace[i] *= ad.trace_decay;
                ad.B_trace[i] *= ad.trace_decay;
            }
            const float max_b_col_norm = ((int32_t) k == res_slot) ? 0.08f : 0.025f;
            clamp_a_rows(ad.A_host, ad.rank, n_embd, 1.5f);
            clamp_b_cols(ad.B_host, ad.rank, n_embd, max_b_col_norm);
            sync_adapter_to_device(k);
        }
    }

    last_td_credit = td_error;
    feedback_count++;
    return td_error;
}

void llama_continual_state::profile_layer(int32_t il, const float * act, int64_t n_elems) {
    if (!params.profile_neurons || !act || n_elems <= 0 || il < 0 || il >= (int32_t) neuron_stats.size()) {
        return;
    }
    double norm_sq = 0.0;
    int64_t n_zero = 0;
    for (int64_t i = 0; i < n_elems; ++i) {
        const float v = act[i];
        norm_sq += (double) v * (double) v;
        if (std::fabs(v) < 1e-6f) {
            n_zero++;
        }
    }
    const double norm = std::sqrt(norm_sq);
    const double zf   = (double) n_zero / (double) n_elems;

    auto & st = neuron_stats[il];
    st.count++;
    const double delta = norm - st.mean_norm;
    st.mean_norm += delta / (double) st.count;
    const double delta2 = norm - st.mean_norm;
    st.m2_norm += delta * delta2;
    st.zero_frac += (zf - st.zero_frac) / (double) st.count;
}

void llama_continual_state::consolidate() {
    for (auto & ad : adapters) {
        ad.A_slow = ad.A_host;
        ad.B_slow = ad.B_host;
    }
}

void llama_continual_state::reset_plastic() {
    const float a_std = 1.0f / std::sqrt(float(n_embd));
    for (size_t k = 0; k < adapters.size(); ++k) {
        auto & ad = adapters[k];
        const size_t n_elems = (size_t) n_embd * (size_t) ad.rank;

        std::mt19937 rng(params.seed + (uint32_t) k * 1009u);
        std::normal_distribution<float> dist(0.0f, a_std);
        for (size_t i = 0; i < n_elems; ++i) {
            ad.A_host[i] = dist(rng);
        }
        std::fill(ad.B_host.begin(), ad.B_host.end(), 0.0f);
        ad.A_slow = ad.A_host;
        ad.B_slow = ad.B_host;
        std::fill(ad.A_m.begin(), ad.A_m.end(), 0.0f);
        std::fill(ad.B_m.begin(), ad.B_m.end(), 0.0f);
        std::fill(ad.A_v.begin(), ad.A_v.end(), 0.0f);
        std::fill(ad.B_v.begin(), ad.B_v.end(), 0.0f);
        std::fill(ad.A_trace.begin(), ad.A_trace.end(), 0.0f);
        std::fill(ad.B_trace.begin(), ad.B_trace.end(), 0.0f);
    }
    sync_weights_to_device();
    total_steps = 0;
    total_tokens_seen = 0;
    total_tokens_learned = 0;
    total_tokens_skipped = 0;
    opt_step = 0;
    mean_surprise = 0.0;
    last_surprise = 0.0;
    snr_pass_rate = 0.0;
}

void llama_continual_state::reset_episodic() {
    ep_keys.clear();
    ep_meta.clear();
    std::fill(ep_keys_host_f16.begin(), ep_keys_host_f16.end(), 0);
    std::fill(ep_vals_host_f16.begin(), ep_vals_host_f16.end(), 0);
    std::fill(ep_gpu_tokens.begin(), ep_gpu_tokens.end(), -1);
    std::fill(ep_gpu_utility.begin(), ep_gpu_utility.end(), 0.0f);
    std::fill(ep_gpu_step.begin(), ep_gpu_step.end(), 0);
    ep_gpu_count = 0;
    ep_gpu_dirty = false;
    sync_episodic_to_device(true);
    episodic_hits      = 0;
    episodic_rewards   = 0;
    episodic_penalties = 0;
}

void llama_continual_state::reset_all() {
    reset_plastic();
    reset_episodic();
    std::fill(w_v.begin(), w_v.end(), 0.0f);
    b_v            = 0.0f;
    prev_value     = 0.5f;
    last_value     = 0.5f;
    last_td_credit = 0.0f;
    has_prev_value = false;
    has_last_h     = false;
    std::fill(last_h.begin(), last_h.end(), 0.0f);
    feedback_count = 0;
    neuron_stats.assign(n_layer, llama_cl_neuron_stat{});
}

uint64_t llama_continual_state::estimate_cpu_bytes() const {
    uint64_t bytes = 0;
    for (const auto & ad : adapters) {
        bytes += (ad.A_host.size() + ad.B_host.size() +
                  ad.A_slow.size() + ad.B_slow.size() +
                  ad.A_m.size() + ad.B_m.size() +
                  ad.A_v.size() + ad.B_v.size() +
                  ad.A_trace.size() + ad.B_trace.size()) * sizeof(float);
    }
    bytes += output_mirror.size();
    bytes += proj_matrix.size() * sizeof(float);
    bytes += ep_keys.size() * sizeof(float);
    bytes += ep_meta.size() * sizeof(llama_cl_episode_meta);
    bytes += (ep_keys_host_f16.size() + ep_vals_host_f16.size()) * sizeof(ggml_fp16_t);
    bytes += ep_gpu_tokens.size() * sizeof(llama_token);
    bytes += ep_gpu_utility.size() * sizeof(float);
    bytes += ep_gpu_step.size() * sizeof(uint64_t);
    bytes += (w_v.size() + last_h.size()) * sizeof(float);
    return bytes;
}

void llama_continual_state::get_status(llama_cl_status * status) const {
    if (!status) {
        return;
    }
    std::memset(status, 0, sizeof(*status));
    status->initialized          = (buf_dev != nullptr);
    status->enabled              = enabled;
    status->auto_learn           = params.auto_learn;
    status->episodic_enabled     = params.episodic_enabled;
    status->value_head_enabled   = params.value_head_enabled;
    status->n_plastic_layers     = params.n_plastic_layers;
    status->n_adapters           = (int32_t) adapters.size();
    status->total_steps          = total_steps;
    status->total_tokens_seen    = total_tokens_seen;
    status->total_tokens_learned = total_tokens_learned;
    status->total_tokens_skipped = total_tokens_skipped;
    status->gpu_bytes            = gpu_bytes;
    status->cpu_bytes            = estimate_cpu_bytes();
    status->mean_surprise        = mean_surprise;
    status->last_surprise        = last_surprise;
    status->snr_pass_rate        = snr_pass_rate;
    status->episodic_count       = (uint32_t) ep_meta.size();
    status->episodic_gpu_count   = (uint32_t) ep_gpu_count;
    status->episodic_hits        = episodic_hits;
    status->episodic_rewards     = episodic_rewards;
    status->episodic_penalties   = episodic_penalties;
    status->value_forecast       = last_value;
    status->last_td_credit       = last_td_credit;
    status->feedback_count       = feedback_count;

    double b_norm_sq = 0.0;
    for (const auto & ad : adapters) {
        for (float v : ad.B_host) {
            b_norm_sq += (double) v * (double) v;
        }
    }
    status->plastic_l2_norm = std::sqrt(b_norm_sq);
}

bool llama_continual_state::save(const char * dir) const {
    if (!dir || dir[0] == '\0') {
        return false;
    }
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        LLAMA_LOG_ERROR("%s: failed to create directory '%s': %s\n", __func__, dir, ec.message().c_str());
        return false;
    }
    const std::string base(dir);

    // 1. plastic.bin
    {
        std::ofstream os(base + "/plastic.bin", std::ios::binary | std::ios::trunc);
        if (!os) {
            LLAMA_LOG_ERROR("%s: failed to open %s/plastic.bin for write\n", __func__, dir);
            return false;
        }
        const uint32_t magic = CL_MAGIC_PLASTIC;
        const uint32_t ver   = CL_FILE_VERSION;
        const int32_t  n_ad  = (int32_t) adapters.size();
        bool ok = write_pod(os, magic) && write_pod(os, ver) &&
                  write_pod(os, n_embd) && write_pod(os, n_layer) &&
                  write_pod(os, params.n_plastic_layers) && write_pod(os, n_ad) &&
                  write_pod(os, total_steps) && write_pod(os, total_tokens_seen) &&
                  write_pod(os, total_tokens_learned) && write_pod(os, total_tokens_skipped) &&
                  write_pod(os, opt_step) &&
                  write_pod(os, mean_surprise) && write_pod(os, last_surprise) &&
                  write_pod(os, snr_pass_rate);
        for (const auto & ad : adapters) {
            ok = ok && write_pod(os, ad.layer_idx) && write_pod(os, ad.rank) &&
                 write_vec(os, ad.A_host) && write_vec(os, ad.B_host) &&
                 write_vec(os, ad.A_slow) && write_vec(os, ad.B_slow) &&
                 write_vec(os, ad.A_m)    && write_vec(os, ad.B_m)    &&
                 write_vec(os, ad.A_v)    && write_vec(os, ad.B_v)    &&
                 write_vec(os, ad.A_trace)&& write_vec(os, ad.B_trace);
        }
        if (!ok) {
            LLAMA_LOG_ERROR("%s: failed writing %s/plastic.bin\n", __func__, dir);
            return false;
        }
    }

    // 2. episodic.bin
    {
        std::ofstream os(base + "/episodic.bin", std::ios::binary | std::ios::trunc);
        if (!os) {
            return false;
        }
        const uint32_t magic = CL_MAGIC_EPISODIC;
        const uint32_t ver   = CL_FILE_VERSION;
        const uint32_t n_ep  = (uint32_t) ep_meta.size();
        bool ok = write_pod(os, magic) && write_pod(os, ver) &&
                  write_pod(os, n_embd) && write_pod(os, params.episodic_proj_dim) &&
                  write_pod(os, n_ep) &&
                  write_pod(os, episodic_hits) && write_pod(os, episodic_rewards) &&
                  write_pod(os, episodic_penalties) &&
                  write_vec(os, proj_matrix) && write_vec(os, ep_keys) &&
                  write_vec(os, ep_meta);
        if (!ok) {
            return false;
        }
    }

    // 2b. episodic_gpu.bin (fixed-address GPU episodic bank)
    {
        std::ofstream os(base + "/episodic_gpu.bin", std::ios::binary | std::ios::trunc);
        if (!os) {
            return false;
        }
        const uint32_t magic = CL_MAGIC_EPISODIC_GPU;
        const uint32_t ver   = CL_FILE_VERSION;
        const int32_t  n_cap = N_EP_GPU;
        bool ok = write_pod(os, magic) && write_pod(os, ver) &&
                  write_pod(os, n_embd) && write_pod(os, n_cap) &&
                  write_pod(os, ep_gpu_count) &&
                  write_vec(os, ep_keys_host_f16) && write_vec(os, ep_vals_host_f16) &&
                  write_vec(os, ep_gpu_tokens) && write_vec(os, ep_gpu_utility) &&
                  write_vec(os, ep_gpu_step);
        if (!ok) {
            return false;
        }
    }

    // 3. value_head.bin
    {
        std::ofstream os(base + "/value_head.bin", std::ios::binary | std::ios::trunc);
        if (!os) {
            return false;
        }
        const uint32_t magic = CL_MAGIC_VALUE;
        const uint32_t ver   = CL_FILE_VERSION;
        const uint8_t hp = has_prev_value ? 1u : 0u;
        const uint8_t hl = has_last_h ? 1u : 0u;
        bool ok = write_pod(os, magic) && write_pod(os, ver) &&
                  write_pod(os, n_embd) && write_pod(os, b_v) &&
                  write_pod(os, prev_value) && write_pod(os, last_value) &&
                  write_pod(os, last_td_credit) && write_pod(os, feedback_count) &&
                  write_pod(os, hp) && write_pod(os, hl) &&
                  write_vec(os, w_v) && write_vec(os, last_h);
        if (!ok) {
            return false;
        }
    }

    // 4. neuron_stats.bin
    {
        std::ofstream os(base + "/neuron_stats.bin", std::ios::binary | std::ios::trunc);
        if (!os) {
            return false;
        }
        const uint32_t magic = CL_MAGIC_NEURONS;
        const uint32_t ver   = CL_FILE_VERSION;
        const uint32_t n_ls  = (uint32_t) neuron_stats.size();
        bool ok = write_pod(os, magic) && write_pod(os, ver) &&
                  write_pod(os, n_ls) && write_vec(os, neuron_stats);
        if (!ok) {
            return false;
        }
    }

    LLAMA_LOG_INFO("%s: saved Glimmer-CL state to '%s' (steps=%llu, episodes=%zu)\n",
            __func__, dir, (unsigned long long) total_steps, ep_meta.size());
    return true;
}

bool llama_continual_state::load(const char * dir) {
    if (!dir || dir[0] == '\0') {
        return false;
    }
    const std::string base(dir);

    // 1. plastic.bin (required)
    {
        std::ifstream is(base + "/plastic.bin", std::ios::binary);
        if (!is) {
            LLAMA_LOG_ERROR("%s: failed to open %s/plastic.bin\n", __func__, dir);
            return false;
        }
        uint32_t magic = 0, ver = 0;
        int32_t f_embd = 0, f_layer = 0, f_plastic = 0, f_ad = 0;
        if (!read_pod(is, magic) || !read_pod(is, ver) ||
            magic != CL_MAGIC_PLASTIC || ver != CL_FILE_VERSION) {
            LLAMA_LOG_ERROR("%s: invalid plastic.bin header\n", __func__);
            return false;
        }
        if (!read_pod(is, f_embd) || !read_pod(is, f_layer) ||
            !read_pod(is, f_plastic) || !read_pod(is, f_ad) ||
            f_embd != n_embd || f_layer != n_layer ||
            f_plastic != params.n_plastic_layers || f_ad != (int32_t) adapters.size()) {
            LLAMA_LOG_ERROR("%s: plastic.bin shape mismatch (got embd=%d layer=%d plastic=%d ad=%d)\n",
                    __func__, f_embd, f_layer, f_plastic, f_ad);
            return false;
        }

        uint64_t l_steps = 0, l_seen = 0, l_learned = 0, l_skipped = 0, l_opt = 0;
        double l_ms = 0.0, l_ls = 0.0, l_snr = 0.0;
        bool ok = read_pod(is, l_steps) && read_pod(is, l_seen) &&
                  read_pod(is, l_learned) && read_pod(is, l_skipped) &&
                  read_pod(is, l_opt) &&
                  read_pod(is, l_ms) && read_pod(is, l_ls) && read_pod(is, l_snr);
        if (!ok) {
            return false;
        }

        for (auto & ad : adapters) {
            int32_t li = 0, rk = 0;
            if (!read_pod(is, li) || !read_pod(is, rk) || li != ad.layer_idx || rk != ad.rank) {
                LLAMA_LOG_ERROR("%s: adapter mismatch in plastic.bin (expected layer=%d rank=%d, got %d/%d)\n",
                        __func__, ad.layer_idx, ad.rank, li, rk);
                return false;
            }
            ok = read_vec(is, ad.A_host) && read_vec(is, ad.B_host) &&
                 read_vec(is, ad.A_slow) && read_vec(is, ad.B_slow) &&
                 read_vec(is, ad.A_m)    && read_vec(is, ad.B_m)    &&
                 read_vec(is, ad.A_v)    && read_vec(is, ad.B_v)    &&
                 read_vec(is, ad.A_trace)&& read_vec(is, ad.B_trace);
            if (!ok) {
                return false;
            }
        }

        total_steps          = l_steps;
        total_tokens_seen    = l_seen;
        total_tokens_learned = l_learned;
        total_tokens_skipped = l_skipped;
        opt_step             = l_opt;
        mean_surprise        = l_ms;
        last_surprise        = l_ls;
        snr_pass_rate        = l_snr;

        sync_weights_to_device();
    }

    // 2. episodic.bin (optional if missing)
    {
        std::ifstream is(base + "/episodic.bin", std::ios::binary);
        if (is) {
            uint32_t magic = 0, ver = 0, n_ep = 0;
            int32_t f_embd = 0, f_pdim = 0;
            if (read_pod(is, magic) && read_pod(is, ver) &&
                magic == CL_MAGIC_EPISODIC && ver == CL_FILE_VERSION &&
                read_pod(is, f_embd) && read_pod(is, f_pdim) &&
                f_embd == n_embd && f_pdim == params.episodic_proj_dim &&
                read_pod(is, n_ep) &&
                read_pod(is, episodic_hits) && read_pod(is, episodic_rewards) &&
                read_pod(is, episodic_penalties)) {
                ep_keys.resize((size_t) n_ep * (size_t) f_pdim);
                ep_meta.resize(n_ep);
                if (!read_vec(is, proj_matrix) || !read_vec(is, ep_keys) || !read_vec(is, ep_meta)) {
                    ep_keys.clear();
                    ep_meta.clear();
                }
            }
        }
    }

    // 2b. episodic_gpu.bin (optional if missing)
    {
        std::ifstream is(base + "/episodic_gpu.bin", std::ios::binary);
        if (is) {
            uint32_t magic = 0, ver = 0;
            int32_t f_embd = 0, f_cap = 0, f_cnt = 0;
            if (read_pod(is, magic) && read_pod(is, ver) &&
                magic == CL_MAGIC_EPISODIC_GPU && ver == CL_FILE_VERSION &&
                read_pod(is, f_embd) && read_pod(is, f_cap) && read_pod(is, f_cnt) &&
                f_embd == n_embd && f_cap == N_EP_GPU && f_cnt >= 0 && f_cnt <= N_EP_GPU) {
                if (read_vec(is, ep_keys_host_f16) && read_vec(is, ep_vals_host_f16) &&
                    read_vec(is, ep_gpu_tokens) && read_vec(is, ep_gpu_utility) &&
                    read_vec(is, ep_gpu_step)) {
                    ep_gpu_count = f_cnt;
                } else {
                    std::fill(ep_keys_host_f16.begin(), ep_keys_host_f16.end(), 0);
                    std::fill(ep_vals_host_f16.begin(), ep_vals_host_f16.end(), 0);
                    std::fill(ep_gpu_tokens.begin(), ep_gpu_tokens.end(), -1);
                    std::fill(ep_gpu_utility.begin(), ep_gpu_utility.end(), 0.0f);
                    std::fill(ep_gpu_step.begin(), ep_gpu_step.end(), 0);
                    ep_gpu_count = 0;
                }
            }
        }
        sync_episodic_to_device(true);
    }

    // 3. value_head.bin (optional if missing)
    {
        std::ifstream is(base + "/value_head.bin", std::ios::binary);
        if (is) {
            uint32_t magic = 0, ver = 0;
            int32_t f_embd = 0;
            uint8_t hp = 0, hl = 0;
            if (read_pod(is, magic) && read_pod(is, ver) &&
                magic == CL_MAGIC_VALUE && ver == CL_FILE_VERSION &&
                read_pod(is, f_embd) && f_embd == n_embd &&
                read_pod(is, b_v) && read_pod(is, prev_value) && read_pod(is, last_value) &&
                read_pod(is, last_td_credit) && read_pod(is, feedback_count) &&
                read_pod(is, hp) && read_pod(is, hl) &&
                read_vec(is, w_v) && read_vec(is, last_h)) {
                has_prev_value = (hp != 0);
                has_last_h     = (hl != 0);
            }
        }
    }

    // 4. neuron_stats.bin (optional if missing)
    {
        std::ifstream is(base + "/neuron_stats.bin", std::ios::binary);
        if (is) {
            uint32_t magic = 0, ver = 0, n_ls = 0;
            if (read_pod(is, magic) && read_pod(is, ver) &&
                magic == CL_MAGIC_NEURONS && ver == CL_FILE_VERSION &&
                read_pod(is, n_ls) && n_ls == (uint32_t) neuron_stats.size()) {
                read_vec(is, neuron_stats);
            }
        }
    }

    LLAMA_LOG_INFO("%s: loaded Glimmer-CL state from '%s' (steps=%llu, episodes=%zu)\n",
            __func__, dir, (unsigned long long) total_steps, ep_meta.size());
    return true;
}

//
// Public C API wrappers
//

bool llama_cl_init(llama_context * ctx, llama_cl_params params) {
    if (!ctx) {
        return false;
    }
    return ctx->cl_init(params);
}

void llama_cl_free(llama_context * ctx) {
    if (!ctx) {
        return;
    }
    ctx->cl_free();
}

bool llama_cl_is_enabled(const llama_context * ctx) {
    if (!ctx) {
        return false;
    }
    const auto * cl = ctx->get_cl_state();
    return cl != nullptr && cl->enabled;
}

void llama_cl_set_enabled(llama_context * ctx, bool enabled) {
    if (!ctx) {
        return;
    }
    auto * cl = ctx->get_cl_state();
    if (!cl) {
        return;
    }
    if (cl->enabled != enabled) {
        cl->enabled = enabled;
        ctx->cl_mark_need_reserve();
    }
}

void llama_cl_set_auto_learn(llama_context * ctx, bool auto_learn) {
    if (!ctx) {
        return;
    }
    auto * cl = ctx->get_cl_state();
    if (!cl) {
        return;
    }
    if (cl->params.auto_learn != auto_learn) {
        cl->params.auto_learn = auto_learn;
        cl->capture_layer_inps = auto_learn;
        cl->pending_valid = false;
        ctx->cl_mark_need_reserve();
    }
}

void llama_cl_set_episodic_enabled(llama_context * ctx, bool enabled) {
    if (!ctx || !ctx->get_cl_state()) {
        return;
    }
    auto * cl = ctx->get_cl_state();
    if (cl->params.episodic_enabled != enabled) {
        ctx->synchronize();
        cl->params.episodic_enabled = enabled;
        cl->sync_episodic_to_device();
    }
}

void llama_cl_set_lr(llama_context * ctx, float lr) {
    if (!ctx || !ctx->get_cl_state()) {
        return;
    }
    ctx->get_cl_state()->params.lr = std::max(0.0f, lr);
}

void llama_cl_set_snr_threshold(llama_context * ctx, float snr_threshold) {
    if (!ctx || !ctx->get_cl_state()) {
        return;
    }
    ctx->get_cl_state()->params.snr_threshold = std::max(0.0f, snr_threshold);
}

void llama_cl_set_surprise_threshold(llama_context * ctx, float surprise_threshold) {
    if (!ctx || !ctx->get_cl_state()) {
        return;
    }
    ctx->get_cl_state()->params.surprise_threshold = std::max(0.0f, surprise_threshold);
}

bool llama_cl_consolidate(llama_context * ctx) {
    if (!ctx || !ctx->get_cl_state()) {
        return false;
    }
    ctx->synchronize();
    ctx->get_cl_state()->consolidate();
    return true;
}

int32_t llama_cl_learn_tokens(llama_context * ctx, const llama_token * tokens, int32_t n_tokens, float weight_scale) {
    return llama_cl_learn_tokens_seq(ctx, tokens, n_tokens, weight_scale, 0);
}

int32_t llama_cl_learn_tokens_seq(llama_context * ctx, const llama_token * tokens, int32_t n_tokens, float weight_scale, llama_seq_id seq_id) {
    if (!ctx || !tokens || n_tokens < 2) {
        return 0;
    }
    return ctx->cl_learn_tokens(tokens, n_tokens, weight_scale, seq_id);
}

void llama_cl_apply_episodic(llama_context * ctx, const float * h, float * logits) {
    if (!ctx || !ctx->get_cl_state()) {
        return;
    }
    ctx->get_cl_state()->apply_episodic(h, logits);
}

void llama_cl_apply_episodic_last(llama_context * ctx, float * logits) {
    if (!ctx) {
        return;
    }
    auto * cl = ctx->get_cl_state();
    if (!cl || !cl->has_last_h || !logits) {
        return;
    }
    cl->apply_episodic(cl->last_h.data(), logits);
}

float llama_cl_feedback(llama_context * ctx, float goal_met) {
    if (!ctx || !ctx->get_cl_state()) {
        return 0.0f;
    }
    ctx->synchronize();
    return ctx->get_cl_state()->apply_feedback(goal_met);
}

bool llama_cl_save(const llama_context * ctx, const char * dir) {
    if (!ctx || !ctx->get_cl_state()) {
        return false;
    }
    return ctx->get_cl_state()->save(dir);
}

bool llama_cl_load(struct llama_context * ctx, const char * dir) {
    if (!ctx || !ctx->get_cl_state()) {
        return false;
    }
    ctx->synchronize();
    return ctx->get_cl_state()->load(dir);
}

bool llama_cl_reset_plastic(llama_context * ctx) {
    if (!ctx || !ctx->get_cl_state()) {
        return false;
    }
    ctx->synchronize();
    ctx->get_cl_state()->reset_plastic();
    return true;
}

bool llama_cl_reset_episodic(llama_context * ctx) {
    if (!ctx || !ctx->get_cl_state()) {
        return false;
    }
    ctx->synchronize();
    ctx->get_cl_state()->reset_episodic();
    return true;
}

bool llama_cl_reset_all(llama_context * ctx) {
    if (!ctx || !ctx->get_cl_state()) {
        return false;
    }
    ctx->synchronize();
    ctx->get_cl_state()->reset_all();
    return true;
}

bool llama_cl_get_status(const llama_context * ctx, llama_cl_status * status) {
    if (!status) {
        return false;
    }
    if (!ctx || !ctx->get_cl_state()) {
        std::memset(status, 0, sizeof(*status));
        return false;
    }
    ctx->get_cl_state()->get_status(status);
    return true;
}

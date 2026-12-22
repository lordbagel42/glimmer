#include "draft-scorer.h"

#include "log.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>

static constexpr uint32_t STATE_MAGIC = 0x32534444;  // "DDS2"

static constexpr uint32_t TABLE_BITS = 20;
static constexpr uint32_t TABLE_SIZE = 1u << TABLE_BITS;

// learning rates, tuned on recorded rounds of agent and chat requests
static constexpr float LR_TABLE   = 0.4f;
static constexpr float LR_UNI     = 0.12f;
static constexpr float LR_SCALE   = 0.003f;
static constexpr float LR_BIAS    = 0.05f;
static constexpr float LR_FLAT    = 0.01f;
static constexpr float INIT_SCALE = 0.62f;
static constexpr float MAX_WEIGHT = 6.0f;
static constexpr float MIN_GRAD   = 1e-3f;
static constexpr float LR_DRAW    = 0.003f;
static constexpr float INIT_PROB  = 1.05f;
static constexpr float INIT_NOISE = 0.55f;
static constexpr float INIT_NONE  = 0.35f;
static constexpr float MIN_LOG_P  = -12.0f;

static uint32_t hash_tokens(uint32_t salt, uint32_t a, uint32_t b, uint32_t c) {
    uint32_t h = salt;
    for (const uint32_t v : { a, b, c }) {
        h = (h ^ v) * 0x9E3779B1u;
        h ^= h >> 15;
    }
    h *= 0x85EBCA77u;
    h ^= h >> 13;
    return h & (TABLE_SIZE - 1);
}

common_draft_scorer::common_draft_scorer(int32_t n_cand, const std::string & fname) : n_cand(n_cand), fname(fname) {
    GGML_ASSERT(n_cand > 0 && n_cand <= MAX_CAND);
    reset();
    if (!fname.empty() && load()) {
        LOG_INF("%s: continuing from the weights in '%s'\n", __func__, fname.c_str());
    }
}

common_draft_scorer::~common_draft_scorer() {
    save();
}

void common_draft_scorer::reset() {
    table.assign(3 * (size_t) TABLE_SIZE, 0.0f);
    for (auto & q : par) {
        q.scale       = INIT_SCALE;
        q.match_long  = 0.5f;
        q.match_short = 0.5f;
        q.none_flat   = 2.0f;
        std::fill_n(q.depth_scale, MAX_DEPTH, 0.0f);
        std::fill_n(q.none, MAX_DEPTH, -2.5f);
    }
    for (auto & d : draw) {
        std::fill_n(d.prob, MAX_DEPTH, INIT_PROB);
        std::fill_n(d.noise, MAX_DEPTH, INIT_NOISE);
        std::fill_n(d.none, MAX_DEPTH, INIT_NONE);
    }
}

void common_draft_scorer::eval(const context & ctx, const float * ids, const float * scores, features & f) const {
    f.par   = &par[ctx.temp <= 0.3f ? 0 : ctx.temp <= 0.8f ? 1 : 2];
    f.depth = std::clamp(ctx.depth, 0, MAX_DEPTH - 1);

    const params & q     = *f.par;
    const float    s_max = *std::max_element(scores, scores + n_cand);
    const float    scale = q.scale + q.depth_scale[f.depth];

    float sum = 0.0f;
    float z[MAX_CAND + 1];
    for (int32_t k = 0; k < n_cand; ++k) {
        const llama_token id = (llama_token) ids[k];

        f.delta[k] = scores[k] - s_max;
        f.i_uni[k] = hash_tokens(1, id, 0, 0);
        f.i_bi[k]  = TABLE_SIZE + hash_tokens(2, id, ctx.prev1, 0);
        f.i_tri[k] = 2 * TABLE_SIZE + hash_tokens(3, id, ctx.prev1, ctx.prev2);

        sum += std::exp(f.delta[k]);
        z[k] = scale * f.delta[k] + table[f.i_uni[k]] + table[f.i_bi[k]] + table[f.i_tri[k]];
        if (id == ctx.match_long) {
            z[k] += q.match_long;
        } else if (id == ctx.match_short) {
            z[k] += q.match_short;
        }
        if (!ctx.penalty.empty()) {
            z[k] -= ctx.penalty[k] / std::max(ctx.temp, 0.3f);
        }
    }
    f.flat    = std::log(sum);
    z[n_cand] = q.none[f.depth] + q.none_flat * f.flat;

    const float z_max = *std::max_element(z, z + n_cand + 1);
    sum               = 0.0f;
    for (int32_t k = 0; k <= n_cand; ++k) {
        f.p[k] = std::exp(z[k] - z_max);
        sum += f.p[k];
    }
    for (int32_t k = 0; k <= n_cand; ++k) {
        f.p[k] /= sum;
    }
}

void common_draft_scorer::eval_draw(const context &  ctx,
                                    const float *    ids,
                                    const features & f,
                                    float *          noise,
                                    float *          p_draw) const {
    const draw_params & d = draw[f.par - par];

    float z[MAX_CAND + 1];
    for (int32_t k = 0; k <= n_cand; ++k) {
        z[k] = d.prob[f.depth] * std::max(std::log(f.p[k]), MIN_LOG_P);
        if (k < n_cand) {
            noise[k] = ctx.noise.gumbel((llama_token) ids[k]);
            z[k] += d.noise[f.depth] * noise[k];
        } else {
            z[k] += d.none[f.depth];
        }
    }
    const float z_max = *std::max_element(z, z + n_cand + 1);
    float       sum   = 0.0f;
    for (int32_t k = 0; k <= n_cand; ++k) {
        p_draw[k] = std::exp(z[k] - z_max);
        sum += p_draw[k];
    }
    for (int32_t k = 0; k <= n_cand; ++k) {
        p_draw[k] /= sum;
    }
}

void common_draft_scorer::predict(const context & ctx, const float * ids, const float * scores, float * p) const {
    features f;
    eval(ctx, ids, scores, f);
    if (ctx.noise.enabled) {
        float noise[MAX_CAND];
        float p_draw[MAX_CAND + 1];
        eval_draw(ctx, ids, f, noise, p_draw);
        std::copy_n(p_draw, n_cand, p);
        return;
    }
    std::copy_n(f.p, n_cand, p);
}

void common_draft_scorer::learn(const context & ctx,
                                const float *   ids,
                                const float *   scores,
                                const float *   y,
                                float           weight,
                                llama_token     drawn) {
    features f;
    eval(ctx, ids, scores, f);
    if (!std::isfinite(f.p[n_cand]) || !(weight > 0.0f)) {
        return;
    }

    params & q = par[f.par - par];

    // gradient of the cross entropy between the target distribution and the prediction
    const auto step = [&](float & w, float lr, float g, float limit) {
        w = std::clamp(w + lr * weight * g, -limit, limit);
    };

    if (ctx.noise.enabled && drawn != LLAMA_TOKEN_NULL) {
        float noise[MAX_CAND];
        float p_draw[MAX_CAND + 1];
        eval_draw(ctx, ids, f, noise, p_draw);

        float g_prob  = 0.0f;
        float g_noise = 0.0f;
        float y_miss  = 1.0f;
        for (int32_t k = 0; k <= n_cand; ++k) {
            const float hit = k == n_cand ? y_miss : (llama_token) ids[k] == drawn ? 1.0f : 0.0f;
            const float g   = hit - p_draw[k];
            g_prob += g * std::max(std::log(f.p[k]), MIN_LOG_P);
            if (k < n_cand) {
                g_noise += g * noise[k];
                y_miss -= hit;
            }
        }
        draw_params & d = draw[f.par - par];
        step(d.prob[f.depth], LR_DRAW, g_prob, 20.0f);
        step(d.noise[f.depth], LR_DRAW, g_noise, 20.0f);
        step(d.none[f.depth], LR_BIAS, y_miss - p_draw[n_cand], 20.0f);
    }

    float y_none  = 1.0f;
    float g_scale = 0.0f;
    for (int32_t k = 0; k < n_cand; ++k) {
        const llama_token id = (llama_token) ids[k];
        const float       g  = y[k] - f.p[k];
        y_none -= y[k];
        g_scale += g * f.delta[k];
        if (std::fabs(g) > MIN_GRAD) {
            step(table[f.i_uni[k]], LR_UNI, g, MAX_WEIGHT);
            step(table[f.i_bi[k]], LR_TABLE, g, MAX_WEIGHT);
            step(table[f.i_tri[k]], LR_TABLE, g, MAX_WEIGHT);
        }
        if (id == ctx.match_long) {
            step(q.match_long, LR_BIAS, g, MAX_WEIGHT);
        } else if (id == ctx.match_short) {
            step(q.match_short, LR_BIAS, g, MAX_WEIGHT);
        }
    }
    const float g_none = std::max(0.0f, y_none) - f.p[n_cand];

    step(q.scale, LR_SCALE, g_scale, 4.0f);
    step(q.depth_scale[f.depth], LR_SCALE, g_scale, 4.0f);
    step(q.none[f.depth], LR_BIAS, g_none, 2 * MAX_WEIGHT);
    step(q.none_flat, LR_FLAT, g_none * f.flat, MAX_WEIGHT);
    q.scale = std::max(q.scale, 0.1f);

    ++n_unsaved;
}

bool common_draft_scorer::load() {
    std::ifstream f(fname, std::ios::binary);
    if (!f) {
        return false;
    }
    uint32_t hdr[4] = {};
    f.read((char *) hdr, sizeof(hdr));
    f.read((char *) par, sizeof(par));
    f.read((char *) draw, sizeof(draw));
    f.read((char *) table.data(), table.size() * sizeof(float));

    const auto finite = [](const float * p, size_t n) {
        return std::all_of(p, p + n, [](float x) { return std::isfinite(x); });
    };
    if (!f || hdr[0] != STATE_MAGIC || hdr[1] != (uint32_t) n_cand || hdr[2] != sizeof(par) + sizeof(draw) ||
        hdr[3] != TABLE_SIZE || !finite((const float *) par, sizeof(par) / (sizeof(float))) ||
        !finite((const float *) draw, sizeof(draw) / (sizeof(float))) || !finite(table.data(), table.size())) {
        LOG_WRN("%s: ignoring '%s', it is damaged or belongs to another draft model\n", __func__, fname.c_str());
        reset();
        return false;
    }
    return true;
}

bool common_draft_scorer::save() {
    if (fname.empty() || n_unsaved == 0) {
        return true;
    }
    n_unsaved = 0;

    const std::string tmp = fname + ".tmp";
    {
        const uint32_t hdr[4] = { STATE_MAGIC, (uint32_t) n_cand, (uint32_t) (sizeof(par) + sizeof(draw)), TABLE_SIZE };
        std::ofstream  f(tmp, std::ios::binary | std::ios::trunc);
        f.write((const char *) hdr, sizeof(hdr));
        f.write((const char *) par, sizeof(par));
        f.write((const char *) draw, sizeof(draw));
        f.write((const char *) table.data(), table.size() * sizeof(float));
        f.close();
        if (!f) {
            LOG_WRN("%s: cannot write '%s'\n", __func__, tmp.c_str());
            return false;
        }
    }
    if (std::rename(tmp.c_str(), fname.c_str()) != 0) {
        LOG_WRN("%s: cannot replace '%s'\n", __func__, fname.c_str());
        return false;
    }
    return true;
}

#pragma once

#include "llama.h"

#include <cstdint>
#include <string>
#include <vector>

// Turns the candidate scores of a draft model into the probabilities that the target model takes each
// candidate, and learns from the target distribution after every verified draft token.
// The model is a softmax over the candidates plus one class for "none of them", with these logits:
//   candidate: scale[depth] * (score - best score) + weight(token) + weight(previous token, token)
//              + weight(previous 2 tokens, token) + a bonus if the token repeats the context
//   none:      bias[depth] + a multiple of the log partition of the scores, which is high for flat scores
struct common_draft_scorer {
    static constexpr int MAX_DEPTH = 32;
    static constexpr int MAX_CAND  = 32;

    // where a set of candidates was proposed
    struct context {
        int32_t     depth       = 0;  // number of draft tokens before it
        llama_token prev2       = LLAMA_TOKEN_NULL;
        llama_token prev1       = LLAMA_TOKEN_NULL;
        llama_token match_long  = LLAMA_TOKEN_NULL;  // what followed the last occurrence of (prev2, prev1)
        llama_token match_short = LLAMA_TOKEN_NULL;  // what followed the last occurrence of prev1
        float       temp        = 1.0f;              // sampling temperature of the target
    };

    // fname stores the learned weights (empty: do not store them)
    common_draft_scorer(int32_t n_cand, const std::string & fname);
    ~common_draft_scorer();

    // ids and scores have n_cand entries; p gets the probability of each candidate
    void predict(const context & ctx, const float * ids, const float * scores, float * p) const;

    // y is the target probability of each candidate, weight is the probability that the target gets here
    void learn(const context & ctx, const float * ids, const float * scores, const float * y, float weight);

    bool save();

    uint64_t n_unsaved = 0;  // calls of learn() since the last save

  private:
    // the best scale depends on how sharp the target distribution is, so there is one set for each range of temperatures
    struct params {
        float scale;
        float match_long;
        float match_short;
        float none_flat;
        float depth_scale[MAX_DEPTH];
        float none[MAX_DEPTH];
    };

    static constexpr int N_TEMPS = 3;

    struct features {
        const params * par;
        int32_t        depth;
        float          flat;
        float          delta[MAX_CAND];
        uint32_t       i_uni[MAX_CAND];
        uint32_t       i_bi[MAX_CAND];
        uint32_t       i_tri[MAX_CAND];
        float          p[MAX_CAND + 1];
    };

    int32_t     n_cand;
    std::string fname;

    params             par[N_TEMPS];
    std::vector<float> table;  // hashed weights of 1, 2 and 3 tokens

    void eval(const context & ctx, const float * ids, const float * scores, features & f) const;
    void reset();
    bool load();
};

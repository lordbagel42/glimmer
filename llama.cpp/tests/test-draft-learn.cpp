// The draft vocabulary must bring in the tokens in use, keep the rows of the tokens that still matter and
// remember what it learned after a restart. The draft scorer must learn the probabilities of the target.

#include "draft-scorer.h"
#include "draft-vocab.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"

#undef NDEBUG
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

static constexpr int64_t N_EMBD = 8;

// a head whose row for token id holds 100*id + column, so that a misplaced row is visible
struct test_head {
    ggml_context_ptr        ctx;
    ggml_backend_buffer_ptr buf;
    ggml_tensor *           head;
    ggml_tensor *           d2t;

    explicit test_head(const std::vector<int32_t> & ids) {
        ctx.reset(ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true }));
        head = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, N_EMBD, ids.size());
        d2t  = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, ids.size());
        ggml_set_name(head, "output.weight");
        ggml_set_name(d2t, "d2t");
        buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
        for (size_t r = 0; r < ids.size(); ++r) {
            ((int32_t *) d2t->data)[r] = ids[r];
            for (int64_t c = 0; c < N_EMBD; ++c) {
                ((float *) head->data)[r * N_EMBD + c] = 100.0f * ids[r] + c;
            }
        }
    }

    // every row must hold the weights of the token that d2t names, without duplicates
    std::vector<int32_t> check() const {
        std::vector<int32_t> ids((int32_t *) d2t->data, (int32_t *) d2t->data + d2t->ne[0]);
        for (size_t r = 0; r < ids.size(); ++r) {
            for (int64_t c = 0; c < N_EMBD; ++c) {
                assert(((float *) head->data)[r * N_EMBD + c] == 100.0f * ids[r] + c);
            }
            for (size_t q = 0; q < r; ++q) {
                assert(ids[q] != ids[r]);
            }
        }
        return ids;
    }
};

static void test_vocab() {
    const std::string fname_rows  = "test-draft-learn-rows.gguf";
    const std::string fname_state = "test-draft-learn-state.bin";
    std::remove(fname_state.c_str());

    {
        // tokens 0..19 are available, but not in id order, and token 50 is not
        std::vector<int32_t> ids;
        for (int32_t i = 0; i < 20; ++i) {
            ids.push_back((i * 7) % 20);
        }
        test_head        src(ids);
        gguf_context_ptr gguf(gguf_init_empty());
        gguf_add_tensor(gguf.get(), src.d2t);
        gguf_add_tensor(gguf.get(), src.head);
        assert(gguf_write_to_file(gguf.get(), fname_rows.c_str(), false));
    }

    const std::vector<int32_t> base = { 3, 1, 50, 2, 5, 4 };

    {
        test_head          h(base);
        common_draft_vocab v(h.head, h.d2t, fname_rows, fname_state);
        assert(h.check() == base);

        // 5 is the unused token with the highest id, 50 cannot come back and must stay
        const std::vector<llama_token> prompt = { 1, 4, 17, 17, 99999, -1 };
        v.see_prompt(prompt.data(), prompt.size());
        assert(v.has_pending() && !v.contains(17));
        assert(v.apply() == 1);
        assert((h.check() == std::vector<int32_t>{ 3, 1, 50, 2, 17, 4 }));

        // tokens of the prompt stay, although 4 now has the highest id of the original tokens
        const std::vector<llama_token> output = { 9, 9, 9, 12, 13, 51 };
        v.see_output(output.data(), output.size());
        assert(v.n_output == 6 && v.n_output_miss == 6);
        assert(v.apply() == 2);  // rows of 3 and 2, then every row is in use
        const auto ids = h.check();
        assert(v.contains(1) && v.contains(4) && v.contains(17) && v.contains(50) && v.contains(9));
        assert(!v.contains(3) && !v.contains(2));
        assert(ids.size() == base.size());

        // the tokens of an old prompt give way to the tokens of a new one
        const std::vector<llama_token> other = { 6, 7 };
        for (int i = 0; i < 20; ++i) {
            v.see_prompt(other.data(), other.size());
        }
        assert(v.apply() == 2);
        h.check();
        assert(v.contains(6) && v.contains(7) && v.contains(9) && !v.contains(17) && !v.contains(4));
    }

    {
        // the restart begins with the most used tokens of the last run
        test_head          h(base);
        common_draft_vocab v(h.head, h.d2t, fname_rows, fname_state);
        h.check();
        assert(v.contains(9) && v.contains(50));
        assert(!v.has_pending());
    }

    {
        // a head with another row format must be refused
        test_head     h(base);
        ggml_tensor * f16    = ggml_new_tensor_2d(h.ctx.get(), GGML_TYPE_F16, N_EMBD, base.size());
        bool          failed = false;
        try {
            common_draft_vocab v(f16, h.d2t, fname_rows, "");
        } catch (const std::exception &) {
            failed = true;
        }
        assert(failed);
    }

    std::remove(fname_rows.c_str());
    std::remove(fname_state.c_str());
}

static void test_scorer() {
    const std::string fname = "test-draft-learn-scorer.bin";
    std::remove(fname.c_str());

    // the draft likes token 10 best, but after token 5 the target prefers token 12 and often takes a token
    // that is not a candidate; after token 6 the target agrees with the draft
    const float ids[]    = { 10, 11, 12 };
    const float scores[] = { 9.0f, 7.0f, 6.0f };
    const float y5[]     = { 0.1f, 0.0f, 0.6f };
    const float y6[]     = { 0.9f, 0.1f, 0.0f };

    common_draft_scorer::context after5;
    after5.prev1 = 5;
    common_draft_scorer::context after6;
    after6.prev1 = 6;

    const auto near = [](const float * p, const float * y) {
        return std::fabs(p[0] - y[0]) < 0.05f && std::fabs(p[1] - y[1]) < 0.05f && std::fabs(p[2] - y[2]) < 0.05f;
    };

    float p5[3];
    float p6[3];
    {
        common_draft_scorer s(3, fname);
        s.predict(after5, ids, scores, p5);
        assert(p5[0] > p5[1] && p5[1] > p5[2] && p5[0] + p5[1] + p5[2] < 1.0f);

        for (int i = 0; i < 500; ++i) {
            s.learn(after5, ids, scores, y5, 1.0f, LLAMA_TOKEN_NULL);
            s.learn(after6, ids, scores, y6, 1.0f, LLAMA_TOKEN_NULL);
        }
        s.predict(after5, ids, scores, p5);
        s.predict(after6, ids, scores, p6);
        assert(near(p5, y5) && near(p6, y6));
    }
    {
        common_draft_scorer s(3, fname);
        float               q[3];
        s.predict(after5, ids, scores, q);
        assert(q[0] == p5[0] && q[1] == p5[1] && q[2] == p5[2]);
    }
    {
        // a damaged file must not stop the start or leave broken weights
        std::ofstream(fname, std::ios::binary | std::ios::trunc) << "damaged";
        common_draft_scorer s(3, fname);
        float               q[3];
        s.predict(after5, ids, scores, q);
        assert(q[0] > q[1] && q[1] > q[2]);
    }
    std::remove(fname.c_str());
}

// a draw with shared noise must follow the probabilities of the target, and the scorer must learn to predict it
static void test_shared_noise() {
    static constexpr int N = 5;

    const float ids[N]    = { 700, 3, 90000, 41, 8 };
    const float scores[N] = { 2.0f, 1.5f, 1.0f, 0.0f, -1.0f };
    const float y[N]      = { 0.45f, 0.10f, 0.25f, 0.15f, 0.05f };

    const auto draw = [&](const common_shared_noise & noise) {
        int best = 0;
        for (int k = 1; k < N; ++k) {
            if (std::log(y[k]) + noise.gumbel((llama_token) ids[k]) >
                std::log(y[best]) + noise.gumbel((llama_token) ids[best])) {
                best = k;
            }
        }
        return best;
    };

    static constexpr int n = 200000;

    std::vector<double> count(N, 0.0);
    std::vector<double> pair(N * N, 0.0);
    int                 prev = 0;
    for (int i = 0; i < n; ++i) {
        const int cur = draw({ true, 1234, (uint64_t) i });
        count[cur] += 1.0 / n;
        pair[prev * N + cur] += 1.0 / n;
        prev = cur;
    }
    for (int k = 0; k < N; ++k) {
        assert(std::fabs(count[k] - y[k]) < 0.005);
        for (int j = 0; j < N; ++j) {
            // draws of consecutive tokens must be independent
            assert(std::fabs(pair[k * N + j] - y[k] * y[j]) < 0.005);
        }
    }

    common_draft_scorer scorer(N, "");
    int                 n_hit = 0;
    for (int i = 0; i < 20000; ++i) {
        common_draft_scorer::context ctx;
        ctx.noise = { true, 77, (uint64_t) i };

        float p[N];
        scorer.predict(ctx, ids, scores, p);
        const int cur = draw(ctx.noise);
        if (i >= 10000) {
            n_hit += std::max_element(p, p + N) - p == cur;
        }
        scorer.learn(ctx, ids, scores, y, 1.0f, (llama_token) ids[cur]);
    }
    // without the noise the best guess is right in 45% of the cases
    assert(n_hit > 9000);
}

int main() {
    test_vocab();
    test_scorer();
    test_shared_noise();
    return 0;
}

// scratch checks of the Glimmer QSA path on a tiny random model
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

static const int NV = 128, NE = 128, NH = 4, NKV = 2, HD = 64, NL = 4, FF = 128, IH = 16, ID = 128, K = 4;
static const float EPS = 1e-5f;
static std::vector<float> knorm[NL];

static void make_model(const char * path) {
    std::mt19937 rng(7);
    ggml_context * ctx = ggml_init({ 64u*1024*1024, nullptr, false });
    gguf_context * g = gguf_init_empty();
    std::string a = "muse-glimmer.";
    gguf_set_val_str(g, "general.architecture", "muse-glimmer");
    auto u = [&](const char * k, uint32_t v) { gguf_set_val_u32(g, (a + k).c_str(), v); };
    auto f = [&](const char * k, float v) { gguf_set_val_f32(g, (a + k).c_str(), v); };
    u("vocab_size", NV); u("context_length", 4096); u("embedding_length", NE); u("block_count", NL); u("feed_forward_length", FF);
    u("attention.head_count", NH); u("attention.head_count_kv", NKV); u("attention.key_length", HD); u("attention.value_length", HD);
    u("rope.dimension_count", HD); f("rope.freq_base", 10000.0f);
    f("attention.layer_norm_rms_epsilon", EPS); u("attention.sliding_window", 32); f("logit_scale", 1.0f);
    uint32_t pat[NL] = {1, 0, 1, 0}, ratio[NL] = {0, K, 0, K};
    gguf_set_arr_data(g, (a + "attention.sliding_window_pattern").c_str(), GGUF_TYPE_UINT32, pat, NL);
    gguf_set_arr_data(g, (a + "attention.compress_ratios").c_str(), GGUF_TYPE_UINT32, ratio, NL);
    u("attention.indexer.head_count", IH); u("attention.indexer.key_length", ID); u("attention.indexer.top_k", 16);
    gguf_set_val_str(g, "tokenizer.ggml.model", "none");
    auto t = [&](std::string n, int64_t n0, int64_t n1, float mean, float sd) {
        ggml_tensor * x = n1 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n0, n1) : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n0);
        std::normal_distribution<float> d(mean, sd);
        for (int64_t i = 0; i < ggml_nelements(x); ++i) ((float *) x->data)[i] = d(rng);
        ggml_set_name(x, (n + ".weight").c_str());
        gguf_add_tensor(g, x);
        return (float *) x->data;
    };
    const float s = 1.0f/sqrtf(NE);
    t("token_embd", NE, NV, 0, 1); t("output_norm", NE, 0, 1, 0.1f); t("output", NE, NV, 0, s);
    for (int i = 0; i < NL; ++i) {
        std::string b = "blk." + std::to_string(i) + ".";
        t(b + "attn_norm", NE, 0, 1, 0.1f); t(b + "post_attention_norm", NE, 0, 1, 0.1f);
        t(b + "attn_q", NE, HD*NH, 0, s); t(b + "attn_k", NE, HD*NKV, 0, s); t(b + "attn_v", NE, HD*NKV, 0, s);
        t(b + "attn_gate", NE, HD*NH, 0, s); t(b + "attn_output", HD*NH, NE, 0, s);
        t(b + "attn_q_norm", HD, 0, 2, 0.1f); t(b + "attn_k_norm", HD, 0, 1, 0.0f);
        t(b + "ffn_norm", NE, 0, 1, 0.1f); t(b + "post_ffw_norm", NE, 0, 1, 0.1f);
        t(b + "ffn_gate", NE, FF, 0, s); t(b + "ffn_up", NE, FF, 0, s); t(b + "ffn_down", FF, NE, 0, s);
        if (ratio[i]) {
            t(b + "indexer.q_proj", NE, IH*ID, 0, s); t(b + "indexer.k_proj", NE, ID, 0, s); t(b + "indexer.q_norm", ID, 0, 1, 0.2f);
            float * kn = t(b + "indexer.k_norm", ID, 0, 1, 0.2f);
            knorm[i].assign(kn, kn + ID);
        }
    }
    gguf_write_to_file(g, path, false);
    gguf_free(g); ggml_free(ctx);
}

struct cap { std::map<std::string, std::vector<uint8_t>> d; std::map<std::string, std::vector<int64_t>> ne; bool on = false; };
static bool cb(ggml_tensor * t, bool ask, void * ud) {
    cap & c = *(cap *) ud;
    const bool want = c.on && (!strncmp(t->name, "indexer_k_raw", 13) || !strncmp(t->name, "indexer_q-", 10) || !strncmp(t->name, "indexer_far_", 12));
    if (ask) return want;
    if (want) { auto & v = c.d[t->name]; v.resize(ggml_nbytes(t)); ggml_backend_tensor_get(t, v.data(), 0, v.size()); c.ne[t->name] = { t->ne[0], t->ne[1], t->ne[2] }; }
    return true;
}

struct cfg { const char * qsa = "1"; int topk = 16; int pin = 0; ggml_type kv = GGML_TYPE_F16; int seqs = 1; int ub = 64; int ctx = 2048; };
static llama_context * mk(llama_model * m, const cfg & c, cap * cp = nullptr) {
    setenv("GLIMMER_QSA", c.qsa, 1); setenv("GLIMMER_QSA_TOPK", std::to_string(c.topk).c_str(), 1); setenv("GLIMMER_QSA_PIN_RECENT", std::to_string(c.pin).c_str(), 1);
    auto p = llama_context_default_params();
    p.n_ctx = c.ctx; p.n_batch = 512; p.n_ubatch = c.ub; p.n_seq_max = c.seqs; p.kv_unified = true; p.n_threads = p.n_threads_batch = 2;
    p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; p.type_k = p.type_v = c.kv; p.swa_full = true;
    p.type_k_swa = p.type_v_swa = c.kv;
    if (cp) { p.cb_eval = cb; p.cb_eval_user_data = cp; }
    llama_context * r = llama_init_from_model(m, p);
    if (!r) { fprintf(stderr, "ctx failed\n"); exit(1); }
    return r;
}

struct tok { llama_token t; int pos; std::vector<int> s; };
static bool dec(llama_context * c, const std::vector<tok> & v) {
    llama_batch b = llama_batch_init(v.size(), 0, 64);
    b.n_tokens = v.size();
    for (size_t i = 0; i < v.size(); ++i) { b.token[i] = v[i].t; b.pos[i] = v[i].pos; b.n_seq_id[i] = v[i].s.size(); for (size_t j = 0; j < v[i].s.size(); ++j) b.seq_id[i][j] = v[i].s[j]; b.logits[i] = 1; }
    int r = llama_decode(c, b); llama_batch_free(b);
    if (r) { fprintf(stderr, "decode failed %d\n", r); exit(1); }
    return true;
}
static std::vector<float> lg(llama_context * c, int i) { const float * l = llama_get_logits_ith(c, i); return std::vector<float>(l, l + NV); }
static double nmse(const std::vector<float> & a, const std::vector<float> & b) { double e = 0, s = 0; for (size_t i = 0; i < a.size(); ++i) { e += (a[i]-b[i])*(a[i]-b[i]); s += b[i]*b[i]; } return e/s; }

int main() {
    const char * path = "/tmp/qsa-tiny.gguf";
    make_model(path);
    llama_log_set([](ggml_log_level l, const char * t, void *) { if (l >= GGML_LOG_LEVEL_ERROR) fputs(t, stderr); }, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params();
    if (!getenv("GPU")) mp.n_gpu_layers = 0; else mp.n_gpu_layers = 99;
    llama_model * m = llama_model_load_from_file(path, mp);
    if (!m) return 1;
    std::mt19937 rng(3);
    int fail = 0;
    auto report = [&](const char * n, bool ok, const std::string & x) { printf("%-44s %s  %s\n", n, ok ? "ok" : "FAIL", x.c_str()); fail += !ok; };
    std::vector<llama_token> T(4000); for (auto & x : T) x = rng() % NV;

    if (!getenv("CK")) {
    // A: all pools selected == dense, and a small top_k must differ (else the comparison shows nothing)
    for (ggml_type kv : { GGML_TYPE_F16, GGML_TYPE_Q4_1 }) for (int pin : { 0, 37 }) for (int topk : { 4096, 16 }) {
        cfg c; c.kv = kv; c.pin = pin; c.topk = topk; c.ctx = 1024; cfg d = c; d.qsa = "0";
        llama_context * a = mk(m, c), * b = mk(m, d);
        double mx = 0; int p = 0;
        for (int n : { 1, 2, 3, 200, 1, 1, 1, 1, 1, 64, 7, 130, 1, 1, 9 }) {
            std::vector<tok> v; for (int i = 0; i < n; ++i, ++p) v.push_back({ T[p], p, { 0 } });
            dec(a, v); dec(b, v);
            for (int i = 0; i < n; ++i) mx = std::max(mx, nmse(lg(a, i), lg(b, i)));
        }
        char buf[99]; snprintf(buf, 99, "max nmse %.2e", mx);
        report(("A " + std::string(topk > 1000 ? "equals dense " : "differs from dense ") + ggml_type_name(kv) + " pin " + std::to_string(pin)).c_str(), topk > 1000 ? mx < (kv == GGML_TYPE_F16 ? 1e-6 : 1e-2) : mx > 1e-4, buf);
        llama_free(a); llama_free(b);
    }

    // A with q4_1 is bit-identical below 64 queries per list, above it the dense path uses the tiled CPU kernel
    for (ggml_type kv : { GGML_TYPE_F16, GGML_TYPE_Q4_1 }) {
        cfg d; d.kv = kv; d.qsa = "0"; d.ctx = 1024; setenv("LLAMA_KV_ROWS_DISABLE", "1", 1); llama_context * a = mk(m, d); unsetenv("LLAMA_KV_ROWS_DISABLE"); llama_context * b = mk(m, d);
        double mx = 0; int p = 0;
        for (int n : { 1, 2, 3, 200, 1, 1, 64, 7, 130, 1 }) { std::vector<tok> v; for (int i = 0; i < n; ++i, ++p) v.push_back({ T[p], p, { 0 } }); dec(a, v); dec(b, v); for (int i = 0; i < n; ++i) mx = std::max(mx, nmse(lg(a, i), lg(b, i))); }
        printf("A dense with/without kv_rows, %s: max nmse %.2e\n", ggml_type_name(kv), mx); llama_free(a); llama_free(b);
    }

    // B: the selected pools against a brute force from the captured keys and queries
    for (int pin : { 0, 21 }) {
        cap cp; cp.on = true; cfg c; c.pin = pin; c.topk = 24; c.ctx = 1024;
        llama_context * a = mk(m, c, &cp);
        std::vector<float> raw[NL]; int p = 0, bad = 0, rows = 0, live = 0;
        for (int n : { 5, 60, 1, 1, 1, 1, 1, 33, 64, 1, 2, 64, 1, 50, 1 }) {
            std::vector<tok> v; for (int i = 0; i < n; ++i) v.push_back({ T[p + i], p + i, { 0 } });
            cp.d.clear(); dec(a, v);
            for (int il : { 1, 3 }) {
                std::string sfx = "-" + std::to_string(il);
                const int nfar = p > pin ? (p - pin)/K : 0;
                std::vector<std::vector<float>> pool(nfar, std::vector<float>(ID, 0));
                for (int g = 0; g < nfar; ++g) {
                    double s = 0;
                    for (int e = 0; e < ID; ++e) { for (int k = 0; k < K; ++k) pool[g][e] += raw[il][(g*K + k)*ID + e]/K; s += pool[g][e]*pool[g][e]; }
                    s = 1.0/sqrt(s/ID + EPS); for (int e = 0; e < ID; ++e) pool[g][e] *= s*knorm[il][e];
                }
                const float * q = (const float *) cp.d["indexer_q" + sfx].data();
                const int32_t * fr = (const int32_t *) cp.d["indexer_far_rows" + sfx].data();
                const uint16_t * fm = (const uint16_t *) cp.d["indexer_far_mask" + sfx].data();
                const int64_t nr = cp.ne["indexer_far_rows" + sfx][0], G = cp.ne["indexer_far_mask" + sfx][1]/cp.ne["indexer_far_rows" + sfx][1];
                for (int i = 0; i < n; ++i, ++rows) {
                    std::vector<double> sc(nfar);
                    for (int g = 0; g < nfar; ++g) for (int h = 0; h < IH; ++h) { double x = 0; for (int e = 0; e < ID; ++e) x += q[(i*IH + h)*ID + e]*pool[g][e]; sc[g] += std::max(0.0, x); }
                    std::vector<double> so(sc); std::sort(so.rbegin(), so.rend());
                    const int want = std::min(nfar, c.topk/K);
                    std::vector<int> seen(nfar*K, 0); int cnt = 0; bool ok = true;
                    for (int64_t e = 0; e < nr; ++e) if (fm[i*nr + e] == 0) { int cell = fr[(i/G)*nr + e]; if (cell < 0 || cell >= nfar*K || seen[cell]++) { ok = false; continue; } ++cnt; if (sc[cell/K] < so[want - 1] - 0.03*fabs(so[want - 1])) ok = false; }
                    for (int g = 0; g < nfar; ++g) for (int k = 1; k < K; ++k) ok = ok && seen[g*K] == seen[g*K + k];
                    ok = ok && cnt == want*K; bad += !ok; live += cnt;
                }
                const float * kr = (const float *) cp.d["indexer_k_raw" + sfx].data();
                raw[il].insert(raw[il].end(), kr, kr + n*ID);
            }
            p += n;
        }
        report(("B selection equals brute force, pin " + std::to_string(pin)).c_str(), bad == 0, std::to_string(bad) + " of " + std::to_string(rows) + " rows differ, " + std::to_string(live) + " cells");
        llama_free(a);
    }

    }
    // C: slots with draft trees, rejected drafts, truncation, prefix sharing and save/restore against a clean replay of each slot
    for (const char * qsa : { "0", "1" }) for (ggml_type kv : { GGML_TYPE_F16, GGML_TYPE_Q4_1 }) for (int pin : { 0, 10 }) {
        if (*qsa == '0' && pin) continue; if (getenv("CK") && kv != GGML_TYPE_F16) continue;
        const int S = 3, B = 8; rng.seed(getenv("SEED") ? atoi(getenv("SEED")) : 5);
        cfg c; c.qsa = qsa; c.kv = kv; c.pin = pin; c.topk = 32; c.seqs = S + B; c.ctx = 1024; cfg r1 = c; r1.seqs = 1;
        llama_context * a = mk(m, c); auto * mem = llama_get_memory(a);
        llama_context * ref[S]; for (auto & x : ref) x = mk(m, r1);
        std::vector<std::vector<llama_token>> hist(S); std::vector<std::vector<int>> steps(S);
        int cur_op = -1; double mx = 0; int n_cmp = 0, n_bad = 0, ops[6] = {0};
        auto check = [&](int i, int s, int j) { double e = nmse(lg(a, i), lg(ref[s], j)); mx = std::max(mx, e); ++n_cmp; n_bad += e > 1e-3; if (e > 1e-3 && n_bad < 4 && getenv("V")) printf("  first bad: op %d slot %d len %d nmse %.2e\n", cur_op, s, (int) hist[s].size(), e); };
        auto replay = [&](int s) { // the clean context repeats the accepted batches of the slot
            llama_memory_clear(llama_get_memory(ref[s]), true); int p = 0;
            for (int n : steps[s]) { std::vector<tok> v; for (int i = 0; i < n; ++i, ++p) v.push_back({ hist[s][p], p, { 0 } }); dec(ref[s], v); }
        };
        for (int it = 0; it < 260; ++it) {
            int s = rng() % S, op = rng() % 20; int p = hist[s].size(); cur_op = op;
            if (p < 40 || (op < 2 && p < 250)) { // several slots prefill in one batch
                std::vector<tok> v; std::vector<std::vector<int>> at(S); ++ops[0];
                for (int z = 0; z < S; ++z) if (z == s || (int) hist[z].size() < 200) { int n = 1 + rng() % 20; int q = hist[z].size(); for (int i = 0; i < n; ++i) { at[z].push_back(v.size()); v.push_back({ (llama_token) (rng() % NV), q + i, { z } }); } }
                dec(a, v);
                for (int z = 0; z < S; ++z) if (!at[z].empty()) { std::vector<tok> w; int q = hist[z].size(); for (int i : at[z]) { w.push_back({ v[i].t, v[i].pos, { 0 } }); hist[z].push_back(v[i].t); } (void) q; dec(ref[z], w); steps[z].push_back(w.size()); for (size_t j = 0; j < w.size(); ++j) check(at[z][j], z, j); }
            } else if (op < 14) { // trees for two slots in one batch, one root token, B/2 branches of depth 3 each, sharing the first draft in pairs
                std::vector<tok> v; int zs[2] = { s, (s + 1) % S }; int nz = hist[zs[1]].size() >= 1 ? 2 : 1; ++ops[1];
                struct tr { int s, root; std::vector<std::vector<int>> br; }; std::vector<tr> trees;
                for (int z = 0; z < nz; ++z) {
                    int sl = zs[z], q = hist[sl].size(); tr t; t.s = sl; std::vector<int> all = { sl };
                    for (int b = 0; b < B/2; ++b) { llama_memory_seq_rm(mem, S + z*B/2 + b, -1, -1); llama_memory_seq_cp(mem, sl, S + z*B/2 + b, -1, -1); all.push_back(S + z*B/2 + b); }
                    t.root = v.size(); v.push_back({ (llama_token) (rng() % NV), q, all }); t.br.resize(B/2);
                    for (int b = 0; b < B/2; b += 2) { int b0 = S + z*B/2 + b; t.br[b].push_back(v.size()); t.br[b + 1].push_back(v.size()); v.push_back({ (llama_token) (rng() % NV), q + 1, { b0, b0 + 1 } }); }
                    for (int d = 2; d <= 3; ++d) for (int b = 0; b < B/2; ++b) { t.br[b].push_back(v.size()); v.push_back({ (llama_token) (rng() % NV), q + d, { S + z*B/2 + b } }); }
                    trees.push_back(t);
                }
                dec(a, v);
                for (size_t z = 0; z < trees.size(); ++z) {
                    auto & t = trees[z]; int q = hist[t.s].size(), b = rng() % (B/2), acc = rng() % 4; int bs = S + z*B/2 + b;
                    std::vector<int> path = { t.root }; path.insert(path.end(), t.br[b].begin(), t.br[b].begin() + acc);
                    if (acc) llama_memory_seq_cp(mem, bs, t.s, q + 1, q + 1 + acc);
                    for (int x = 0; x < B/2; ++x) llama_memory_seq_rm(mem, S + z*B/2 + x, -1, -1);
                    std::vector<tok> w; for (int i : path) { w.push_back({ v[i].t, v[i].pos, { 0 } }); hist[t.s].push_back(v[i].t); }
                    dec(ref[t.s], w); steps[t.s].push_back(w.size());
                    for (size_t j = 0; j < w.size(); ++j) check(path[j], t.s, j);
                }
            } else if (op < 16 && p > 60) { // truncate at a batch boundary
                int n = 0; size_t k = 0; int cut = p - 1 - rng() % 30; while (k < steps[s].size() && n + steps[s][k] <= cut) n += steps[s][k++];
                if (!n || llama_memory_seq_pos_min(mem, s) > std::max(0, n - 32)) continue; /* the SWA cells are gone */ ++ops[2];
                steps[s].resize(k); hist[s].resize(n); llama_memory_seq_rm(mem, s, n, -1); replay(s);
            } else if (op < 18) { // save, erase, restore
                ++ops[3]; std::vector<uint8_t> st(llama_state_seq_get_size(a, s)); size_t n = llama_state_seq_get_data(a, st.data(), st.size(), s);
                llama_memory_seq_rm(mem, s, -1, -1); int o = (s + 1) % S; // other work takes the freed cells
                std::vector<tok> v, w; int q = hist[o].size(); for (int i = 0; i < 5; ++i) { llama_token x = rng() % NV; v.push_back({ x, q + i, { o } }); w.push_back({ x, q + i, { 0 } }); hist[o].push_back(x); }
                dec(a, v); dec(ref[o], w); steps[o].push_back(5); for (int j = 0; j < 5; ++j) check(j, o, j);
                if (llama_state_seq_set_data(a, st.data(), n, s) != n) { printf("restore failed\n"); ++fail; }
            } else if (op == 18 && p > 100) { // slot o becomes a copy of slot s, then both go on
                ++ops[4]; int o = (s + 1) % S; llama_memory_seq_rm(mem, o, -1, -1); llama_memory_seq_cp(mem, s, o, -1, -1); hist[o] = hist[s]; steps[o] = steps[s]; replay(o);
            } else if (p > 260) { ++ops[5]; llama_memory_seq_rm(mem, s, -1, -1); hist[s].clear(); steps[s].clear(); llama_memory_clear(llama_get_memory(ref[s]), true); }
        }
        char buf[199]; snprintf(buf, 199, "max nmse %.2e, %d of %d bad, ops %d %d %d %d %d %d", mx, n_bad, n_cmp, ops[0], ops[1], ops[2], ops[3], ops[4], ops[5]);
        report((std::string(*qsa == '0' ? "C dense control " : "C slots and trees equal replay ") + std::string(ggml_type_name(kv)) + " pin " + std::to_string(pin)).c_str(), n_bad <= (*qsa == '0' ? 0 : n_cmp/100), buf);
        llama_free(a); for (auto * x : ref) llama_free(x);
    }
    llama_model_free(m);
    printf("%s\n", fail ? "FAILED" : "PASSED");
    return fail != 0;
}

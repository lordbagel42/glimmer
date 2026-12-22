// compare full attention and QSA on one model: speed, KL divergence, top-1 agreement and fact recall at growing context lengths
// usage: qsa-eval model.gguf doc.txt [--facts] [--ctx N] [--ub N] [--kv q4_1] [--steps N] [--at 16384,32768,...] [--cfg topk:pin,...]
// the full attention run is always first and is the reference
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <thread>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using clk = std::chrono::steady_clock;
static double wall() { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); }
static void cool() { // wait until the GPU is at 65 C or below, at most 75 s
    for (int i = 0; i < 25; ++i) { FILE * f = popen("nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits", "r"); int t = 0; if (f) { if (fscanf(f, "%d", &t) != 1) t = 0; pclose(f); } if (t <= 65) break; std::this_thread::sleep_for(std::chrono::seconds(3)); }
}
static double sec(clk::time_point a) { return std::chrono::duration<double>(clk::now() - a).count(); }

static std::vector<llama_token> tokenize(const llama_vocab * v, const std::string & s, bool bos) {
    if (llama_vocab_type(v) == LLAMA_VOCAB_TYPE_NONE) { std::vector<llama_token> r; for (unsigned char c : s) r.push_back(c % llama_vocab_n_tokens(v)); return r; }
    std::vector<llama_token> r(s.size() + 8);
    int n = llama_tokenize(v, s.data(), s.size(), r.data(), r.size(), bos, false);
    if (n < 0) { r.resize(-n); n = llama_tokenize(v, s.data(), s.size(), r.data(), r.size(), bos, false); }
    r.resize(n); return r;
}
static std::string piece(const llama_vocab * v, llama_token t) { char b[256]; int n = llama_token_to_piece(v, t, b, sizeof b, 0, false); return n > 0 ? std::string(b, n) : ""; }

static void decode(llama_context * c, const llama_token * t, int n, int pos, int seq, bool last) {
    llama_batch b = llama_batch_init(n, 0, 1); b.n_tokens = n;
    for (int i = 0; i < n; ++i) { b.token[i] = t[i]; b.pos[i] = pos + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = seq; b.logits[i] = last && i == n - 1; }
    if (int r = llama_decode(c, b)) { fprintf(stderr, "decode failed: %d at %d\n", r, pos); exit(1); }
    llama_batch_free(b);
}

struct fact { int kind; size_t end; std::string q, a; }; // end: tokens of the document after which the fact is complete

int main(int argc, char ** argv) {
    if (argc < 3) return 1;
    const char * path = argv[1], * doc = argv[2]; bool facts = false; int n_ctx = 262144, ub = 512, steps = 256; std::string kv = "q4_1", at = "16384,32768,65536,131072,196608,250000", cfgs = "2048:0,4096:0,2048:12288,4096:12288";
    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--facts") facts = true;
        else if (a == "--ctx") n_ctx = atoi(argv[++i]); else if (a == "--ub") ub = atoi(argv[++i]); else if (a == "--kv") kv = argv[++i];
        else if (a == "--steps") steps = atoi(argv[++i]); else if (a == "--at") at = argv[++i]; else if (a == "--cfg") cfgs = argv[++i];
    }
    std::vector<int> lens; { std::stringstream s(at); std::string x; while (std::getline(s, x, ',')) lens.push_back(atoi(x.c_str())); }
    llama_backend_init();
    llama_log_set([](ggml_log_level l, const char * t, void *) { static bool on = getenv("VERBOSE"); if (on || l >= GGML_LOG_LEVEL_WARN) fputs(t, stderr); }, nullptr);
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 99;
    std::vector<std::string> ps; { std::stringstream s(path); std::string x; while (std::getline(s, x, ',')) ps.push_back(x); }
    std::vector<const char *> pp; for (auto & x : ps) pp.push_back(x.c_str());
    ggml_backend_dev_t gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    auto used = [&]() { size_t f = 0, t = 0; if (gpu) ggml_backend_dev_memory(gpu, &f, &t); return (t - f)/1048576.0; }; const double used0 = used();
    llama_model * m = pp.size() > 1 ? llama_model_load_from_splits(pp.data(), pp.size(), mp) : llama_model_load_from_file(path, mp); if (!m) return 1;
    const llama_vocab * v = llama_model_get_vocab(m); const int nv = llama_vocab_n_tokens(v);

    std::string text; { std::ifstream f(doc); std::stringstream s; s << f.rdbuf(); text = s.str(); }
    std::vector<llama_token> T; std::vector<fact> F;
    const size_t want = lens.back() + 16;
    if (!facts) {
        T = tokenize(v, text, true);
    } else {
        // one fact about every 1500 tokens: 0 literal, 1 paraphrased question, 2 two hops
        std::mt19937 rng(11);
        const char * who[] = {"Marta","Oswin","Priya","Tobias","Ingrid","Kwame","Leila","Bruno","Saoirse","Dmitri","Yuki","Rafael","Amara","Niels","Zofia","Hassan","Elodie","Viktor","Chiara","Mateus"};
        const char * sur[] = {"Quill","Harrow","Venn","Ostrander","Bexley","Lindqvist","Marlowe","Achterberg","Tamsin","Corvo"};
        const char * obj[] = {"violin","telescope","passport","typewriter","compass","teapot","kite","chess set","sewing machine","globe"};
        const char * place[] = {"lighthouse","bakery","greenhouse","boathouse","observatory","windmill","chapel","library","foundry","stable"};
        std::vector<int> perm(200); for (int i = 0; i < 200; ++i) perm[i] = i; std::shuffle(perm.begin(), perm.end(), rng);
        std::vector<std::string> paras; { std::stringstream s(text); std::string l, p; while (std::getline(s, l)) { if (!l.empty() && l.back() == '\r') l.pop_back(); if (l.empty()) { if (!p.empty()) paras.push_back(p); p.clear(); } else p += (p.empty() ? "" : " ") + l; } if (!p.empty()) paras.push_back(p); }
        size_t next = 700; int k = 0; bool first = true;
        std::string pend; fact pf; size_t pend_at = 0;
        for (auto & p : paras) {
            if (T.size() >= want) break;
            auto t = tokenize(v, p + "\n\n", first); first = false; T.insert(T.end(), t.begin(), t.end());
            auto add = [&](const std::string & s) { auto x = tokenize(v, s + "\n\n", false); T.insert(T.end(), x.begin(), x.end()); };
            if (!pend.empty() && T.size() >= pend_at) { add(pend); pf.end = T.size(); F.push_back(pf); pend.clear(); }
            else if (T.size() >= next && k < 200) {
                std::string n = std::string(who[perm[k] % 20]) + " " + sur[perm[k] / 20]; fact f; f.kind = k % 3;
                const std::string num = std::to_string(100000 + rng() % 900000);
                if (f.kind == 0) { add("The access code of " + n + " is " + num + "."); f.q = "The access code of " + n + " is"; f.a = num; }
                else if (f.kind == 1) { std::string o = obj[rng() % 10], w = place[rng() % 10]; add("Before leaving town, " + n + " hid the old " + o + " inside the " + w + "."); f.q = "Question: In which building did " + n + " conceal a " + o + "?\nAnswer: the"; f.a = w; }
                else { const std::string box = std::to_string(1000 + k); pf = f; pf.q = "Question: What number is written in the locker that belongs to " + n + "?\nAnswer: The locker of " + n + " is locker " + box + ", and the number written in locker " + box + " is"; pf.q = "Question: " + n + " owns one locker. Name the locker number first, then the number that is written in that locker.\nAnswer: " + n + " owns locker number"; pf.a = box + "|" + num; add(n + " owns locker number " + box + "."); pend = "The number written in locker number " + box + " is " + num + "."; pend_at = T.size() + 600; }
                if (f.kind != 2) { f.end = T.size(); F.push_back(f); }
                ++k; next = T.size() + 1300;
            }
        }
    }
    if (T.size() < want) { fprintf(stderr, "the document has %zu tokens, need %zu\n", T.size(), want); return 1; }

    struct cfg { std::string name; int topk, pin, ub = 0, maxlen = 1 << 30; }; std::vector<cfg> C = { { "dense", 0, 0 } };
    { std::stringstream s(cfgs); std::string x; while (std::getline(s, x, ',')) { cfg c; sscanf(x.c_str(), "%d:%d:%d:%d", &c.topk, &c.pin, &c.ub, &c.maxlen); c.name = "qsa-" + x; C.push_back(c); } }
    ggml_type kt = kv == "f16" ? GGML_TYPE_F16 : kv == "q8_0" ? GGML_TYPE_Q8_0 : GGML_TYPE_Q4_1;

    std::vector<std::vector<float>> base(lens.size()); // log-probabilities of the reference
    printf("%-16s %8s %9s %9s %8s %8s %7s  %s\n", "config", "context", "prefill/s", "decode/s", "nll", "kld", "top1", facts ? "facts right: literal, paraphrased, two hops" : "");
    printf("weights %.0f MiB, before %.0f MiB\n", used() - used0, used0);
    for (auto & c : C) {
        const bool is_ref = &c == &C[0]; if (!is_ref && !c.topk) c.name = c.ub ? "dense-ub" + std::to_string(c.ub) : "dense-again";
        setenv("GLIMMER_QSA", c.topk ? "1" : "0", 1); setenv("GLIMMER_QSA_TOPK", std::to_string(c.topk).c_str(), 1); setenv("GLIMMER_QSA_PIN_RECENT", std::to_string(c.pin).c_str(), 1);
        auto p = llama_context_default_params(); p.n_ctx = n_ctx; p.n_batch = 2048; p.n_ubatch = c.ub ? c.ub : ub; p.n_seq_max = 2; p.kv_unified = true; p.swa_full = false;
        p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; p.type_k = p.type_v = kt; p.type_k_swa = p.type_v_swa = kt; p.n_threads = p.n_threads_batch = 8;
        llama_context * x = llama_init_from_model(m, p); if (!x) { printf("%-16s no context\n", c.name.c_str()); fflush(stdout); continue; }
        if (gpu) cool();
        int pos = 0; std::vector<float> lp(nv);
        for (size_t li = 0; li < lens.size() && lens[li] <= c.maxlen; ++li) {
            const double w0 = wall();
            const int L = lens[li] - steps; auto t0 = clk::now(); const int p0 = pos;
            while (pos < L) { int n = std::min(2048, L - pos); decode(x, &T[pos], n, pos, 0, pos + n == L); pos += n; }
            llama_synchronize(x); const double tp = sec(t0), w1 = wall();
            if (is_ref) base[li].resize((size_t) nv*steps);
            double nll = 0, kld = 0; int top1 = 0; double td = 0, w2 = 0;
            for (int s = 0; s < steps; ++s) { // the document goes on, one token per decode
                auto t1 = clk::now(); decode(x, &T[pos], 1, pos, 0, true); const float * l = llama_get_logits_ith(x, 0); td += sec(t1); ++pos;
                float mx = *std::max_element(l, l + nv); double z = 0; for (int i = 0; i < nv; ++i) z += exp((double) l[i] - mx); const float lz = mx + log(z);
                for (int i = 0; i < nv; ++i) lp[i] = l[i] - lz;
                nll -= lp[T[pos]];
                if (s == steps - 1) w2 = wall();
                float * b = base[li].data() + (size_t) s*nv;
                if (is_ref) std::copy(lp.begin(), lp.end(), b);
                double k = 0; for (int i = 0; i < nv; ++i) if (b[i] > -30) k += exp(b[i])*(b[i] - lp[i]);
                kld += k; top1 += std::max_element(b, b + nv) - b == std::max_element(lp.begin(), lp.end()) - lp.begin();
            }
            printf("%-16s %8d %9.1f %9.1f %8.4f %8.5f %6.1f%%", c.name.c_str(), pos, (L - p0)/tp, steps/td, nll/steps, kld/steps, 100.0*top1/steps);
            if (facts) {
                int ok[3] = {0}, n[3] = {0}; auto * mem = llama_get_memory(x);
                for (auto & f : F) if ((int) f.end <= pos) {
                    llama_memory_seq_cp(mem, 0, 1, -1, -1); int q = pos; auto t = tokenize(v, "\n\n" + f.q, false); decode(x, t.data(), t.size(), q, 1, true); q += t.size();
                    std::string out; for (int g = 0; g < (f.kind == 2 ? 28 : 10); ++g) { const float * l = llama_get_logits_ith(x, -1); llama_token y = std::max_element(l, l + nv) - l; if (llama_vocab_is_eog(v, y)) break; out += piece(v, y); decode(x, &y, 1, q++, 1, true); }
                    bool good; size_t bar = f.a.find('|'); if (bar != std::string::npos) good = out.find(f.a.substr(bar + 1)) != std::string::npos; else good = out.find(f.a) != std::string::npos;
                    ++n[f.kind]; ok[f.kind] += good; if (getenv("SHOW")) fprintf(stderr, "[%s @%d end %zu %s] %s ->%s (%s)\n", c.name.c_str(), pos, f.end, good ? "ok" : "MISS", f.q.c_str(), out.c_str(), f.a.c_str());
                    llama_memory_seq_rm(mem, 1, -1, -1);
                }
                printf("  %d/%d %d/%d %d/%d", ok[0], n[0], ok[1], n[1], ok[2], n[2]);
            }
            printf("  vram %.0f  t %.1f %.1f %.1f\n", used() - used0, w0, w1, w2); fflush(stdout);
        }
        if (getenv("PERF")) llama_perf_context_print(x);
        llama_free(x);
    }
    llama_model_free(m);
}

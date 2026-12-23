// Glimmer-CL: CLA-1 Figure 6 & Full-Suite Continual Learning Benchmark
//
// Evaluates:
//   0. Step-0 Identity Check (logits before vs immediately after llama_cl_init)
//   A. CLA-1 Fig. 6 Left  — Fact recall in weights alone (KV & episodic cleared,
//                           followed by ~250 tokens of unrelated English prose)
//   B. CLA-1 Fig. 6 Right — New-language Finnish adaptation in weights alone
//   C. Anti-Forgetting    — General English technical passage stability
//   D. Phase 3 Episodic   — Utility-gated episodic memory (OFF vs ON, KV cleared)
//   E. Phase 4 Value Head — TD value forecast & td_credit weight shift
//   F. Persistence        — Save -> reset_plastic -> load round-trip verification
//
// Usage:
//   ./build/bench_glimmer_cl [--model <path>] [--ngl 99] [--lr 5e-3] [--snr 0.15]
//                            [--surprise 0.3] [--passes 1] [--passes-4x 4]
//                            [--finnish-passes 2] [--save-dir /tmp/glimmer-cl-bench]

#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct Options {
    std::string model_path = "models/Muse-Glimmer-1.5-30B-Uncensored-IQ2_S-fd15-imat-fused.gguf";
    std::string save_dir   = "/tmp/glimmer-cl-bench";
    int32_t ngl            = 99;
    int32_t n_ctx          = 2048;
    int32_t n_batch        = 512;
    int32_t n_ubatch       = 256;
    int32_t threads        = 8;
    int32_t n_plastic      = 8;
    int32_t rank_layer     = 32;
    int32_t rank_top       = 64;
    int32_t rank_res_mem   = 128;
    float   lr             = 5e-3f;
    float   snr            = 0.15f;
    float   surprise       = 0.3f;
    int32_t passes         = 1;
    int32_t passes_4x      = 4;
    int32_t finnish_passes = 2;
    bool    passes_4x_set  = false;
};

static void print_usage(const char * prog) {
    std::fprintf(stderr,
        "Usage: %s [options]\n"
        "  --model <path>          GGUF model path (default: models/Muse-Glimmer-1.5-30B-Uncensored-IQ2_S-fd15-imat-fused.gguf)\n"
        "  --ngl <int>             GPU layers (default: 99; token_embd.weight kept on CPU)\n"
        "  --n-ctx <int>           Context size (default: 2048)\n"
        "  --threads <int>         CPU threads (default: 8)\n"
        "  --n-plastic <int>       Number of plastic transformer layers (default: 8)\n"
        "  --lr <float>            Learning rate (default: 5e-3)\n"
        "  --snr <float>           SNR gate threshold (default: 0.15)\n"
        "  --surprise <float>      Surprise gate threshold in nats (default: 0.3)\n"
        "  --passes <int>          Teaching passes for Told 1x facts (default: 1)\n"
        "  --passes-4x <int>       Teaching passes for Told 4x facts (default: 4)\n"
        "  --finnish-passes <int>  Online passes over Finnish training text (default: 2)\n"
        "  --save-dir <dir>        Persistence test directory (default: /tmp/glimmer-cl-bench)\n"
        "  -h, --help              Show this help\n",
        prog);
}

static bool parse_args(int argc, char ** argv, Options & opt) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char * flag) -> const char * {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "error: missing value for %s\n", flag);
                std::exit(1);
            }
            return argv[++i];
        };
        if      (a == "--model")          opt.model_path     = need("--model");
        else if (a == "--save-dir")       opt.save_dir       = need("--save-dir");
        else if (a == "--ngl")            opt.ngl            = std::atoi(need("--ngl"));
        else if (a == "--n-ctx")          opt.n_ctx          = std::atoi(need("--n-ctx"));
        else if (a == "--threads")        opt.threads        = std::atoi(need("--threads"));
        else if (a == "--n-plastic")      opt.n_plastic      = std::atoi(need("--n-plastic"));
        else if (a == "--lr")             opt.lr             = std::strtof(need("--lr"), nullptr);
        else if (a == "--snr")            opt.snr            = std::strtof(need("--snr"), nullptr);
        else if (a == "--surprise")       opt.surprise       = std::strtof(need("--surprise"), nullptr);
        else if (a == "--passes")         opt.passes         = std::atoi(need("--passes"));
        else if (a == "--passes-4x")    { opt.passes_4x      = std::atoi(need("--passes-4x")); opt.passes_4x_set = true; }
        else if (a == "--finnish-passes") opt.finnish_passes = std::atoi(need("--finnish-passes"));
        else if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        } else {
            std::fprintf(stderr, "error: unknown option '%s'\n", a.c_str());
            print_usage(argv[0]);
            return false;
        }
    }
    if (opt.passes < 1) opt.passes = 1;
    if (!opt.passes_4x_set) opt.passes_4x = 4;
    if (opt.passes_4x < 1) opt.passes_4x = 1;
    if (opt.finnish_passes < 1) opt.finnish_passes = 1;
    if (opt.n_ctx < 512) opt.n_ctx = 512;
    return true;
}

static std::vector<llama_token> tokenize_text(const llama_vocab * vocab, const std::string & text, bool add_special) {
    const int32_t est = (int32_t) text.size() + 32;
    std::vector<llama_token> out(est);
    int32_t n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), out.data(), est, add_special, true);
    if (n < 0) {
        out.resize((size_t) (-n));
        n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), out.data(), (int32_t) out.size(), add_special, true);
    }
    if (n < 0) {
        std::fprintf(stderr, "error: llama_tokenize failed (ret=%d)\n", n);
        return {};
    }
    out.resize((size_t) n);
    return out;
}

static double token_nll(const float * logits, int32_t n_vocab, llama_token target) {
    float max_l = logits[0];
    for (int32_t v = 1; v < n_vocab; ++v) {
        if (logits[v] > max_l) max_l = logits[v];
    }
    double sum_exp = 0.0;
    for (int32_t v = 0; v < n_vocab; ++v) {
        sum_exp += std::exp((double) logits[v] - (double) max_l);
    }
    const double log_z = (double) max_l + std::log(sum_exp);
    return log_z - (double) logits[target];
}

struct NllResult {
    double  mean_nll = 0.0;
    double  ppl      = 0.0;
    int32_t n_tokens = 0;
};

static bool eval_prompt_logits(
        llama_context * ctx,
        const std::vector<llama_token> & tokens,
        int32_t n_vocab,
        int32_t max_chunk,
        std::vector<float> & out_last_logits) {
    if (tokens.empty()) return false;
    llama_memory_clear(llama_get_memory(ctx), true);

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    if (!batch) {
        std::fprintf(stderr, "error: llama_batch_ext_init failed\n");
        return false;
    }

    bool ok = true;
    const int32_t n_tok = (int32_t) tokens.size();
    for (int32_t start = 0; start < n_tok; start += max_chunk) {
        const int32_t len = std::min(max_chunk, n_tok - start);
        const bool is_last = (start + len == n_tok);
        llama_batch_ext_clear(batch);
        for (int32_t i = 0; i < len; ++i) {
            const llama_pos pos = start + i;
            const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[pos]);
            if (idx < 0) {
                std::fprintf(stderr, "error: llama_batch_ext_add_token failed (%d)\n", idx);
                ok = false;
                break;
            }
            llama_batch_ext_set_pos(batch, idx, &pos);
            if (is_last && i == len - 1) {
                llama_batch_ext_set_output_logits(batch, idx, true);
            }
        }
        if (!ok || llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            std::fprintf(stderr, "error: llama_process failed in eval_prompt_logits\n");
            ok = false;
            break;
        }
        if (is_last) {
            const float * l = llama_get_logits_ith(ctx, len - 1);
            if (!l) {
                ok = false;
                break;
            }
            out_last_logits.assign(l, l + n_vocab);
        }
    }
    llama_batch_ext_free(batch);
    return ok;
}

// Evaluates mean NLL on targets tokens[target_start .. target_end) with KV cache cleared.
// If apply_ep_with_embd is true, calls llama_cl_apply_episodic(ctx, embd, logits_copy) on each scored step.
static NllResult eval_span_nll(
        llama_context * ctx,
        const std::vector<llama_token> & tokens,
        int32_t target_start,
        int32_t target_end,
        int32_t n_vocab,
        int32_t n_embd,
        int32_t max_chunk,
        bool apply_ep_with_embd,
        std::vector<float> * scratch_logits = nullptr) {
    NllResult res;
    const int32_t n_tok = (int32_t) tokens.size();
    if (n_tok < 2) return res;
    if (target_start < 1) target_start = 1;
    if (target_end > n_tok || target_end <= 0) target_end = n_tok;
    if (target_start >= target_end) return res;

    llama_memory_clear(llama_get_memory(ctx), true);

    std::vector<float> local_logits;
    std::vector<float> & lbuf = scratch_logits ? *scratch_logits : local_logits;
    lbuf.resize((size_t) n_vocab);

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    if (!batch) {
        std::fprintf(stderr, "error: llama_batch_ext_init failed\n");
        return res;
    }

    double sum_nll = 0.0;
    int32_t count = 0;

    for (int32_t start = 0; start < target_end - 1; start += max_chunk) {
        const int32_t end = std::min(start + max_chunk, target_end - 1);
        const int32_t len = end - start;
        llama_batch_ext_clear(batch);

        bool any_logit = false;
        for (int32_t i = 0; i < len; ++i) {
            const llama_pos pos = start + i;
            const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[pos]);
            if (idx < 0) {
                std::fprintf(stderr, "error: llama_batch_ext_add_token failed (%d)\n", idx);
                llama_batch_ext_free(batch);
                return NllResult{};
            }
            llama_batch_ext_set_pos(batch, idx, &pos);
            const int32_t pred_pos = pos + 1;
            if (pred_pos >= target_start && pred_pos < target_end) {
                llama_batch_ext_set_output_logits(batch, idx, true);
                any_logit = true;
            }
        }
        if (!any_logit) {
            llama_batch_ext_set_output_logits(batch, len - 1, true);
        }

        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            std::fprintf(stderr, "error: llama_process failed in eval_span_nll (start=%d len=%d)\n", start, len);
            llama_batch_ext_free(batch);
            return NllResult{};
        }

        for (int32_t i = 0; i < len; ++i) {
            const int32_t pred_pos = start + i + 1;
            if (pred_pos < target_start || pred_pos >= target_end) continue;
            const float * l = llama_get_logits_ith(ctx, i);
            if (!l) continue;
            if (apply_ep_with_embd) {
                const float * h = llama_get_embeddings_ith(ctx, i);
                std::memcpy(lbuf.data(), l, (size_t) n_vocab * sizeof(float));
                if (h && n_embd > 0) {
                    llama_cl_apply_episodic(ctx, h, lbuf.data());
                }
                sum_nll += token_nll(lbuf.data(), n_vocab, tokens[pred_pos]);
            } else {
                sum_nll += token_nll(l, n_vocab, tokens[pred_pos]);
            }
            count++;
        }
    }

    llama_batch_ext_free(batch);
    if (count > 0) {
        res.n_tokens = count;
        res.mean_nll = sum_nll / (double) count;
        res.ppl      = std::exp(res.mean_nll);
    }
    return res;
}

static void print_cl_status(const char * label, const llama_cl_status & st) {
    std::printf("  [%s] steps=%llu seen=%llu learned=%llu skipped=%llu "
                "L2=%.4f surp=%.3f snr_pass=%.1f%% ep=%u(hits=%llu) V=%.4f td=%+.4f fb=%llu\n",
                label,
                (unsigned long long) st.total_steps,
                (unsigned long long) st.total_tokens_seen,
                (unsigned long long) st.total_tokens_learned,
                (unsigned long long) st.total_tokens_skipped,
                st.plastic_l2_norm,
                st.mean_surprise,
                100.0 * st.snr_pass_rate,
                st.episodic_count,
                (unsigned long long) st.episodic_hits,
                st.value_forecast,
                st.last_td_credit,
                (unsigned long long) st.feedback_count);
}

struct Fact {
    const char * group;
    int32_t      passes;
    const char * prompt;
    const char * answer;
    std::vector<llama_token> full_toks;
    int32_t      ans_start = 0;
    double       nll_base  = 0.0;
    double       nll_teach = 0.0;
    double       nll_post  = 0.0;
};

int main(int argc, char ** argv) {
    Options opt;
    if (!parse_args(argc, argv, opt)) {
        return 1;
    }

    std::printf("================================================================\n");
    std::printf(" Glimmer-CL Continual Learning Benchmark (CLA-1 Fig. 6 + Suite)\n");
    std::printf("================================================================\n");
    std::printf("model:          %s\n", opt.model_path.c_str());
    std::printf("ngl:            %d (token_embd.weight -> CPU)\n", opt.ngl);
    std::printf("n_ctx:          %d (batch=%d, ubatch=%d)\n", opt.n_ctx, opt.n_batch, opt.n_ubatch);
    std::printf("cl_params:      layers=%d ranks=[%d/%d/%d] lr=%.4g snr=%.3f surprise=%.3f\n",
                opt.n_plastic, opt.rank_layer, opt.rank_top, opt.rank_res_mem,
                opt.lr, opt.snr, opt.surprise);
    std::printf("passes:         told_1x=%d, told_4x=%d, finnish=%d\n",
                opt.passes, opt.passes_4x, opt.finnish_passes);
    std::printf("save_dir:       %s\n\n", opt.save_dir.c_str());

    llama_backend_init();

    // Keep token_embd.weight on CPU so 30B model + KV fits comfortably in 12 GB VRAM (matches start.sh)
    const struct llama_model_tensor_buft_override overrides[] = {
        { "token_embd\\.weight", ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers          = opt.ngl;
    mparams.tensor_buft_overrides = overrides;

    auto t0 = std::chrono::steady_clock::now();
    llama_model * model = llama_model_load_from_file(opt.model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "error: failed to load model '%s'\n", opt.model_path.c_str());
        llama_backend_free();
        return 1;
    }
    auto t1 = std::chrono::steady_clock::now();
    std::printf("[load] model loaded in %.2f s\n",
                std::chrono::duration<double>(t1 - t0).count());

    const llama_vocab * vocab   = llama_model_get_vocab(model);
    const int32_t       n_vocab = llama_vocab_n_tokens(vocab);
    const int32_t       n_embd  = llama_model_n_embd(model);
    const int32_t       n_layer = llama_model_n_layer(model);
    std::printf("[model] n_layer=%d, n_embd=%d, n_vocab=%d\n\n", n_layer, n_embd, n_vocab);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = (uint32_t) opt.n_ctx;
    cparams.n_batch         = (uint32_t) opt.n_batch;
    cparams.n_ubatch        = (uint32_t) opt.n_ubatch;
    cparams.n_threads       = opt.threads;
    cparams.n_threads_batch = opt.threads;
    cparams.embeddings      = true; // enables llama_get_embeddings_ith for Test D

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "error: failed to create llama_context\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    const int32_t eval_chunk = std::min(opt.n_batch, 256);

    // -----------------------------------------------------------------------
    // Test 0: Step-0 Identity Check
    // -----------------------------------------------------------------------
    std::printf("--- [Test 0] Step-0 Identity Check ---\n");
    const auto id_toks = tokenize_text(vocab, "The speed of light in a vacuum is approximately", true);
    std::vector<float> logits_before, logits_after;
    if (!eval_prompt_logits(ctx, id_toks, n_vocab, eval_chunk, logits_before)) {
        std::fprintf(stderr, "error: failed step-0 pre-init eval\n");
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    llama_cl_params clp = llama_cl_default_params();
    clp.n_plastic_layers      = opt.n_plastic;
    clp.rank_layer            = opt.rank_layer;
    clp.rank_top_layer        = opt.rank_top;
    clp.rank_res_mem          = opt.rank_res_mem;
    clp.lr                    = opt.lr;
    clp.snr_threshold         = opt.snr;
    clp.surprise_threshold    = opt.surprise;
    clp.auto_learn            = false;
    clp.episodic_enabled      = false; // kept OFF for Tests A, B, C
    clp.value_head_enabled    = true;
    clp.profile_neurons       = true;
    clp.mirror_output_weights = true;
    clp.enabled               = true;

    if (!llama_cl_init(ctx, clp)) {
        std::fprintf(stderr, "error: llama_cl_init failed\n");
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    if (!eval_prompt_logits(ctx, id_toks, n_vocab, eval_chunk, logits_after)) {
        std::fprintf(stderr, "error: failed step-0 post-init eval\n");
        llama_cl_free(ctx);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    float max_abs_diff = 0.0f;
    double sum_abs_diff = 0.0;
    for (int32_t v = 0; v < n_vocab; ++v) {
        const float d = std::fabs(logits_after[v] - logits_before[v]);
        if (d > max_abs_diff) max_abs_diff = d;
        sum_abs_diff += d;
    }
    const double mean_abs_diff = sum_abs_diff / (double) n_vocab;
    const bool id_pass = (max_abs_diff < 1e-4f);
    std::printf("  max_abs_logit_diff = %.6e  mean_abs_diff = %.6e  => %s (threshold < 1e-4)\n",
                max_abs_diff, mean_abs_diff, id_pass ? "PASS" : "FAIL");
    llama_cl_status st0 = {};
    llama_cl_get_status(ctx, &st0);
    std::printf("  CL mem: gpu=%.2f MiB, cpu=%.2f MiB, adapters=%d\n\n",
                st0.gpu_bytes / (1024.0 * 1024.0),
                st0.cpu_bytes / (1024.0 * 1024.0),
                st0.n_adapters);

    // -----------------------------------------------------------------------
    // Prepare Test C baseline (General English stability) BEFORE any learning
    // -----------------------------------------------------------------------
    const std::string eng_holdout =
        "Modern storage engines rely on carefully balanced trade-offs between write amplification, "
        "read latency, and space overhead. Log-structured merge trees convert random updates into "
        "sequential appends by buffering mutations in a sorted in-memory table before flushing "
        "immutable runs to disk. Background compaction periodically merges overlapping levels to "
        "bound read fan-out while reclaiming overwritten keys and tombstones. Bloom filters placed "
        "in front of each sorted run eliminate most unnecessary disk lookups for absent keys, "
        "allowing point queries to remain predictable even across terabyte-scale datasets. "
        "Meanwhile, write-ahead logs preserve crash durability by recording every committed batch "
        "before acknowledging the client, enabling deterministic recovery without full scans of "
        "persistent index structures.";
    const auto eng_holdout_toks = tokenize_text(vocab, eng_holdout, true);
    const NllResult eng_base = eval_span_nll(ctx, eng_holdout_toks, 1, (int32_t) eng_holdout_toks.size(),
                                             n_vocab, n_embd, eval_chunk, false);

    // -----------------------------------------------------------------------
    // Prepare Test B baseline (Finnish held-out) BEFORE any learning
    // -----------------------------------------------------------------------
    const std::string fi_train =
        "Suomen pohjoisimmat järvet jäätyvät myöhään syksyllä, kun yöt pitenevät ja pakkanen "
        "asettuu metsien ylle. Paikallinen kirjasto järjestää joka talvi luentosarjan, jossa "
        "tutkijat esittelevät tähtitiedettä, jääkauden jälkeistä maisemaa sekä vanhojen "
        "puurakennusten korjausmenetelmiä. Kaupungin keskustassa sijaitseva observatorio "
        "rakennettiin graniittikalliolle yli sata vuotta sitten, ja sen kupolista on seurattu "
        "sekä revontulia että komeettojen liikkeitä vuosikymmenten ajan. "
        "Keväällä lumi sulaa nopeasti, ja sulamisvedet virtaavat kapeiden jokien kautta "
        "suurempiin vesistöihin. Silloin kalastajat tarkistavat verkot ja veneiden rungot, "
        "sillä jäiden lähtö aloittaa lyhyen mutta vilkkaan kesäkauden. "
        "Yliopiston insinöörit kehittävät samalla energiatehokkaita lämpöpumppuja ja älykkäitä "
        "sähköverkkoja, jotka kestävät kovaa pakkasta ja äkillisiä tuulenpuuskia. "
        "Heidän tavoitteenaan on vähentää lämmityksen hukkaa vanhoissa kerrostaloissa "
        "hyödyntämällä tarkkoja lämpötila-antureita ja yksinkertaisia säätöalgoritmeja. "
        "Pienissä kylissä osuuskunnat ylläpitävät valokuituyhteyksiä, jotta etätyö ja "
        "digitaaliset palvelut toimivat luotettavasti ympäri vuoden. "
        "Syksyllä marjastajat suuntaavat soille ja kangasmetsiin keräämään mustikoita, "
        "puolukoita ja lakkoja. Sato kuivataan tai pakastetaan talvea varten, ja sitä "
        "käytetään leivonnassa, puuroissa sekä perinteisissä jälkiruoissa. "
        "Kun ensimmäinen ohut lumikerros laskeutuu pihoille, koululaiset kaivavat esiin "
        "sukset ja luistimet odottaen pitkää kirkasta talvea.";

    const std::string fi_holdout =
        "Rannikkokaupungin satamassa laivat lastataan varhain aamulla puutavaralla ja "
        "kierrätetyllä metallilla ennen merelle lähtöä. Kapteeni tarkistaa säätiedotukset "
        "ja merikartat huolellisesti, sillä kapeiden salmien navigointi vaatii tarkkuutta "
        "varsinkin sumuisella säällä. Lähistön telakalla asentajat huoltavat jäänmurtajan "
        "potkureita ja sähköjärjestelmiä, jotta alus pysyy toimintakunnossa seuraavana "
        "talvena. Kaupungin museossa on esillä vanhoja kompassimalleja, lokikirjoja sekä "
        "valokuvia entisaikojen purjelaivoista.";

    const auto fi_train_toks   = tokenize_text(vocab, fi_train, true);
    const auto fi_holdout_toks = tokenize_text(vocab, fi_holdout, true);
    const NllResult fi_base = eval_span_nll(ctx, fi_holdout_toks, 1, (int32_t) fi_holdout_toks.size(),
                                            n_vocab, n_embd, eval_chunk, false);

    // -----------------------------------------------------------------------
    // Test A: CLA-1 Figure 6 Left — Fact Recall in Weights Alone
    // -----------------------------------------------------------------------
    std::printf("--- [Test A] CLA-1 Fig. 6 Left: Fact Recall (Weights Alone, KV & Episodic Cleared) ---\n");
    std::vector<Fact> facts = {
        { "Told 4x",    opt.passes_4x, "The archival vault code for Project Heliotrope is", " KQ94-Z71M-TR38.", {}, 0, 0.0, 0.0, 0.0 },
        { "Told 4x",    opt.passes_4x, "Dr. Mireille Kovacs discovered the compound called", " veloranthine-7b.", {}, 0, 0.0, 0.0, 0.0 },
        { "Told 1x",    opt.passes,    "The relay frequency assigned to Outpost Bramble is", " 418.736 MHz.", {}, 0, 0.0, 0.0, 0.0 },
        { "Told 1x",    opt.passes,    "The shipyard manifest number for vessel Halcyon-V is", " SHM-882419-Q.", {}, 0, 0.0, 0.0, 0.0 },
        { "Never told", 0,             "The calibration seed for Beacon Solace is", " XN52-P804-KD17.", {}, 0, 0.0, 0.0, 0.0 },
        { "Never told", 0,             "The botanical specimen code for glacier lichen is", " GLC-60932-W.", {}, 0, 0.0, 0.0, 0.0 },
    };

    for (auto & f : facts) {
        auto ptoks = tokenize_text(vocab, f.prompt, true);
        auto atoks = tokenize_text(vocab, f.answer, false);
        f.full_toks = ptoks;
        f.full_toks.insert(f.full_toks.end(), atoks.begin(), atoks.end());
        f.ans_start = (int32_t) ptoks.size();
        const auto r = eval_span_nll(ctx, f.full_toks, f.ans_start, (int32_t) f.full_toks.size(),
                                     n_vocab, n_embd, eval_chunk, false);
        f.nll_base = r.mean_nll;
    }

    // Teach Told 1x and Told 4x facts
    for (const auto & f : facts) {
        for (int32_t p = 0; p < f.passes; ++p) {
            llama_cl_learn_tokens(ctx, f.full_toks.data(), (int32_t) f.full_toks.size(), 1.0f);
        }
    }

    // Immediate post-teach recall (KV cleared, episodic OFF)
    for (auto & f : facts) {
        const auto r = eval_span_nll(ctx, f.full_toks, f.ans_start, (int32_t) f.full_toks.size(),
                                     n_vocab, n_embd, eval_chunk, false);
        f.nll_teach = r.mean_nll;
    }

    // Clear KV cache and stream ~250 tokens of unrelated English prose
    llama_memory_clear(llama_get_memory(ctx), true);
    const std::string unrelated_prose =
        "During the late nineteenth century, municipal water engineers across Northern Europe "
        "expanded masonry reservoirs and cast-iron aqueducts to supply rapidly growing harbor "
        "districts. Field notebooks from that era document careful measurements of rainfall "
        "catchment, seasonal silt accumulation, and valve pressure variations across steep hills. "
        "Surveyors relied on brass theodolites, hemp chains, and hand-inked contour maps to plan "
        "gentle gradients that allowed water to travel miles by gravity alone. At the same time, "
        "botanical gardens catalogued hardy coastal grasses and ornamental shrubs suited for salt "
        "spray and shifting dunes. Curators exchanged pressed leaf specimens with distant "
        "universities by steamship, recording soil acidity, bloom duration, and winter survival "
        "rates in leather-bound ledgers. Meanwhile, clockmakers in small alpine workshops refined "
        "brass escapements and temperature-compensated pendulums for railway station towers. "
        "Their meticulous calibration tables kept freight timetables synchronized across entire "
        "mountain valleys long before radio time signals became commonplace in public buildings. "
        "Even today, historians admire how those ordinary civic records reveal the patience and "
        "quantitative discipline behind everyday infrastructure that most residents rarely noticed.";
    const auto unrelated_toks = tokenize_text(vocab, unrelated_prose, true);
    const int32_t prose_learned = llama_cl_learn_tokens(ctx, unrelated_toks.data(), (int32_t) unrelated_toks.size(), 1.0f);
    llama_memory_clear(llama_get_memory(ctx), true);

    std::printf("  unrelated prose streamed: %zu tokens (%d updated plastic weights)\n",
                unrelated_toks.size(), prose_learned);
    std::printf("  %-10s | %-6s | %-8s | %-8s | %-8s | %-9s | %s\n",
                "Group", "AnsTok", "BaseNLL", "PostTch", "PostPrs", "DeltaNLL", "Answer");
    std::printf("  -----------+--------+----------+----------+----------+-----------+------------------\n");

    double sum_base[3] = {0}, sum_tch[3] = {0}, sum_post[3] = {0};
    int cnt_grp[3] = {0};
    auto grp_idx = [](const char * g) -> int {
        if (std::strcmp(g, "Told 4x") == 0) return 0;
        if (std::strcmp(g, "Told 1x") == 0) return 1;
        return 2;
    };

    for (auto & f : facts) {
        const auto r = eval_span_nll(ctx, f.full_toks, f.ans_start, (int32_t) f.full_toks.size(),
                                     n_vocab, n_embd, eval_chunk, false);
        f.nll_post = r.mean_nll;
        const int gi = grp_idx(f.group);
        sum_base[gi] += f.nll_base;
        sum_tch[gi]  += f.nll_teach;
        sum_post[gi] += f.nll_post;
        cnt_grp[gi]++;
        std::printf("  %-10s | %6d | %8.4f | %8.4f | %8.4f | %+9.4f |%s\n",
                    f.group, (int32_t) f.full_toks.size() - f.ans_start,
                    f.nll_base, f.nll_teach, f.nll_post, f.nll_post - f.nll_base, f.answer);
    }

    const char * grp_names[3] = { "Told 4x", "Told 1x", "Never told" };
    std::printf("  --- Group Averages ---\n");
    for (int g = 0; g < 3; ++g) {
        const double b = sum_base[g] / cnt_grp[g];
        const double t = sum_tch[g]  / cnt_grp[g];
        const double p = sum_post[g] / cnt_grp[g];
        const double pct = (b > 1e-9) ? 100.0 * (b - p) / b : 0.0;
        std::printf("  %-10s : Base=%.4f  PostTeach=%.4f  PostProse=%.4f  Delta=%+.4f (%+.2f%% improvement)\n",
                    grp_names[g], b, t, p, p - b, pct);
    }
    llama_cl_status stA = {};
    llama_cl_get_status(ctx, &stA);
    print_cl_status("after Test A", stA);
    std::printf("\n");

    // -----------------------------------------------------------------------
    // Test B: CLA-1 Figure 6 Right — New-Language Finnish Adaptation
    // -----------------------------------------------------------------------
    std::printf("--- [Test B] CLA-1 Fig. 6 Right: Finnish Adaptation (Weights Alone, KV & Episodic Cleared) ---\n");
    std::printf("  train tokens: %zu, held-out tokens: %zu, passes: %d\n",
                fi_train_toks.size(), fi_holdout_toks.size(), opt.finnish_passes);
    int32_t fi_learned_total = 0;
    auto tfi0 = std::chrono::steady_clock::now();
    for (int32_t p = 0; p < opt.finnish_passes; ++p) {
        const int32_t l = llama_cl_learn_tokens(ctx, fi_train_toks.data(), (int32_t) fi_train_toks.size(), 1.0f);
        fi_learned_total += l;
        llama_memory_clear(llama_get_memory(ctx), true);
        const NllResult r_p = eval_span_nll(ctx, fi_holdout_toks, 1, (int32_t) fi_holdout_toks.size(),
                                            n_vocab, n_embd, eval_chunk, false);
        const double nll_imp = (fi_base.mean_nll > 1e-9) ? 100.0 * (fi_base.mean_nll - r_p.mean_nll) / fi_base.mean_nll : 0.0;
        const double ppl_imp = (fi_base.ppl > 1e-9)      ? 100.0 * (fi_base.ppl - r_p.ppl) / fi_base.ppl : 0.0;
        std::printf("  pass %d: learned=%d  held-out NLL=%.4f (%.2f%% imp)  PPL=%.2f (%.2f%% imp)\n",
                    p + 1, l, r_p.mean_nll, nll_imp, r_p.ppl, ppl_imp);
    }
    auto tfi1 = std::chrono::steady_clock::now();
    llama_memory_clear(llama_get_memory(ctx), true);
    const NllResult fi_after = eval_span_nll(ctx, fi_holdout_toks, 1, (int32_t) fi_holdout_toks.size(),
                                             n_vocab, n_embd, eval_chunk, false);
    const double fi_nll_pct = (fi_base.mean_nll > 1e-9) ? 100.0 * (fi_base.mean_nll - fi_after.mean_nll) / fi_base.mean_nll : 0.0;
    const double fi_ppl_pct = (fi_base.ppl > 1e-9)      ? 100.0 * (fi_base.ppl - fi_after.ppl) / fi_base.ppl : 0.0;
    std::printf("  Summary: NLL %.4f -> %.4f (%+.4f, %+.2f%% improvement)\n",
                fi_base.mean_nll, fi_after.mean_nll, fi_after.mean_nll - fi_base.mean_nll, fi_nll_pct);
    std::printf("           PPL %.2f -> %.2f (%+.2f, %+.2f%% improvement)  [total_learned=%d, %.2fs]\n",
                fi_base.ppl, fi_after.ppl, fi_after.ppl - fi_base.ppl, fi_ppl_pct,
                fi_learned_total, std::chrono::duration<double>(tfi1 - tfi0).count());
    llama_cl_status stB = {};
    llama_cl_get_status(ctx, &stB);
    print_cl_status("after Test B", stB);
    std::printf("\n");

    // -----------------------------------------------------------------------
    // Test C: Anti-Forgetting Check (General English Technical Passage)
    // -----------------------------------------------------------------------
    std::printf("--- [Test C] Anti-Forgetting Check (General English Stability) ---\n");
    const NllResult eng_after = eval_span_nll(ctx, eng_holdout_toks, 1, (int32_t) eng_holdout_toks.size(),
                                              n_vocab, n_embd, eval_chunk, false);
    const double eng_nll_drift = (eng_base.mean_nll > 1e-9) ? 100.0 * (eng_after.mean_nll - eng_base.mean_nll) / eng_base.mean_nll : 0.0;
    const double eng_ppl_drift = (eng_base.ppl > 1e-9)      ? 100.0 * (eng_after.ppl - eng_base.ppl) / eng_base.ppl : 0.0;
    std::printf("  tokens: %zu\n", eng_holdout_toks.size());
    std::printf("  NLL: %.4f -> %.4f (%+.4f, %+.2f%% drift)\n",
                eng_base.mean_nll, eng_after.mean_nll, eng_after.mean_nll - eng_base.mean_nll, eng_nll_drift);
    std::printf("  PPL: %.2f -> %.2f (%+.2f, %+.2f%% drift)\n\n",
                eng_base.ppl, eng_after.ppl, eng_after.ppl - eng_base.ppl, eng_ppl_drift);

    // -----------------------------------------------------------------------
    // Test D: Phase 3 Utility-Gated Episodic Memory
    // -----------------------------------------------------------------------
    std::printf("--- [Test D] Phase 3 Utility-Gated Episodic Memory ---\n");
    const std::string ep_prompt = "The emergency docking bay passphrase for Station Kepler-9 is";
    const std::string ep_answer = " ORION-4471-DELTA.";
    auto ep_ptoks = tokenize_text(vocab, ep_prompt, true);
    auto ep_atoks = tokenize_text(vocab, ep_answer, false);
    auto ep_full  = ep_ptoks;
    ep_full.insert(ep_full.end(), ep_atoks.begin(), ep_atoks.end());
    const int32_t ep_ans_start = (int32_t) ep_ptoks.size();

    llama_cl_set_episodic_enabled(ctx, true);
    llama_cl_status stD0 = {};
    llama_cl_get_status(ctx, &stD0);

    // Observe the 1-shot fact once (weight_scale=0.0 so we isolate episodic memory cleanly!)
    llama_cl_learn_tokens(ctx, ep_full.data(), (int32_t) ep_full.size(), 0.0f);
    llama_memory_clear(llama_get_memory(ctx), true);

    llama_cl_status stD1 = {};
    llama_cl_get_status(ctx, &stD1);
    const uint32_t ep_added = stD1.episodic_count - stD0.episodic_count;

    // 1. Span evaluation with llama_cl_apply_episodic(ctx, h, logits) (OFF vs ON)
    std::vector<float> lbuf(n_vocab);
    llama_cl_set_episodic_enabled(ctx, false);
    const NllResult ep_off = eval_span_nll(ctx, ep_full, ep_ans_start, (int32_t) ep_full.size(),
                                           n_vocab, n_embd, eval_chunk, false);
    llama_cl_set_episodic_enabled(ctx, true);
    const uint64_t hits_before = stD1.episodic_hits;
    const NllResult ep_on = eval_span_nll(ctx, ep_full, ep_ans_start, (int32_t) ep_full.size(),
                                          n_vocab, n_embd, eval_chunk, true, &lbuf);
    llama_cl_status stD2 = {};
    llama_cl_get_status(ctx, &stD2);
    const uint64_t hits_delta = stD2.episodic_hits - hits_before;

    std::printf("  episodes added: %u (total=%u), hits during span eval: %llu\n",
                ep_added, stD2.episodic_count, (unsigned long long) hits_delta);
    std::printf("  [apply_episodic]      span NLL: OFF=%.4f -> ON=%.4f (%+.4f)\n",
                ep_off.mean_nll, ep_on.mean_nll, ep_on.mean_nll - ep_off.mean_nll);

    // 2. Also check exact first-answer-token lookup using llama_cl_apply_episodic_last (exact pre-res_mem h_res)
    if (!ep_atoks.empty()) {
        std::vector<llama_token> ep_probe = ep_ptoks;
        ep_probe.push_back(ep_atoks[0]);
        llama_cl_set_episodic_enabled(ctx, false);
        llama_cl_learn_tokens(ctx, ep_probe.data(), (int32_t) ep_probe.size(), 0.0f);
        llama_memory_clear(llama_get_memory(ctx), true);
        std::vector<float> p_logits;
        if (eval_prompt_logits(ctx, ep_ptoks, n_vocab, eval_chunk, p_logits)) {
            const double nll_off_0 = token_nll(p_logits.data(), n_vocab, ep_atoks[0]);
            llama_cl_set_episodic_enabled(ctx, true);
            llama_cl_status stDl0 = {};
            llama_cl_get_status(ctx, &stDl0);
            llama_cl_apply_episodic_last(ctx, p_logits.data());
            llama_cl_status stDl1 = {};
            llama_cl_get_status(ctx, &stDl1);
            const double nll_on_0 = token_nll(p_logits.data(), n_vocab, ep_atoks[0]);
            std::printf("  [apply_episodic_last] tok0 NLL: OFF=%.4f -> ON=%.4f (%+.4f, hits=%llu)\n",
                        nll_off_0, nll_on_0, nll_on_0 - nll_off_0,
                        (unsigned long long) (stDl1.episodic_hits - stDl0.episodic_hits));
        }
    }
    llama_cl_set_episodic_enabled(ctx, false);
    std::printf("\n");

    // -----------------------------------------------------------------------
    // Test E: Phase 4 TD Value Forecast Head (Credit Without a Verifier)
    // -----------------------------------------------------------------------
    std::printf("--- [Test E] Phase 4 TD Value Forecast Head ---\n");
    const auto good_toks = tokenize_text(vocab,
        "Build succeeded with zero errors. All 48 unit tests passed cleanly and verification checks returned OK.", true);
    const auto bad_toks  = tokenize_text(vocab,
        "Build failed with fatal compiler error. Assertion failed in 17 unit tests and crash dump aborted execution.", true);

    llama_cl_status stE0 = {};
    llama_cl_get_status(ctx, &stE0);
    double total_fb_weight_shift = 0.0;

    for (int round = 1; round <= 3; ++round) {
        llama_cl_learn_tokens(ctx, good_toks.data(), (int32_t) good_toks.size(), 1.0f);
        llama_cl_status s_gb = {};
        llama_cl_get_status(ctx, &s_gb);
        const float td_g = llama_cl_feedback(ctx, 1.0f);
        llama_cl_status s_ga = {};
        llama_cl_get_status(ctx, &s_ga);
        total_fb_weight_shift += std::fabs(s_ga.plastic_l2_norm - s_gb.plastic_l2_norm);

        llama_cl_learn_tokens(ctx, bad_toks.data(), (int32_t) bad_toks.size(), 1.0f);
        llama_cl_status s_bb = {};
        llama_cl_get_status(ctx, &s_bb);
        const float td_b = llama_cl_feedback(ctx, 0.0f);
        llama_cl_status s_ba = {};
        llama_cl_get_status(ctx, &s_ba);
        total_fb_weight_shift += std::fabs(s_ba.plastic_l2_norm - s_bb.plastic_l2_norm);

        std::printf("  round %d: good(V=%.4f -> td=%+.4f -> V'=%.4f, dL2=%+.6f)  "
                    "bad(V=%.4f -> td=%+.4f -> V'=%.4f, dL2=%+.6f)\n",
                    round,
                    s_gb.value_forecast, td_g, s_ga.value_forecast, s_ga.plastic_l2_norm - s_gb.plastic_l2_norm,
                    s_bb.value_forecast, td_b, s_ba.value_forecast, s_ba.plastic_l2_norm - s_bb.plastic_l2_norm);
    }

    // Read-only value probe (weight_scale=0.0, episodic OFF)
    llama_cl_set_episodic_enabled(ctx, false);
    llama_cl_learn_tokens(ctx, good_toks.data(), (int32_t) good_toks.size(), 0.0f);
    llama_cl_status s_pg = {};
    llama_cl_get_status(ctx, &s_pg);
    llama_cl_learn_tokens(ctx, bad_toks.data(), (int32_t) bad_toks.size(), 0.0f);
    llama_cl_status s_pb = {};
    llama_cl_get_status(ctx, &s_pb);

    const bool val_pass = (s_pg.value_forecast > s_pb.value_forecast);
    const bool shift_pass = (total_fb_weight_shift > 1e-9);
    std::printf("  Final probe: V(good)=%.4f  V(bad)=%.4f  diff=%+.4f => %s\n",
                s_pg.value_forecast, s_pb.value_forecast,
                s_pg.value_forecast - s_pb.value_forecast,
                val_pass ? "PASS" : "FAIL");
    std::printf("  Cumulative |dL2| from td_credit feedback: %.6f => %s\n\n",
                total_fb_weight_shift, shift_pass ? "PASS" : "FAIL");

    // -----------------------------------------------------------------------
    // Test F: Persistence Round-Trip (save -> reset_plastic -> load)
    // -----------------------------------------------------------------------
    std::printf("--- [Test F] Persistence Round-Trip ---\n");
    llama_cl_status stF_saved = {};
    llama_cl_get_status(ctx, &stF_saved);
    const NllResult fi_saved = eval_span_nll(ctx, fi_holdout_toks, 1, (int32_t) fi_holdout_toks.size(),
                                             n_vocab, n_embd, eval_chunk, false);

    if (!llama_cl_save(ctx, opt.save_dir.c_str())) {
        std::fprintf(stderr, "error: llama_cl_save('%s') failed\n", opt.save_dir.c_str());
        llama_cl_free(ctx);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    std::error_code ec;
    for (const auto & entry : fs::directory_iterator(opt.save_dir, ec)) {
        if (entry.is_regular_file(ec)) {
            std::printf("  saved %-18s : %10llu bytes\n",
                        entry.path().filename().c_str(),
                        (unsigned long long) entry.file_size(ec));
        }
    }

    if (!llama_cl_reset_plastic(ctx)) {
        std::fprintf(stderr, "error: llama_cl_reset_plastic failed\n");
    }
    llama_cl_status stF_reset = {};
    llama_cl_get_status(ctx, &stF_reset);
    const NllResult fi_reset = eval_span_nll(ctx, fi_holdout_toks, 1, (int32_t) fi_holdout_toks.size(),
                                             n_vocab, n_embd, eval_chunk, false);

    if (!llama_cl_load(ctx, opt.save_dir.c_str())) {
        std::fprintf(stderr, "error: llama_cl_load('%s') failed\n", opt.save_dir.c_str());
        llama_cl_free(ctx);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    llama_cl_status stF_loaded = {};
    llama_cl_get_status(ctx, &stF_loaded);
    const NllResult fi_loaded = eval_span_nll(ctx, fi_holdout_toks, 1, (int32_t) fi_holdout_toks.size(),
                                              n_vocab, n_embd, eval_chunk, false);

    const double norm_diff = std::fabs(stF_loaded.plastic_l2_norm - stF_saved.plastic_l2_norm);
    const double nll_diff  = std::fabs(fi_loaded.mean_nll - fi_saved.mean_nll);
    const bool persist_pass = (norm_diff < 1e-6) &&
                              (nll_diff < 1e-4) &&
                              (stF_loaded.total_steps == stF_saved.total_steps) &&
                              (stF_loaded.episodic_count == stF_saved.episodic_count);

    std::printf("  saved:  L2=%.6f  steps=%llu  ep=%u  fi_NLL=%.4f\n",
                stF_saved.plastic_l2_norm, (unsigned long long) stF_saved.total_steps,
                stF_saved.episodic_count, fi_saved.mean_nll);
    std::printf("  reset:  L2=%.6f  steps=%llu  ep=%u  fi_NLL=%.4f\n",
                stF_reset.plastic_l2_norm, (unsigned long long) stF_reset.total_steps,
                stF_reset.episodic_count, fi_reset.mean_nll);
    std::printf("  loaded: L2=%.6f  steps=%llu  ep=%u  fi_NLL=%.4f\n",
                stF_loaded.plastic_l2_norm, (unsigned long long) stF_loaded.total_steps,
                stF_loaded.episodic_count, fi_loaded.mean_nll);
    std::printf("  diff:   |dL2|=%.3e  |dfi_NLL|=%.3e  => %s\n\n",
                norm_diff, nll_diff, persist_pass ? "PASS" : "FAIL");

    // -----------------------------------------------------------------------
    // Final Summary
    // -----------------------------------------------------------------------
    std::printf("================================================================\n");
    std::printf(" SUMMARY\n");
    std::printf("================================================================\n");
    std::printf("  [0] Step-0 Identity      : max_diff=%.3e (%s)\n", max_abs_diff, id_pass ? "PASS" : "FAIL");
    std::printf("  [A] Fact Recall (4x/1x/0): %+.2f%% / %+.2f%% / %+.2f%%\n",
                100.0 * (sum_base[0] - sum_post[0]) / sum_base[0],
                100.0 * (sum_base[1] - sum_post[1]) / sum_base[1],
                100.0 * (sum_base[2] - sum_post[2]) / sum_base[2]);
    std::printf("  [B] Finnish Weights-Only : NLL %+.2f%%, PPL %+.2f%%\n", fi_nll_pct, fi_ppl_pct);
    std::printf("  [C] English Stability    : NLL %+.2f%% drift, PPL %+.2f%% drift\n", eng_nll_drift, eng_ppl_drift);
    std::printf("  [D] Episodic Memory      : span NLL %+.4f (%llu hits)\n",
                ep_on.mean_nll - ep_off.mean_nll, (unsigned long long) hits_delta);
    std::printf("  [E] Value Forecast Head  : V(good)=%.4f > V(bad)=%.4f (%s), |dL2|=%.6f (%s)\n",
                s_pg.value_forecast, s_pb.value_forecast, val_pass ? "PASS" : "FAIL",
                total_fb_weight_shift, shift_pass ? "PASS" : "FAIL");
    std::printf("  [F] Persistence RoundTrip: |dL2|=%.3e, |dfi_NLL|=%.3e (%s)\n",
                norm_diff, nll_diff, persist_pass ? "PASS" : "FAIL");
    std::printf("================================================================\n");

    llama_cl_free(ctx);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

// CPU time of the QSA selection at n cells, tiny model on the CPU. the time of the exported llama_kv_qsa functions is measured through interposition
#include "llama.h"
#include "../../llama.cpp/src/llama-kv-qsa.h"
#include <dlfcn.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
using clk = std::chrono::steady_clock; static double tp = 0, ts = 0; static int np = 0;
static double ms(clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); }
llama_kv_qsa::plan llama_kv_qsa::plan_ubatch(const llama_kv_cache & kv, const slot_info & s, const llama_ubatch & u) {
    using F = plan (*)(llama_kv_qsa *, const llama_kv_cache &, const slot_info &, const llama_ubatch &);
    static F f = (F) dlsym(RTLD_NEXT, "_ZN12llama_kv_qsa11plan_ubatchERK14llama_kv_cacheRKNS0_9slot_infoERK12llama_ubatch");
    auto t = clk::now(); auto r = f(this, kv, s, u); tp += ms(t); ++np; return r;
}
void llama_kv_qsa::set_input(const plan & p, const llama_kv_cache & kv, const llama_ubatch & u, bool c, ggml_tensor * a, ggml_tensor * b, ggml_tensor * d, ggml_tensor * e, ggml_tensor * g, ggml_tensor * h, ggml_tensor * i) const {
    using F = void (*)(const llama_kv_qsa *, const plan &, const llama_kv_cache &, const llama_ubatch &, bool, ggml_tensor *, ggml_tensor *, ggml_tensor *, ggml_tensor *, ggml_tensor *, ggml_tensor *, ggml_tensor *);
    static F f = (F) dlsym(RTLD_NEXT, "_ZNK12llama_kv_qsa9set_inputERKNS_4planERK14llama_kv_cacheRK12llama_ubatchbP11ggml_tensorSA_SA_SA_SA_SA_SA_");
    auto t = clk::now(); f(this, p, kv, u, c, a, b, d, e, g, h, i); ts += ms(t);
}
static void dec(llama_context * c, int pos, int n) { llama_batch b = llama_batch_init(n, 0, 1); b.n_tokens = n; for (int i = 0; i < n; ++i) { b.token[i] = (pos*7 + i*13) % 128; b.pos[i] = pos + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = i == n - 1; } if (llama_decode(c, b)) exit(1); llama_batch_free(b); }
int main() {
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr); setenv("GLIMMER_QSA_TOPK", "2048", 1);
    for (int pin : {0, 12288}) {
        setenv("GLIMMER_QSA_PIN_RECENT", std::to_string(pin).c_str(), 1);
        auto mp = llama_model_default_params(); mp.n_gpu_layers = 0; auto * m = llama_model_load_from_file("/tmp/qsa-tiny.gguf", mp);
        auto p = llama_context_default_params(); p.n_ctx = 262144; p.n_batch = p.n_ubatch = 512; p.kv_unified = true; p.n_seq_max = 2; p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; p.type_k = p.type_v = GGML_TYPE_Q4_1; p.n_threads = p.n_threads_batch = 8; auto * c = llama_init_from_model(m, p); int pos = 0;
        for (int L : {131072, 250000}) {
            while (pos + 512 <= L - 512*8) { dec(c, pos, 512); pos += 512; }
            tp = ts = 0; np = 0; for (int i = 0; i < 8; ++i) { dec(c, pos, 512); pos += 512; } printf("pin %5d at %6d: prefill ubatch 512: plan %.2f ms, set_input %.2f ms", pin, pos, tp/np, ts/np);
            tp = ts = 0; np = 0; for (int i = 0; i < 32; ++i) dec(c, pos++, 1); printf(" | decode: plan %.3f ms, set_input %.3f ms (%d)\n", tp/np, ts/np, np); fflush(stdout);
        }
        llama_free(c); llama_model_free(m);
    }
}

// Glimmer Base-Weight Surgery, Pruning, Reordering & Consolidation Tool
//
// Operates on an unfused Q8_0 Muse-Glimmer GGUF (e.g. Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf)
// and supports composable operations:
//   Mode 1: Importance Scoring & Dead-Neuron Stripping (--prune-ratio / --prune-spec)
//           Optionally writes a dimension-matched sliced/reordered imatrix GGUF (--imatrix-out).
//   Mode 2: Hot-Neuron Reordering & Smooth Scaling (--reorder-hot, --hot-boost)
//   Mode 3: Consolidate / Bake Plastic Continual-Learning Weights (--merge-plastic)
//           Reads GLCP plastic.bin (llama-continual.cpp format, magic 0x474C4350, v1)
//           or legacy GLCL plastic.bin (magic 0x474C434C, v1).
//   Mode 4: Read-only Analysis Report (--analyze-only)
//
// Streaming GGUF writer keeps peak RAM low (~1 GiB) even for 30B Q8_0 models.

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <fcntl.h>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

static constexpr int QK8_0_SZ = 32;
struct __attribute__((packed)) block_q8_0_local {
    ggml_fp16_t d;
    int8_t qs[QK8_0_SZ];
};
static_assert(sizeof(block_q8_0_local) == 34, "block_q8_0 size must be 34");

static constexpr uint32_t GLCP_MAGIC = 0x474C4350u; // "GLCP" (llama-continual.cpp plastic.bin)
static constexpr uint32_t GLCL_MAGIC = 0x474C434Cu; // "GLCL" (legacy plastic.bin)
static constexpr uint32_t GLCN_MAGIC = 0x474C434Eu; // "GLCN" (llama-continual.cpp neuron_stats.bin)
static constexpr uint32_t GLNS_MAGIC = 0x474C4E53u; // "GLNS" (legacy per-neuron stats)

struct NeuronLayerStatGLCN {
    uint64_t count     = 0;
    double   mean_norm = 0.0;
    double   m2_norm   = 0.0;
    double   zero_frac = 0.0;
};
static_assert(sizeof(NeuronLayerStatGLCN) == 32, "NeuronLayerStatGLCN must match llama_cl_neuron_stat (32 bytes)");

static constexpr double BYTES_IQ2_XS_PER_ELEM = 74.0 / 256.0;   // 2.3125 bpw (live IQ2_S-fd15 fused FFN default)
static constexpr double BYTES_IQ3_S_PER_ELEM  = 110.0 / 256.0;  // 3.4375 bpw (live fd15 high-precision ffn_down)
static constexpr double BYTES_Q8_0_PER_ELEM   = 34.0 / 32.0;    // 8.5 bpw

// ---------------------------------------------------------------------------
// Memory-mapped GGUF reader
// ---------------------------------------------------------------------------
struct MmapGGUF {
    gguf_context * g = nullptr;
    ggml_context * meta = nullptr;
    uint8_t * map_base = nullptr;
    size_t map_size = 0;
    int fd = -1;
    const uint8_t * data = nullptr;

    bool open(const std::string & path) {
        g = gguf_init_from_file(path.c_str(), { /*no_alloc=*/true, &meta });
        if (!g) {
            fprintf(stderr, "error: cannot open GGUF '%s'\n", path.c_str());
            return false;
        }
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            perror("open");
            return false;
        }
        struct stat st;
        if (fstat(fd, &st) != 0) {
            perror("fstat");
            return false;
        }
        map_size = (size_t) st.st_size;
        void * p = mmap(nullptr, map_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) {
            perror("mmap");
            return false;
        }
        map_base = (uint8_t *) p;
        data = map_base + gguf_get_data_offset(g);
        return true;
    }

    ~MmapGGUF() {
        if (map_base && map_base != MAP_FAILED) {
            munmap(map_base, map_size);
        }
        if (fd >= 0) {
            ::close(fd);
        }
        if (meta) {
            ggml_free(meta);
        }
        if (g) {
            gguf_free(g);
        }
    }

    int64_t find_tensor(const std::string & nm) const {
        return gguf_find_tensor(g, nm.c_str());
    }

    ggml_tensor * tensor(const std::string & nm) const {
        return ggml_get_tensor(meta, nm.c_str());
    }

    const uint8_t * ptr(const std::string & nm) const {
        const int64_t tid = find_tensor(nm);
        if (tid < 0) return nullptr;
        return data + gguf_get_tensor_offset(g, tid);
    }

    size_t size(const std::string & nm) const {
        const int64_t tid = find_tensor(nm);
        if (tid < 0) return 0;
        return gguf_get_tensor_size(g, tid);
    }
};

// ---------------------------------------------------------------------------
// Q8_0 helpers
// ---------------------------------------------------------------------------
static inline void quantize_row_q8_0_fast(const float * x, block_q8_0_local * y, int64_t k) {
    const int64_t nb = k / QK8_0_SZ;
    for (int64_t i = 0; i < nb; ++i) {
        const float * xb = x + i * QK8_0_SZ;
        float amax = 0.0f;
        for (int j = 0; j < QK8_0_SZ; ++j) {
            const float a = fabsf(xb[j]);
            if (a > amax) amax = a;
        }
        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        y[i].d = ggml_fp32_to_fp16(d);
        for (int j = 0; j < QK8_0_SZ; ++j) {
            long v = lrintf(xb[j] * id);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            y[i].qs[j] = (int8_t) v;
        }
    }
}

static inline void dequantize_row_q8_0_fast(const block_q8_0_local * x, float * y, int64_t k) {
    const int64_t nb = k / QK8_0_SZ;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = ggml_fp16_to_fp32(x[i].d);
        float * yb = y + i * QK8_0_SZ;
        for (int j = 0; j < QK8_0_SZ; ++j) {
            yb[j] = d * (float) x[i].qs[j];
        }
    }
}

// Compute L2 norm of each row of a Q8_0 matrix of shape {ne0, ne1}
static void q8_0_row_norms(const uint8_t * raw, int64_t ne0, int64_t ne1, std::vector<float> & out_norms) {
    out_norms.resize((size_t) ne1);
    const int64_t nb = ne0 / QK8_0_SZ;
    const auto * blocks = (const block_q8_0_local *) raw;

    #pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < ne1; ++r) {
        const block_q8_0_local * row = blocks + r * nb;
        double sum2 = 0.0;
        for (int64_t b = 0; b < nb; ++b) {
            const double d = (double) ggml_fp16_to_fp32(row[b].d);
            int32_t qs2 = 0;
            for (int j = 0; j < QK8_0_SZ; ++j) {
                const int32_t q = (int32_t) row[b].qs[j];
                qs2 += q * q;
            }
            sum2 += (d * d) * (double) qs2;
        }
        out_norms[(size_t) r] = (float) sqrt(sum2);
    }
}

// Compute L2 norm of each column of a Q8_0 matrix of shape {ne0, ne1} (sequential streaming!)
static void q8_0_col_norms(const uint8_t * raw, int64_t ne0, int64_t ne1, std::vector<float> & out_norms) {
    out_norms.assign((size_t) ne0, 0.0f);
    const int64_t nb = ne0 / QK8_0_SZ;
    const auto * blocks = (const block_q8_0_local *) raw;

    std::vector<double> global_sum2((size_t) ne0, 0.0);

    #pragma omp parallel
    {
        std::vector<double> local_sum2((size_t) ne0, 0.0);
        #pragma omp for schedule(static)
        for (int64_t r = 0; r < ne1; ++r) {
            const block_q8_0_local * row = blocks + r * nb;
            for (int64_t b = 0; b < nb; ++b) {
                const double d = (double) ggml_fp16_to_fp32(row[b].d);
                const double d2 = d * d;
                const int64_t base = b * QK8_0_SZ;
                for (int j = 0; j < QK8_0_SZ; ++j) {
                    const int32_t q = (int32_t) row[b].qs[j];
                    local_sum2[(size_t) (base + j)] += d2 * (double) (q * q);
                }
            }
        }
        #pragma omp critical
        {
            for (int64_t c = 0; c < ne0; ++c) {
                global_sum2[(size_t) c] += local_sum2[(size_t) c];
            }
        }
    }

    for (int64_t c = 0; c < ne0; ++c) {
        out_norms[(size_t) c] = (float) sqrt(global_sum2[(size_t) c]);
    }
}

// ---------------------------------------------------------------------------
// Plastic continual-learning weights (GLCP v1 from llama-continual.cpp, or legacy GLCL v1)
// ---------------------------------------------------------------------------
struct PlasticLayer {
    uint32_t layer_idx = 0; // transformer layer index, or UINT32_MAX (-1) for res_mem
    uint32_t rank = 0;
    uint32_t n_embd = 0;
    std::vector<float> A; // [rank * n_embd], row-major
    std::vector<float> B; // [n_embd * rank], row-major
};

struct PlasticBundle {
    uint32_t n_embd = 0;
    std::unordered_map<uint32_t, PlasticLayer> layers;
    std::string source_path;
};

static bool load_plastic_bundle(const std::string & path_arg, uint32_t expected_embd, PlasticBundle & out) {
    struct stat st;
    if (stat(path_arg.c_str(), &st) != 0) {
        fprintf(stderr, "error: cannot stat plastic path '%s'\n", path_arg.c_str());
        return false;
    }
    std::string file_path = path_arg;
    if (S_ISDIR(st.st_mode)) {
        if (!file_path.empty() && file_path.back() != '/') file_path.push_back('/');
        file_path += "plastic.bin";
    }
    FILE * f = fopen(file_path.c_str(), "rb");
    if (!f) {
        fprintf(stderr, "error: cannot open plastic file '%s'\n", file_path.c_str());
        return false;
    }
    if (fseeko(f, 0, SEEK_END) != 0) {
        fprintf(stderr, "error: fseeko failed on '%s'\n", file_path.c_str());
        fclose(f);
        return false;
    }
    const int64_t fsize = (int64_t) ftello(f);
    if (fsize < 16 || fseeko(f, 0, SEEK_SET) != 0) {
        fprintf(stderr, "error: empty or unreadable plastic file '%s'\n", file_path.c_str());
        fclose(f);
        return false;
    }

    uint32_t magic = 0;
    uint32_t version = 0;
    if (fread(&magic, sizeof(uint32_t), 1, f) != 1 ||
        fread(&version, sizeof(uint32_t), 1, f) != 1) {
        fprintf(stderr, "error: truncated header in '%s'\n", file_path.c_str());
        fclose(f);
        return false;
    }

    if (magic == GLCP_MAGIC) {
        // Exact llama-continual.cpp plastic.bin layout (v1)
        if (version != 1) {
            fprintf(stderr, "error: unsupported GLCP version %u in '%s' (expected 1)\n", version, file_path.c_str());
            fclose(f);
            return false;
        }
        int32_t f_embd = 0, f_layer = 0, f_plastic = 0, f_ad = 0;
        uint64_t l_steps = 0, l_seen = 0, l_learned = 0, l_skipped = 0, l_opt = 0;
        double l_ms = 0.0, l_ls = 0.0, l_snr = 0.0;
        const bool ok_hdr =
            fread(&f_embd, sizeof(f_embd), 1, f) == 1 &&
            fread(&f_layer, sizeof(f_layer), 1, f) == 1 &&
            fread(&f_plastic, sizeof(f_plastic), 1, f) == 1 &&
            fread(&f_ad, sizeof(f_ad), 1, f) == 1 &&
            fread(&l_steps, sizeof(l_steps), 1, f) == 1 &&
            fread(&l_seen, sizeof(l_seen), 1, f) == 1 &&
            fread(&l_learned, sizeof(l_learned), 1, f) == 1 &&
            fread(&l_skipped, sizeof(l_skipped), 1, f) == 1 &&
            fread(&l_opt, sizeof(l_opt), 1, f) == 1 &&
            fread(&l_ms, sizeof(l_ms), 1, f) == 1 &&
            fread(&l_ls, sizeof(l_ls), 1, f) == 1 &&
            fread(&l_snr, sizeof(l_snr), 1, f) == 1;
        if (!ok_hdr) {
            fprintf(stderr, "error: truncated GLCP header in '%s'\n", file_path.c_str());
            fclose(f);
            return false;
        }
        if (f_embd <= 0 || (uint32_t) f_embd != expected_embd) {
            fprintf(stderr, "error: GLCP plastic n_embd=%d does not match model n_embd=%u\n", f_embd, expected_embd);
            fclose(f);
            return false;
        }
        if (f_ad < 0) {
            fprintf(stderr, "error: invalid GLCP n_adapters=%d in '%s'\n", f_ad, file_path.c_str());
            fclose(f);
            return false;
        }

        out.n_embd = (uint32_t) f_embd;
        out.source_path = file_path;

        uint32_t loaded = 0;
        uint32_t skipped_zero = 0;
        for (int32_t k = 0; k < f_ad; ++k) {
            int32_t li = 0, rk = 0;
            if (fread(&li, sizeof(li), 1, f) != 1 || fread(&rk, sizeof(rk), 1, f) != 1) {
                fprintf(stderr, "error: truncated GLCP adapter record %d in '%s'\n", k, file_path.c_str());
                fclose(f);
                return false;
            }
            if (rk < 0) {
                fprintf(stderr, "error: invalid GLCP adapter rank %d for layer %d in '%s'\n", rk, li, file_path.c_str());
                fclose(f);
                return false;
            }
            if (rk == 0) {
                continue;
            }
            const size_t n_elem = (size_t) rk * (size_t) f_embd;
            const uint64_t total_adapter_bytes = 10ull * (uint64_t) n_elem * sizeof(float);
            const int64_t remaining = fsize - (int64_t) ftello(f);
            if (remaining < 0 || total_adapter_bytes > (uint64_t) remaining) {
                fprintf(stderr, "error: truncated GLCP payload for layer %d (rank=%d) in '%s'\n",
                        li, rk, file_path.c_str());
                fclose(f);
                return false;
            }

            PlasticLayer pl;
            pl.layer_idx = (uint32_t) li; // -1 maps to UINT32_MAX (res_mem -> output.weight)
            pl.rank = (uint32_t) rk;
            pl.n_embd = (uint32_t) f_embd;
            pl.A.resize(n_elem);
            pl.B.resize(n_elem);
            if (fread(pl.A.data(), sizeof(float), n_elem, f) != n_elem ||
                fread(pl.B.data(), sizeof(float), n_elem, f) != n_elem) {
                fprintf(stderr, "error: failed reading GLCP A_host/B_host for layer %d in '%s'\n", li, file_path.c_str());
                fclose(f);
                return false;
            }
            // Skip A_slow, B_slow, A_m, B_m, A_v, B_v, A_trace, B_trace (8 * n_elem floats)
            const off_t skip_bytes = (off_t) (8ull * (uint64_t) n_elem * sizeof(float));
            if (fseeko(f, skip_bytes, SEEK_CUR) != 0) {
                fprintf(stderr, "error: failed skipping GLCP optimizer state for layer %d in '%s'\n", li, file_path.c_str());
                fclose(f);
                return false;
            }

            bool b_nonzero = false;
            for (float v : pl.B) {
                if (v != 0.0f) {
                    b_nonzero = true;
                    break;
                }
            }
            if (!b_nonzero) {
                skipped_zero++;
                continue;
            }
            out.layers[pl.layer_idx] = std::move(pl);
            loaded++;
        }
        fclose(f);
        printf("[plastic] loaded %u active GLCP adapters (%u zero-B skipped) from %s "
               "(n_embd=%d, n_layer=%d, n_plastic=%d, steps=%llu, learned=%llu, mean_surp=%.3f)\n",
               loaded, skipped_zero, file_path.c_str(), f_embd, f_layer, f_plastic,
               (unsigned long long) l_steps, (unsigned long long) l_learned, l_ms);
        return true;
    }

    if (magic != GLCL_MAGIC) {
        fprintf(stderr, "error: bad plastic magic 0x%08X in '%s' (expected GLCP 0x%08X or GLCL 0x%08X)\n",
                magic, file_path.c_str(), GLCP_MAGIC, GLCL_MAGIC);
        fclose(f);
        return false;
    }
    if (version != 1) {
        fprintf(stderr, "error: unsupported GLCL version %u in '%s' (expected 1)\n", version, file_path.c_str());
        fclose(f);
        return false;
    }

    uint32_t n_embd = 0;
    uint32_t n_layers = 0;
    if (fread(&n_embd, sizeof(uint32_t), 1, f) != 1 ||
        fread(&n_layers, sizeof(uint32_t), 1, f) != 1) {
        fprintf(stderr, "error: truncated GLCL header in '%s'\n", file_path.c_str());
        fclose(f);
        return false;
    }
    if (n_embd != expected_embd) {
        fprintf(stderr, "error: plastic n_embd=%u does not match model n_embd=%u\n", n_embd, expected_embd);
        fclose(f);
        return false;
    }

    out.n_embd = n_embd;
    out.source_path = file_path;

    uint32_t loaded = 0;
    for (uint32_t i = 0; i < n_layers; ++i) {
        if ((int64_t) ftello(f) >= fsize) {
            break;
        }
        uint32_t rec[2] = {0, 0};
        if (fread(rec, sizeof(uint32_t), 2, f) != 2) {
            fprintf(stderr, "error: truncated layer record %u in '%s'\n", i, file_path.c_str());
            fclose(f);
            return false;
        }
        PlasticLayer pl;
        pl.layer_idx = rec[0];
        pl.rank = rec[1];
        pl.n_embd = n_embd;
        if (pl.rank == 0) {
            continue;
        }
        const size_t n_elem = (size_t) pl.rank * (size_t) n_embd;
        const int64_t remaining = fsize - (int64_t) ftello(f);
        if (remaining < 0 || (uint64_t) (2 * n_elem * sizeof(float)) > (uint64_t) remaining) {
            fprintf(stderr, "error: truncated A/B payload for layer %u (rank=%u) in '%s'\n",
                    pl.layer_idx, pl.rank, file_path.c_str());
            fclose(f);
            return false;
        }
        pl.A.resize(n_elem);
        pl.B.resize(n_elem);
        if (fread(pl.A.data(), sizeof(float), n_elem, f) != n_elem ||
            fread(pl.B.data(), sizeof(float), n_elem, f) != n_elem) {
            fprintf(stderr, "error: failed reading A/B floats for layer %u in '%s'\n", pl.layer_idx, file_path.c_str());
            fclose(f);
            return false;
        }
        out.layers[pl.layer_idx] = std::move(pl);
        loaded++;
    }
    fclose(f);
    printf("[plastic] loaded %u active GLCL layer adapters from %s (n_embd=%u, header n_layers=%u)\n",
           loaded, file_path.c_str(), n_embd, n_layers);
    return true;
}

// Bake left-multiplied residual delta: W' = (I + scale * B @ A) @ W
// W_f32 is [n_embd, in_dim] row-major (GGML ne[0] = in_dim, ne[1] = n_embd).
static void apply_plastic_left_f32(std::vector<float> & W_f32, int64_t in_dim, int64_t n_embd,
                                   const PlasticLayer & pl, float scale,
                                   double & out_w_norm2, double & out_d_norm2) {
    const int64_t r = (int64_t) pl.rank;
    std::vector<float> T((size_t) (r * in_dim), 0.0f); // T = A @ W, shape [r, in_dim]

    // Compute T = A @ W
    #pragma omp parallel for schedule(static)
    for (int64_t k = 0; k < r; ++k) {
        const float * Ak = pl.A.data() + k * n_embd;
        float * Tk = T.data() + k * in_dim;
        for (int64_t row = 0; row < n_embd; ++row) {
            const float a = Ak[row];
            if (a == 0.0f) continue;
            const float * Wr = W_f32.data() + row * in_dim;
            for (int64_t c = 0; c < in_dim; ++c) {
                Tk[c] += a * Wr[c];
            }
        }
    }

    double w2 = 0.0;
    double d2 = 0.0;

    // Update W' = W + scale * B @ T
    #pragma omp parallel for schedule(static) reduction(+:w2, d2)
    for (int64_t row = 0; row < n_embd; ++row) {
        const float * Br = pl.B.data() + row * r;
        float * Wr = W_f32.data() + row * in_dim;
        for (int64_t c = 0; c < in_dim; ++c) {
            const float w = Wr[c];
            float delta = 0.0f;
            for (int64_t k = 0; k < r; ++k) {
                delta += Br[k] * T[(size_t) (k * in_dim + c)];
            }
            delta *= scale;
            w2 += (double) w * (double) w;
            d2 += (double) delta * (double) delta;
            Wr[c] = w + delta;
        }
    }

    out_w_norm2 = w2;
    out_d_norm2 = d2;
}

// Bake right-multiplied delta (for output.weight): W' = W @ (I + scale * B @ A)
// Streaming row-by-row from src_raw to dst_raw, both Q8_0 {n_embd, n_vocab}.
static void apply_plastic_right_q8_0(const uint8_t * src_raw, uint8_t * dst_raw,
                                     int64_t n_embd, int64_t n_vocab,
                                     const PlasticLayer & pl, float scale,
                                     double & out_w_norm2, double & out_d_norm2) {
    const int64_t r = (int64_t) pl.rank;
    const int64_t nb = n_embd / QK8_0_SZ;
    const auto * src_blocks = (const block_q8_0_local *) src_raw;
    auto * dst_blocks = (block_q8_0_local *) dst_raw;

    double w2 = 0.0;
    double d2 = 0.0;

    #pragma omp parallel reduction(+:w2, d2)
    {
        std::vector<float> row_f((size_t) n_embd);
        std::vector<float> tmp((size_t) r);
        #pragma omp for schedule(static)
        for (int64_t v = 0; v < n_vocab; ++v) {
            dequantize_row_q8_0_fast(src_blocks + v * nb, row_f.data(), n_embd);
            // tmp = row @ B  (shape [r])
            for (int64_t k = 0; k < r; ++k) {
                tmp[(size_t) k] = 0.0f;
            }
            for (int64_t c = 0; c < n_embd; ++c) {
                const float wc = row_f[(size_t) c];
                w2 += (double) wc * (double) wc;
                const float * Bc = pl.B.data() + c * r;
                for (int64_t k = 0; k < r; ++k) {
                    tmp[(size_t) k] += wc * Bc[k];
                }
            }
            // row += scale * tmp @ A
            for (int64_t c = 0; c < n_embd; ++c) {
                float delta = 0.0f;
                for (int64_t k = 0; k < r; ++k) {
                    delta += tmp[(size_t) k] * pl.A[(size_t) (k * n_embd + c)];
                }
                delta *= scale;
                d2 += (double) delta * (double) delta;
                row_f[(size_t) c] += delta;
            }
            quantize_row_q8_0_fast(row_f.data(), dst_blocks + v * nb, n_embd);
        }
    }

    out_w_norm2 = w2;
    out_d_norm2 = d2;
}

// ---------------------------------------------------------------------------
// Live neuron stats loader (optional)
// ---------------------------------------------------------------------------
// Supports:
//  1) Binary GLCN format (llama-continual.cpp): uint32 magic=0x474C434E, version=1, n_layers,
//     llama_cl_neuron_stat[n_layers] ({uint64 count, double mean_norm, double m2_norm, double zero_frac})
//  2) Binary GLNS format (legacy): uint32 magic=0x474C4E53, version=1, n_layers, n_ff, float act_rms[n_layers * n_ff]
//  3) Raw binary float32 array of exact size (n_layers * n_ff * sizeof(float))
//  4) Text lines: "<layer> <neuron> <act_rms> [optional count/extra]" (ignores # comments)
static bool load_neuron_stats(const std::string & path, int n_layers, int n_ff,
                              std::vector<std::vector<float>> & act_rms) {
    struct stat st;
    if (stat(path.c_str(), &st) != 0) {
        fprintf(stderr, "error: cannot stat neuron stats '%s'\n", path.c_str());
        return false;
    }
    act_rms.assign((size_t) n_layers, std::vector<float>((size_t) n_ff, 0.0f));

    FILE * f = fopen(path.c_str(), "rb");
    if (!f) {
        fprintf(stderr, "error: cannot open neuron stats '%s'\n", path.c_str());
        return false;
    }

    uint32_t hdr3[3] = {0, 0, 0};
    if ((size_t) st.st_size >= 12 && fread(hdr3, sizeof(uint32_t), 3, f) == 3) {
        if (hdr3[0] == GLCN_MAGIC) {
            if (hdr3[1] != 1 || (int) hdr3[2] != n_layers) {
                fprintf(stderr, "error: GLCN header mismatch (ver=%u, n_layers=%u vs expected 1, %d)\n",
                        hdr3[1], hdr3[2], n_layers);
                fclose(f);
                return false;
            }
            const size_t need_bytes = 12u + (size_t) hdr3[2] * sizeof(NeuronLayerStatGLCN);
            if ((size_t) st.st_size < need_bytes) {
                fprintf(stderr, "error: truncated GLCN file '%s' (%zu < %zu bytes)\n",
                        path.c_str(), (size_t) st.st_size, need_bytes);
                fclose(f);
                return false;
            }
            std::vector<NeuronLayerStatGLCN> layer_stats((size_t) n_layers);
            if (fread(layer_stats.data(), sizeof(NeuronLayerStatGLCN), (size_t) n_layers, f) != (size_t) n_layers) {
                fprintf(stderr, "error: failed reading GLCN layer stats from '%s'\n", path.c_str());
                fclose(f);
                return false;
            }
            fclose(f);

            int active_layers = 0;
            double min_norm = std::numeric_limits<double>::max();
            double max_norm = 0.0;
            double sum_zf = 0.0;
            for (int il = 0; il < n_layers; ++il) {
                const auto & s = layer_stats[(size_t) il];
                const float layer_rms = (s.count > 0 && s.mean_norm > 0.0) ? (float) s.mean_norm : 1.0f;
                std::fill(act_rms[(size_t) il].begin(), act_rms[(size_t) il].end(), layer_rms);
                if (s.count > 0) {
                    active_layers++;
                    if (s.mean_norm < min_norm) min_norm = s.mean_norm;
                    if (s.mean_norm > max_norm) max_norm = s.mean_norm;
                    sum_zf += s.zero_frac;
                }
            }
            printf("[stats] loaded binary GLCN per-layer neuron stats from %s "
                   "(%d/%d active layers, mean_norm=[%.3f..%.3f], avg_zero_frac=%.4f; broadcast per layer)\n",
                   path.c_str(), active_layers, n_layers,
                   active_layers > 0 ? min_norm : 0.0,
                   active_layers > 0 ? max_norm : 0.0,
                   active_layers > 0 ? (sum_zf / active_layers) : 0.0);
            return true;
        }
        if (hdr3[0] == GLNS_MAGIC) {
            uint32_t f_nff = 0;
            if ((size_t) st.st_size < 16 || fread(&f_nff, sizeof(uint32_t), 1, f) != 1) {
                fprintf(stderr, "error: truncated GLNS header in '%s'\n", path.c_str());
                fclose(f);
                return false;
            }
            if (hdr3[1] != 1 || (int) hdr3[2] != n_layers || (int) f_nff != n_ff) {
                fprintf(stderr, "error: GLNS header mismatch (ver=%u, n_layers=%u, n_ff=%u vs expected 1, %d, %d)\n",
                        hdr3[1], hdr3[2], f_nff, n_layers, n_ff);
                fclose(f);
                return false;
            }
            for (int il = 0; il < n_layers; ++il) {
                if (fread(act_rms[(size_t) il].data(), sizeof(float), (size_t) n_ff, f) != (size_t) n_ff) {
                    fprintf(stderr, "error: truncated GLNS stats at layer %d\n", il);
                    fclose(f);
                    return false;
                }
            }
            fclose(f);
            printf("[stats] loaded binary GLNS neuron stats from %s\n", path.c_str());
            return true;
        }
    }

    const size_t expected_raw = (size_t) n_layers * (size_t) n_ff * sizeof(float);
    if ((size_t) st.st_size == expected_raw) {
        fseek(f, 0, SEEK_SET);
        for (int il = 0; il < n_layers; ++il) {
            if (fread(act_rms[(size_t) il].data(), sizeof(float), (size_t) n_ff, f) != (size_t) n_ff) {
                fclose(f);
                return false;
            }
        }
        fclose(f);
        printf("[stats] loaded raw float32 neuron stats from %s\n", path.c_str());
        return true;
    }

    fclose(f);

    // Fallback: text format
    std::ifstream in(path);
    if (!in) {
        fprintf(stderr, "error: cannot read neuron stats text file '%s'\n", path.c_str());
        return false;
    }
    std::string line;
    size_t n_loaded = 0;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        int il = -1, j = -1;
        float v = 0.0f;
        if (!(iss >> il >> j >> v)) continue;
        if (il >= 0 && il < n_layers && j >= 0 && j < n_ff) {
            act_rms[(size_t) il][(size_t) j] = v;
            n_loaded++;
        }
    }
    if (n_loaded == 0) {
        fprintf(stderr, "error: no valid neuron stats parsed from '%s'\n", path.c_str());
        return false;
    }
    printf("[stats] loaded %zu text neuron stats entries from %s\n", n_loaded, path.c_str());
    return true;
}

// ---------------------------------------------------------------------------
// Utility helpers
// ---------------------------------------------------------------------------
static int64_t get_u32_or_i32_kv(const gguf_context * g, const char * key, int64_t fallback = -1) {
    const int64_t kid = gguf_find_key(g, key);
    if (kid < 0) return fallback;
    const enum gguf_type t = gguf_get_kv_type(g, kid);
    if (t == GGUF_TYPE_UINT32) return (int64_t) gguf_get_val_u32(g, kid);
    if (t == GGUF_TYPE_INT32)  return (int64_t) gguf_get_val_i32(g, kid);
    if (t == GGUF_TYPE_UINT64) return (int64_t) gguf_get_val_u64(g, kid);
    return fallback;
}

static std::string get_str_kv(const gguf_context * g, const char * key, const std::string & fallback = "") {
    const int64_t kid = gguf_find_key(g, key);
    if (kid < 0 || gguf_get_kv_type(g, kid) != GGUF_TYPE_STRING) return fallback;
    return gguf_get_val_str(g, kid);
}

static bool ends_with(const std::string & s, const char * suf) {
    const size_t n = strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

static int parse_layer_prefix(const std::string & nm, std::string & suffix_out) {
    if (nm.rfind("blk.", 0) != 0) return -1;
    size_t dot = nm.find('.', 4);
    if (dot == std::string::npos) return -1;
    int il = atoi(nm.c_str() + 4);
    suffix_out = nm.substr(dot + 1);
    return il;
}

static int round_to_mult(int val, int mult, int min_val, int max_val) {
    if (mult < 1) mult = 1;
    int rounded = ((val + mult / 2) / mult) * mult;
    if (rounded < min_val) rounded = min_val;
    if (rounded > max_val) rounded = max_val;
    return rounded;
}

static float percentile_sorted(const std::vector<float> & sorted, double p) {
    if (sorted.empty()) return 0.0f;
    const double idx = p * (double) (sorted.size() - 1);
    const size_t lo = (size_t) floor(idx);
    const size_t hi = std::min(lo + 1, sorted.size() - 1);
    const double frac = idx - (double) lo;
    return (float) ((1.0 - frac) * sorted[lo] + frac * sorted[hi]);
}

static void write_zeros(FILE * f, size_t nbytes) {
    static constexpr size_t CHUNK = 65536;
    static const uint8_t zeros[CHUNK] = {0};
    while (nbytes > 0) {
        const size_t w = std::min(nbytes, CHUNK);
        if (fwrite(zeros, 1, w, f) != w) {
            fprintf(stderr, "error: write failed while padding zeros\n");
            exit(1);
        }
        nbytes -= w;
    }
}

static void write_exact(FILE * f, const void * buf, size_t nbytes) {
    if (nbytes == 0) return;
    if (fwrite(buf, 1, nbytes, f) != nbytes) {
        fprintf(stderr, "error: fwrite failed (%zu bytes)\n", nbytes);
        exit(1);
    }
}

static void print_usage(const char * prog) {
    fprintf(stderr,
        "Usage: %s [options]\n\n"
        "I/O:\n"
        "  --in <path>                 Input unfused Q8_0 GGUF (required)\n"
        "  --out <path>                Output refined Q8_0 GGUF (required unless --analyze-only)\n"
        "  --analyze-only              Read-only analysis report (does not write output GGUF)\n"
        "  --imatrix <path>            Input imatrix GGUF (e.g. models/src/imatrix-bartowski.gguf)\n"
        "  --imatrix-out <path>        Write dimension-matched sliced/reordered imatrix GGUF\n"
        "  --neuron-stats <path>       Live Glimmer-CL neuron stats (GLCN / GLNS bin / raw f32 / text)\n"
        "  --save-scores <path>        Save per-layer scores & prune summary table to file\n\n"
        "Mode 1: Importance Scoring & Dead-Neuron Stripping:\n"
        "  --prune-ratio <0..0.5>      Fraction of FFN neurons to drop on unprotected layers (default: 0.0)\n"
        "  --prune-spec <file>         Per-layer spec lines: '<layer> <n_ff_new_or_prune_ratio>'\n"
        "  --protect-layers <list>     Comma-separated layer indices kept at 100%% (e.g. 0,1,2,49,50,51)\n"
        "  --round-to <int>            Alignment multiple for kept n_ff (default: 256)\n"
        "  --min-ff <int>              Minimum kept n_ff per layer (default: 256)\n\n"
        "Mode 2: Hot-Neuron Reordering & Scaling:\n"
        "  --reorder-hot               Sort kept FFN neurons in descending importance order\n"
        "  --hot-boost <float>         Smooth scale multiplier on top hot neurons (default: 1.0)\n"
        "  --hot-frac <float>          Fraction of top neurons boosted (default: 0.05)\n\n"
        "Mode 3: Consolidate / Bake Plastic Continual-Learning Weights:\n"
        "  --merge-plastic <dir|file>  Directory containing plastic.bin or direct file path\n"
        "  --plastic-alpha <float>     Scale multiplier alpha (default: 1.0)\n"
        "  --plastic-silu-scale <f>    SiLU linear-tangent factor (0.5 for SiLU'(0), 1.0 for pure linear; default: 0.5)\n"
        "  --plastic-target <mode>     auto|ffn_down|attn_output|both|output (default: auto -> ffn_down)\n\n"
        "Misc:\n"
        "  --threads <int>             OpenMP threads (default: system max)\n"
        "  -h, --help                  Show this help\n",
        prog);
}

struct Options {
    std::string in_path;
    std::string out_path;
    std::string imatrix_path;
    std::string imatrix_out_path;
    std::string neuron_stats_path;
    std::string prune_spec_path;
    std::string protect_layers_str;
    std::string save_scores_path;
    std::string merge_plastic_path;
    std::string plastic_target = "auto";
    bool analyze_only = false;
    bool reorder_hot = false;
    float prune_ratio = 0.0f;
    float hot_boost = 1.0f;
    float hot_frac = 0.05f;
    float plastic_alpha = 1.0f;
    float plastic_silu_scale = 0.5f;
    int round_to = 256;
    int min_ff = 256;
    int threads = 0;
};

static bool parse_args(int argc, char ** argv, Options & opt) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need_val = [&](const char * flag) -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: missing value for %s\n", flag);
                exit(1);
            }
            return argv[++i];
        };
        if (a == "--in")                  opt.in_path = need_val("--in");
        else if (a == "--out")            opt.out_path = need_val("--out");
        else if (a == "--imatrix")        opt.imatrix_path = need_val("--imatrix");
        else if (a == "--imatrix-out")    opt.imatrix_out_path = need_val("--imatrix-out");
        else if (a == "--neuron-stats")   opt.neuron_stats_path = need_val("--neuron-stats");
        else if (a == "--prune-spec")     opt.prune_spec_path = need_val("--prune-spec");
        else if (a == "--protect-layers") opt.protect_layers_str = need_val("--protect-layers");
        else if (a == "--save-scores")    opt.save_scores_path = need_val("--save-scores");
        else if (a == "--merge-plastic")  opt.merge_plastic_path = need_val("--merge-plastic");
        else if (a == "--plastic-target") opt.plastic_target = need_val("--plastic-target");
        else if (a == "--analyze-only")   opt.analyze_only = true;
        else if (a == "--reorder-hot")    opt.reorder_hot = true;
        else if (a == "--prune-ratio")    opt.prune_ratio = (float) atof(need_val("--prune-ratio"));
        else if (a == "--hot-boost")      opt.hot_boost = (float) atof(need_val("--hot-boost"));
        else if (a == "--hot-frac")       opt.hot_frac = (float) atof(need_val("--hot-frac"));
        else if (a == "--plastic-alpha")  opt.plastic_alpha = (float) atof(need_val("--plastic-alpha"));
        else if (a == "--plastic-silu-scale") opt.plastic_silu_scale = (float) atof(need_val("--plastic-silu-scale"));
        else if (a == "--round-to")       opt.round_to = atoi(need_val("--round-to"));
        else if (a == "--min-ff")         opt.min_ff = atoi(need_val("--min-ff"));
        else if (a == "--threads")        opt.threads = atoi(need_val("--threads"));
        else if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            exit(0);
        } else {
            fprintf(stderr, "error: unknown option '%s'\n", a.c_str());
            print_usage(argv[0]);
            return false;
        }
    }
    if (opt.in_path.empty()) {
        fprintf(stderr, "error: --in is required\n");
        return false;
    }
    if (!opt.analyze_only && opt.out_path.empty()) {
        fprintf(stderr, "error: --out is required unless --analyze-only is specified\n");
        return false;
    }
    if (opt.prune_ratio < 0.0f || opt.prune_ratio > 0.5f) {
        fprintf(stderr, "error: --prune-ratio must be in [0.0, 0.5] (got %.4f)\n", opt.prune_ratio);
        return false;
    }
    if (opt.round_to < 32 || (opt.round_to % 32) != 0) {
        fprintf(stderr, "error: --round-to must be a positive multiple of 32 (got %d)\n", opt.round_to);
        return false;
    }
    if (opt.hot_frac <= 0.0f || opt.hot_frac > 1.0f) {
        fprintf(stderr, "error: --hot-frac must be in (0.0, 1.0]\n");
        return false;
    }
    if (opt.plastic_target != "auto" && opt.plastic_target != "ffn_down" &&
        opt.plastic_target != "attn_output" && opt.plastic_target != "both" &&
        opt.plastic_target != "output") {
        fprintf(stderr, "error: invalid --plastic-target '%s'\n", opt.plastic_target.c_str());
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Write sliced / reordered imatrix GGUF
// ---------------------------------------------------------------------------
static bool write_sliced_imatrix(const MmapGGUF & imat,
                                 const std::string & out_path,
                                 int n_layer,
                                 int n_ff_orig,
                                 const std::vector<std::vector<int>> & keep_idx) {
    gguf_context * g_out = gguf_init_empty();
    gguf_set_kv(g_out, imat.g);

    const int64_t nt = gguf_get_n_tensors(imat.g);
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * (size_t) (nt + 16), nullptr, true });

    std::vector<std::vector<float>> owned;
    owned.reserve((size_t) n_layer * 3);

    // Precompute counts per layer for stats recomputation
    std::vector<float> layer_count((size_t) n_layer, 1.0f);
    for (int il = 0; il < n_layer; ++il) {
        std::string cname = "blk." + std::to_string(il) + ".ffn_down.weight.counts";
        if (imat.find_tensor(cname) >= 0) {
            const float * cptr = (const float *) imat.ptr(cname);
            if (cptr && cptr[0] > 0.0f) layer_count[(size_t) il] = cptr[0];
        }
    }

    int sliced_count = 0;
    for (int64_t i = 0; i < nt; ++i) {
        const std::string nm = gguf_get_tensor_name(imat.g, i);
        ggml_tensor * tin = imat.tensor(nm);
        const uint8_t * raw_in = imat.ptr(nm);

        std::string suf;
        int il = parse_layer_prefix(nm, suf);
        bool is_ffn_down = (il >= 0 && il < n_layer && suf.rfind("ffn_down.weight.", 0) == 0);

        if (is_ffn_down && (suf == "ffn_down.weight.in_sum2" || suf == "ffn_down.weight.in_sum")) {
            if (tin->type != GGML_TYPE_F32 || ggml_nelements(tin) != n_ff_orig) {
                fprintf(stderr, "error: unexpected shape/type for imatrix tensor '%s'\n", nm.c_str());
                ggml_free(ctx);
                gguf_free(g_out);
                return false;
            }
            const auto & keep = keep_idx[(size_t) il];
            const int64_t n_new = (int64_t) keep.size();
            const float * src = (const float *) raw_in;
            owned.emplace_back((size_t) n_new);
            float * dst = owned.back().data();
            for (int64_t k = 0; k < n_new; ++k) {
                dst[k] = src[keep[(size_t) k]];
            }
            ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_new);
            ggml_set_name(t, nm.c_str());
            t->data = dst;
            gguf_add_tensor(g_out, t);
            sliced_count++;
            continue;
        }

        if (is_ffn_down && suf == "ffn_down.weight.stats" && tin->type == GGML_TYPE_F32 && ggml_nelements(tin) >= 4) {
            const int64_t n_st = ggml_nelements(tin);
            owned.emplace_back((size_t) n_st);
            memcpy(owned.back().data(), raw_in, (size_t) n_st * sizeof(float));
            float * st_out = owned.back().data();

            // Recompute [0]=sum_sq, [1]=mean, [2]=elements, [3]=std_deviation from sliced in_sum2/in_sum
            std::string s2_nm = "blk." + std::to_string(il) + ".ffn_down.weight.in_sum2";
            std::string s1_nm = "blk." + std::to_string(il) + ".ffn_down.weight.in_sum";
            if (imat.find_tensor(s2_nm) >= 0 && imat.find_tensor(s1_nm) >= 0) {
                const float * s2_src = (const float *) imat.ptr(s2_nm);
                const float * s1_src = (const float *) imat.ptr(s1_nm);
                const float cnt = layer_count[(size_t) il];
                const auto & keep = keep_idx[(size_t) il];
                double sum_e = 0.0, sum_m = 0.0, sum_m2 = 0.0;
                for (int j : keep) {
                    const double e = (double) s2_src[j] / (double) cnt;
                    const double m = (double) s1_src[j] / (double) cnt;
                    sum_e += e;
                    sum_m += m;
                    sum_m2 += m * m;
                }
                const double n_el = (double) keep.size();
                const double mean_e = (n_el > 0.0) ? (sum_e / n_el) : 0.0;
                const double mean_m = (n_el > 0.0) ? (sum_m / n_el) : 0.0;
                const double var_e = std::max(0.0, mean_e - mean_m * mean_m);
                (void) sum_m2;
                st_out[0] = (float) sum_e;
                st_out[1] = (float) mean_m;
                st_out[2] = (float) n_el;
                st_out[3] = (float) sqrt(var_e);
            }
            ggml_tensor * t = ggml_new_tensor(ctx, tin->type, ggml_n_dims(tin), tin->ne);
            ggml_set_name(t, nm.c_str());
            t->data = st_out;
            gguf_add_tensor(g_out, t);
            continue;
        }

        // Copy tensor unchanged
        ggml_tensor * t = ggml_new_tensor(ctx, tin->type, ggml_n_dims(tin), tin->ne);
        ggml_set_name(t, nm.c_str());
        t->data = (void *) raw_in;
        gguf_add_tensor(g_out, t);
    }

    printf("[imatrix-out] writing %s (%d ffn_down vectors sliced/reordered)\n", out_path.c_str(), sliced_count);
    const bool ok = gguf_write_to_file(g_out, out_path.c_str(), false);
    ggml_free(ctx);
    gguf_free(g_out);
    if (!ok) {
        fprintf(stderr, "error: failed writing imatrix '%s'\n", out_path.c_str());
    }
    return ok;
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------
int main(int argc, char ** argv) {
    Options opt;
    if (!parse_args(argc, argv, opt)) {
        return 1;
    }

#ifdef _OPENMP
    if (opt.threads > 0) {
        omp_set_num_threads(opt.threads);
    }
    const int n_threads = omp_get_max_threads();
#else
    const int n_threads = 1;
#endif

    printf("=== glimmer_refine ===\n");
    printf("input:   %s\n", opt.in_path.c_str());
    printf("threads: %d\n", n_threads);

    MmapGGUF in;
    if (!in.open(opt.in_path)) {
        return 1;
    }

    const std::string arch = get_str_kv(in.g, "general.architecture");
    const std::string pfx = arch.empty() ? "muse-glimmer" : arch;
    const int n_layer = (int) get_u32_or_i32_kv(in.g, (pfx + ".block_count").c_str(), -1);
    const int n_embd  = (int) get_u32_or_i32_kv(in.g, (pfx + ".embedding_length").c_str(), -1);
    const std::string ff_key = pfx + ".feed_forward_length";
    const int64_t ff_kid = gguf_find_key(in.g, ff_key.c_str());

    if (n_layer <= 0 || n_embd <= 0 || ff_kid < 0) {
        fprintf(stderr, "error: missing core architecture metadata (arch=%s, n_layer=%d, n_embd=%d)\n",
                arch.c_str(), n_layer, n_embd);
        return 1;
    }
    if (gguf_get_kv_type(in.g, ff_kid) == GGUF_TYPE_ARRAY) {
        fprintf(stderr, "error: input already has per-layer %s array; expected uniform unfused Q8_0 base\n", ff_key.c_str());
        return 1;
    }
    const int n_ff = (int) get_u32_or_i32_kv(in.g, ff_key.c_str(), -1);
    if (n_ff <= 0 || (n_ff % 32) != 0 || (n_embd % 32) != 0) {
        fprintf(stderr, "error: invalid n_embd=%d or n_ff=%d (must be positive multiples of 32)\n", n_embd, n_ff);
        return 1;
    }

    // Verify unfused Q8_0 FFN tensors
    for (int il = 0; il < n_layer; ++il) {
        const std::string base = "blk." + std::to_string(il) + ".";
        ggml_tensor * tg = in.tensor(base + "ffn_gate.weight");
        ggml_tensor * tu = in.tensor(base + "ffn_up.weight");
        ggml_tensor * td = in.tensor(base + "ffn_down.weight");
        if (!tg || !tu || !td) {
            fprintf(stderr, "error: layer %d missing unfused ffn_gate/ffn_up/ffn_down tensor\n", il);
            return 1;
        }
        if (tg->type != GGML_TYPE_Q8_0 || tu->type != GGML_TYPE_Q8_0 || td->type != GGML_TYPE_Q8_0) {
            fprintf(stderr, "error: layer %d FFN tensors must be Q8_0\n", il);
            return 1;
        }
        if (tg->ne[0] != n_embd || tg->ne[1] != n_ff ||
            tu->ne[0] != n_embd || tu->ne[1] != n_ff ||
            td->ne[0] != n_ff   || td->ne[1] != n_embd) {
            fprintf(stderr, "error: layer %d unexpected FFN tensor shapes\n", il);
            return 1;
        }
    }

    printf("arch:    %s  (n_layer=%d, n_embd=%d, n_ff=%d)\n", arch.c_str(), n_layer, n_embd, n_ff);

    // Optional imatrix
    MmapGGUF imat;
    bool has_imat = false;
    if (!opt.imatrix_path.empty()) {
        if (!imat.open(opt.imatrix_path)) {
            return 1;
        }
        has_imat = true;
        printf("imatrix: %s (%lld tensors)\n", opt.imatrix_path.c_str(), (long long) gguf_get_n_tensors(imat.g));
    }

    // Optional live neuron stats
    std::vector<std::vector<float>> act_rms;
    bool has_stats = false;
    if (!opt.neuron_stats_path.empty()) {
        if (!load_neuron_stats(opt.neuron_stats_path, n_layer, n_ff, act_rms)) {
            return 1;
        }
        has_stats = true;
    }

    // Optional plastic bundle
    PlasticBundle plastic;
    bool has_plastic = false;
    if (!opt.merge_plastic_path.empty()) {
        if (!load_plastic_bundle(opt.merge_plastic_path, (uint32_t) n_embd, plastic)) {
            return 1;
        }
        has_plastic = true;
    }

    // Protected layers
    std::set<int> protected_layers;
    if (!opt.protect_layers_str.empty()) {
        std::stringstream ss(opt.protect_layers_str);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            if (!tok.empty()) protected_layers.insert(std::stoi(tok));
        }
    }

    // Optional prune spec file: "<layer> <target_n_ff_or_prune_ratio>"
    std::unordered_map<int, double> prune_spec;
    if (!opt.prune_spec_path.empty()) {
        std::ifstream fs(opt.prune_spec_path);
        if (!fs) {
            fprintf(stderr, "error: cannot open prune spec '%s'\n", opt.prune_spec_path.c_str());
            return 1;
        }
        std::string line;
        while (std::getline(fs, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            int il = -1;
            double v = 0.0;
            if (iss >> il >> v) {
                prune_spec[il] = v;
            }
        }
        printf("[spec] loaded %zu per-layer targets from %s\n", prune_spec.size(), opt.prune_spec_path.c_str());
    }

    const int min_ff_aligned = round_to_mult(opt.min_ff, opt.round_to, opt.round_to, n_ff);
    const char * score_mode = has_stats ? "live-stats (act_rms * ||down[:,j]||)"
                            : has_imat  ? "wanda-imatrix (sqrt(imat) * ||down[:,j]|| * (||up[j,:]|| + ||gate[j,:]||))"
                                        : "magnitude (||down[:,j]|| * (||up[j,:]|| + ||gate[j,:]||))";
    printf("scoring: %s\n", score_mode);
    if (!protected_layers.empty()) {
        printf("protect: ");
        for (int il : protected_layers) printf("%d ", il);
        printf("\n");
    }

    // -----------------------------------------------------------------------
    // Step 1: Compute per-layer FFN neuron importance scores
    // -----------------------------------------------------------------------
    std::vector<std::vector<float>> scores((size_t) n_layer, std::vector<float>((size_t) n_ff, 0.0f));
    std::vector<std::vector<float>> imat_vals((size_t) n_layer);

    printf("[score] scanning all %d layers...\n", n_layer);
    fflush(stdout);

    for (int il = 0; il < n_layer; ++il) {
        const std::string base = "blk." + std::to_string(il) + ".";
        std::vector<float> n_down, n_gate, n_up;

        q8_0_col_norms(in.ptr(base + "ffn_down.weight"), n_ff, n_embd, n_down);
        if (!has_stats) {
            q8_0_row_norms(in.ptr(base + "ffn_gate.weight"), n_embd, n_ff, n_gate);
            q8_0_row_norms(in.ptr(base + "ffn_up.weight"), n_embd, n_ff, n_up);
        }

        if (has_imat) {
            const std::string s2_nm = base + "ffn_down.weight.in_sum2";
            const std::string cnt_nm = base + "ffn_down.weight.counts";
            if (imat.find_tensor(s2_nm) < 0 || imat.find_tensor(cnt_nm) < 0) {
                fprintf(stderr, "error: imatrix missing '%s' or '%s'\n", s2_nm.c_str(), cnt_nm.c_str());
                return 1;
            }
            const ggml_tensor * ts2 = imat.tensor(s2_nm);
            if (ts2->type != GGML_TYPE_F32 || ggml_nelements(ts2) != n_ff) {
                fprintf(stderr, "error: imatrix tensor '%s' expected F32[%d]\n", s2_nm.c_str(), n_ff);
                return 1;
            }
            const float * s2 = (const float *) imat.ptr(s2_nm);
            const float * cnt_p = (const float *) imat.ptr(cnt_nm);
            const float cnt = (cnt_p && cnt_p[0] > 0.0f) ? cnt_p[0] : 1.0f;
            imat_vals[(size_t) il].resize((size_t) n_ff);
            for (int j = 0; j < n_ff; ++j) {
                imat_vals[(size_t) il][(size_t) j] = std::max(0.0f, s2[j] / cnt);
            }
        }

        auto & sc = scores[(size_t) il];
        if (has_stats) {
            const auto & ar = act_rms[(size_t) il];
            for (int j = 0; j < n_ff; ++j) {
                sc[(size_t) j] = ar[(size_t) j] * n_down[(size_t) j];
            }
        } else if (has_imat) {
            const auto & iv = imat_vals[(size_t) il];
            for (int j = 0; j < n_ff; ++j) {
                sc[(size_t) j] = sqrtf(iv[(size_t) j]) * (n_down[(size_t) j] * (n_up[(size_t) j] + n_gate[(size_t) j]));
            }
        } else {
            for (int j = 0; j < n_ff; ++j) {
                sc[(size_t) j] = n_down[(size_t) j] * (n_up[(size_t) j] + n_gate[(size_t) j]);
            }
        }
    }

    // -----------------------------------------------------------------------
    // Step 2: Determine target n_ff_new[il] and kept/ordered neuron indices
    // -----------------------------------------------------------------------
    std::vector<int> n_ff_new((size_t) n_layer, n_ff);
    std::vector<std::vector<int>> keep_idx((size_t) n_layer);
    std::vector<std::vector<float>> neuron_scale((size_t) n_layer);

    // Compute total model & FFN byte baselines
    double orig_total_bytes = 0.0;
    double orig_ffn_bytes = 0.0;
    for (int64_t i = 0; i < gguf_get_n_tensors(in.g); ++i) {
        const std::string nm = gguf_get_tensor_name(in.g, i);
        const double sz = (double) gguf_get_tensor_size(in.g, i);
        orig_total_bytes += sz;
        if (ends_with(nm, ".ffn_gate.weight") || ends_with(nm, ".ffn_up.weight") || ends_with(nm, ".ffn_down.weight")) {
            orig_ffn_bytes += sz;
        }
    }
    const double orig_non_ffn_bytes = orig_total_bytes - orig_ffn_bytes;

    // Live fd15 IQ2_S-imat-fused baseline (measured): 9117.7 MB total, 2844.1 MB non-FFN.
    // blk.{0..8, 46..51}.ffn_down are IQ3_S (15 layers), remaining FFN tensors are IQ2_XS.
    static const std::set<int> fd15_iq3_layers = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 46, 47, 48, 49, 50, 51 };
    const double est_iq2s_non_ffn_bytes = 2844.1e6;

    auto est_ffn_iq2s_bytes = [&](int il, int ff_len) -> double {
        const double per_mat = (double) n_embd * (double) ff_len;
        const double down_b = fd15_iq3_layers.count(il) ? (per_mat * BYTES_IQ3_S_PER_ELEM) : (per_mat * BYTES_IQ2_XS_PER_ELEM);
        const double up_gate_b = 2.0 * per_mat * BYTES_IQ2_XS_PER_ELEM;
        return up_gate_b + down_b;
    };

    double orig_est_iq2s_ffn = 0.0;
    for (int il = 0; il < n_layer; ++il) orig_est_iq2s_ffn += est_ffn_iq2s_bytes(il, n_ff);

    // Build per-layer targets
    std::vector<int> rec_ff_energy98((size_t) n_layer, n_ff);
    std::vector<int> rec_ff_energy95((size_t) n_layer, n_ff);

    FILE * score_fp = nullptr;
    if (!opt.save_scores_path.empty()) {
        score_fp = fopen(opt.save_scores_path.c_str(), "w");
        if (!score_fp) {
            fprintf(stderr, "error: cannot open --save-scores '%s'\n", opt.save_scores_path.c_str());
            return 1;
        }
        fprintf(score_fp, "# layer,n_ff,n_ff_new,p01,p10,p50,p99,max,skew_p99_p10,weak_lt_25pct_med,weak_lt_50pct_med,rec_e98,rec_e95,kept_energy_pct\n");
    }

    printf("\n");
    printf("Layer |  p01    p10    p50    p99    max   | p99/p10 | <25%%m  <50%%m |  e98   e95  | Target  KeepE%% |  dQ8 MB  dIQ2 MB\n");
    printf("------+------------------------------------+---------+---------------+-------------+----------------+-----------------\n");

    double new_ffn_q8_bytes = 0.0;
    double new_ffn_iq2s_bytes = 0.0;
    double total_rec98_ff = 0.0;
    double total_rec95_ff = 0.0;
    double total_kept_ff = 0.0;
    double total_orig_ff = (double) n_layer * (double) n_ff;
    double total_e98_iq2_saved = 0.0;
    double total_e95_iq2_saved = 0.0;
    double sum_kept_energy_ratio = 0.0;

    for (int il = 0; il < n_layer; ++il) {
        const auto & sc = scores[(size_t) il];
        std::vector<int> order((size_t) n_ff);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return sc[(size_t) a] > sc[(size_t) b];
        });

        std::vector<float> sorted_asc((size_t) n_ff);
        double total_e2 = 0.0;
        for (int k = 0; k < n_ff; ++k) {
            const float v = sc[(size_t) order[(size_t) (n_ff - 1 - k)]];
            sorted_asc[(size_t) k] = v;
            total_e2 += (double) v * (double) v;
        }
        const float p01 = percentile_sorted(sorted_asc, 0.01);
        const float p10 = percentile_sorted(sorted_asc, 0.10);
        const float p50 = percentile_sorted(sorted_asc, 0.50);
        const float p99 = percentile_sorted(sorted_asc, 0.99);
        const float vmax = sorted_asc.back();
        const float skew = (p10 > 1e-12f) ? (p99 / p10) : 0.0f;

        int weak25 = 0, weak50 = 0;
        for (float v : sorted_asc) {
            if (v < 0.25f * p50) weak25++;
            if (v < 0.50f * p50) weak50++;
        }

        // Cumulative squared-importance energy retention recommendations (clamped >= 50% n_ff to stay sane)
        double cum = 0.0;
        int k98 = n_ff, k95 = n_ff;
        for (int k = 0; k < n_ff; ++k) {
            const double v = (double) sc[(size_t) order[(size_t) k]];
            cum += v * v;
            if (k95 == n_ff && cum >= 0.95 * total_e2) k95 = k + 1;
            if (k98 == n_ff && cum >= 0.98 * total_e2) { k98 = k + 1; break; }
        }
        const int r98 = protected_layers.count(il) ? n_ff : round_to_mult(k98, opt.round_to, std::max(min_ff_aligned, n_ff / 2), n_ff);
        const int r95 = protected_layers.count(il) ? n_ff : round_to_mult(k95, opt.round_to, std::max(min_ff_aligned, n_ff / 2), n_ff);
        rec_ff_energy98[(size_t) il] = r98;
        rec_ff_energy95[(size_t) il] = r95;
        total_rec98_ff += r98;
        total_rec95_ff += r95;
        total_e98_iq2_saved += est_ffn_iq2s_bytes(il, n_ff) - est_ffn_iq2s_bytes(il, r98);
        total_e95_iq2_saved += est_ffn_iq2s_bytes(il, n_ff) - est_ffn_iq2s_bytes(il, r95);

        // Determine actual target n_ff_new[il]
        int target = n_ff;
        if (protected_layers.count(il)) {
            target = n_ff;
        } else if (prune_spec.count(il)) {
            const double spec_v = prune_spec.at(il);
            if (spec_v >= 1.0) {
                target = round_to_mult((int) llround(spec_v), opt.round_to, min_ff_aligned, n_ff);
            } else {
                const double ratio = std::clamp(spec_v, 0.0, 0.5);
                target = round_to_mult((int) llround((1.0 - ratio) * n_ff), opt.round_to, min_ff_aligned, n_ff);
            }
        } else if (opt.prune_ratio > 0.0f) {
            target = round_to_mult((int) llround((1.0 - opt.prune_ratio) * n_ff), opt.round_to, min_ff_aligned, n_ff);
        }
        n_ff_new[(size_t) il] = target;
        total_kept_ff += target;

        // Compute kept energy %
        double kept_e2 = 0.0;
        for (int k = 0; k < target; ++k) {
            const double v = (double) sc[(size_t) order[(size_t) k]];
            kept_e2 += v * v;
        }
        const double kept_e_pct = (total_e2 > 0.0) ? (100.0 * kept_e2 / total_e2) : 100.0;
        sum_kept_energy_ratio += kept_e_pct;

        // Populate keep_idx[il]
        auto & keep = keep_idx[(size_t) il];
        keep.assign(order.begin(), order.begin() + target);
        if (!opt.reorder_hot) {
            std::sort(keep.begin(), keep.end());
        }

        // Compute optional smooth hot-neuron scale multipliers
        auto & scl = neuron_scale[(size_t) il];
        scl.assign((size_t) target, 1.0f);
        if (fabsf(opt.hot_boost - 1.0f) > 1e-6f) {
            std::vector<int> rank_pos((size_t) target);
            std::iota(rank_pos.begin(), rank_pos.end(), 0);
            std::stable_sort(rank_pos.begin(), rank_pos.end(), [&](int a, int b) {
                return sc[(size_t) keep[(size_t) a]] > sc[(size_t) keep[(size_t) b]];
            });
            const int k_hot = std::max(1, (int) llround((double) opt.hot_frac * target));
            for (int r = 0; r < k_hot; ++r) {
                // Smooth cosine ramp from hot_boost at r=0 down to 1.0 at r=k_hot
                const float t = (float) r / (float) k_hot;
                const float w = 0.5f * (1.0f + cosf((float) M_PI * t));
                scl[(size_t) rank_pos[(size_t) r]] = 1.0f + (opt.hot_boost - 1.0f) * w;
            }
        }

        const double dq8_mb = 3.0 * (double) n_embd * (double) (n_ff - target) * BYTES_Q8_0_PER_ELEM / 1e6;
        const double diq2_mb = (est_ffn_iq2s_bytes(il, n_ff) - est_ffn_iq2s_bytes(il, target)) / 1e6;
        new_ffn_q8_bytes += 3.0 * (double) n_embd * (double) target * BYTES_Q8_0_PER_ELEM;
        new_ffn_iq2s_bytes += est_ffn_iq2s_bytes(il, target);

        printf("%5d | %6.3f %6.3f %6.3f %6.3f %6.2f | %7.2f | %5.1f%% %5.1f%% | %5d %5d | %6d %6.2f%% | %7.1f %7.1f%s\n",
               il, p01, p10, p50, p99, vmax, skew,
               100.0 * weak25 / n_ff, 100.0 * weak50 / n_ff,
               r98, r95, target, kept_e_pct, dq8_mb, diq2_mb,
               protected_layers.count(il) ? " [P]" : "");

        if (score_fp) {
            fprintf(score_fp, "%d,%d,%d,%.6g,%.6g,%.6g,%.6g,%.6g,%.4f,%.3f,%.3f,%d,%d,%.4f\n",
                    il, n_ff, target, p01, p10, p50, p99, vmax, skew,
                    100.0 * weak25 / n_ff, 100.0 * weak50 / n_ff,
                    r98, r95, kept_e_pct);
        }
    }
    if (score_fp) {
        fclose(score_fp);
        printf("[scores] saved per-layer table to %s\n", opt.save_scores_path.c_str());
    }

    // -----------------------------------------------------------------------
    // Summary & projected VRAM / speed savings
    // -----------------------------------------------------------------------
    const double pruned_frac = 1.0 - (total_kept_ff / total_orig_ff);
    const double new_total_q8_bytes = orig_non_ffn_bytes + new_ffn_q8_bytes;
    const double orig_est_iq2s_total = est_iq2s_non_ffn_bytes + orig_est_iq2s_ffn;
    const double new_est_iq2s_total = est_iq2s_non_ffn_bytes + new_ffn_iq2s_bytes;
    const double iq2s_bw_speedup = (new_est_iq2s_total > 0.0) ? (orig_est_iq2s_total / new_est_iq2s_total) : 1.0;

    printf("\n=== Summary & Projected Savings ===\n");
    printf("Total FFN neurons:       %.0f -> %.0f  (pruned %.2f%%, avg kept energy %.2f%%)\n",
           total_orig_ff, total_kept_ff, 100.0 * pruned_frac, sum_kept_energy_ratio / n_layer);
    printf("Q8_0 model size:         %.2f GB -> %.2f GB  (saved %.2f GB)\n",
           orig_total_bytes / 1e9, new_total_q8_bytes / 1e9, (orig_total_bytes - new_total_q8_bytes) / 1e9);
    printf("Est. IQ2_S-fd15 fused:   %.2f GB -> %.2f GB  (saved %.2f MB VRAM)\n",
           orig_est_iq2s_total / 1e9, new_est_iq2s_total / 1e9, (orig_est_iq2s_total - new_est_iq2s_total) / 1e6);
    printf("Est. decode BW speedup:  %.3fx  (memory-bandwidth bound token gen)\n", iq2s_bw_speedup);
    printf("\nEnergy-retention recommendations (rounded to %d, floor 50%% n_ff):\n", opt.round_to);
    printf("  98%% energy kept: avg n_ff = %.0f (%.1f%% pruned)  -> est. IQ2_S saved %.1f MB\n",
           total_rec98_ff / n_layer, 100.0 * (1.0 - total_rec98_ff / total_orig_ff), total_e98_iq2_saved / 1e6);
    printf("  95%% energy kept: avg n_ff = %.0f (%.1f%% pruned)  -> est. IQ2_S saved %.1f MB\n",
           total_rec95_ff / n_layer, 100.0 * (1.0 - total_rec95_ff / total_orig_ff), total_e95_iq2_saved / 1e6);

    // Quick uniform prune sweep table for planning
    if (opt.analyze_only) {
        printf("\nUniform prune sweep (unprotected layers, avg kept energy %% vs est. IQ2_S size):\n");
        const float ratios[] = { 0.05f, 0.10f, 0.15f, 0.20f, 0.25f, 0.30f, 0.40f, 0.50f };
        for (float pr : ratios) {
            double kept_e = 0.0, tot_e = 0.0, ff_kept = 0.0, iq2_ff = 0.0;
            for (int il = 0; il < n_layer; ++il) {
                std::vector<float> tmp = scores[(size_t) il];
                std::sort(tmp.begin(), tmp.end(), std::greater<float>());
                int k = protected_layers.count(il) ? n_ff : round_to_mult((int) llround((1.0 - pr) * n_ff), opt.round_to, min_ff_aligned, n_ff);
                double le = 0.0, te = 0.0;
                for (int j = 0; j < n_ff; ++j) {
                    const double v = (double) tmp[(size_t) j];
                    te += v * v;
                    if (j < k) le += v * v;
                }
                kept_e += le;
                tot_e += te;
                ff_kept += k;
                iq2_ff += est_ffn_iq2s_bytes(il, k);
            }
            const double est_sz = est_iq2s_non_ffn_bytes + iq2_ff;
            printf("  prune %4.0f%%: kept %5.1f%% neurons | energy %6.2f%% | est. IQ2_S %.2f GB (-%.0f MB) | %.3fx BW\n",
                   100.0f * pr, 100.0 * ff_kept / total_orig_ff, 100.0 * kept_e / tot_e,
                   est_sz / 1e9, (orig_est_iq2s_total - est_sz) / 1e6, orig_est_iq2s_total / est_sz);
        }
        printf("\n(--analyze-only: no files written)\n");
        return 0;
    }

    // -----------------------------------------------------------------------
    // Step 3: Optional sliced/reordered imatrix GGUF
    // -----------------------------------------------------------------------
    if (!opt.imatrix_out_path.empty()) {
        if (!has_imat) {
            fprintf(stderr, "error: --imatrix-out requires --imatrix\n");
            return 1;
        }
        if (!write_sliced_imatrix(imat, opt.imatrix_out_path, n_layer, n_ff, keep_idx)) {
            return 1;
        }
    }

    // -----------------------------------------------------------------------
    // Step 4: Streaming write of refined Q8_0 GGUF
    // -----------------------------------------------------------------------
    const int64_t nt = gguf_get_n_tensors(in.g);
    gguf_context * g_out = gguf_init_empty();
    gguf_set_kv(g_out, in.g);

    // Replace scalar feed_forward_length with uint32_t array of length n_layer
    std::vector<uint32_t> ff_arr((size_t) n_layer);
    for (int il = 0; il < n_layer; ++il) {
        ff_arr[(size_t) il] = (uint32_t) n_ff_new[(size_t) il];
    }
    gguf_set_arr_data(g_out, ff_key.c_str(), GGUF_TYPE_UINT32, ff_arr.data(), (size_t) n_layer);
    gguf_set_val_bool(g_out, "glimmer.refined", true);
    if (opt.reorder_hot) gguf_set_val_bool(g_out, "glimmer.reordered_hot", true);
    if (fabsf(opt.hot_boost - 1.0f) > 1e-6f) gguf_set_val_f32(g_out, "glimmer.hot_boost", opt.hot_boost);

    ggml_context * ctx_out = ggml_init({ ggml_tensor_overhead() * (size_t) (nt + 16), nullptr, true });

    struct TensorPlan {
        std::string name;
        int layer = -1;
        std::string suffix;
        int64_t ne0 = 0, ne1 = 0;
        ggml_type type = GGML_TYPE_F32;
    };
    std::vector<TensorPlan> plans;
    plans.reserve((size_t) nt);

    for (int64_t i = 0; i < nt; ++i) {
        const std::string nm = gguf_get_tensor_name(in.g, i);
        ggml_tensor * tin = in.tensor(nm);
        std::string suf;
        int il = parse_layer_prefix(nm, suf);

        TensorPlan p;
        p.name = nm;
        p.layer = il;
        p.suffix = suf;
        p.type = tin->type;
        p.ne0 = tin->ne[0];
        p.ne1 = tin->ne[1];

        if (il >= 0 && il < n_layer) {
            if (suf == "ffn_gate.weight" || suf == "ffn_up.weight") {
                p.ne1 = n_ff_new[(size_t) il];
            } else if (suf == "ffn_down.weight") {
                p.ne0 = n_ff_new[(size_t) il];
            }
        }
        int64_t ne_out[4] = { p.ne0, p.ne1, tin->ne[2], tin->ne[3] };
        ggml_tensor * tout = ggml_new_tensor(ctx_out, p.type, ggml_n_dims(tin), ne_out);
        ggml_set_name(tout, nm.c_str());
        gguf_add_tensor(g_out, tout);
        plans.push_back(std::move(p));
    }

    const size_t size_meta = gguf_get_meta_size(g_out);
    printf("\n[write] streaming %s (meta=%zu bytes, %lld tensors)...\n",
           opt.out_path.c_str(), size_meta, (long long) nt);
    fflush(stdout);

    FILE * fout = fopen(opt.out_path.c_str(), "wb");
    if (!fout) {
        fprintf(stderr, "error: cannot open output '%s' for writing\n", opt.out_path.c_str());
        return 1;
    }

    // Reserve placeholder space for metadata header
    write_zeros(fout, size_meta);
    size_t cur_data_pos = 0;

    const bool do_plastic_ffn_down = has_plastic && (opt.plastic_target == "auto" || opt.plastic_target == "ffn_down" || opt.plastic_target == "both");
    const bool do_plastic_attn_out = has_plastic && (opt.plastic_target == "attn_output" || opt.plastic_target == "both");
    const bool do_plastic_output   = has_plastic && (opt.plastic_target == "auto" || opt.plastic_target == "output");
    const float plastic_scale = opt.plastic_alpha * opt.plastic_silu_scale;
    const bool do_hot_boost = fabsf(opt.hot_boost - 1.0f) > 1e-6f;

    std::vector<uint8_t> scratch_u8;
    std::vector<float> scratch_f32;
    int plastic_applied = 0;

    for (int64_t tid = 0; tid < nt; ++tid) {
        const auto & p = plans[(size_t) tid];
        const size_t target_off = gguf_get_tensor_offset(g_out, tid);
        const size_t target_sz  = gguf_get_tensor_size(g_out, tid);
        if (target_off > cur_data_pos) {
            write_zeros(fout, target_off - cur_data_pos);
            cur_data_pos = target_off;
        }
        const uint8_t * src_ptr = in.ptr(p.name);
        const size_t src_sz = in.size(p.name);

        // Case A: ffn_gate / ffn_up -> bit-exact Q8_0 row copy/gather
        if (p.layer >= 0 && p.layer < n_layer && (p.suffix == "ffn_gate.weight" || p.suffix == "ffn_up.weight")) {
            const auto & keep = keep_idx[(size_t) p.layer];
            if ((int) keep.size() == n_ff && !opt.reorder_hot) {
                write_exact(fout, src_ptr, src_sz);
            } else {
                const size_t row_bytes = (size_t) (n_embd / QK8_0_SZ) * sizeof(block_q8_0_local);
                scratch_u8.resize(target_sz);
                #pragma omp parallel for schedule(static)
                for (int64_t k = 0; k < (int64_t) keep.size(); ++k) {
                    const int orig_j = keep[(size_t) k];
                    memcpy(scratch_u8.data() + (size_t) k * row_bytes,
                           src_ptr + (size_t) orig_j * row_bytes,
                           row_bytes);
                }
                write_exact(fout, scratch_u8.data(), target_sz);
            }
            cur_data_pos += target_sz;
            continue;
        }

        // Case B: ffn_down -> slice/reorder columns, optional hot-boost, optional plastic delta
        if (p.layer >= 0 && p.layer < n_layer && p.suffix == "ffn_down.weight") {
            const auto & keep = keep_idx[(size_t) p.layer];
            const auto & scl = neuron_scale[(size_t) p.layer];
            const int64_t ff_k = (int64_t) keep.size();
            const bool layer_has_plastic = do_plastic_ffn_down && plastic.layers.count((uint32_t) p.layer);
            const bool needs_repack = (ff_k != n_ff) || opt.reorder_hot || do_hot_boost || layer_has_plastic;

            if (!needs_repack) {
                write_exact(fout, src_ptr, src_sz);
            } else {
                const int64_t src_nb = n_ff / QK8_0_SZ;
                const int64_t dst_nb = ff_k / QK8_0_SZ;
                const auto * src_blocks = (const block_q8_0_local *) src_ptr;

                scratch_u8.resize(target_sz);
                auto * dst_blocks = (block_q8_0_local *) scratch_u8.data();

                if (layer_has_plastic) {
                    // Full float32 slice + scale + plastic left-multiply (I + scale*B@A) @ W
                    scratch_f32.resize((size_t) n_embd * (size_t) ff_k);
                    #pragma omp parallel for schedule(static)
                    for (int64_t r = 0; r < n_embd; ++r) {
                        const block_q8_0_local * srow = src_blocks + r * src_nb;
                        float * drow = scratch_f32.data() + r * ff_k;
                        for (int64_t k = 0; k < ff_k; ++k) {
                            const int j = keep[(size_t) k];
                            const auto & blk = srow[j >> 5];
                            const float v = ggml_fp16_to_fp32(blk.d) * (float) blk.qs[j & 31];
                            drow[k] = v * scl[(size_t) k];
                        }
                    }
                    double w2 = 0.0, d2 = 0.0;
                    const auto & pl = plastic.layers.at((uint32_t) p.layer);
                    apply_plastic_left_f32(scratch_f32, ff_k, n_embd, pl, plastic_scale, w2, d2);
                    printf("[plastic] baked layer %2d -> ffn_down (rank=%u, scale=%.4f, ||dW||/||W||=%.4e)\n",
                           p.layer, pl.rank, plastic_scale, (w2 > 0.0) ? sqrt(d2 / w2) : 0.0);
                    plastic_applied++;

                    #pragma omp parallel for schedule(static)
                    for (int64_t r = 0; r < n_embd; ++r) {
                        quantize_row_q8_0_fast(scratch_f32.data() + r * ff_k, dst_blocks + r * dst_nb, ff_k);
                    }
                } else {
                    #pragma omp parallel
                    {
                        std::vector<float> row_f((size_t) ff_k);
                        #pragma omp for schedule(static)
                        for (int64_t r = 0; r < n_embd; ++r) {
                            const block_q8_0_local * srow = src_blocks + r * src_nb;
                            for (int64_t k = 0; k < ff_k; ++k) {
                                const int j = keep[(size_t) k];
                                const auto & blk = srow[j >> 5];
                                const float v = ggml_fp16_to_fp32(blk.d) * (float) blk.qs[j & 31];
                                row_f[(size_t) k] = v * scl[(size_t) k];
                            }
                            quantize_row_q8_0_fast(row_f.data(), dst_blocks + r * dst_nb, ff_k);
                        }
                    }
                }
                write_exact(fout, scratch_u8.data(), target_sz);
            }
            cur_data_pos += target_sz;
            if ((p.layer + 1) % 8 == 0 || p.layer == n_layer - 1) {
                printf("  processed layer %2d / %d\n", p.layer + 1, n_layer);
                fflush(stdout);
            }
            continue;
        }

        // Case C: attn_output with plastic merge
        if (p.layer >= 0 && p.layer < n_layer && p.suffix == "attn_output.weight" &&
            do_plastic_attn_out && plastic.layers.count((uint32_t) p.layer)) {
            const int64_t in_dim = p.ne0;
            const int64_t out_dim = p.ne1;
            const int64_t nb = in_dim / QK8_0_SZ;
            const auto * src_blocks = (const block_q8_0_local *) src_ptr;

            scratch_f32.resize((size_t) out_dim * (size_t) in_dim);
            #pragma omp parallel for schedule(static)
            for (int64_t r = 0; r < out_dim; ++r) {
                dequantize_row_q8_0_fast(src_blocks + r * nb, scratch_f32.data() + r * in_dim, in_dim);
            }
            double w2 = 0.0, d2 = 0.0;
            const auto & pl = plastic.layers.at((uint32_t) p.layer);
            apply_plastic_left_f32(scratch_f32, in_dim, out_dim, pl, plastic_scale, w2, d2);
            printf("[plastic] baked layer %2d -> attn_output (rank=%u, scale=%.4f, ||dW||/||W||=%.4e)\n",
                   p.layer, pl.rank, plastic_scale, (w2 > 0.0) ? sqrt(d2 / w2) : 0.0);
            plastic_applied++;

            scratch_u8.resize(target_sz);
            auto * dst_blocks = (block_q8_0_local *) scratch_u8.data();
            #pragma omp parallel for schedule(static)
            for (int64_t r = 0; r < out_dim; ++r) {
                quantize_row_q8_0_fast(scratch_f32.data() + r * in_dim, dst_blocks + r * nb, in_dim);
            }
            write_exact(fout, scratch_u8.data(), target_sz);
            cur_data_pos += target_sz;
            continue;
        }

        // Case D: output.weight with plastic merge (layer_idx == n_layer or UINT32_MAX / -1 res_mem)
        if (p.name == "output.weight" && do_plastic_output) {
            bool has_out_key = false;
            uint32_t out_key = 0;
            if (plastic.layers.count((uint32_t) n_layer)) {
                out_key = (uint32_t) n_layer;
                has_out_key = true;
            } else if (plastic.layers.count(UINT32_MAX)) {
                out_key = UINT32_MAX;
                has_out_key = true;
            }
            if (has_out_key) {
                const auto & pl = plastic.layers.at(out_key);
                scratch_u8.resize(target_sz);
                double w2 = 0.0, d2 = 0.0;
                apply_plastic_right_q8_0(src_ptr, scratch_u8.data(), p.ne0, p.ne1, pl, plastic_scale, w2, d2);
                printf("[plastic] baked output adapter -> output.weight (rank=%u, scale=%.4f, ||dW||/||W||=%.4e)\n",
                       pl.rank, plastic_scale, (w2 > 0.0) ? sqrt(d2 / w2) : 0.0);
                plastic_applied++;
                write_exact(fout, scratch_u8.data(), target_sz);
                cur_data_pos += target_sz;
                continue;
            }
        }

        // Default: bit-exact copy
        write_exact(fout, src_ptr, src_sz);
        cur_data_pos += target_sz;
    }

    // Write final metadata header at file offset 0
    std::vector<uint8_t> meta_buf(size_meta);
    gguf_get_meta_data(g_out, meta_buf.data());
    if (fseek(fout, 0, SEEK_SET) != 0) {
        fprintf(stderr, "error: fseek(0) failed\n");
        fclose(fout);
        return 1;
    }
    write_exact(fout, meta_buf.data(), size_meta);
    if (fclose(fout) != 0) {
        fprintf(stderr, "error: fclose failed\n");
        return 1;
    }

    ggml_free(ctx_out);
    gguf_free(g_out);

    printf("\n[done] wrote %s (%.2f GB tensor data, %d plastic adapters baked)\n",
           opt.out_path.c_str(), (double) cur_data_pos / 1e9, plastic_applied);
    return 0;
}

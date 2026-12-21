// Fuse Muse Glimmer tensors for the local-glimmer fork:
//   attn_qkv = [attn_q; attn_gate; attn_k] rows, ffn_up = [ffn_gate; ffn_up] rows, drop identity attn_k_norm.
// Optionally take attn_q/attn_gate/attn_k of selected layers from a second GGUF (same shapes, any type).
// usage: pack base.gguf out.gguf [qkv_src.gguf layer,layer,...|all]
#include "ggml.h"
#include "gguf.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <set>
#include <sstream>
#include <string>
#include <vector>

struct src_file {
    gguf_context *  g    = nullptr;
    ggml_context *  meta = nullptr;
    const uint8_t * data = nullptr;

    explicit src_file(const char * path) {
        g = gguf_init_from_file(path, { true, &meta });
        if (!g) {
            fprintf(stderr, "cannot open %s\n", path);
            exit(1);
        }
        int         fd = open(path, O_RDONLY);
        struct stat st;
        fstat(fd, &st);
        auto * base = (const uint8_t *) mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED) {
            perror("mmap");
            exit(1);
        }
        data = base + gguf_get_data_offset(g);
    }

    ggml_tensor * t(const std::string & nm) const {
        ggml_tensor * r = ggml_get_tensor(meta, nm.c_str());
        if (!r) {
            fprintf(stderr, "missing tensor %s\n", nm.c_str());
            exit(1);
        }
        return r;
    }

    const uint8_t * ptr(const std::string & nm) const {
        return data + gguf_get_tensor_offset(g, gguf_find_tensor(g, nm.c_str()));
    }

    size_t size(const std::string & nm) const { return gguf_get_tensor_size(g, gguf_find_tensor(g, nm.c_str())); }
};

static int layer_of(const std::string & nm) {
    return nm.rfind("blk.", 0) == 0 ? atoi(nm.c_str() + 4) : -1;
}

static bool ends_with(const std::string & s, const char * suf) {
    const size_t n = strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

int main(int argc, char ** argv) {
    if (argc != 3 && argc != 5) {
        fprintf(stderr, "usage: %s base.gguf out.gguf [qkv_src.gguf layers|all]\n", argv[0]);
        return 1;
    }
    src_file      in(argv[1]);
    src_file *    alt = argc == 5 ? new src_file(argv[3]) : nullptr;
    std::set<int> alt_layers;
    bool          alt_all = false;
    if (alt) {
        if (std::string(argv[4]) == "all") {
            alt_all = true;
        }
        std::stringstream ss(argv[4]);
        std::string       tok;
        while (!alt_all && std::getline(ss, tok, ',')) {
            alt_layers.insert(std::stoi(tok));
        }
    }

    gguf_context * g_out = gguf_init_empty();
    gguf_set_kv(g_out, in.g);
    ggml_context *                    ctx = ggml_init({ ggml_tensor_overhead() * 2048, nullptr, true });
    std::vector<std::vector<uint8_t>> owned;
    owned.reserve(256);

    auto concat = [&](const std::vector<std::pair<const src_file *, std::string>> & parts, const std::string & name) {
        ggml_tensor * t0    = parts[0].first->t(parts[0].second);
        int64_t       rows  = 0;
        size_t        bytes = 0;
        for (auto & [f, nm] : parts) {
            ggml_tensor * t = f->t(nm);
            if (t->type != t0->type || t->ne[0] != t0->ne[0]) {
                fprintf(stderr, "type/shape mismatch in %s\n", name.c_str());
                exit(1);
            }
            rows += t->ne[1];
            bytes += f->size(nm);
        }
        owned.emplace_back(bytes);
        size_t off = 0;
        for (auto & [f, nm] : parts) {
            memcpy(owned.back().data() + off, f->ptr(nm), f->size(nm));
            off += f->size(nm);
        }
        ggml_tensor * t = ggml_new_tensor_2d(ctx, t0->type, t0->ne[0], rows);
        ggml_set_name(t, name.c_str());
        t->data = owned.back().data();
        gguf_add_tensor(g_out, t);
    };

    int           n_alt = 0;
    const int64_t nt    = gguf_get_n_tensors(in.g);
    for (int64_t i = 0; i < nt; ++i) {
        const std::string nm = gguf_get_tensor_name(in.g, i);
        if (ends_with(nm, ".attn_gate.weight") || ends_with(nm, ".attn_k.weight") ||
            ends_with(nm, ".ffn_gate.weight") || ends_with(nm, ".attn_k_norm.weight")) {
            continue;
        }
        if (ends_with(nm, ".attn_q.weight")) {
            const int         il  = layer_of(nm);
            const std::string pfx = nm.substr(0, nm.size() - strlen(".attn_q.weight"));
            const src_file *  f   = alt && (alt_all || alt_layers.count(il)) ? alt : &in;
            n_alt += f == alt;
            concat(
                {
                    { f, pfx + ".attn_q.weight"    },
                    { f, pfx + ".attn_gate.weight" },
                    { f, pfx + ".attn_k.weight"    }
            },
                pfx + ".attn_qkv.weight");
            continue;
        }
        if (ends_with(nm, ".ffn_up.weight")) {
            const std::string pfx = nm.substr(0, nm.size() - strlen(".ffn_up.weight"));
            concat(
                {
                    { &in, pfx + ".ffn_gate.weight" },
                    { &in, nm                       }
            },
                nm);
            continue;
        }
        ggml_tensor * tin = in.t(nm);
        ggml_tensor * t   = ggml_new_tensor(ctx, tin->type, ggml_n_dims(tin), tin->ne);
        ggml_set_name(t, nm.c_str());
        t->data = (void *) in.ptr(nm);
        gguf_add_tensor(g_out, t);
    }

    printf("layers with alternate qkv: %d\nwriting %s\n", n_alt, argv[2]);
    if (!gguf_write_to_file(g_out, argv[2], false)) {
        fprintf(stderr, "write failed\n");
        return 1;
    }
    return 0;
}

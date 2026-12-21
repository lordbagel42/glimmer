// Keep only the FR-Spec head rows whose target token id is listed, copying the rows bit-exact.
// usage: subset_fr_head in_dflash.gguf out_dflash.gguf ids.txt
#include "ggml.h"
#include "gguf.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <set>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s in.gguf out.gguf ids.txt\n", argv[0]);
        return 1;
    }
    ggml_context * meta = nullptr;
    gguf_context * g_in = gguf_init_from_file(argv[1], { false, &meta });
    if (!g_in) {
        fprintf(stderr, "cannot open %s\n", argv[1]);
        return 1;
    }

    std::set<int32_t> keep;
    std::ifstream     f(argv[3]);
    for (int32_t id; f >> id;) {
        keep.insert(id);
    }

    ggml_tensor *   head = ggml_get_tensor(meta, "output.weight");
    ggml_tensor *   d2t  = ggml_get_tensor(meta, "d2t");
    const int32_t * ids  = (const int32_t *) d2t->data;
    const size_t    row  = ggml_row_size(head->type, head->ne[0]);

    std::vector<int32_t> new_ids;
    std::vector<uint8_t> new_head;
    for (int64_t r = 0; r < d2t->ne[0]; ++r) {
        if (keep.count(ids[r])) {
            new_ids.push_back(ids[r]);
            new_head.insert(new_head.end(), (const uint8_t *) head->data + r * row,
                            (const uint8_t *) head->data + (r + 1) * row);
        }
    }
    if (new_ids.size() % 256 != 0) {
        fprintf(stderr, "row count %zu is not a multiple of 256\n", new_ids.size());
        return 1;
    }

    gguf_context * g_out = gguf_init_empty();
    gguf_set_kv(g_out, g_in);
    ggml_context * ctx = ggml_init({ ggml_tensor_overhead() * 8, nullptr, true });
    for (int64_t i = 0; i < gguf_get_n_tensors(g_in); ++i) {
        const std::string nm = gguf_get_tensor_name(g_in, i);
        ggml_tensor *     t  = ggml_get_tensor(meta, nm.c_str());
        if (nm == "output.weight") {
            t = ggml_new_tensor_2d(ctx, head->type, head->ne[0], (int64_t) new_ids.size());
            ggml_set_name(t, "output.weight");
            t->data = new_head.data();
        } else if (nm == "d2t") {
            t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) new_ids.size());
            ggml_set_name(t, "d2t");
            t->data = new_ids.data();
        }
        gguf_add_tensor(g_out, t);
    }
    if (!gguf_write_to_file(g_out, argv[2], false)) {
        fprintf(stderr, "write failed\n");
        return 1;
    }
    printf("kept %zu of %lld rows, head %.1f -> %.1f MiB\n", new_ids.size(), (long long) d2t->ne[0],
           ggml_nbytes(head) / 1048576.0, new_head.size() / 1048576.0);
    return 0;
}

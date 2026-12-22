#include "draft-vocab.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "log.h"

#include <algorithm>
#include <cinttypes>
#include <cstring>
#include <fstream>
#include <stdexcept>

static constexpr uint32_t STATE_MAGIC = 0x31564444;   // "DDV1"

static constexpr float    PROMPT_WEIGHT  = 0.5f;      // a token that was only read counts less than one the model wrote
static constexpr uint32_t KEEP_PROMPTS   = 16;        // tokens of the most recent prompts keep their rows
static constexpr uint64_t HALF_LIFE      = 1u << 20;  // output tokens
static constexpr size_t   VICTIMS_FACTOR = 4;

static int seek_to(FILE * f, size_t offs) {
#ifdef _WIN32
    return _fseeki64(f, (__int64) offs, SEEK_SET);
#else
    return fseeko(f, (off_t) offs, SEEK_SET);
#endif
}

common_draft_vocab::common_draft_vocab(ggml_tensor *       head,
                                       ggml_tensor *       d2t,
                                       const std::string & fname_rows,
                                       const std::string & fname_state) :
    head(head),
    d2t(d2t),
    fname_state(fname_state) {
    if (!head || !d2t || d2t->type != GGML_TYPE_I32 || head->ne[1] != d2t->ne[0]) {
        throw std::runtime_error("the draft model has no reduced LM head with an I32 d2t map");
    }

    ggml_context *   meta_raw = nullptr;
    gguf_context_ptr gguf(gguf_init_from_file(fname_rows.c_str(), { /*.no_alloc =*/true, /*.ctx =*/&meta_raw }));
    ggml_context_ptr meta(meta_raw);
    if (!gguf) {
        throw std::runtime_error("cannot read draft head rows from '" + fname_rows + "'");
    }

    const int64_t id_head = gguf_find_tensor(gguf.get(), "output.weight");
    const int64_t id_d2t  = gguf_find_tensor(gguf.get(), "d2t");
    if (id_head < 0 || id_d2t < 0) {
        throw std::runtime_error("'" + fname_rows + "' has no output.weight or d2t tensor");
    }
    const ggml_tensor * src_head = ggml_get_tensor(meta.get(), "output.weight");
    const ggml_tensor * src_d2t  = ggml_get_tensor(meta.get(), "d2t");
    if (src_head->type != head->type || src_head->ne[0] != head->ne[0] || src_d2t->type != GGML_TYPE_I32 ||
        src_head->ne[1] != src_d2t->ne[0]) {
        throw std::runtime_error("the head rows of '" + fname_rows + "' do not have the format of the draft model");
    }

    file_rows.reset(ggml_fopen(fname_rows.c_str(), "rb"));
    offs_rows = gguf_get_data_offset(gguf.get()) + gguf_get_tensor_offset(gguf.get(), id_head);

    std::vector<int32_t> src_ids(src_d2t->ne[0]);
    if (!file_rows ||
        seek_to(file_rows.get(), gguf_get_data_offset(gguf.get()) + gguf_get_tensor_offset(gguf.get(), id_d2t)) != 0 ||
        fread(src_ids.data(), sizeof(int32_t), src_ids.size(), file_rows.get()) != src_ids.size()) {
        throw std::runtime_error("cannot read the d2t map of '" + fname_rows + "'");
    }

    tok_of.resize(d2t->ne[0]);
    ggml_backend_tensor_get(d2t, tok_of.data(), 0, ggml_nbytes(d2t));

    const int32_t id_max =
        std::max(*std::max_element(tok_of.begin(), tok_of.end()), *std::max_element(src_ids.begin(), src_ids.end()));
    if (*std::min_element(tok_of.begin(), tok_of.end()) < 0 || *std::min_element(src_ids.begin(), src_ids.end()) < 0) {
        throw std::runtime_error("negative token id in a d2t map");
    }

    row_of.assign(id_max + 1, -1);
    src_of.assign(id_max + 1, -1);
    weight.assign(id_max + 1, 0.0f);
    seen_at.assign(id_max + 1, 0);
    queued.assign(id_max + 1, 0);
    for (size_t r = 0; r < tok_of.size(); ++r) {
        row_of[tok_of[r]] = (int32_t) r;
    }
    for (size_t r = 0; r < src_ids.size(); ++r) {
        src_of[src_ids[r]] = (int32_t) r;
    }

    load();
    const size_t n_learned = apply();

    LOG_INF("%s: %zu head rows, %zu tokens available, %zu rows replaced by learned tokens\n", __func__, tok_of.size(),
            src_ids.size(), n_learned);
}

common_draft_vocab::~common_draft_vocab() {
    save();
}

bool common_draft_vocab::is_recent(llama_token id) const {
    return seen_at[id] > 0 && seen_at[id] + KEEP_PROMPTS > n_prompts;
}

void common_draft_vocab::enqueue(llama_token id) {
    if (row_of[id] < 0 && src_of[id] >= 0 && !queued[id]) {
        queued[id] = 1;
        pending.push_back(id);
    }
}

void common_draft_vocab::see_prompt(const llama_token * tokens, size_t n) {
    ++n_prompts;
    for (size_t i = 0; i < n; ++i) {
        const llama_token id = tokens[i];
        if (id < 0 || (size_t) id >= row_of.size()) {
            continue;
        }
        weight[id]  = std::max(weight[id], PROMPT_WEIGHT);
        seen_at[id] = n_prompts;
        enqueue(id);
    }
}

void common_draft_vocab::see_output(const llama_token * tokens, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const llama_token id = tokens[i];
        ++n_output;
        ++n_unsaved;
        ++n_since_half;
        if (!contains(id)) {
            ++n_output_miss;
        }
        if (id < 0 || (size_t) id >= row_of.size()) {
            continue;
        }
        weight[id] += 1.0f;
        seen_at[id] = n_prompts;
        enqueue(id);
    }

    if (n_since_half >= HALF_LIFE) {
        n_since_half = 0;
        for (auto & w : weight) {
            w *= 0.5f;
        }
    }
}

void common_draft_vocab::find_victims() {
    victims.clear();
    for (size_t r = 0; r < tok_of.size(); ++r) {
        const int32_t id = tok_of[r];
        // a token that the source file does not have could not come back
        if (src_of[id] >= 0 && !is_recent(id)) {
            victims.push_back((int32_t) r);
        }
    }
    // among equal weights the higher token id goes first: the tokenizer learned it later, so it is less common
    const auto colder = [&](int32_t a, int32_t b) {
        const int32_t ta = tok_of[a];
        const int32_t tb = tok_of[b];
        return weight[ta] != weight[tb] ? weight[ta] < weight[tb] : ta > tb;
    };
    const size_t n = std::min(victims.size(), VICTIMS_FACTOR * std::max<size_t>(pending.size(), 256));
    std::partial_sort(victims.begin(), victims.begin() + n, victims.end(), colder);
    victims.resize(n);
    std::reverse(victims.begin(), victims.end());
}

size_t common_draft_vocab::apply() {
    if (pending.empty()) {
        return 0;
    }

    // the most used tokens choose first
    std::stable_sort(pending.begin(), pending.end(),
                     [&](llama_token a, llama_token b) { return weight[a] > weight[b]; });

    const size_t         row_size = ggml_row_size(head->type, head->ne[0]);
    std::vector<uint8_t> buf(row_size);

    size_t n_done    = 0;
    bool   refreshed = false;
    for (const llama_token id : pending) {
        queued[id] = 0;

        int32_t row = -1;
        while (row < 0) {
            if (victims.empty()) {
                if (refreshed) {
                    break;
                }
                find_victims();
                refreshed = true;
                continue;
            }
            const int32_t cand = victims.back();
            victims.pop_back();
            // the row may have become useful since the list was made
            const int32_t old = tok_of[cand];
            if (!is_recent(old) && (is_recent(id) || weight[old] < weight[id])) {
                row = cand;
            }
        }
        if (row < 0) {
            continue;
        }

        if (seek_to(file_rows.get(), offs_rows + (size_t) src_of[id] * row_size) != 0 ||
            fread(buf.data(), 1, row_size, file_rows.get()) != row_size) {
            LOG_WRN("%s: cannot read the head row of token %d\n", __func__, id);
            continue;
        }
        ggml_backend_tensor_set(head, buf.data(), (size_t) row * head->nb[1], row_size);
        ggml_backend_tensor_set(d2t, &id, (size_t) row * sizeof(int32_t), sizeof(int32_t));

        row_of[tok_of[row]] = -1;
        row_of[id]          = row;
        tok_of[row]         = id;
        ++n_done;
    }
    pending.clear();
    n_replaced += n_done;
    return n_done;
}

void common_draft_vocab::load() {
    if (fname_state.empty()) {
        return;
    }
    std::ifstream f(fname_state, std::ios::binary);
    if (!f) {
        return;
    }
    uint32_t           hdr[2] = {};
    std::vector<float> w(weight.size());
    f.read((char *) hdr, sizeof(hdr));
    if (!f || hdr[0] != STATE_MAGIC || hdr[1] != w.size() || !f.read((char *) w.data(), w.size() * sizeof(float))) {
        LOG_WRN("%s: ignoring '%s', it does not fit this draft model\n", __func__, fname_state.c_str());
        return;
    }
    weight = std::move(w);
    for (size_t id = 0; id < weight.size(); ++id) {
        if (!(weight[id] >= 0.0f)) {
            weight[id] = 0.0f;
        }
        if (weight[id] > 0.0f) {
            enqueue((llama_token) id);
        }
    }
}

bool common_draft_vocab::save() {
    if (fname_state.empty() || n_unsaved == 0) {
        return true;
    }
    n_unsaved = 0;

    const std::string tmp = fname_state + ".tmp";
    {
        const uint32_t hdr[2] = { STATE_MAGIC, (uint32_t) weight.size() };
        std::ofstream  f(tmp, std::ios::binary | std::ios::trunc);
        f.write((const char *) hdr, sizeof(hdr));
        f.write((const char *) weight.data(), weight.size() * sizeof(float));
        f.close();
        if (!f) {
            LOG_WRN("%s: cannot write '%s'\n", __func__, tmp.c_str());
            return false;
        }
    }
    if (std::rename(tmp.c_str(), fname_state.c_str()) != 0) {
        LOG_WRN("%s: cannot replace '%s'\n", __func__, fname_state.c_str());
        return false;
    }
    LOG_INF("%s: %" PRIu64 " output tokens, %" PRIu64 " had no head row, %" PRIu64 " rows replaced\n", __func__,
            n_output, n_output_miss, n_replaced);
    return true;
}

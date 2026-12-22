#pragma once

#include "ggml.h"
#include "llama.h"

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

// A draft model with a reduced vocabulary can only propose the tokens that have a row in its LM head.
// This keeps the head filled with the tokens that the target uses: a token that appears in a prompt or in
// the output takes the row of the least used token. The head keeps its size, so the compute graphs stay valid.
// The learned token weights can be stored in a file, so that the next start begins with the best rows.
struct common_draft_vocab {
    // head and d2t are the "output.weight" and "d2t" tensors of the loaded draft model
    // fname_rows is a GGUF draft whose head has the same row format and more tokens
    // fname_state stores the learned weights (empty: do not store them)
    // throws std::runtime_error if the files do not fit the model
    common_draft_vocab(ggml_tensor *       head,
                       ggml_tensor *       d2t,
                       const std::string & fname_rows,
                       const std::string & fname_state);
    ~common_draft_vocab();

    void see_prompt(const llama_token * tokens, size_t n);
    void see_output(const llama_token * tokens, size_t n);

    bool has_pending() const { return !pending.empty(); }

    // writes the pending rows, no graph that reads the head may run meanwhile
    // returns the number of replaced rows
    size_t apply();

    bool save();

    bool contains(llama_token id) const { return id >= 0 && (size_t) id < row_of.size() && row_of[id] >= 0; }

    uint64_t n_output      = 0;  // output tokens seen
    uint64_t n_output_miss = 0;  // output tokens that had no row when the target chose them
    uint64_t n_replaced    = 0;  // rows replaced since the start
    uint64_t n_unsaved     = 0;  // output tokens seen since the last save

  private:
    struct file_closer {
        void operator()(FILE * f) const { fclose(f); }
    };

    ggml_tensor * head;
    ggml_tensor * d2t;

    std::unique_ptr<FILE, file_closer> file_rows;
    size_t                             offs_rows = 0;

    std::string fname_state;

    // indexed by token id
    std::vector<int32_t>  row_of;   // row in the head, -1 if none
    std::vector<int32_t>  src_of;   // row in the source file, -1 if none
    std::vector<float>    weight;   // learned use, halved from time to time
    std::vector<uint32_t> seen_at;  // value of n_prompts when the token was last seen
    std::vector<uint8_t>  queued;

    std::vector<int32_t> tok_of;  // indexed by row

    std::vector<llama_token> pending;
    std::vector<int32_t>     victims;  // rows to replace, the best victim last

    uint32_t n_prompts    = 0;
    uint64_t n_since_half = 0;

    bool is_recent(llama_token id) const;

    void enqueue(llama_token id);
    void find_victims();
    void load();
};

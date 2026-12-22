#pragma once

#include "llama-hparams.h"
#include "llama-kv-cache.h"

#include <memory>
#include <vector>

//
// llama_kv_qsa
//

// query sparse attention (QSA) over the cells of a llama_kv_cache: each token attends to the pools of kpool consecutive cells that its
// indexer query scores best, plus all recent cells
//
// the cells of the ubatch and an incomplete last pool are always recent, so a pool only holds cells of earlier ubatches: tokens that are
// removed again (rejected drafts) are never pooled, and all draft branches of a sequence share its pools
//
// the index has one row per cell: raw indexer key | pooled key. the pooled key is stored in the row of one member of the pool, together with
// the members and the write count of their cells. a pool is computed again when these do not match, so sequence edits need no tracking
class llama_kv_qsa {
  public:
    using slot_info = llama_kv_cache::slot_info;

    // the selection for one ubatch
    struct plan {
        // tensor sizes, padded so that most ubatches can reuse the graph
        uint32_t n_pool  = 0;
        uint32_t n_new   = 0;
        uint32_t n_near  = 0;
        uint32_t n_group = 0;            // tokens that share one list of cells

        std::vector<int32_t> pool_rep;   // [n_pool]        cell that stores the pooled key
        std::vector<int32_t> pool_idxs;  // [kpool*n_pool] cells of the pool
        std::vector<int32_t> new_pools;  // pools to compute in this ubatch

        // the cells before the ubatch of one or more sequences of the ubatch
        struct root {
            std::vector<uint32_t> pools;
            std::vector<uint32_t> near;
            llama_pos             pos_max = -1;
        };

        std::vector<root>     roots;
        std::vector<uint32_t> token_root;  // [n_tokens]

        // near cells of each group of tokens: a cell of a root, or a token of the ubatch (root == -1, idx is the token)
        struct near_cell {
            uint32_t cell;
            int32_t  root;
            uint32_t idx;
        };

        std::vector<std::vector<near_cell>> near;
    };

    llama_kv_qsa(const llama_model &                     model,
                 bool                                    no_alloc,
                 bool                                    offload,
                 uint32_t                                kv_size,
                 uint32_t                                n_seq_max,
                 const llama_kv_cache::layer_filter_cb & filter);

    // false if the model has no indexer or GLIMMER_QSA=0
    static bool is_enabled(const llama_hparams & hparams);

    void clear(bool data);

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    uint32_t get_top_k() const { return top_k; }

    // the largest sizes that ubatch can need, for the graph reserve
    plan plan_max(const llama_ubatch & ubatch) const;

    // call after the ubatch was applied to the cells of kv
    plan plan_ubatch(const llama_kv_cache & kv, const slot_info & sinfo, const llama_ubatch & ubatch);

    // the graph of the plan was computed
    void commit(const plan & p);

    void set_input(const plan &           p,
                   const llama_kv_cache & kv,
                   const llama_ubatch &   ubatch,
                   bool                   causal,
                   ggml_tensor *          pool_rep,
                   ggml_tensor *          pool_idxs,
                   ggml_tensor *          pool_mask,
                   ggml_tensor *          new_idxs,
                   ggml_tensor *          new_rep,
                   ggml_tensor *          near_rows,
                   ggml_tensor *          near_mask) const;

    // views of the raw and the pooled keys, [n_embd, kv_size]
    ggml_tensor * get_raw(ggml_context * ctx, int32_t il) const;
    ggml_tensor * get_pooled(ggml_context * ctx, int32_t il) const;

    // cells: the cells of the restored sequence, in the order in which state_write saw them
    void state_write(llama_io_write_i & io, const std::vector<uint32_t> & cells) const;
    void state_read(llama_io_read_i & io, const std::vector<uint32_t> & cells);

  private:
    llama_hparams hparams;  // the shape of the index rows, store keeps a reference

    const uint32_t kpool;
    const uint32_t n_embd;

    uint32_t top_k;
    uint32_t n_recent;

    std::unique_ptr<llama_kv_cache> store;  // only the tensors are used, the cells are those of the attention cache

    std::vector<uint32_t> cell_gen;         // [kv_size]       write count of the cell
    std::vector<uint32_t> pool_cells;       // [kv_size*kpool] members of the pooled key in the row of the cell
    std::vector<uint32_t> pool_gens;        // [kv_size*kpool] their write counts, 0 if there is no valid pooled key

    // scratch of plan_ubatch, valid for the cells where the epoch matches
    uint32_t              epoch = 0;
    std::vector<uint32_t> ub_epoch;     // the cell belongs to the ubatch
    std::vector<uint32_t> claim_epoch;  // the row of the cell holds a pool of the plan
    std::vector<uint32_t> claim_pool;
};

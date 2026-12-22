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
// the index is one table of keys: a few raw keys | one pooled key per kpool cells | one scratch row
//
// a cell needs its raw key only until its pool is computed, then the row is free again. a cell belongs to at most one pool, so the pools always fit.
// a write to a cell drops its pool. the other cells of that pool, and those of a pool that a sequence has only in part, have no raw key any more and
// are recent cells from then on. each truncation or split of a sequence costs at most kpool - 1 such cells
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

        std::vector<int32_t> pool_rows;  // [n_pool]        index row of the pooled key
        std::vector<int32_t> pool_idxs;  // [kpool*n_pool] cells of the pool
        std::vector<int32_t> raw_rows;   // [n_tokens]      index row for the raw key of the token
        std::vector<int32_t> new_rows;   // index rows of the pools to compute in this ubatch
        std::vector<int32_t> new_idxs;   // [kpool*new_rows.size()] index rows of their raw keys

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
                 uint32_t                                n_ubatch,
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
                   ggml_tensor *          raw_rows,
                   ggml_tensor *          pool_rows,
                   ggml_tensor *          pool_idxs,
                   ggml_tensor *          pool_mask,
                   ggml_tensor *          new_idxs,
                   ggml_tensor *          new_rows,
                   ggml_tensor *          near_rows,
                   ggml_tensor *          near_mask) const;

    // the keys, [n_embd, n_rows]
    ggml_tensor * get_keys(ggml_context * ctx, int32_t il) const;

    // cells: the cells of the restored sequence, in the order in which state_write saw them
    void state_write(llama_io_write_i & io, const std::vector<uint32_t> & cells) const;
    void state_read(llama_io_read_i & io, const llama_kv_cache & kv, const std::vector<uint32_t> & cells);

  private:
    llama_hparams hparams;  // the shape of the index rows, store keeps a reference

    const uint32_t kpool;
    const uint32_t n_embd;

    uint32_t top_k;
    uint32_t n_recent;

    std::unique_ptr<llama_kv_cache> store;  // only the tensors are used, the cells are those of the attention cache

    uint32_t n_raw;                         // rows of raw keys
    uint32_t n_pools;                       // rows of pooled keys, they start at n_raw
    uint32_t raw_head = 0;                  // where the search for a free raw row starts

    std::vector<int32_t>  cell_raw;         // [kv_size]       row of the raw key, -1 if there is none
    std::vector<int32_t>  raw_cell;         // [n_raw]         the inverse
    std::vector<int32_t>  cell_pool;        // [kv_size]       pool of the cell, -1 if there is none
    std::vector<uint32_t> pool_cells;       // [n_pools*kpool] in the order of the sequence
    std::vector<uint8_t>  pool_ready;       // [n_pools]       the pooled key was computed
    std::vector<uint32_t> pool_free;
    std::vector<uint32_t> pool_pending;     // pools of the last plan, until commit()

    void reset();
    void free_pool(uint32_t pool);
    void release_cell(uint32_t c);
    void drop_pending();

    uint32_t add_pool(const uint32_t * members);

    // the row for the raw key of the cell, or the scratch row if all rows are in use. n_try: the rows that the caller can still look at
    uint32_t add_raw(const llama_kv_cells & cells, uint32_t c, uint32_t & n_try);

    // scratch of plan_ubatch, valid for the cells where the epoch matches
    uint32_t              epoch = 0;
    std::vector<uint32_t> ub_epoch;     // the cell belongs to the ubatch
    std::vector<uint32_t> claim_epoch;  // [n_pools] the pool is in the plan
    std::vector<uint32_t> claim_id;     // [n_pools] and has this index there
};

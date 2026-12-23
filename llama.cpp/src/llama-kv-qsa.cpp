#include "llama-kv-qsa.h"

#include "llama-impl.h"
#include "llama-io.h"
#include "llama-model.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

static uint32_t qsa_env(const char * name, uint32_t def) {
    const char * val = std::getenv(name);
    return val ? (uint32_t) std::max(0, std::atoi(val)) : def;
}

static uint32_t qsa_pad_new(uint32_t n) {
    uint32_t res = 4;
    while (res < n) {
        res *= 2;
    }
    return res;
}

// the tokens of a small ubatch (a decode with drafts) share one list, their picks and recent cells are mostly the same. a prompt has one list per
// 8 tokens, the query tile of the flash attention kernels
static uint32_t qsa_n_group(const llama_ubatch & ubatch) {
    return ubatch.n_tokens <= 32 ? ubatch.n_tokens : 8;
}

bool llama_kv_qsa::is_enabled(const llama_hparams & hparams) {
    return hparams.indexer_kpool > 0 && qsa_env("GLIMMER_QSA", 1) != 0;
}

llama_kv_qsa::llama_kv_qsa(const llama_model &                     model,
                           bool                                    no_alloc,
                           bool                                    offload,
                           uint32_t                                kv_size,
                           uint32_t                                n_seq_max,
                           uint32_t                                n_ubatch,
                           const llama_kv_cache::layer_filter_cb & filter) :
    hparams(model.hparams),
    kpool(hparams.indexer_kpool),
    n_embd(hparams.indexer_head_size) {
    top_k    = std::max(qsa_env("GLIMMER_QSA_TOPK", hparams.indexer_top_k) / kpool, 1u) * kpool;
    n_recent = qsa_env("GLIMMER_QSA_PIN_RECENT", 0);

    // one key head without rotation, and no V (see llama_memory_hybrid_idx)
    std::fill(hparams.n_head_kv_arr.begin(), hparams.n_head_kv_arr.end(), 1);
    hparams.n_embd_head_k_full     = n_embd;
    hparams.rope_type              = LLAMA_ROPE_TYPE_NONE;
    hparams.n_embd_head_k_mla_impl = n_embd;
    hparams.n_embd_head_v_mla_impl = n_embd;

    // a sequence can wait with the raw keys of one ubatch until its next decode
    n_raw   = std::min(kv_size, 8 * n_ubatch);
    n_pools = kv_size / kpool;

    LLAMA_LOG_INFO("%s: creating QSA index, size = %u cells, rows = %u raw + %u pooled, top_k = %u, recent = %u\n",
                   __func__, kv_size, n_raw, n_pools, top_k, n_recent);

    store = std::make_unique<llama_kv_cache>(model, no_alloc, hparams, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, false, offload,
                                             true, n_raw + n_pools + 1, n_seq_max, 0, LLAMA_SWA_TYPE_NONE, nullptr,
                                             filter, nullptr, nullptr, "idx_");

    cell_raw.resize(kv_size);
    raw_cell.resize(n_raw);
    cell_pool.resize(kv_size);
    pool_cells.resize((size_t) n_pools * kpool);
    pool_ready.resize(n_pools);
    ub_epoch.assign(kv_size, 0);
    claim_epoch.assign(n_pools, 0);
    claim_id.assign(n_pools, 0);
    reset();
}

void llama_kv_qsa::reset() {
    std::fill(cell_raw.begin(), cell_raw.end(), -1);
    std::fill(raw_cell.begin(), raw_cell.end(), -1);
    std::fill(cell_pool.begin(), cell_pool.end(), -1);
    std::fill(pool_ready.begin(), pool_ready.end(), 0);
    pool_pending.clear();
    pool_free.resize(n_pools);
    for (uint32_t i = 0; i < n_pools; ++i) {
        pool_free[i] = n_pools - 1 - i;
    }
    raw_head = 0;
}

void llama_kv_qsa::clear(bool data) {
    store->clear(data);
    if (data) {
        reset();
    }
}

void llama_kv_qsa::free_pool(uint32_t pool) {
    for (uint32_t k = 0; k < kpool; ++k) {
        cell_pool[pool_cells[(size_t) pool * kpool + k]] = -1;
    }
    pool_ready[pool] = 0;
    pool_free.push_back(pool);
}

void llama_kv_qsa::release_cell(uint32_t c) {
    if (cell_pool[c] >= 0) {
        free_pool(cell_pool[c]);
    }
    if (cell_raw[c] >= 0) {
        raw_cell[cell_raw[c]] = -1;
        cell_raw[c]           = -1;
    }
}

// the graph of the last plan failed, its raw keys are still there
void llama_kv_qsa::drop_pending() {
    for (uint32_t pool : pool_pending) {
        free_pool(pool);
    }
    pool_pending.clear();
}

uint32_t llama_kv_qsa::add_pool(const uint32_t * members) {
    GGML_ASSERT(!pool_free.empty());
    const uint32_t pool = pool_free.back();
    pool_free.pop_back();
    for (uint32_t k = 0; k < kpool; ++k) {
        pool_cells[(size_t) pool * kpool + k] = members[k];
        cell_pool[members[k]]                 = pool;
    }
    return pool;
}

uint32_t llama_kv_qsa::add_raw(const llama_kv_cells & cells, uint32_t c, uint32_t & n_try) {
    while (n_try > 0) {
        --n_try;
        const uint32_t row = raw_head;
        raw_head           = (raw_head + 1) % n_raw;

        // rejected drafts leave the keys of empty cells
        const int32_t old = raw_cell[row];
        if (old >= 0 && !cells.is_empty(old)) {
            continue;
        }
        if (old >= 0) {
            cell_raw[old] = -1;
        }
        raw_cell[row] = c;
        cell_raw[c]   = row;
        return row;
    }
    return n_raw + n_pools;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_qsa::memory_breakdown() const {
    return store->memory_breakdown();
}

llama_kv_qsa::plan llama_kv_qsa::plan_max(const llama_ubatch & ubatch) const {
    plan res;
    res.n_pool  = GGML_PAD(n_pools, 256);
    res.n_new   = qsa_pad_new(ubatch.n_tokens / kpool + 1);
    res.n_near  = GGML_PAD(n_recent + kpool - 1 + ubatch.n_tokens, 256);
    res.n_group = qsa_n_group(ubatch);
    return res;
}

llama_kv_qsa::plan llama_kv_qsa::plan_ubatch(const llama_kv_cache & kv,
                                             const slot_info &      sinfo,
                                             const llama_ubatch &   ubatch) {
    GGML_ASSERT(sinfo.n_stream() == 1);

    const auto &   ub_cells = sinfo.idxs[0];
    const auto &   cells    = kv.get_cells(0);
    const uint32_t n_tokens = ubatch.n_tokens;

    drop_pending();

    if (++epoch == 0) {
        std::fill(ub_epoch.begin(), ub_epoch.end(), 0);
        std::fill(claim_epoch.begin(), claim_epoch.end(), 0);
        epoch = 1;
    }

    for (uint32_t c : ub_cells) {
        ub_epoch[c] = epoch;
        release_cell(c);
    }

    plan res;
    res.n_group = qsa_n_group(ubatch);
    res.token_root.resize(n_tokens);

    // the pool that starts with the first of n cells, or -1. sequences with a common prefix share its pools
    auto get_pool = [&](const std::pair<llama_pos, uint32_t> * data, size_t n) -> int32_t {
        if (n < kpool) {
            return -1;
        }
        const int32_t pool = cell_pool[data[0].second];
        if (pool >= 0) {
            for (uint32_t k = 0; k < kpool; ++k) {
                if (pool_cells[(size_t) pool * kpool + k] != data[k].second) {
                    return -1;
                }
            }
            return pool;
        }
        std::vector<uint32_t> members(kpool);
        for (uint32_t k = 0; k < kpool; ++k) {
            members[k] = data[k].second;
            if (cell_pool[members[k]] >= 0 || cell_raw[members[k]] < 0) {
                return -1;
            }
        }
        const uint32_t res_pool = add_pool(members.data());
        pool_pending.push_back(res_pool);
        res.new_rows.push_back(n_raw + res_pool);
        for (uint32_t c : members) {
            res.new_idxs.push_back(cell_raw[c]);
        }
        return res_pool;
    };

    // sequences with the same earlier cells (the draft branches of a sequence) have one root
    struct seq_view {
        const std::pair<llama_pos, uint32_t> * data;
        size_t                                 n;
    };

    std::vector<seq_view>                                    root_views;
    std::vector<std::vector<std::pair<llama_pos, uint32_t>>> filtered;
    filtered.reserve(n_tokens);
    std::vector<int32_t> seq_root(LLAMA_MAX_SEQ, -1);

    for (uint32_t i = 0; i < n_tokens; ++i) {
        const llama_seq_id s = ubatch.seq_id[i][0];
        if (seq_root[s] < 0) {
            const auto & all = cells.seq_pos_get(s);

            size_t n_ub = 0;
            for (uint32_t c : ub_cells) {
                n_ub += cells.seq_has(c, s);
            }

            // the cells of the ubatch are the last ones, unless it writes to earlier positions
            size_t n = all.size();
            while (n > 0 && ub_epoch[all[n - 1].second] == epoch) {
                --n;
            }
            seq_view view = { all.data(), n };
            if (all.size() - n != n_ub) {
                filtered.emplace_back();
                std::copy_if(all.begin(), all.end(), std::back_inserter(filtered.back()),
                             [&](const auto & pc) { return ub_epoch[pc.second] != epoch; });
                view = { filtered.back().data(), filtered.back().size() };
            }

            size_t r = 0;
            while (r < root_views.size() &&
                   !(root_views[r].n == view.n && std::equal(view.data, view.data + view.n, root_views[r].data))) {
                ++r;
            }
            if (r == root_views.size()) {
                root_views.push_back(view);
                res.roots.emplace_back();
                auto & root = res.roots.back();

                const size_t n_far = view.n > n_recent ? view.n - n_recent : 0;
                root.pools.reserve(n_far / kpool);
                for (size_t j = 0; j < view.n;) {
                    const int32_t pool = get_pool(view.data + j, view.n - j);
                    if (pool < 0) {
                        root.near.push_back(view.data[j++].second);
                        continue;
                    }
                    if (j + kpool > n_far) {
                        for (uint32_t k = 0; k < kpool; ++k) {
                            root.near.push_back(view.data[j + k].second);
                        }
                    } else {
                        if (claim_epoch[pool] != epoch) {
                            claim_epoch[pool] = epoch;
                            claim_id[pool]    = res.pool_rows.size();
                            res.pool_rows.push_back(n_raw + pool);
                            for (uint32_t k = 0; k < kpool; ++k) {
                                res.pool_idxs.push_back(view.data[j + k].second);
                            }
                        }
                        root.pools.push_back(claim_id[pool]);
                    }
                    j += kpool;
                }
                root.pos_max = view.n > 0 ? view.data[view.n - 1].first : -1;
            }
            seq_root[s] = r;
        }
        res.token_root[i] = seq_root[s];
    }

    // the near cells of each group
    size_t n_near = 0;
    for (uint32_t i0 = 0; i0 < n_tokens; i0 += res.n_group) {
        const uint32_t i1 = std::min(i0 + res.n_group, n_tokens);

        res.near.emplace_back();
        auto & near = res.near.back();
        for (uint32_t i = i0; i < i1; ++i) {
            const uint32_t r = res.token_root[i];
            if (std::find(res.token_root.begin() + i0, res.token_root.begin() + i, r) != res.token_root.begin() + i) {
                continue;
            }
            for (uint32_t c : res.roots[r].near) {
                near.push_back({ c, (int32_t) r, 0 });
            }
        }
        for (uint32_t j = 0; j < n_tokens; ++j) {
            for (uint32_t i = i0; i < i1; ++i) {
                if (cells.seq_has(ub_cells[j], ubatch.seq_id[i][0])) {
                    near.push_back({ ub_cells[j], -1, j });
                    break;
                }
            }
        }
        n_near = std::max(n_near, near.size());
    }

    res.n_pool = GGML_PAD(std::max<uint32_t>(res.pool_rows.size(), 1), 256);
    res.n_new  = qsa_pad_new(res.new_rows.size());
    res.n_near = GGML_PAD(n_near, 256);

    // after the pools, which read other rows in the same graph
    uint32_t n_try = n_raw;
    res.raw_rows.reserve(n_tokens);
    for (uint32_t c : ub_cells) {
        res.raw_rows.push_back(add_raw(cells, c, n_try));
    }

    return res;
}

void llama_kv_qsa::commit(const plan & p) {
    for (int32_t row : p.new_rows) {
        pool_ready[row - n_raw] = 1;
    }
    for (int32_t row : p.new_idxs) {
        cell_raw[raw_cell[row]] = -1;
        raw_cell[row]           = -1;
    }
    pool_pending.clear();
}

void llama_kv_qsa::set_input(const plan &           p,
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
                             ggml_tensor *          near_mask) const {
    const auto &   cells    = kv.get_cells(0);
    const uint32_t n_tokens = ubatch.n_tokens;
    const uint32_t n_groups = p.near.size();

    const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t ninf = ggml_fp32_to_fp16(-INFINITY);

    {
        // the padding reads and writes the scratch row
        const int32_t scratch = n_raw + n_pools;

        std::vector<int64_t> raw(p.raw_rows.begin(), p.raw_rows.end());
        std::vector<int32_t> rows(p.pool_rows);
        std::vector<int32_t> idxs(p.pool_idxs);
        std::vector<int64_t> dst(p.new_rows.begin(), p.new_rows.end());
        std::vector<int32_t> src(p.new_idxs);
        rows.resize(p.n_pool, scratch);
        idxs.resize((size_t) p.n_pool * kpool, 0);
        dst.resize(p.n_new, scratch);
        src.resize((size_t) p.n_new * kpool, scratch);
        ggml_backend_tensor_set(raw_rows, raw.data(), 0, ggml_nbytes(raw_rows));
        ggml_backend_tensor_set(pool_rows, rows.data(), 0, ggml_nbytes(pool_rows));
        ggml_backend_tensor_set(pool_idxs, idxs.data(), 0, ggml_nbytes(pool_idxs));
        ggml_backend_tensor_set(new_rows, dst.data(), 0, ggml_nbytes(new_rows));
        ggml_backend_tensor_set(new_idxs, src.data(), 0, ggml_nbytes(new_idxs));
    }

    {
        std::vector<std::vector<ggml_fp16_t>> root_mask(p.roots.size(), std::vector<ggml_fp16_t>(p.n_pool, ninf));
        for (size_t r = 0; r < p.roots.size(); ++r) {
            for (uint32_t id : p.roots[r].pools) {
                root_mask[r][id] = zero;
            }
        }

        std::vector<ggml_fp16_t> mask;
        mask.reserve((size_t) p.n_pool * n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            const auto & root = p.roots[p.token_root[i]];
            mask.insert(mask.end(), root_mask[p.token_root[i]].begin(), root_mask[p.token_root[i]].end());

            // the token has an earlier position than cells of its sequence
            if (causal && root.pos_max > ubatch.pos[i]) {
                ggml_fp16_t * row = mask.data() + (size_t) i * p.n_pool;
                for (uint32_t id : root.pools) {
                    if (cells.pos_get(p.pool_idxs[(size_t) id * kpool + kpool - 1]) > ubatch.pos[i]) {
                        row[id] = ninf;
                    }
                }
            }
        }
        ggml_backend_tensor_set(pool_mask, mask.data(), 0, ggml_nbytes(pool_mask));
    }

    {
        std::vector<int32_t>     rows((size_t) p.n_near * n_groups, -1);
        std::vector<ggml_fp16_t> mask((size_t) p.n_near * n_groups * p.n_group, ninf);
        for (uint32_t g = 0; g < n_groups; ++g) {
            const auto & near = p.near[g];
            for (size_t e = 0; e < near.size(); ++e) {
                rows[(size_t) g * p.n_near + e] = near[e].cell;
            }
            for (uint32_t i = g * p.n_group; i < std::min((g + 1) * p.n_group, n_tokens); ++i) {
                ggml_fp16_t *      row   = mask.data() + (size_t) i * p.n_near;
                const llama_pos    pos   = ubatch.pos[i];
                const llama_seq_id s     = ubatch.seq_id[i][0];
                const int32_t      r     = p.token_root[i];
                const bool         check = causal && p.roots[r].pos_max > pos;
                for (size_t e = 0; e < near.size(); ++e) {
                    const auto & nc   = near[e];
                    const bool   keep = nc.root >= 0 ?
                                            nc.root == r && (!check || cells.pos_get(nc.cell) <= pos) :
                                            cells.seq_has(nc.cell, s) && (!causal || ubatch.pos[nc.idx] <= pos);
                    if (keep) {
                        row[e] = zero;
                    }
                }
            }
        }
        ggml_backend_tensor_set(near_rows, rows.data(), 0, ggml_nbytes(near_rows));
        ggml_backend_tensor_set(near_mask, mask.data(), 0, ggml_nbytes(near_mask));
    }
}

ggml_tensor * llama_kv_qsa::get_keys(ggml_context * ctx, int32_t il) const {
    ggml_tensor * k = store->get_k_storage(il);
    return ggml_view_2d(ctx, k, n_embd, k->ne[1], k->nb[1], 0);
}

// call f(offset, size) for each run of consecutive rows
template <typename F> static void qsa_for_runs(const ggml_tensor * k, const std::vector<uint32_t> & rows, F && f) {
    for (size_t i0 = 0; i0 < rows.size();) {
        size_t i1 = i0 + 1;
        while (i1 < rows.size() && rows[i1] == rows[i1 - 1] + 1) {
            ++i1;
        }
        f(rows[i0] * k->nb[1], (i1 - i0) * k->nb[1]);
        i0 = i1;
    }
}

void llama_kv_qsa::state_write(llama_io_write_i & io, const std::vector<uint32_t> & cells) const {
    const auto layers = store->get_layer_ids();

    // the cells are saved as indices into cells
    std::vector<int32_t> order(cell_raw.size(), -1);
    for (size_t i = 0; i < cells.size(); ++i) {
        order[cells[i]] = i;
    }

    std::vector<uint32_t> members;
    std::vector<uint32_t> raws;
    std::vector<uint32_t> rows;
    for (uint32_t c : cells) {
        const int32_t pool = cell_pool[c];
        if (pool < 0 || !pool_ready[pool] || pool_cells[(size_t) pool * kpool] != c) {
            continue;
        }
        const uint32_t * pc = pool_cells.data() + (size_t) pool * kpool;
        if (std::all_of(pc, pc + kpool, [&](uint32_t m) { return order[m] >= 0; })) {
            std::transform(pc, pc + kpool, std::back_inserter(members), [&](uint32_t m) { return order[m]; });
            rows.push_back(n_raw + pool);
        }
    }
    for (uint32_t c : cells) {
        if (cell_raw[c] >= 0) {
            raws.push_back(order[c]);
            rows.push_back(cell_raw[c]);
        }
    }

    const uint32_t head[4] = { (uint32_t) cells.size(), (uint32_t) layers.size(), (uint32_t) (members.size() / kpool),
                               (uint32_t) raws.size() };
    io.write(head, sizeof(head));
    io.write(members.data(), members.size() * sizeof(uint32_t));
    io.write(raws.data(), raws.size() * sizeof(uint32_t));

    for (uint32_t il : layers) {
        ggml_tensor * k = store->get_k_storage(il);
        qsa_for_runs(k, rows, [&](size_t offset, size_t size) { io.write_tensor(k, offset, size); });
    }
}

void llama_kv_qsa::state_read(llama_io_read_i & io, const llama_kv_cache & kv, const std::vector<uint32_t> & cells) {
    const auto layers = store->get_layer_ids();

    drop_pending();
    for (uint32_t c : cells) {
        release_cell(c);
    }

    uint32_t head[4];
    io.read(head, sizeof(head));
    if (head[0] != cells.size() || head[1] != layers.size() || (uint64_t) head[2] * kpool > cells.size() ||
        head[3] > cells.size()) {
        throw std::runtime_error("failed to restore the QSA index: the state has other cells or layers");
    }

    std::vector<uint32_t> members((size_t) head[2] * kpool);
    std::vector<uint32_t> raws(head[3]);
    io.read(members.data(), members.size() * sizeof(uint32_t));
    io.read(raws.data(), raws.size() * sizeof(uint32_t));

    // each cell has one key at most
    std::vector<uint8_t> seen(cells.size(), 0);
    for (auto * list : { &members, &raws }) {
        for (uint32_t & i : *list) {
            if (i >= cells.size() || seen[i]++) {
                throw std::runtime_error("failed to restore the QSA index: invalid cell");
            }
            i = cells[i];
        }
    }

    std::vector<uint32_t> rows;
    for (size_t i = 0; i < members.size(); i += kpool) {
        const uint32_t pool = add_pool(members.data() + i);
        pool_ready[pool]    = 1;
        rows.push_back(n_raw + pool);
    }
    uint32_t n_try = n_raw;
    for (uint32_t c : raws) {
        rows.push_back(add_raw(kv.get_cells(0), c, n_try));
    }

    for (uint32_t il : layers) {
        ggml_tensor * k = store->get_k_storage(il);
        qsa_for_runs(k, rows, [&](size_t offset, size_t size) { io.read_tensor(k, offset, size); });
    }
}

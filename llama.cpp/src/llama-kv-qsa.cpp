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

// a decode has one list per token, a prompt shares one list per 8 tokens, the query tile of the flash attention kernels
static uint32_t qsa_n_group(const llama_ubatch & ubatch) {
    return ubatch.n_tokens <= 8 * ubatch.n_seqs_unq && ubatch.n_tokens <= 64 ? 1 : 8;
}

bool llama_kv_qsa::is_enabled(const llama_hparams & hparams) {
    return hparams.indexer_kpool > 0 && qsa_env("GLIMMER_QSA", 1) != 0;
}

llama_kv_qsa::llama_kv_qsa(const llama_model &                     model,
                           bool                                    no_alloc,
                           bool                                    offload,
                           uint32_t                                kv_size,
                           uint32_t                                n_seq_max,
                           const llama_kv_cache::layer_filter_cb & filter) :
    hparams(model.hparams),
    kpool(hparams.indexer_kpool),
    n_embd(hparams.indexer_head_size) {
    top_k    = std::max(qsa_env("GLIMMER_QSA_TOPK", hparams.indexer_top_k) / kpool, 1u) * kpool;
    n_recent = qsa_env("GLIMMER_QSA_PIN_RECENT", 0);

    // one key head without rotation, and no V (see llama_memory_hybrid_idx)
    std::fill(hparams.n_head_kv_arr.begin(), hparams.n_head_kv_arr.end(), 1);
    hparams.n_embd_head_k_full     = 2 * n_embd;
    hparams.rope_type              = LLAMA_ROPE_TYPE_NONE;
    hparams.n_embd_head_k_mla_impl = n_embd;
    hparams.n_embd_head_v_mla_impl = n_embd;

    LLAMA_LOG_INFO("%s: creating QSA index, size = %u cells, top_k = %u, recent = %u\n", __func__, kv_size, top_k,
                   n_recent);

    store = std::make_unique<llama_kv_cache>(model, no_alloc, hparams, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, false, offload,
                                             true, kv_size, n_seq_max, 0, LLAMA_SWA_TYPE_NONE, nullptr, filter, nullptr,
                                             nullptr, "idx_");

    cell_gen.assign(kv_size, 1);
    pool_cells.assign((size_t) kv_size * kpool, 0);
    pool_gens.assign((size_t) kv_size * kpool, 0);
    ub_epoch.assign(kv_size, 0);
    claim_epoch.assign(kv_size, 0);
    claim_pool.assign(kv_size, 0);
}

void llama_kv_qsa::clear(bool data) {
    store->clear(data);
    if (data) {
        std::fill(pool_gens.begin(), pool_gens.end(), 0);
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_qsa::memory_breakdown() const {
    return store->memory_breakdown();
}

llama_kv_qsa::plan llama_kv_qsa::plan_max(const llama_ubatch & ubatch) const {
    plan res;
    res.n_pool  = GGML_PAD((uint32_t) cell_gen.size() / kpool, 256);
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

    if (++epoch == 0) {
        std::fill(ub_epoch.begin(), ub_epoch.end(), 0);
        std::fill(claim_epoch.begin(), claim_epoch.end(), 0);
        epoch = 1;
    }

    for (uint32_t c : ub_cells) {
        ub_epoch[c] = epoch;
        if (++cell_gen[c] == 0) {
            cell_gen[c] = 1;
        }
    }

    plan res;
    res.n_group = qsa_n_group(ubatch);
    res.token_root.resize(n_tokens);

    // the pool of kpool consecutive cells, or -1 if other pools of the plan occupy the rows of all its cells
    auto add_pool = [&](const std::pair<llama_pos, uint32_t> * members) -> int64_t {
        for (uint32_t m = kpool; m-- > 0;) {
            const uint32_t rep = members[m].second;
            if (claim_epoch[rep] == epoch) {
                // sequences with a common prefix share its pools
                const int32_t * other = res.pool_idxs.data() + (size_t) claim_pool[rep] * kpool;
                bool            same  = true;
                for (uint32_t k = 0; k < kpool; ++k) {
                    same = same && other[k] == (int32_t) members[k].second;
                }
                if (same) {
                    return claim_pool[rep];
                }
                continue;
            }

            const uint32_t id = res.pool_rep.size();
            claim_epoch[rep]  = epoch;
            claim_pool[rep]   = id;
            res.pool_rep.push_back(rep);

            uint32_t * rep_cells = pool_cells.data() + (size_t) rep * kpool;
            uint32_t * rep_gens  = pool_gens.data() + (size_t) rep * kpool;
            bool       valid     = true;
            for (uint32_t k = 0; k < kpool; ++k) {
                const uint32_t c = members[k].second;
                res.pool_idxs.push_back(c);
                valid = valid && rep_cells[k] == c && rep_gens[k] == cell_gen[c];
            }
            if (!valid) {
                // not valid until commit(), the graph can fail
                std::fill(rep_gens, rep_gens + kpool, 0);
                res.new_pools.push_back(id);
            }
            return id;
        }
        return -1;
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

                const size_t n_far = view.n > n_recent ? (view.n - n_recent) / kpool : 0;
                root.pools.reserve(n_far);
                for (size_t g = 0; g < n_far; ++g) {
                    const auto *  members = view.data + g * kpool;
                    const int64_t id      = add_pool(members);
                    if (id >= 0) {
                        root.pools.push_back(id);
                        continue;
                    }
                    for (uint32_t k = 0; k < kpool; ++k) {
                        root.near.push_back(members[k].second);
                    }
                }
                for (size_t j = n_far * kpool; j < view.n; ++j) {
                    root.near.push_back(view.data[j].second);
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

    res.n_pool = GGML_PAD(std::max<uint32_t>(res.pool_rep.size(), 1), 256);
    res.n_new  = qsa_pad_new(res.new_pools.size());
    res.n_near = GGML_PAD(n_near, 256);

    // the padding computes a pool of the plan again. without pools it writes to row 0, which can hold a pool of another sequence
    if (res.pool_rep.empty()) {
        std::fill(pool_gens.begin(), pool_gens.begin() + kpool, 0);
    }

    return res;
}

void llama_kv_qsa::commit(const plan & p) {
    for (int32_t id : p.new_pools) {
        const size_t rep = p.pool_rep[id];
        for (uint32_t k = 0; k < kpool; ++k) {
            const uint32_t c            = p.pool_idxs[(size_t) id * kpool + k];
            pool_cells[rep * kpool + k] = c;
            pool_gens[rep * kpool + k]  = cell_gen[c];
        }
    }
}

void llama_kv_qsa::set_input(const plan &           p,
                             const llama_kv_cache & kv,
                             const llama_ubatch &   ubatch,
                             bool                   causal,
                             ggml_tensor *          pool_rep,
                             ggml_tensor *          pool_idxs,
                             ggml_tensor *          pool_mask,
                             ggml_tensor *          new_idxs,
                             ggml_tensor *          new_rep,
                             ggml_tensor *          near_rows,
                             ggml_tensor *          near_mask) const {
    const auto &   cells    = kv.get_cells(0);
    const uint32_t n_tokens = ubatch.n_tokens;
    const uint32_t n_groups = p.near.size();

    const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t ninf = ggml_fp32_to_fp16(-INFINITY);

    {
        std::vector<int32_t> rep(p.pool_rep);
        std::vector<int32_t> idx(p.pool_idxs);
        rep.resize(p.n_pool, 0);
        idx.resize((size_t) p.n_pool * kpool, 0);
        ggml_backend_tensor_set(pool_rep, rep.data(), 0, ggml_nbytes(pool_rep));
        ggml_backend_tensor_set(pool_idxs, idx.data(), 0, ggml_nbytes(pool_idxs));
    }

    {
        std::vector<int32_t> idx((size_t) p.n_new * kpool, 0);
        std::vector<int64_t> rep(p.n_new, 0);
        for (uint32_t i = 0; i < p.n_new && !p.pool_rep.empty(); ++i) {
            const int32_t id = p.new_pools.empty() ? 0 : p.new_pools[i < p.new_pools.size() ? i : 0];
            rep[i]           = p.pool_rep[id];
            std::copy_n(p.pool_idxs.begin() + (size_t) id * kpool, kpool, idx.begin() + (size_t) i * kpool);
        }
        ggml_backend_tensor_set(new_idxs, idx.data(), 0, ggml_nbytes(new_idxs));
        ggml_backend_tensor_set(new_rep, rep.data(), 0, ggml_nbytes(new_rep));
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

ggml_tensor * llama_kv_qsa::get_raw(ggml_context * ctx, int32_t il) const {
    ggml_tensor * k = store->get_k_storage(il);
    return ggml_view_2d(ctx, k, n_embd, k->ne[1], k->nb[1], 0);
}

ggml_tensor * llama_kv_qsa::get_pooled(ggml_context * ctx, int32_t il) const {
    ggml_tensor * k = store->get_k_storage(il);
    return ggml_view_2d(ctx, k, n_embd, k->ne[1], k->nb[1], ggml_row_size(k->type, n_embd));
}

// call f(first cell, count) for each run of consecutive cells
template <typename F> static void qsa_for_runs(const std::vector<uint32_t> & cells, F && f) {
    for (size_t i0 = 0; i0 < cells.size();) {
        size_t i1 = i0 + 1;
        while (i1 < cells.size() && cells[i1] == cells[i1 - 1] + 1) {
            ++i1;
        }
        f(cells[i0], i1 - i0);
        i0 = i1;
    }
}

void llama_kv_qsa::state_write(llama_io_write_i & io, const std::vector<uint32_t> & cells) const {
    const uint32_t n_cells = cells.size();
    const auto     layers  = store->get_layer_ids();
    const uint32_t n_layer = layers.size();

    io.write(&n_cells, sizeof(n_cells));
    io.write(&n_layer, sizeof(n_layer));

    // the members of each valid pooled key as indices into cells, -1 if there is none
    std::vector<int32_t> order(cell_gen.size(), -1);
    for (uint32_t i = 0; i < n_cells; ++i) {
        order[cells[i]] = i;
    }
    std::vector<int32_t> members((size_t) n_cells * kpool, -1);
    for (uint32_t i = 0; i < n_cells; ++i) {
        const size_t rep   = (size_t) cells[i] * kpool;
        bool         valid = true;
        for (uint32_t k = 0; k < kpool; ++k) {
            const uint32_t c = pool_cells[rep + k];
            valid            = valid && pool_gens[rep + k] == cell_gen[c] && order[c] >= 0;
        }
        for (uint32_t k = 0; k < kpool && valid; ++k) {
            members[(size_t) i * kpool + k] = order[pool_cells[rep + k]];
        }
    }
    io.write(members.data(), members.size() * sizeof(int32_t));

    for (uint32_t il : layers) {
        ggml_tensor * k = store->get_k_storage(il);
        qsa_for_runs(cells, [&](uint32_t first, size_t n) { io.write_tensor(k, first * k->nb[1], n * k->nb[1]); });
    }
}

void llama_kv_qsa::state_read(llama_io_read_i & io, const std::vector<uint32_t> & cells) {
    const auto layers = store->get_layer_ids();

    uint32_t n_cells;
    uint32_t n_layer;
    io.read(&n_cells, sizeof(n_cells));
    io.read(&n_layer, sizeof(n_layer));
    if (n_cells != cells.size() || n_layer != layers.size()) {
        throw std::runtime_error("failed to restore the QSA index: the state has other cells or layers");
    }

    std::vector<int32_t> members((size_t) n_cells * kpool);
    io.read(members.data(), members.size() * sizeof(int32_t));

    for (uint32_t c : cells) {
        if (++cell_gen[c] == 0) {
            cell_gen[c] = 1;
        }
        std::fill_n(pool_gens.begin() + (size_t) c * kpool, kpool, 0);
    }

    for (uint32_t il : layers) {
        ggml_tensor * k = store->get_k_storage(il);
        qsa_for_runs(cells, [&](uint32_t first, size_t n) { io.read_tensor(k, first * k->nb[1], n * k->nb[1]); });
    }

    for (uint32_t i = 0; i < n_cells; ++i) {
        for (uint32_t m = 0; m < kpool; ++m) {
            const int32_t j = members[(size_t) i * kpool + m];
            if (j < 0 || (uint32_t) j >= n_cells) {
                break;
            }
            pool_cells[(size_t) cells[i] * kpool + m] = cells[j];
            pool_gens[(size_t) cells[i] * kpool + m]  = cell_gen[cells[j]];
        }
    }
}

# write the packed model as 2 shards without a copy of the base: metadata + QSA keys + 52 head tensors. the base GGUF is the second shard
import sys, struct, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "orb-backup/kvqsa"))
import pack_qsa_glimmer_gguf as P
base, mod, out = map(Path, sys.argv[1:4])
with base.open("rb") as f:
    assert f.read(4) == b"GGUF"
    ver, nt, nkv = struct.unpack("<IQQ", f.read(20)); assert ver == 3
    kvs = []
    for _ in range(nkv):
        k = P.rd_str(f); vt = struct.unpack("<I", f.read(4))[0]; raw = P.read_gguf_value_raw(f, vt)
        assert k != b"general.alignment" and b"indexer" not in k and not k.startswith(b"split.")
        kvs.append(P.wr_str(k) + struct.pack("<I", vt) + raw)
p = b"muse-glimmer.attention."
for k, v in ((b"indexer.head_count", P.IDX_HEADS), (b"indexer.key_length", P.IDX_DIM), (b"indexer.top_k", 2048)):
    kvs.append(P.wr_str(p + k) + struct.pack("<II", 4, v))
kvs.append(P.wr_str(p + b"compress_ratios") + struct.pack("<IIQ", 9, 4, P.N_LAYERS) + struct.pack(f"<{P.N_LAYERS}I", *[P.RATIO if i in P.GLOBAL_LAYERS else 0 for i in range(P.N_LAYERS)]))
infos, data = b"", b""; n = 0
for il in P.GLOBAL_LAYERS:
    for name, dims, f16, fn in (("q_proj", (P.N_EMBD, 512), 1, "query"), ("k_proj", (P.N_EMBD, 128), 1, "key"), ("q_norm", (128,), 0, "query_norm"), ("k_norm", (128,), 0, "key_norm")):
        raw = P.f32_file_to_raw(mod / f"{il}-{fn}.f32", math.prod(dims), bool(f16))
        infos += P.wr_str(f"blk.{il}.indexer.{name}.weight".encode()) + struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, f16, len(data))
        data += raw + bytes(P.align_up(len(raw)) - len(raw)); n += 1
hdr = b"GGUF" + struct.pack("<IQQ", 3, n, len(kvs)) + b"".join(kvs) + infos
out.write_bytes(hdr + bytes(P.align_up(len(hdr)) - len(hdr)) + data)
print(out, out.stat().st_size / 2**20, "MiB", n, "tensors")

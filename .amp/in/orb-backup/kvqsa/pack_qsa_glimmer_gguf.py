#!/usr/bin/env python3
"""
Pack distilled Qwen4-style NoPE QSA heads (13 global layers x 4 tensors = +106 MiB)
into a standalone HuggingFace-ready GGUF v3 file:
  Muse-Glimmer-1.5-30B-UD-IQ4_XS-QSA.gguf

Zero external dependencies (pure Python + numpy). Preserves all 731 base tensors byte-for-byte
and appends the 52 QSA indexer tensors + 4 standard indexer metadata keys so our patched
qsa-engine loads and accelerates qsa-glimmer out of the box with ZERO env vars.
"""
import argparse
import math
import struct
from pathlib import Path
try:
    import numpy as np
except ImportError:
    np = None


def f32_file_to_raw(path: Path, expected: int, to_f16: bool) -> bytes:
    raw_f32 = path.read_bytes()
    assert len(raw_f32) == expected * 4, f"{path.name}: got {len(raw_f32)//4}, expected {expected}"
    if not to_f16:
        return raw_f32
    if np is not None:
        return np.frombuffer(raw_f32, dtype="<f4").astype("<f2").tobytes()
    out = bytearray(expected * 2)
    chunk = 65536
    for i in range(0, expected, chunk):
        n = min(chunk, expected - i)
        vals = struct.unpack_from(f"<{n}f", raw_f32, i * 4)
        struct.pack_into(f"<{n}e", out, i * 2, *vals)
    return bytes(out)

GLOBAL_LAYERS = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51]
N_LAYERS = 52
N_EMBD = 6656
IDX_HEADS = 4
IDX_DIM = 128
RATIO = 4

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_ARRAY = 9
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1


def align_up(n: int, align: int = 32) -> int:
    return (n + align - 1) // align * align


def rd_str(f) -> bytes:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n)


def wr_str(b: bytes) -> bytes:
    return struct.pack("<Q", len(b)) + b


def read_gguf_value_raw(f, vtype: int) -> bytes:
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if vtype in sizes:
        return f.read(sizes[vtype])
    if vtype == 8:
        s = rd_str(f)
        return wr_str(s)
    if vtype == 9:
        hdr = f.read(12)
        et, cnt = struct.unpack("<IQ", hdr)
        parts = [hdr]
        if et in sizes:
            parts.append(f.read(sizes[et] * cnt))
        else:
            for _ in range(cnt):
                parts.append(read_gguf_value_raw(f, et))
        return b"".join(parts)
    raise RuntimeError(f"Unsupported GGUF value type: {vtype}")


def pack_qsa_gguf(base_gguf: Path, module_dir: Path, out_gguf: Path, top_k: int = 2048):
    with base_gguf.open("rb") as fin:
        magic = fin.read(4)
        assert magic == b"GGUF", f"Not a GGUF file: {magic}"
        ver, n_tensors, n_kv = struct.unpack("<IQQ", fin.read(20))
        assert ver == 3, f"Expected GGUF v3, got v{ver}"

        alignment = 32
        kv_blobs = []
        for _ in range(n_kv):
            k = rd_str(fin)
            vtype = struct.unpack("<I", fin.read(4))[0]
            vraw = read_gguf_value_raw(fin, vtype)
            if k == b"general.alignment" and vtype == GGUF_TYPE_UINT32:
                alignment = struct.unpack("<I", vraw)[0]
            kv_blobs.append(wr_str(k) + struct.pack("<I", vtype) + vraw)

        # Append 4 standard QSA indexer metadata keys
        new_kvs = [
            (b"muse-glimmer.attention.indexer.head_count", GGUF_TYPE_UINT32, struct.pack("<I", IDX_HEADS)),
            (b"muse-glimmer.attention.indexer.key_length", GGUF_TYPE_UINT32, struct.pack("<I", IDX_DIM)),
            (b"muse-glimmer.attention.indexer.top_k",      GGUF_TYPE_UINT32, struct.pack("<I", top_k)),
            (
                b"muse-glimmer.attention.compress_ratios",
                GGUF_TYPE_ARRAY,
                struct.pack("<IQ", GGUF_TYPE_UINT32, N_LAYERS)
                + struct.pack(f"<{N_LAYERS}I", *[RATIO if il in GLOBAL_LAYERS else 0 for il in range(N_LAYERS)]),
            ),
        ]
        for k, vt, vr in new_kvs:
            kv_blobs.append(wr_str(k) + struct.pack("<I", vt) + vr)

        # Read existing tensor infos
        tensor_infos = []
        for _ in range(n_tensors):
            name = rd_str(fin)
            n_dims = struct.unpack("<I", fin.read(4))[0]
            dims = struct.unpack(f"<{n_dims}Q", fin.read(8 * n_dims))
            ggml_type, offset = struct.unpack("<IQ", fin.read(12))
            tensor_infos.append((name, dims, ggml_type, offset))

        data_start_in = align_up(fin.tell(), alignment)
        fin.seek(0, 2)
        file_size = fin.tell()
        base_data_bytes = file_size - data_start_in

        # Prepare 52 new QSA tensors (13 layers x 4 tensors: F16 proj + F32 norm)
        extra_tensors = []
        cur_off = align_up(base_data_bytes, alignment)
        for il in GLOBAL_LAYERS:
            specs = [
                (f"blk.{il}.indexer.q_proj.weight", (N_EMBD, IDX_DIM * IDX_HEADS), GGML_TYPE_F16, f"{il}-query.f32"),
                (f"blk.{il}.indexer.k_proj.weight", (N_EMBD, IDX_DIM),             GGML_TYPE_F16, f"{il}-key.f32"),
                (f"blk.{il}.indexer.q_norm.weight", (IDX_DIM,),                    GGML_TYPE_F32, f"{il}-query_norm.f32"),
                (f"blk.{il}.indexer.k_norm.weight", (IDX_DIM,),                    GGML_TYPE_F32, f"{il}-key_norm.f32"),
            ]
            for tname, dims, gtype, fname in specs:
                expected = math.prod(dims)
                raw = f32_file_to_raw(module_dir / fname, expected, gtype == GGML_TYPE_F16)
                extra_tensors.append((tname.encode(), dims, gtype, cur_off, raw))
                cur_off = align_up(cur_off + len(raw), alignment)

        # Write output GGUF v3
        out_gguf.parent.mkdir(parents=True, exist_ok=True)
        with out_gguf.open("wb") as fout:
            fout.write(b"GGUF")
            fout.write(struct.pack("<IQQ", 3, n_tensors + len(extra_tensors), n_kv + len(new_kvs)))
            for kb in kv_blobs:
                fout.write(kb)
            for name, dims, gtype, off in tensor_infos:
                fout.write(wr_str(name))
                fout.write(struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, gtype, off))
            for name, dims, gtype, off, _ in extra_tensors:
                fout.write(wr_str(name))
                fout.write(struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, gtype, off))

            pad_hdr = align_up(fout.tell(), alignment) - fout.tell()
            if pad_hdr:
                fout.write(b"\x00" * pad_hdr)

            # Stream base tensor data chunk-by-chunk (zero RAM spike)
            fin.seek(data_start_in)
            rem = base_data_bytes
            chunk_sz = 64 * 1024 * 1024
            while rem > 0:
                buf = fin.read(min(chunk_sz, rem))
                if not buf:
                    break
                fout.write(buf)
                rem -= len(buf)

            # Pad to first extra tensor offset and write all 52 QSA tensors
            cur_written = base_data_bytes
            for name, dims, gtype, off, raw in extra_tensors:
                if off > cur_written:
                    fout.write(b"\x00" * (off - cur_written))
                    cur_written = off
                fout.write(raw)
                cur_written += len(raw)

    print(f"[PACKED] {out_gguf} ({out_gguf.stat().st_size / (1024**3):.2f} GiB, +{len(extra_tensors)} QSA tensors, top_k={top_k})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-gguf", required=True, type=Path)
    ap.add_argument("--module-dir", required=True, type=Path)
    ap.add_argument("--out-gguf", required=True, type=Path)
    ap.add_argument("--top-k", type=int, default=2048)
    args = ap.parse_args()
    pack_qsa_gguf(args.base_gguf, args.module_dir, args.out_gguf, args.top_k)

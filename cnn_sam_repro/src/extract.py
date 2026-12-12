"""Stream the 10 class tarballs and keep only what the numeracy probe needs.

usage: python -I extract.py SHARE_DIR DATA_DIR

Writes
  DATA_DIR/images/cell-XX/NNNN.png        final images (for SAM 3)
  DATA_DIR/meta/NNNN.json                 generation metadata
  DATA_DIR/block20_020.npy                (600,1536,48,48) float16  block-20 acts at 20%
  DATA_DIR/latent_020.npy                 (600,16,128,128) float16  noisy latent at 20%
  DATA_DIR/ids.json                       row order of the .npy arrays
Tar members are matched against a strict name pattern; nothing else is written.
"""
import glob
import io
import json
import os
import re
import struct
import sys
import tarfile

import numpy as np

share, data = sys.argv[1:3]
REV = json.load(open(os.path.join(share, "sd35-v3-reviews.json"), encoding="utf-8"))
ids = sorted(r["id"] for r in REV)
row = {i: k for k, i in enumerate(ids)}
os.makedirs(os.path.join(data, "images"), exist_ok=True)
os.makedirs(os.path.join(data, "meta"), exist_ok=True)

F = np.lib.format.open_memmap(os.path.join(data, "block20_020.npy"), mode="w+",
                              dtype=np.float16, shape=(len(ids), 1536, 48, 48))
L = np.lib.format.open_memmap(os.path.join(data, "latent_020.npy"), mode="w+",
                              dtype=np.float16, shape=(len(ids), 16, 128, 128))
got = {"png": set(), "json": set(), "safetensors": set()}
PAT = re.compile(r"(?:^|/)(cell-\d{2})/(\d{4})\.(png|json|safetensors)$")


def tensors(buf, keys):
    n = struct.unpack("<Q", buf[:8])[0]
    hdr = json.loads(buf[8:8 + n])
    out = {}
    for k in keys:
        v = hdr[k]
        s, e = v["data_offsets"]
        raw = np.frombuffer(buf, np.uint16, count=(e - s) // 2, offset=8 + n + s)
        assert v["dtype"] == "BF16", v["dtype"]
        f32 = (raw.astype(np.uint32) << 16).view(np.float32)
        out[k] = f32.reshape(v["shape"]).astype(np.float16)
    return out


archives = sorted(p for p in glob.glob(os.path.join(share, "sd35-v3-*.tar.gz")) if "viewer" not in p)
for a in archives:
    with tarfile.open(a, "r:gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            mt = PAT.search(m.name)
            if not mt:
                continue
            cell, sid, ext = mt.groups()
            if sid not in row:
                continue
            buf = tf.extractfile(m).read()
            if ext == "png":
                d = os.path.join(data, "images", cell)
                os.makedirs(d, exist_ok=True)
                with open(os.path.join(d, f"{sid}.png"), "wb") as f:
                    f.write(buf)
            elif ext == "json":
                with open(os.path.join(data, "meta", f"{sid}.json"), "wb") as f:
                    f.write(buf)
            else:
                t = tensors(buf, ["block20_020", "latent_020"])
                F[row[sid]] = t["block20_020"]
                L[row[sid]] = t["latent_020"]
            got[ext].add(sid)
    print(f"{os.path.basename(a)}: png {len(got['png'])} json {len(got['json'])} "
          f"st {len(got['safetensors'])}", flush=True)

F.flush(); L.flush()
json.dump(ids, open(os.path.join(data, "ids.json"), "w"))
missing = {k: sorted(set(ids) - v)[:5] for k, v in got.items() if len(v) != len(ids)}
print("missing:", missing or "none")

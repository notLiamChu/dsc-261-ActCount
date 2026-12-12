"""Pull block-20 activations and noisy latents at every stored timestep out of the tarballs.

usage: python -I extract_timesteps.py SHARE_DIR DATA_DIR
Writes DATA_DIR/feat/<key>.npy (float16, rows in DATA_DIR/ids.json order) for
  block20_000 ... block20_050   (600,1536,48,48)
  latent_000  ... latent_050, latent_100   (600,16,128,128)
Archives are processed in parallel (one process each); each worker writes only its own rows.
"""
import glob
import json
import os
import re
import struct
import sys
import tarfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np

PCTS = ["000", "010", "020", "030", "040", "050"]
KEYS = [f"block20_{p}" for p in PCTS] + [f"latent_{p}" for p in PCTS + ["100"]]
SHAPES = {k: ((1536, 48, 48) if k.startswith("block") else (16, 128, 128)) for k in KEYS}
PAT = re.compile(r"(?:^|/)cell-\d{2}/(\d{4})\.safetensors$")


def tensors(buf):
    n = struct.unpack("<Q", buf[:8])[0]
    hdr = json.loads(buf[8:8 + n])
    out = {}
    for k in KEYS:
        v = hdr[k]
        s, e = v["data_offsets"]
        raw = np.frombuffer(buf, np.uint16, count=(e - s) // 2, offset=8 + n + s)
        out[k] = (raw.astype(np.uint32) << 16).view(np.float32).reshape(v["shape"]).astype(np.float16)
    return out


def work(args):
    archive, feat_dir, row = args
    mm = {k: np.load(os.path.join(feat_dir, f"{k}.npy"), mmap_mode="r+") for k in KEYS}
    done = []
    with tarfile.open(archive, "r:gz") as tf:
        for m in tf:
            mt = PAT.search(m.name) if m.isfile() else None
            if not mt or mt.group(1) not in row:
                continue
            t = tensors(tf.extractfile(m).read())
            for k in KEYS:
                mm[k][row[mt.group(1)]] = t[k]
            done.append(mt.group(1))
    for a in mm.values():
        a.flush()
    return os.path.basename(archive), done


if __name__ == "__main__":
    share, data = sys.argv[1:3]
    ids = json.load(open(os.path.join(data, "ids.json")))
    row = {s: i for i, s in enumerate(ids)}
    feat = os.path.join(data, "feat")
    os.makedirs(feat, exist_ok=True)
    for k in KEYS:
        np.lib.format.open_memmap(os.path.join(feat, f"{k}.npy"), mode="w+", dtype=np.float16,
                                  shape=(len(ids),) + SHAPES[k]).flush()
    archives = sorted(p for p in glob.glob(os.path.join(share, "sd35-v3-*.tar.gz")) if "viewer" not in p)
    got = set()
    with ProcessPoolExecutor(5) as ex:
        for name, done in ex.map(work, [(a, feat, row) for a in archives]):
            got.update(done)
            print(f"{name}: {len(done)} samples", flush=True)
    print("missing:", sorted(set(ids) - got)[:5] or "none")

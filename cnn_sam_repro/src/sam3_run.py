"""SAM 3 (text prompt = class name) on every final image. Resumable.

usage: python -I sam3_run.py REVIEWS_JSON IMAGES_DIR OUT_DIR
Per image -> OUT_DIR/<id>.npz: scores (K,), boxes (K,4) xyxy px, masks_bits (K, H*W/8),
grid48 (K,48,48) float16 = fraction of each 48x48 activation cell covered, hw (2,).
Stores detections with score >= 0.3; the final threshold is applied downstream.
"""
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor

rev, img_dir, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
R = json.load(open(rev, encoding="utf-8"))
model = Sam3Model.from_pretrained("facebook/sam3").to(dev).eval()
proc = Sam3Processor.from_pretrained("facebook/sam3")
print("device", dev, flush=True)

t0, done = time.time(), 0
for r in R:
    dst = os.path.join(out, f"{r['id']}.npz")
    if os.path.exists(dst):
        continue
    img = Image.open(os.path.join(img_dir, *r["image_path"].split("/"))).convert("RGB")
    inp = proc(images=img, text=r["object_class"], return_tensors="pt").to(dev)
    with torch.inference_mode():
        o = model(**inp)
    res = proc.post_process_instance_segmentation(
        o, threshold=0.3, mask_threshold=0.5,
        target_sizes=inp.get("original_sizes").tolist())[0]
    m = res["masks"].bool().cpu().numpy()
    H, W = img.size[1], img.size[0]
    K = m.shape[0] if m.ndim == 3 else 0
    if K:
        grid = m.reshape(K, 48, H // 48, 48, W // 48).mean((2, 4)) if H % 48 == 0 else np.stack(
            [np.asarray(Image.fromarray(x.astype(np.uint8) * 255).resize((48, 48), Image.BOX)) / 255.0
             for x in m])
        bits = np.packbits(m.reshape(K, -1), axis=1)
    else:
        grid, bits = np.zeros((0, 48, 48)), np.zeros((0, H * W // 8), np.uint8)
    tmp = dst + ".tmp.npz"
    np.savez_compressed(tmp, scores=res["scores"].float().cpu().numpy(),
                        boxes=res["boxes"].float().cpu().numpy(), masks_bits=bits,
                        grid48=grid.astype(np.float16), hw=np.array([H, W]))
    os.replace(tmp, dst)
    done += 1
    if done % 50 == 0:
        print(f"{done} done, {(time.time() - t0) / done:.2f}s/img", flush=True)
print("ALL DONE", flush=True)

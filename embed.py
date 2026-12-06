"""
embed.py — turn screens and clickstreams into fixed-size vectors, saved to disk.

Backends
--------
pretrained (default, used for the reported results)
    image: CLIP ViT-B/32 (openai/clip-vit-base-patch32) or SigLIP-base (google/siglip-base-patch16-224)
    text : sentence-transformers/all-MiniLM-L6-v2
    device: mps on Apple Silicon, else cuda, else cpu. Models are small (~150M + 22M params)
    and run comfortably on an 8 GB M-series MacBook with batch size 16.

classical (no downloads, no GPU; also a useful extra baseline)
    image: HOG + HSV colour histogram (scikit-image)
    text : hashed word 1–2-gram counts (scikit-learn HashingVectorizer, no fitting → no leakage)

Long clickstreams
-----------------
MiniLM truncates at 256 word-pieces, but the drop-off cue is usually at the END of a session.
So each clickstream is normalised (absolute timestamps → gaps between events), split into
chunks of events, every chunk is encoded, and the text vector is
    [ mean over all chunks  ||  last chunk ]   (2 × 384 = 768 dims).

Usage:
    python embed.py --data data                         # CLIP + MiniLM on mps
    python embed.py --data data --image-model siglip
    python embed.py --data data --backend classical     # offline
Output: embeddings/<tag>/{image.npy,text.npy,ids.json,info.json}
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_MODELS = {
    "clip": "openai/clip-vit-base-patch32",
    "siglip": "google/siglip-base-patch16-224",
}
TEXT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EVENTS_PER_CHUNK = 12


# ---------------------------------------------------------------------------
# Shared preprocessing (identical for both backends, so comparisons are fair)
# ---------------------------------------------------------------------------
TS = re.compile(r"^t\+([0-9.]+)s\s+")


def normalise_clickstream(text: str) -> list[str]:
    """'header | t+0.0s app_open | t+8.3s screen_view step=welcome | ...'
    -> ['device ios 17 lang en ...', 'gap 0s app open', 'gap 8s screen view step welcome', ...]"""
    parts = [p.strip() for p in text.split(" | ")]
    out, prev = [], 0.0
    for p in parts:
        m = TS.match(p)
        if m:
            t = float(m.group(1))
            gap = t - prev
            prev = t
            p = f"gap {gap:.0f}s " + p[m.end():]
        out.append(p.replace("_", " ").replace("=", " "))
    return out


def chunk_events(events: list[str], k: int = EVENTS_PER_CHUNK) -> list[str]:
    return ["; ".join(events[i:i + k]) for i in range(0, len(events), k)]


def letterbox(img: Image.Image, fill=(255, 255, 255)) -> Image.Image:
    """Pad a tall phone screenshot to a square so the 224×224 centre-crop keeps the whole screen."""
    img = img.convert("RGB")
    w, h = img.size
    s = max(w, h)
    canvas = Image.new("RGB", (s, s), fill)
    canvas.paste(img, ((s - w) // 2, (s - h) // 2))
    return canvas


def pick_device():
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


# ---------------------------------------------------------------------------
# Pretrained backend
# ---------------------------------------------------------------------------
def embed_images_pretrained(paths, model_key, device, bs):
    import torch
    from transformers import AutoModel, AutoImageProcessor
    name = IMAGE_MODELS[model_key]
    proc = AutoImageProcessor.from_pretrained(name)
    model = AutoModel.from_pretrained(name).to(device).eval()
    feats = []
    with torch.no_grad():
        for i in range(0, len(paths), bs):
            ims = [letterbox(Image.open(p)) for p in paths[i:i + bs]]
            px = proc(images=ims, return_tensors="pt")["pixel_values"].to(device)
            f = model.get_image_features(pixel_values=px)
            if not torch.is_tensor(f):          # some transformers versions return an output object
                f = f.pooler_output
            f = torch.nn.functional.normalize(f, dim=-1)
            feats.append(f.float().cpu().numpy())
            if (i // bs) % 10 == 0:
                print(f"  images {min(i + bs, len(paths))}/{len(paths)}")
    del model
    return np.concatenate(feats).astype(np.float32), name


def embed_texts_pretrained(texts, device, bs):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(TEXT_MODEL, device=device)
    all_chunks, owner = [], []
    for j, t in enumerate(texts):
        ch = chunk_events(normalise_clickstream(t))
        all_chunks += ch
        owner += [j] * len(ch)
    print(f"  encoding {len(all_chunks)} text chunks from {len(texts)} sessions")
    E = model.encode(all_chunks, batch_size=bs * 4, normalize_embeddings=True,
                     show_progress_bar=False, convert_to_numpy=True)
    owner = np.array(owner)
    out = np.zeros((len(texts), 2 * E.shape[1]), dtype=np.float32)
    for j in range(len(texts)):
        rows = E[owner == j]
        out[j, :E.shape[1]] = rows.mean(0)
        out[j, E.shape[1]:] = rows[-1]
    return out, TEXT_MODEL


# ---------------------------------------------------------------------------
# Classical backend (offline)
# ---------------------------------------------------------------------------
def embed_images_classical(paths):
    from skimage.feature import hog
    from skimage.color import rgb2hsv
    feats = []
    for i, p in enumerate(paths):
        im = Image.open(p).convert("RGB")
        g = np.asarray(im.convert("L").resize((128, 224)), dtype=np.float32) / 255.0
        h = hog(g, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), feature_vector=True)
        hsv = rgb2hsv(np.asarray(im.resize((64, 112)), dtype=np.float32) / 255.0)
        hist = np.concatenate([np.histogram(hsv[..., c], bins=16, range=(0, 1))[0] for c in range(3)]).astype(np.float32)
        hist /= hist.sum() + 1e-8
        feats.append(np.concatenate([h, hist * 10]))
        if i % 300 == 0:
            print(f"  images {i}/{len(paths)}")
    return np.stack(feats).astype(np.float32), "HOG(9x16x16)+HSV-hist"


def embed_texts_classical(texts):
    from sklearn.feature_extraction.text import HashingVectorizer
    docs = [" ; ".join(normalise_clickstream(t)) for t in texts]
    hv = HashingVectorizer(n_features=4096, ngram_range=(1, 2), alternate_sign=False, norm="l2",
                           token_pattern=r"[A-Za-z0-9]+")
    return hv.transform(docs).toarray().astype(np.float32), "HashingVectorizer(1-2gram,4096)"


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="embeddings")
    ap.add_argument("--backend", choices=["pretrained", "classical"], default="pretrained")
    ap.add_argument("--image-model", choices=list(IMAGE_MODELS), default="clip")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default=None, help="override: mps | cuda | cpu")
    args = ap.parse_args()

    data = Path(args.data)
    rows = [json.loads(l) for l in open(data / "sessions.jsonl")]
    ids = [r["session_id"] for r in rows]
    paths = [str(data / r["image_path"]) for r in rows]
    texts = [r["text"] for r in rows]

    t0 = time.time()
    if args.backend == "pretrained":
        device = args.device or pick_device()
        print(f"device = {device}")
        img, img_name = embed_images_pretrained(paths, args.image_model, device, args.batch_size)
        txt, txt_name = embed_texts_pretrained(texts, device, args.batch_size)
        tag = f"{args.image_model}_minilm"
    else:
        device = "cpu"
        img, img_name = embed_images_classical(paths)
        txt, txt_name = embed_texts_classical(texts)
        tag = "classical"

    out = Path(args.out) / tag
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "image.npy", img)
    np.save(out / "text.npy", txt)
    (out / "ids.json").write_text(json.dumps(ids))
    info = {"backend": args.backend, "image_encoder": img_name, "text_encoder": txt_name,
            "image_dim": int(img.shape[1]), "text_dim": int(txt.shape[1]), "n": len(ids),
            "device": device, "seconds": round(time.time() - t0, 1), "data": str(data)}
    (out / "info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()

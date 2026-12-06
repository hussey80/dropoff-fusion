#!/usr/bin/env bash
# End-to-end run on a MacBook (M-series, 8 GB is enough). SYNTHETIC BENCHMARK.
set -euo pipefail
python generate_data.py --n 1500 --out data
python embed.py --data data --image-model clip              # CLIP ViT-B/32 + MiniLM on mps
python train_eval.py --emb embeddings/clip_minilm
python embed.py --data data --backend classical              # offline reference baseline
python train_eval.py --emb embeddings/classical
# Optional, Apple Silicon only (pip install mlx-vlm):
# python vlm_baseline.py --results results/clip_minilm --n 200 --mode image
# python vlm_baseline.py --results results/clip_minilm --n 200 --mode image+text
cat results/clip_minilm/cv_line.txt

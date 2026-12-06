"""
vlm_baseline.py — OPTIONAL zero-shot vision-language baseline (Apple Silicon only).

Model : mlx-community/Qwen2.5-VL-3B-Instruct-4bit via mlx-vlm (~2 GB of weights; fits an 8 GB M-series Mac).
Task  : given the last screen (and optionally the tail of the clickstream), pick one of the 9 reasons.
Data  : ~200 sessions drawn (stratified) from the split-0 TEST set written by train_eval.py, so the
        zero-shot numbers can be compared with the supervised models on exactly the same sessions.

SYNTHETIC BENCHMARK. No training happens here; the VLM never sees labels.

Install (on the Mac):  pip install mlx-vlm
Usage:
    python vlm_baseline.py --results results/clip_minilm --n 200 --mode image
    python vlm_baseline.py --results results/clip_minilm --n 200 --mode image+text
The run writes predictions as it goes and resumes if interrupted (close other apps; ~3–6 s per sample on an M3).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

MODEL_ID = "mlx-community/Qwen2.5-VL-3B-Instruct-4bit"

DESCRIPTIONS = {
    "otp_failure": "the one-time SMS code kept failing or could not be resent",
    "doc_upload_confusion": "document upload failed or requirements were confusing",
    "fee_shown_late": "extra fees or charges appeared only at the review step",
    "form_validation_error": "form fields kept showing validation errors",
    "slow_page": "a page loaded very slowly or kept spinning",
    "rate_too_high": "the offered interest rate (APR) was too high",
    "ineligible_rejection": "the application was declined or only a much lower amount was offered",
    "session_timeout": "the user went idle and the session expired",
    "privacy_consent_concern": "the user refused a data or device permission request",
}


def build_prompt(mode: str, clickstream_tail: str | None) -> str:
    opts = "\n".join(f"- {k}: {v}" for k, v in DESCRIPTIONS.items())
    p = ("This is the last screen a user saw in a mobile loan application before abandoning it.\n")
    if mode == "image+text" and clickstream_tail:
        p += f"These were the user's last logged app events:\n{clickstream_tail}\n"
    p += (f"Why did the user most likely abandon? Choose exactly one label:\n{opts}\n"
          "Answer with the label only.")
    return p


def parse_label(text: str) -> str:
    t = text.strip().lower()
    for k in DESCRIPTIONS:                         # exact snake_case label
        if k in t:
            return k
    t2 = re.sub(r"[^a-z ]", " ", t)
    for k in DESCRIPTIONS:                         # "rate too high" style
        if k.replace("_", " ") in t2:
            return k
    return "unparsed"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results/clip_minilm", help="train_eval.py output folder")
    ap.add_argument("--data", default="data")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--mode", choices=["image", "image+text"], default="image")
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--tail-events", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    res = Path(args.results)
    test = pd.read_csv(res / "test_predictions_split0.csv")
    per_class = max(1, args.n // test.label.nunique())
    sample = pd.concat([g.sample(min(len(g), per_class), random_state=args.seed)
                        for _, g in test.groupby("label")], ignore_index=True)
    sessions = {json.loads(l)["session_id"]: json.loads(l) for l in open(Path(args.data) / "sessions.jsonl")}

    out = res / f"vlm_{args.mode.replace('+', '_')}"
    out.mkdir(parents=True, exist_ok=True)
    pred_path = out / "predictions.jsonl"
    done = {}
    if pred_path.exists():
        for l in open(pred_path):
            r = json.loads(l)
            done[r["session_id"]] = r
    print(f"{len(sample)} sessions selected, {len(done)} already done")

    try:
        from mlx_vlm import load, generate
        from mlx_vlm.prompt_utils import apply_chat_template
        from mlx_vlm.utils import load_config
    except ImportError:
        sys.exit("mlx-vlm not installed (Apple Silicon only): pip install mlx-vlm")

    model, processor = load(args.model)
    config = getattr(model, "config", None) or load_config(args.model)

    t0 = time.time()
    with open(pred_path, "a") as f:
        for i, row in enumerate(sample.itertuples()):
            if row.session_id in done:
                continue
            s = sessions[row.session_id]
            tail = "\n".join(s["text"].split(" | ")[-args.tail_events:])
            prompt = build_prompt(args.mode, tail)
            formatted = apply_chat_template(processor, config, prompt, num_images=1)
            img = str(Path(args.data) / s["image_path"])
            outp = generate(model, processor, formatted, [img], max_tokens=args.max_tokens, verbose=False)
            raw = outp.text if hasattr(outp, "text") else str(outp)
            r = {"session_id": row.session_id, "label": row.label, "raw": raw, "pred": parse_label(raw)}
            f.write(json.dumps(r) + "\n")
            f.flush()
            done[row.session_id] = r
            if (i + 1) % 10 == 0:
                print(f"  {i + 1}/{len(sample)}  ({(time.time() - t0) / max(1, i + 1):.1f}s/sample)")

    preds = pd.DataFrame([done[s] for s in sample.session_id if s in done])
    merged = sample.merge(preds[["session_id", "pred", "raw"]], on="session_id")
    labels = sorted(DESCRIPTIONS)
    rows = [{"model": f"Zero-shot Qwen2.5-VL-3B ({args.mode})",
             "accuracy": accuracy_score(merged.label, merged.pred),
             "macro_f1": f1_score(merged.label, merged.pred, average="macro", labels=labels, zero_division=0)}]
    for m in ["image_only", "text_only", "early_fusion", "late_fusion"]:
        if m in merged:
            rows.append({"model": f"{m} (supervised, same sessions)",
                         "accuracy": accuracy_score(merged.label, merged[m]),
                         "macro_f1": f1_score(merged.label, merged[m], average="macro", labels=labels, zero_division=0)})
    table = pd.DataFrame(rows)
    unparsed = float((merged.pred == "unparsed").mean())
    md = [f"# Zero-shot VLM baseline — {args.mode}", "", f"SYNTHETIC BENCHMARK. {len(merged)} sessions from the split-0 "
          f"test set (stratified). Model `{args.model}`. Unparseable answers: {unparsed:.1%} (counted as wrong).", "",
          "| Model | Accuracy | Macro-F1 |", "|---|---|---|"]
    md += [f"| {r['model']} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} |" for r in rows]
    (out / "vlm_results.md").write_text("\n".join(md) + "\n")
    (out / "vlm_metrics.json").write_text(json.dumps({"rows": rows, "unparsed": unparsed, "n": len(merged),
                                                      "model": args.model, "mode": args.mode}, indent=2))
    print("\n".join(md))


if __name__ == "__main__":
    main()

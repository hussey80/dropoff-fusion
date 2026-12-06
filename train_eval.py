"""
train_eval.py — image-only vs text-only vs fusion classifiers for drop-off reasons.

SYNTHETIC BENCHMARK. Results describe this generated dataset only.

Protocol
--------
* 5 repeated stratified splits (70 / 15 / 15 train / val / test), seeds 0-4.
* Features are standardised on the training set only.
* Regularisation strength C picked on the validation set; test is touched once per split.
* Models:
    majority        - predicts the most frequent training class (floor)
    image_only      - logistic regression on screen embeddings
    text_only       - logistic regression on clickstream embeddings
    early_fusion    - logistic regression on [image || text]
    late_fusion     - weighted average of image_only and text_only probabilities (weight tuned on val)
    mlp_fusion      - 1-hidden-layer MLP on [image || text]
* Reported: accuracy and macro-F1 (mean ± std over splits), per-class F1, confusion matrices,
  a noise-slice ablation (which modality lost its cue), McNemar test fusion vs best single
  modality, and an error analysis of the fusion model.

Usage:
    python train_eval.py --emb embeddings/clip_minilm
    python train_eval.py --emb embeddings/classical
Output: results/<tag>/  (metrics.json, ablation.md, error_analysis.md, charts/*.png, cv_line.txt, ...)
"""
from __future__ import annotations

import argparse
import json
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

MODELS = ["majority", "image_only", "text_only", "early_fusion", "late_fusion", "mlp_fusion"]
PRETTY = {"majority": "Majority class", "image_only": "Image only", "text_only": "Text only",
          "early_fusion": "Early fusion (concat)", "late_fusion": "Late fusion (prob. avg)",
          "mlp_fusion": "MLP fusion"}
# Colours: validated categorical palette (slots 1-4), fixed order per entity, plus neutral grey.
COLORS = {"majority": "#9a9a9a", "image_only": "#257de0", "text_only": "#f47230",
          "early_fusion": "#00b894", "late_fusion": "#f2a600", "mlp_fusion": "#6a4ce2"}
C_GRID = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]


def short_enc(info):
    if info.get("backend") == "classical":
        return "HOG features + hashed n-grams"
    names = {"openai/clip-vit-base-patch32": "CLIP ViT-B/32", "google/siglip-base-patch16-224": "SigLIP-base",
             "sentence-transformers/all-MiniLM-L6-v2": "MiniLM-L6"}
    return f"{names.get(info['image_encoder'], info['image_encoder'])} + {names.get(info['text_encoder'], info['text_encoder'])}"


# ---------------------------------------------------------------------------
def load(emb_dir: Path, data_dir: Path | None):
    info = json.loads((emb_dir / "info.json").read_text())
    data_dir = data_dir or Path(info["data"])
    ids = json.loads((emb_dir / "ids.json").read_text())
    img = np.load(emb_dir / "image.npy")
    txt = np.load(emb_dir / "text.npy")
    meta = pd.DataFrame([json.loads(l) for l in open(data_dir / "sessions.jsonl")]).set_index("session_id").loc[ids]
    meta = meta.reset_index()
    return info, meta, img, txt


def fit_lr(Xtr, ytr, Xva, yva, seed):
    best = None
    for C in C_GRID:
        m = LogisticRegression(C=C, max_iter=3000, random_state=seed)
        m.fit(Xtr, ytr)
        f = f1_score(yva, m.predict(Xva), average="macro")
        if best is None or f > best[0]:
            best = (f, C, m)
    return best[2], best[1]


def run_split(img, txt, y, seed, n_classes):
    idx = np.arange(len(y))
    tr, tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)
    va, te = train_test_split(tmp, test_size=0.50, stratify=y[tmp], random_state=seed)

    def scale(X):
        s = StandardScaler().fit(X[tr])
        return s.transform(X).astype(np.float32)

    Xi, Xt = scale(img), scale(txt)
    # Each block is down-weighted by sqrt(dim) so neither modality dominates the concat by size.
    Xf = np.hstack([Xi / np.sqrt(Xi.shape[1]), Xt / np.sqrt(Xt.shape[1])]) * np.sqrt(2)

    preds, probs, chosen = {}, {}, {}
    maj = Counter(y[tr]).most_common(1)[0][0]
    preds["majority"] = np.full(len(te), maj)

    mi, chosen["image_only"] = fit_lr(Xi[tr], y[tr], Xi[va], y[va], seed)
    mt, chosen["text_only"] = fit_lr(Xt[tr], y[tr], Xt[va], y[va], seed)
    mf, chosen["early_fusion"] = fit_lr(Xf[tr], y[tr], Xf[va], y[va], seed)
    for name, m, X in [("image_only", mi, Xi), ("text_only", mt, Xt), ("early_fusion", mf, Xf)]:
        probs[name] = m.predict_proba(X[te])
        preds[name] = m.classes_[probs[name].argmax(1)]

    # late fusion: tune weight on validation
    pv_i, pv_t = mi.predict_proba(Xi[va]), mt.predict_proba(Xt[va])
    best_w = max(np.linspace(0, 1, 11),
                 key=lambda w: f1_score(y[va], mi.classes_[(w * pv_i + (1 - w) * pv_t).argmax(1)], average="macro"))
    chosen["late_fusion"] = float(best_w)
    probs["late_fusion"] = best_w * probs["image_only"] + (1 - best_w) * probs["text_only"]
    preds["late_fusion"] = mi.classes_[probs["late_fusion"].argmax(1)]

    mlp = MLPClassifier(hidden_layer_sizes=(256,), alpha=1e-2, early_stopping=True, validation_fraction=0.15,
                        max_iter=300, random_state=seed)
    mlp.fit(Xf[np.r_[tr, va]], y[np.r_[tr, va]])
    preds["mlp_fusion"] = mlp.predict(Xf[te])
    chosen["mlp_fusion"] = "hidden=256, alpha=1e-2, early stopping"
    return te, preds, probs, chosen


def mcnemar(y, a, b):
    """Exact McNemar test on paired predictions a, b."""
    a_ok, b_ok = a == y, b == y
    n01 = int(np.sum(a_ok & ~b_ok))
    n10 = int(np.sum(~a_ok & b_ok))
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return n01, n10, float(p)


# ---------------------------------------------------------------------------
# Charts (matplotlib, static PNGs)
# ---------------------------------------------------------------------------
def _style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#bbbbbb")
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(colors="#444444")
    ax.yaxis.grid(True, color="#eeeeee")
    ax.set_axisbelow(True)


def chart_model_comparison(summary, path, title):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    for ax, metric, lab in [(axes[0], "accuracy", "Accuracy"), (axes[1], "macro_f1", "Macro-F1")]:
        names = MODELS
        means = [summary[m][metric]["mean"] for m in names]
        stds = [summary[m][metric]["std"] for m in names]
        x = np.arange(len(names))
        ax.bar(x, means, yerr=stds, width=0.62, color=[COLORS[m] for m in names],
               edgecolor="white", linewidth=2, capsize=3, error_kw={"ecolor": "#555555", "lw": 1})
        for xi, m in zip(x, means):
            ax.text(xi, m + 0.03, f"{m:.3f}", ha="center", va="bottom", fontsize=8, color="#191919")
        ax.set_xticks(x)
        ax.set_xticklabels([PRETTY[m].replace(" (", "\n(") for m in names], fontsize=7.5)
        ax.set_ylim(0, 1.08)
        ax.set_title(lab, fontsize=11, color="#191919", loc="left")
        _style(ax)
    fig.suptitle(title, fontsize=11, x=0.01, ha="left", color="#191919")
    fig.text(0.01, 0.005, "Mean ± std over 5 stratified splits. Synthetic benchmark.", fontsize=7.5, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path)
    plt.close(fig)


def chart_confusion(cm, labels, path, title):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    blues = LinearSegmentedColormap.from_list("b", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(7.2, 6.2), dpi=150)
    ax.imshow(cmn, cmap=blues, vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j]:
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=7.5,
                        color="white" if cmn[i, j] > 0.55 else "#191919")
    short = [l.replace("_", " ") for l in labels]
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(short, rotation=40, ha="right", fontsize=7.5)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(short, fontsize=7.5)
    ax.set_xlabel("Predicted", fontsize=9)
    ax.set_ylabel("True (annotated) label", fontsize=9)
    ax.set_title(title, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_per_class(per_class, labels, path):
    import matplotlib.pyplot as plt
    show = ["image_only", "text_only", "early_fusion"]
    fig, ax = plt.subplots(figsize=(11, 4.4), dpi=150)
    x = np.arange(len(labels))
    w = 0.26
    for k, m in enumerate(show):
        ax.bar(x + (k - 1) * w, [per_class[m][l] for l in labels], width=w - 0.02, color=COLORS[m],
               label=PRETTY[m], edgecolor="white", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels([l.replace("_", "\n") for l in labels], fontsize=7.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1 (mean over splits)", fontsize=9)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.12))
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_slices(slice_df, path):
    import matplotlib.pyplot as plt
    show = ["image_only", "text_only", "early_fusion", "late_fusion"]
    order = [o for o in ["both cues present", "image cue missing", "text cue missing", "both cues missing"]
             if o in set(slice_df["slice"])]
    d = slice_df.set_index("slice").loc[order]
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=150)
    x = np.arange(len(order))
    w = 0.2
    for k, m in enumerate(show):
        ax.bar(x + (k - 1.5) * w, d[m], width=w - 0.02, color=COLORS[m], label=PRETTY[m],
               edgecolor="white", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{o}\n(n={int(n)})" for o, n in zip(order, d["n"])], fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy (pooled test sets)", fontsize=9)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper left", bbox_to_anchor=(0, 1.12))
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--emb", default="embeddings/clip_minilm")
    ap.add_argument("--data", default=None, help="defaults to the data dir recorded in info.json")
    ap.add_argument("--out", default="results")
    ap.add_argument("--splits", type=int, default=5)
    args = ap.parse_args()

    emb = Path(args.emb)
    info, meta, img, txt = load(emb, Path(args.data) if args.data else None)
    tag = emb.name
    out = Path(args.out) / tag
    (out / "charts").mkdir(parents=True, exist_ok=True)
    y = meta["label"].to_numpy()
    labels = sorted(set(y))
    print(f"{len(y)} sessions, {len(labels)} classes, image dim {img.shape[1]}, text dim {txt.shape[1]}")
    print(f"encoders: {info['image_encoder']} | {info['text_encoder']}")

    per_split = {m: {"accuracy": [], "macro_f1": [], "per_class": []} for m in MODELS}
    pooled = []          # rows of (split, idx, model preds...) for slice analysis
    hyper = []
    mcn = []
    for seed in range(args.splits):
        te, preds, probs, chosen = run_split(img, txt, y, seed, len(labels))
        hyper.append({"split": seed, **{k: v for k, v in chosen.items()}})
        for m in MODELS:
            per_split[m]["accuracy"].append(accuracy_score(y[te], preds[m]))
            per_split[m]["macro_f1"].append(f1_score(y[te], preds[m], average="macro", labels=labels, zero_division=0))
            per_split[m]["per_class"].append(f1_score(y[te], preds[m], average=None, labels=labels, zero_division=0))
        df = meta.iloc[te][["session_id", "label", "true_reason", "img_cue", "txt_cue", "label_flipped",
                            "screen_step", "abandon_step", "img_decoy", "txt_decoy", "text"]].copy()
        df["split"] = seed
        for m in MODELS:
            df[m] = preds[m]
        pooled.append(df)
        best_single = "image_only" if per_split["image_only"]["macro_f1"][-1] > per_split["text_only"]["macro_f1"][-1] else "text_only"
        for fm in ["early_fusion", "late_fusion"]:
            n01, n10, p = mcnemar(y[te], preds[fm], preds[best_single])
            mcn.append({"split": seed, "fusion": fm, "vs": best_single, "fusion_right_only": n01,
                        "single_right_only": n10, "p": p})
        print(f"  split {seed}: " + "  ".join(f"{m}={per_split[m]['macro_f1'][-1]:.3f}" for m in MODELS))
    pooled = pd.concat(pooled, ignore_index=True)
    pooled[pooled.split == 0].drop(columns=["text"]).to_csv(out / "test_predictions_split0.csv", index=False)

    # ---- summary
    summary = {}
    per_class = {}
    for m in MODELS:
        summary[m] = {k: {"mean": float(np.mean(per_split[m][k])), "std": float(np.std(per_split[m][k]))}
                      for k in ["accuracy", "macro_f1"]}
        pc = np.mean(per_split[m]["per_class"], axis=0)
        per_class[m] = dict(zip(labels, map(float, pc)))
    pd.DataFrame(per_class).loc[labels].round(3).to_csv(out / "per_class_f1.csv")

    # ---- noise-slice ablation (pooled over all test sets)
    def slice_name(r):
        if r.img_cue and r.txt_cue:
            return "both cues present"
        if not r.img_cue and r.txt_cue:
            return "image cue missing"
        if r.img_cue and not r.txt_cue:
            return "text cue missing"
        return "both cues missing"
    clean = pooled[~pooled.label_flipped].copy()
    clean["slice"] = clean.apply(slice_name, axis=1)
    rows = []
    for s, g in clean.groupby("slice"):
        rows.append({"slice": s, "n": len(g), **{m: float((g[m] == g.label).mean()) for m in MODELS}})
    order = ["both cues present", "image cue missing", "text cue missing", "both cues missing"]
    slice_df = pd.DataFrame(rows).set_index("slice").reindex(order).dropna(how="all").reset_index()
    flipped = pooled[pooled.label_flipped]
    flip_row = {"slice": "label flipped (annotation noise)", "n": len(flipped),
                **{m: float((flipped[m] == flipped.label).mean()) for m in MODELS}}

    # ---- confusion matrices (pooled test predictions)
    cms = {}
    for m in ["image_only", "text_only", "early_fusion"]:
        cms[m] = confusion_matrix(pooled.label, pooled[m], labels=labels)
        chart_confusion(cms[m], labels, out / "charts" / f"confusion_{m}.png",
                        f"{PRETTY[m]} — pooled test sets ({len(pooled)} predictions)")
    chart_model_comparison(summary, out / "charts" / "model_comparison.png",
                           f"Drop-off reason classification — {short_enc(info)}")
    chart_per_class(per_class, labels, out / "charts" / "per_class_f1.png")
    chart_slices(slice_df, out / "charts" / "noise_slices.png")

    # ---- ablation table (markdown)
    best_single = max(["image_only", "text_only"], key=lambda m: summary[m]["macro_f1"]["mean"])
    best_fusion = max(["early_fusion", "late_fusion", "mlp_fusion"], key=lambda m: summary[m]["macro_f1"]["mean"])
    md = [f"# Ablation — `{tag}`", "", "SYNTHETIC BENCHMARK. "
          f"{len(y)} sessions, {len(labels)} classes, {args.splits} stratified 70/15/15 splits.", "",
          f"Image encoder: `{info['image_encoder']}` · Text encoder: `{info['text_encoder']}`", "",
          "## Main results (mean ± std over splits)", "",
          "| Model | Accuracy | Macro-F1 |", "|---|---|---|"]
    for m in MODELS:
        a, f = summary[m]["accuracy"], summary[m]["macro_f1"]
        md.append(f"| {PRETTY[m]} | {a['mean']:.3f} ± {a['std']:.3f} | {f['mean']:.3f} ± {f['std']:.3f} |")
    d = np.array(per_split[best_fusion]["macro_f1"]) - np.array(per_split[best_single]["macro_f1"])
    md += ["", f"Best fusion (**{PRETTY[best_fusion]}**) minus best single modality (**{PRETTY[best_single]}**): "
           f"Δ macro-F1 = {d.mean():+.3f} ± {d.std():.3f}; fusion higher in {int((d > 0).sum())}/{len(d)} splits.", "",
           "McNemar exact test, each fusion model vs the better single modality on that split's test set "
           "(~225 sessions per test set, so small gaps are not significant):", "",
           "| Split | Fusion model | Compared with | Fusion right only | Single right only | p |",
           "|---|---|---|---|---|---|"]
    for r in mcn:
        md.append(f"| {r['split']} | {PRETTY[r['fusion']]} | {PRETTY[r['vs']]} | {r['fusion_right_only']} | "
                  f"{r['single_right_only']} | {r['p']:.3g} |")
    md += ["", "## Noise-slice ablation (accuracy, pooled test sets, clean labels only)", "",
           "Which modality still carries the drop-off cue for that session (flags saved by generate_data.py).", "",
           "| Slice | n | " + " | ".join(PRETTY[m] for m in MODELS) + " |",
           "|---|---|" + "---|" * len(MODELS)]
    for r in slice_df.to_dict("records") + [flip_row]:
        md.append(f"| {r['slice']} | {r['n']} | " + " | ".join(f"{r[m]:.3f}" for m in MODELS) + " |")
    md += ["", "## Per-class F1 (mean over splits)", "",
           "| Class | Image only | Text only | Early fusion | Late fusion | MLP fusion |", "|---|---|---|---|---|---|"]
    for l in labels:
        md.append(f"| {l} | " + " | ".join(f"{per_class[m][l]:.3f}" for m in
                                         ["image_only", "text_only", "early_fusion", "late_fusion", "mlp_fusion"]) + " |")
    md += ["", "## Selected hyper-parameters (on validation)", "", "```", pd.DataFrame(hyper).to_string(index=False), "```"]
    (out / "ablation.md").write_text("\n".join(md) + "\n")

    # ---- error analysis (early fusion)
    m = "early_fusion"
    err = pooled[pooled[m] != pooled.label].copy()
    err["pred"] = err[m]
    cm = cms[m].copy()
    np.fill_diagonal(cm, 0)
    pairs = sorted(((cm[i, j], labels[i], labels[j]) for i in range(len(labels)) for j in range(len(labels)) if cm[i, j]),
                   reverse=True)[:8]
    ea = [f"# Error analysis — {PRETTY[m]} (`{tag}`)", "",
          f"{len(err)} errors out of {len(pooled)} pooled test predictions "
          f"({len(err) / len(pooled):.1%}).", "", "## Most frequent confusions (true → predicted)", "",
          "| True | Predicted | Count |", "|---|---|---|"]
    ea += [f"| {a} | {b} | {c} |" for c, a, b in pairs]
    ea +=["", "## What the errors have in common", "", "| Condition | Share of errors | Share of all test rows |", "|---|---|---|"]
    conds = {
        "label flipped (annotation noise)": lambda d: d.label_flipped,
        "image cue missing (early screenshot or hidden)": lambda d: ~d.img_cue.astype(bool),
        "text cue missing (tracking loss)": lambda d: ~d.txt_cue.astype(bool),
        "both cues missing": lambda d: ~d.img_cue.astype(bool) & ~d.txt_cue.astype(bool),
        "visual decoy present": lambda d: d.img_decoy != "",
        "text decoy present": lambda d: d.txt_decoy != "",
    }
    for name, f in conds.items():
        ea.append(f"| {name} | {f(err).mean():.1%} | {f(pooled).mean():.1%} |")
    clean_err = err[~err.label_flipped & err.img_cue & err.txt_cue]
    ea += ["", f"Errors where **both cues were present and the label is clean**: {len(clean_err)} "
           f"({len(clean_err) / max(len(err), 1):.1%} of errors). These are genuine model failures rather than "
           "unrecoverable noise; examples below.", "", "## Examples (both cues present, clean label)", ""]
    for r in clean_err.head(8).itertuples():
        tail = " | ".join(r.text.split(" | ")[-6:])
        ea.append(f"- `{r.session_id}` true **{r.label}** → pred **{r.pred}** · screen `{r.screen_step}` · "
                  f"decoys img=`{r.img_decoy or '-'}` txt=`{r.txt_decoy or '-'}`  \n  last events: `{tail}`")
    (out / "error_analysis.md").write_text("\n".join(ea) + "\n")
    err.drop(columns=["text"]).to_csv(out / "errors_early_fusion.csv", index=False)

    # ---- CV line (generated from the numbers above, honest either way)
    f = {k: summary[k]["macro_f1"]["mean"] for k in MODELS}
    a = {k: summary[k]["accuracy"]["mean"] for k in MODELS}
    enc = short_enc(info)
    if f[best_fusion] > f[best_single]:
        rel = (f[best_fusion] - f[best_single]) / f[best_single] * 100
        cv = (f"Built an open-source synthetic multimodal benchmark ({len(y):,} loan-journey sessions, {len(labels)} drop-off "
              f"reasons) fusing UI screenshots and clickstream text ({enc}); {PRETTY[best_fusion].split(' (')[0].lower()} "
              f"reached {f[best_fusion]:.2f} macro-F1 vs {f['text_only']:.2f} text-only and {f['image_only']:.2f} image-only "
              f"(+{rel:.0f}% over the best single modality, {args.splits} seeded splits).")
    else:
        cv = (f"Built an open-source synthetic multimodal benchmark ({len(y):,} loan-journey sessions, {len(labels)} drop-off "
              f"reasons) testing whether fusing UI screenshots with clickstream text ({enc}) helps; showed "
              f"{PRETTY[best_single].lower()} ({f[best_single]:.2f} macro-F1) matched or beat fusion "
              f"({f[best_fusion]:.2f}), with error analysis of when each modality fails.")
    (out / "cv_line.txt").write_text(cv + "\n")

    result = {"tag": tag, "encoders": info, "n": len(y), "classes": labels, "splits": args.splits,
              "summary": summary, "per_class_f1": per_class, "mcnemar": mcn, "hyperparameters": hyper,
              "best_single": best_single, "best_fusion": best_fusion,
              "noise_slices": slice_df.to_dict("records") + [flip_row], "cv_line": cv}
    (out / "metrics.json").write_text(json.dumps(result, indent=2, default=str))

    start = md.index("| Model | Accuracy | Macro-F1 |")
    print("\n" + "\n".join(md[start:start + 2 + len(MODELS)]))
    print(f"\nCV line:\n{cv}\n\nWrote {out}/")


if __name__ == "__main__":
    main()

# Ablation — `clip_minilm`

SYNTHETIC BENCHMARK. 1500 sessions, 9 classes, 5 stratified 70/15/15 splits.

Image encoder: `openai/clip-vit-base-patch32` · Text encoder: `sentence-transformers/all-MiniLM-L6-v2`

## Main results (mean ± std over splits)

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Majority class | 0.115 ± 0.002 | 0.023 ± 0.000 |
| Image only | 0.747 ± 0.018 | 0.744 ± 0.017 |
| Text only | 0.878 ± 0.015 | 0.877 ± 0.014 |
| Early fusion (concat) | 0.910 ± 0.013 | 0.909 ± 0.013 |
| Late fusion (prob. avg) | 0.915 ± 0.016 | 0.914 ± 0.016 |
| MLP fusion | 0.908 ± 0.007 | 0.907 ± 0.006 |

Best fusion (**Late fusion (prob. avg)**) minus best single modality (**Text only**): Δ macro-F1 = +0.037 ± 0.018; fusion higher in 5/5 splits.

McNemar exact test, each fusion model vs the better single modality on that split's test set (~225 sessions per test set, so small gaps are not significant):

| Split | Fusion model | Compared with | Fusion right only | Single right only | p |
|---|---|---|---|---|---|
| 0 | Early fusion (concat) | Text only | 16 | 9 | 0.23 |
| 0 | Late fusion (prob. avg) | Text only | 13 | 2 | 0.00739 |
| 1 | Early fusion (concat) | Text only | 13 | 2 | 0.00739 |
| 1 | Late fusion (prob. avg) | Text only | 10 | 0 | 0.00195 |
| 2 | Early fusion (concat) | Text only | 11 | 6 | 0.332 |
| 2 | Late fusion (prob. avg) | Text only | 4 | 2 | 0.688 |
| 3 | Early fusion (concat) | Text only | 13 | 4 | 0.049 |
| 3 | Late fusion (prob. avg) | Text only | 13 | 0 | 0.000244 |
| 4 | Early fusion (concat) | Text only | 13 | 9 | 0.523 |
| 4 | Late fusion (prob. avg) | Text only | 9 | 4 | 0.267 |

## Noise-slice ablation (accuracy, pooled test sets, clean labels only)

Which modality still carries the drop-off cue for that session (flags saved by generate_data.py).

| Slice | n | Majority class | Image only | Text only | Early fusion (concat) | Late fusion (prob. avg) | MLP fusion |
|---|---|---|---|---|---|---|---|
| both cues present | 582 | 0.096 | 0.990 | 0.983 | 0.998 | 0.997 | 1.000 |
| image cue missing | 303 | 0.116 | 0.373 | 0.967 | 0.911 | 0.970 | 0.908 |
| text cue missing | 131 | 0.130 | 0.985 | 0.649 | 0.969 | 0.908 | 0.962 |
| both cues missing | 73 | 0.151 | 0.301 | 0.479 | 0.548 | 0.466 | 0.534 |
| label flipped (annotation noise) | 36 | 0.278 | 0.000 | 0.083 | 0.000 | 0.056 | 0.000 |

## Per-class F1 (mean over splits)

| Class | Image only | Text only | Early fusion | Late fusion | MLP fusion |
|---|---|---|---|---|---|
| doc_upload_confusion | 0.793 | 0.894 | 0.941 | 0.949 | 0.955 |
| fee_shown_late | 0.784 | 0.913 | 0.912 | 0.927 | 0.919 |
| form_validation_error | 0.759 | 0.916 | 0.922 | 0.917 | 0.911 |
| ineligible_rejection | 0.733 | 0.813 | 0.896 | 0.869 | 0.884 |
| otp_failure | 0.778 | 0.944 | 0.946 | 0.946 | 0.937 |
| privacy_consent_concern | 0.692 | 0.940 | 0.940 | 0.944 | 0.933 |
| rate_too_high | 0.701 | 0.835 | 0.900 | 0.884 | 0.900 |
| session_timeout | 0.737 | 0.809 | 0.881 | 0.906 | 0.875 |
| slow_page | 0.720 | 0.828 | 0.844 | 0.885 | 0.852 |

## Selected hyper-parameters (on validation)

```
 split  image_only  text_only  early_fusion  late_fusion                             mlp_fusion
     0       0.010      0.003           0.3          0.3 hidden=256, alpha=1e-2, early stopping
     1       0.030      0.003           1.0          0.2 hidden=256, alpha=1e-2, early stopping
     2       0.100      0.010           0.3          0.3 hidden=256, alpha=1e-2, early stopping
     3       0.010      0.003           1.0          0.3 hidden=256, alpha=1e-2, early stopping
     4       0.003      0.010           0.3          0.5 hidden=256, alpha=1e-2, early stopping
```

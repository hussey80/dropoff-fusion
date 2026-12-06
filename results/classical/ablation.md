# Ablation — `classical`

SYNTHETIC BENCHMARK. 1500 sessions, 9 classes, 5 stratified 70/15/15 splits.

Image encoder: `HOG(9x16x16)+HSV-hist` · Text encoder: `HashingVectorizer(1-2gram,4096)`

## Main results (mean ± std over splits)

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Majority class | 0.115 ± 0.002 | 0.023 ± 0.000 |
| Image only | 0.753 ± 0.021 | 0.750 ± 0.020 |
| Text only | 0.860 ± 0.015 | 0.858 ± 0.016 |
| Early fusion (concat) | 0.892 ± 0.017 | 0.891 ± 0.016 |
| Late fusion (prob. avg) | 0.916 ± 0.010 | 0.916 ± 0.010 |
| MLP fusion | 0.876 ± 0.027 | 0.875 ± 0.027 |

Best fusion (**Late fusion (prob. avg)**) minus best single modality (**Text only**): Δ macro-F1 = +0.058 ± 0.012; fusion higher in 5/5 splits.

McNemar exact test, each fusion model vs the better single modality on that split's test set (~225 sessions per test set, so small gaps are not significant):

| Split | Fusion model | Compared with | Fusion right only | Single right only | p |
|---|---|---|---|---|---|
| 0 | Early fusion (concat) | Text only | 27 | 14 | 0.0596 |
| 0 | Late fusion (prob. avg) | Text only | 20 | 3 | 0.000488 |
| 1 | Early fusion (concat) | Text only | 15 | 11 | 0.557 |
| 1 | Late fusion (prob. avg) | Text only | 12 | 1 | 0.00342 |
| 2 | Early fusion (concat) | Text only | 16 | 9 | 0.23 |
| 2 | Late fusion (prob. avg) | Text only | 15 | 3 | 0.00754 |
| 3 | Early fusion (concat) | Text only | 19 | 8 | 0.0522 |
| 3 | Late fusion (prob. avg) | Text only | 16 | 2 | 0.00131 |
| 4 | Early fusion (concat) | Text only | 16 | 15 | 1 |
| 4 | Late fusion (prob. avg) | Text only | 16 | 6 | 0.0525 |

## Noise-slice ablation (accuracy, pooled test sets, clean labels only)

Which modality still carries the drop-off cue for that session (flags saved by generate_data.py).

| Slice | n | Majority class | Image only | Text only | Early fusion (concat) | Late fusion (prob. avg) | MLP fusion |
|---|---|---|---|---|---|---|---|
| both cues present | 582 | 0.096 | 0.983 | 0.974 | 0.998 | 0.998 | 0.991 |
| image cue missing | 303 | 0.116 | 0.393 | 0.990 | 0.868 | 0.977 | 0.848 |
| text cue missing | 131 | 0.130 | 0.992 | 0.519 | 0.992 | 0.954 | 0.969 |
| both cues missing | 73 | 0.151 | 0.356 | 0.397 | 0.397 | 0.397 | 0.342 |
| label flipped (annotation noise) | 36 | 0.278 | 0.000 | 0.083 | 0.000 | 0.000 | 0.000 |

## Per-class F1 (mean over splits)

| Class | Image only | Text only | Early fusion | Late fusion | MLP fusion |
|---|---|---|---|---|---|
| doc_upload_confusion | 0.831 | 0.874 | 0.927 | 0.951 | 0.940 |
| fee_shown_late | 0.796 | 0.893 | 0.899 | 0.907 | 0.887 |
| form_validation_error | 0.734 | 0.902 | 0.900 | 0.918 | 0.873 |
| ineligible_rejection | 0.750 | 0.832 | 0.886 | 0.909 | 0.851 |
| otp_failure | 0.761 | 0.878 | 0.870 | 0.938 | 0.871 |
| privacy_consent_concern | 0.754 | 0.950 | 0.946 | 0.958 | 0.921 |
| rate_too_high | 0.682 | 0.869 | 0.878 | 0.889 | 0.898 |
| session_timeout | 0.744 | 0.747 | 0.854 | 0.874 | 0.812 |
| slow_page | 0.696 | 0.781 | 0.857 | 0.902 | 0.822 |

## Selected hyper-parameters (on validation)

```
 split  image_only  text_only  early_fusion  late_fusion                             mlp_fusion
     0       0.003      0.300           1.0          0.5 hidden=256, alpha=1e-2, early stopping
     1       0.003      0.300           1.0          0.4 hidden=256, alpha=1e-2, early stopping
     2       0.003      0.003           1.0          0.3 hidden=256, alpha=1e-2, early stopping
     3       0.003      0.100           1.0          0.5 hidden=256, alpha=1e-2, early stopping
     4       0.003      0.003           1.0          0.4 hidden=256, alpha=1e-2, early stopping
```

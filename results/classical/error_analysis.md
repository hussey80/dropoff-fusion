# Error analysis — Early fusion (concat) (`classical`)

122 errors out of 1125 pooled test predictions (10.8%).

## Most frequent confusions (true → predicted)

| True | Predicted | Count |
|---|---|---|
| session_timeout | otp_failure | 11 |
| form_validation_error | otp_failure | 10 |
| fee_shown_late | rate_too_high | 9 |
| ineligible_rejection | rate_too_high | 7 |
| slow_page | ineligible_rejection | 5 |
| slow_page | doc_upload_confusion | 5 |
| session_timeout | doc_upload_confusion | 5 |
| rate_too_high | ineligible_rejection | 5 |

## What the errors have in common

| Condition | Share of errors | Share of all test rows |
|---|---|---|
| label flipped (annotation noise) | 29.5% | 3.2% |
| image cue missing (early screenshot or hidden) | 80.3% | 34.7% |
| text cue missing (tracking loss) | 45.1% | 19.0% |
| both cues missing | 37.7% | 6.7% |
| visual decoy present | 9.0% | 9.6% |
| text decoy present | 10.7% | 13.2% |

Errors where **both cues were present and the label is clean**: 1 (0.8% of errors). These are genuine model failures rather than unrecoverable noise; examples below.

## Examples (both cues present, clean label)

- `s00319` true **slow_page** → pred **rate_too_high** · screen `offer` · decoys img=`rate_too_high` txt=`-`  
  last events: `t+277.8s screen_view step=offer | t+281.0s perf_load step=offer ms=541 | t+281.6s screen_render step=offer ms=17424 | t+282.1s spinner_shown | t+304.1s network type=wifi_weak | t+312.8s app_close`

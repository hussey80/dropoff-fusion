# Error analysis — Early fusion (concat) (`clip_minilm`)

101 errors out of 1125 pooled test predictions (9.0%).

## Most frequent confusions (true → predicted)

| True | Predicted | Count |
|---|---|---|
| rate_too_high | ineligible_rejection | 7 |
| slow_page | fee_shown_late | 6 |
| slow_page | doc_upload_confusion | 4 |
| session_timeout | ineligible_rejection | 4 |
| otp_failure | slow_page | 4 |
| ineligible_rejection | privacy_consent_concern | 4 |
| form_validation_error | session_timeout | 4 |
| fee_shown_late | slow_page | 4 |

## What the errors have in common

| Condition | Share of errors | Share of all test rows |
|---|---|---|
| label flipped (annotation noise) | 35.6% | 3.2% |
| image cue missing (early screenshot or hidden) | 73.3% | 34.7% |
| text cue missing (tracking loss) | 46.5% | 19.0% |
| both cues missing | 34.7% | 6.7% |
| visual decoy present | 8.9% | 9.6% |
| text decoy present | 11.9% | 13.2% |

Errors where **both cues were present and the label is clean**: 1 (1.0% of errors). These are genuine model failures rather than unrecoverable noise; examples below.

## Examples (both cues present, clean label)

- `s01132` true **session_timeout** → pred **rate_too_high** · screen `offer` · decoys img=`form_validation_error` txt=`-`  
  last events: `t+258.3s btn_next_click | t+258.9s view_screen step=offer | t+279.8s screen_render step=offer ms=300 | t+286.9s app_background | t+1942.0s session_timeout reason=inactivity | t+1946.8s session_end`

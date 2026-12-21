# Held-out evaluation

Data: 94 matches, 7594 rallies, 79410 strokes; test = 19 unseen matches.

## Rally-win model (P(A wins the rally | state, shot, target))

| model | AUC | Brier | log-loss | ECE |
|---|---|---|---|---|
| base rate | 0.500 | 0.2499 | 0.6930 | 0.0006 |
| logistic regression | 0.536 | 0.2484 | 0.6900 | 0.0057 |
| LightGBM, state only (no action) | 0.515 | 0.2497 | 0.6925 | 0.0006 |
| LightGBM, state + action | 0.606 | 0.2304 | 0.6434 | 0.0100 |
| LightGBM + isotonic (used) | 0.604 | 0.2302 | 0.6430 | 0.0039 |
|   ...on non-final strokes only | 0.522 | 0.2509 | 0.6965 | 0.0107 |

## Exchange-outcome model (next 2 strokes: win / lose / continue)

log-loss 0.397 vs 0.603 (table baseline) vs 0.623 (marginal); AUC win-outright 0.728, lose-exchange 0.901

## Multiclass models (top-1 / top-3 accuracy, log-loss)

| task | model | top-1 | top-3 | log-loss |
|---|---|---|---|---|
| return shot type | lightgbm | 0.558 | 0.946 | 1.045 |
| return shot type | baseline_marginal | 0.303 | 0.584 | 1.961 |
| return shot type | baseline_given_A_shot_type | 0.429 | 0.875 | 1.340 |
| return zone | lightgbm | 0.504 | 0.881 | 1.242 |
| return zone | baseline_marginal | 0.169 | 0.481 | 2.085 |
| return zone | baseline_given_return_type | 0.377 | 0.849 | 1.412 |
| pro shot choice | lightgbm | 0.524 | 0.953 | 1.082 |
| pro shot choice | baseline_marginal | 0.340 | 0.651 | 1.816 |
| pro shot choice | baseline_given_prev_shot | 0.461 | 0.921 | 1.201 |

## Skill model (weakly supervised - see README)

Synthetic held-out accuracy 0.538 (within one level 0.924); real held-out pro frames rated: beginner 0.02, intermediate 0.05, advanced 0.20, professional 0.73

## Scenario sanity checks

- **B pulled to the front-right, A in the rear court** -> Smash to mid-left (P(win rally) 0.81, position value 0.65); likely return: Net shot to A's front-left; Continue the attack
- **B stuck deep rear-left, A at the net** -> Net kill (rush) to mid-centre (P(win rally) 0.80, position value 0.64); likely return: Net shot to A's front-centre; Continue the attack
- **B on base, A mid-court after a lift** -> Smash to mid-left (P(win rally) 0.59, position value 0.55); likely return: Net shot to A's front-left; Continue the attack
- **A defending a smash deep on the right** -> Drive to rear-right (P(win rally) 0.59, position value 0.46); likely return: Clear to A's rear-right; Continue the attack

## v2 planner scenario checks (incoming shot -> intercept -> recommendation)

| scenario | contact height | recommended | P(win) | pro policy for it | B's likely reply | recover to |
|---|---|---|---|---|---|---|
| B clears to A's rear, A under it | 3.12 m | Smash to mid-right | 0.73 | 0.35 | Net shot to front-right (0.08) | (3.0, 11.5) |
| B plays a net shot, A at the net | 0.91 m | Lift / lob to rear-left | 0.62 | 0.52 | Smash to mid-left (0.27) | (2.9, 10.1) |
| B smashes at A's body | 0.72 m | Net shot to front-left | 0.54 | 0.83 | Lift / lob to rear-left (0.31) | (2.3, 9.7) |
| B lifts deep to A's right | 2.91 m | Drop to front-left | 0.56 | 0.61 | Net shot to front-left (0.28) | (3.9, 11.8) |
| B drops tight, A rushes in | 0.97 m | Net shot to front-left | 0.55 | 0.87 | Net shot to front-left (0.19) | (2.6, 8.3) |
| B drives flat down the line | 0.14 m | Lift / lob to rear-left | 0.53 | 0.41 | Smash to mid-left (0.33) | (3.3, 10.7) |
| B's clear is going long | 3.10 m | Let it go - likely OUT | 0.63 | 0.47 | Net shot to front-left (0.45) | (2.7, 12.4) |

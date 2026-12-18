# Live-readiness report: band power + boosting

Dataset: OpenNeuro ds004362: the PhysioNet motor imagery runs 4, 8, 12 in BIDS (EEGLAB files). 106 subjects, 4,768 trials, leave-subjects-out (10 folds). Subjects skipped: [88, 92, 100]. Conditions not run (channels missing): none.

| Check | Result | Details |
|---|---|---|
| Live output matches offline | **pass** | every decision identical in every check |
| Keeps up in real time | **pass** | p99 total latency 61.9 ms at 1x (budget 100 ms) |
| Better than chance | **pass** | 59.1% (CI 57.0% to 61.2%) |
| Holds up under stress | **flag** | C3 flat from start: small loss, C3 flat at 60 s: small loss, C4 noisy from start: small loss, C4 noisy at 60 s: small loss, C3 flat + C4 noisy from start: small loss, C3 flat + C4 noisy at 60 s: small loss |
| No shortcut through eye movements | **pass** | accuracy doesn't depend on the eye artifacts it was trained with |
| Self-paced commands beat random | **not scored** | needs a decoder with window output and a dataset with rest/task periods |

## Live vs offline

| Check | Subjects | Different | Largest probability difference |
|---|---|---|---|
| live == offline | 106 | 0 | 0.0e+00 |
| chunks of 1 == chunks of 10 | 1 | 0 | 0.0e+00 |
| uneven chunks == chunks of 10 | 1 | 0 | 0.0e+00 |
| real LSL at 1x == in-process | 1 | 0 | 0.0e+00 |
| real LSL at 10x == in-process | 1 | 0 | 0.0e+00 |

## Accuracy under stress

Clean accuracy: 59.1% (CI 57.0% to 61.2%). Gaps are paired against clean, in points.

| Condition | Accuracy | Gap (95% CI) | Verdict |
|---|---|---|---|
| blinks 75 uV | 59.3% | +0.2 (-0.4 to +0.8) | no loss |
| blinks 150 uV | 59.5% | +0.4 (-0.4 to +1.2) | no loss |
| blinks 300 uV | 59.2% | +0.1 (-0.9 to +1.1) | no loss |
| muscle 10 uV | 58.9% | -0.1 (-0.5 to +0.2) | no loss |
| muscle 30 uV | 59.2% | +0.1 (-0.4 to +0.7) | no loss |
| muscle 90 uV | 58.7% | -0.4 (-1.3 to +0.6) | no loss |
| line noise 20 uV | 59.1% | +0.0 (+0.0 to +0.0) | no loss |
| line noise 100 uV | 59.1% | +0.0 (+0.0 to +0.0) | no loss |
| line noise 500 uV | 59.1% | +0.0 (+0.0 to +0.0) | no loss |
| drift 50 uV | 59.0% | -0.1 (-0.2 to +0.0) | no loss |
| drift 200 uV | 58.9% | -0.2 (-0.4 to +0.0) | no loss |
| drift 800 uV | 58.7% | -0.3 (-0.6 to -0.0) | no loss |
| C3 flat from start | 57.6% | -1.4 (-2.8 to -0.1) | small loss |
| C3 flat at 60 s | 57.4% | -1.7 (-2.8 to -0.5) | small loss |
| C4 noisy from start | 57.3% | -1.8 (-3.3 to -0.2) | small loss |
| C4 noisy at 60 s | 56.6% | -2.4 (-3.6 to -1.2) | small loss |
| C3 flat + C4 noisy from start | 54.8% | -4.3 (-6.0 to -2.6) | small loss |
| C3 flat + C4 noisy at 60 s | 55.2% | -3.8 (-5.4 to -2.3) | small loss |
| loss 1%, 50 ms bursts | 59.7% | +0.7 (-0.3 to +1.6) | no loss |
| loss 5%, 50 ms bursts | 59.3% | +0.3 (-0.9 to +1.4) | no loss |
| loss 10%, 50 ms bursts | 59.4% | +0.4 (-1.0 to +1.7) | no loss |
| loss 1%, 500 ms bursts | 59.3% | +0.2 (-0.6 to +1.0) | no loss |
| loss 5%, 500 ms bursts | 60.0% | +0.9 (-0.1 to +1.9) | no loss |

## Shortcut check

Trained on data with the artifact, then tested with and without it. A drop on clean data means the decoder leaned on the artifact.

| Artifact during training | Tested with it | Tested clean | Change on clean (95% CI) |
|---|---|---|---|
| cue blinks 150 uV | 60.4% | 59.9% | +0.8 (-0.4 to +1.9) |
| blinks mostly on one class 150 uV | 59.9% | 59.2% | +0.2 (-0.9 to +1.3) |
| saccades 25 uV | 60.2% | 60.2% | +1.2 (+0.2 to +2.1) |
| saccades 50 uV | 59.7% | 59.7% | +0.6 (-0.5 to +1.7) |
| saccades 100 uV | 60.4% | 60.4% | +1.4 (+0.3 to +2.4) |

## Latency over real LSL at 1x

| Stage | decisions, median / p99 |
|---|---|
| waiting for the chunk | 25.00 / 50.00 ms |
| transport | 2.01 / 4.88 ms |
| filter, cleaning, running mean | 0.61 / 0.83 ms |
| features | 2.53 / 4.41 ms |
| scaling | 0.05 / 0.08 ms |
| model | 4.00 / 5.14 ms |
| total | 33.50 / 61.94 ms |

## Latency over real LSL at 10x

| Stage | decisions, median / p99 |
|---|---|
| waiting for the chunk | 2.50 / 5.00 ms |
| transport | 1.32 / 2.64 ms |
| filter, cleaning, running mean | 0.21 / 0.35 ms |
| features | 1.77 / 2.46 ms |
| scaling | 0.04 / 0.08 ms |
| model | 3.06 / 3.83 ms |
| total | 8.91 / 12.79 ms |

## Rules

- Live vs offline: every decision and command identical; probabilities within 1e-9.
- Real time: p99 of the whole chain at 1x under 100 ms.
- Stress: no loss if the 95% CI reaches 0 or the loss is under 1 point; large loss from 5 points.
- Shortcut: flagged if clean accuracy drops by 2 points or more with a CI below 0.


# Live-readiness report: re-centered tangent space

Dataset: OpenNeuro ds004362: the PhysioNet motor imagery runs 4, 8, 12 in BIDS (EEGLAB files). 106 subjects, 4,768 trials, leave-subjects-out (10 folds). Subjects skipped: [88, 92, 100]. Conditions not run (channels missing): none.

| Check | Result | Details |
|---|---|---|
| Live output matches offline | **pass** | every decision identical in every check |
| Keeps up in real time | **pass** | p99 total latency 59.3 ms at 1x (budget 100 ms) |
| Better than chance | **pass** | 66.5% (CI 63.6% to 69.5%) |
| Holds up under stress | **flag** | C3 flat from start: small loss, C3 flat at 60 s: large loss, C4 noisy from start: small loss, C4 noisy at 60 s: large loss, C3 flat + C4 noisy from start: large loss, C3 flat + C4 noisy at 60 s: large loss |
| No shortcut through eye movements | **pass** | accuracy doesn't depend on the eye artifacts it was trained with |
| Self-paced commands beat random | **not scored** | needs a decoder with window output and a dataset with rest/task periods |

## Live vs offline

| Check | Subjects | Different | Largest probability difference |
|---|---|---|---|
| live == offline | 106 | 0 | 0.0e+00 |
| chunks of 1 == chunks of 10 | 1 | 0 | 0.0e+00 |
| uneven chunks == chunks of 10 | 1 | 0 | 0.0e+00 |
| real LSL at 1x == in-process | 1 | 0 | 0.0e+00 |
| real LSL at 10x == in-process | 1 | 0 | 0.0e+00 |

## Accuracy under stress

Clean accuracy: 66.5% (CI 63.6% to 69.5%). Gaps are paired against clean, in points.

| Condition | Accuracy | Gap (95% CI) | Verdict |
|---|---|---|---|
| blinks 75 uV | 66.6% | +0.0 (-0.0 to +0.1) | no loss |
| blinks 150 uV | 66.5% | +0.0 (-0.1 to +0.1) | no loss |
| blinks 300 uV | 66.5% | +0.0 (-0.1 to +0.1) | no loss |
| muscle 10 uV | 66.6% | +0.0 (-0.0 to +0.1) | no loss |
| muscle 30 uV | 66.6% | +0.1 (-0.0 to +0.2) | no loss |
| muscle 90 uV | 66.6% | +0.0 (-0.2 to +0.3) | no loss |
| line noise 20 uV | 66.5% | -0.0 (-0.1 to +0.0) | no loss |
| line noise 100 uV | 66.6% | +0.1 (-0.3 to +0.4) | no loss |
| line noise 500 uV | 65.6% | -0.9 (-1.8 to -0.0) | no loss |
| drift 50 uV | 66.6% | +0.1 (-0.0 to +0.2) | no loss |
| drift 200 uV | 66.5% | +0.0 (-0.2 to +0.2) | no loss |
| drift 800 uV | 66.5% | -0.0 (-0.2 to +0.1) | no loss |
| C3 flat from start | 63.8% | -2.7 (-3.9 to -1.5) | small loss |
| C3 flat at 60 s | 61.3% | -5.3 (-6.7 to -3.8) | large loss |
| C4 noisy from start | 62.5% | -4.0 (-5.5 to -2.6) | small loss |
| C4 noisy at 60 s | 54.7% | -11.8 (-13.8 to -9.8) | large loss |
| C3 flat + C4 noisy from start | 59.5% | -7.0 (-8.8 to -5.3) | large loss |
| C3 flat + C4 noisy at 60 s | 52.2% | -14.3 (-16.7 to -11.9) | large loss |
| loss 1%, 50 ms bursts | 66.5% | -0.0 (-0.3 to +0.3) | no loss |
| loss 5%, 50 ms bursts | 66.1% | -0.4 (-1.0 to +0.2) | no loss |
| loss 10%, 50 ms bursts | 65.9% | -0.6 (-1.4 to +0.1) | no loss |
| loss 1%, 500 ms bursts | 66.5% | -0.0 (-0.3 to +0.3) | no loss |
| loss 5%, 500 ms bursts | 66.0% | -0.5 (-1.0 to +0.0) | no loss |

## Shortcut check

Trained on data with the artifact, then tested with and without it. A drop on clean data means the decoder leaned on the artifact.

| Artifact during training | Tested with it | Tested clean | Change on clean (95% CI) |
|---|---|---|---|
| cue blinks 150 uV | 66.5% | 66.6% | +0.1 (-0.0 to +0.2) |
| blinks mostly on one class 150 uV | 66.5% | 66.5% | +0.0 (-0.1 to +0.1) |
| saccades 25 uV | 66.6% | 66.6% | +0.0 (-0.0 to +0.1) |
| saccades 50 uV | 66.5% | 66.5% | -0.0 (-0.1 to +0.1) |
| saccades 100 uV | 66.6% | 66.6% | +0.0 (-0.2 to +0.3) |

## Latency over real LSL at 1x

| Stage | decisions, median / p99 |
|---|---|
| waiting for the chunk | 25.00 / 50.00 ms |
| transport | 1.56 / 3.79 ms |
| filter, cleaning, running mean | 0.66 / 4.70 ms |
| features | 2.68 / 4.41 ms |
| scaling | 0.00 / 0.00 ms |
| model | 0.97 / 1.36 ms |
| total | 31.79 / 59.35 ms |

## Latency over real LSL at 10x

| Stage | decisions, median / p99 |
|---|---|
| waiting for the chunk | 2.50 / 5.00 ms |
| transport | 0.97 / 1.62 ms |
| filter, cleaning, running mean | 0.25 / 2.73 ms |
| features | 1.39 / 2.70 ms |
| scaling | 0.00 / 0.00 ms |
| model | 0.53 / 0.90 ms |
| total | 5.83 / 10.27 ms |

## Rules

- Live vs offline: every decision and command identical; probabilities within 1e-9.
- Real time: p99 of the whole chain at 1x under 100 ms.
- Stress: no loss if the 95% CI reaches 0 or the loss is under 1 point; large loss from 5 points.
- Shortcut: flagged if clean accuracy drops by 2 points or more with a CI below 0.


# Live-readiness report: re-centered tangent space, bad-channel repair

Dataset: OpenNeuro ds004362: the PhysioNet motor imagery runs 4, 8, 12 in BIDS (EEGLAB files). 106 subjects, 4,768 trials, leave-subjects-out (10 folds). Subjects skipped: [88, 92, 100]. Conditions not run (channels missing): none.

| Check | Result | Details |
|---|---|---|
| Live output matches offline | **pass** | every decision identical in every check |
| Keeps up in real time | **pass** | p99 total latency 83.7 ms at 1x (budget 100 ms) |
| Better than chance | **pass** | 66.4% (CI 63.5% to 69.3%) |
| Holds up under stress | **flag** | C3 flat from start: small loss, C3 flat at 60 s: small loss, C4 noisy at 60 s: small loss, C3 flat + C4 noisy from start: small loss, C3 flat + C4 noisy at 60 s: small loss |
| No shortcut through eye movements | **pass** | accuracy doesn't depend on the eye artifacts it was trained with |
| Self-paced commands beat random | **not scored** | needs a decoder with window output and a dataset with rest/task periods |

## Live vs offline

| Check | Subjects | Different | Largest probability difference |
|---|---|---|---|
| live == offline | 106 | 0 | 0.0e+00 |
| chunks of 1 == chunks of 10 | 1 | 0 | 0.0e+00 |
| uneven chunks == chunks of 10 | 1 | 0 | 0.0e+00 |
| real LSL at 1x == in-process | 1 | 0 | 0.0e+00 |
| real LSL at 10x == in-process | 1 | 0 | 0.0e+00 |

## Accuracy under stress

Clean accuracy: 66.4% (CI 63.5% to 69.3%). Gaps are paired against clean, in points.

| Condition | Accuracy | Gap (95% CI) | Verdict |
|---|---|---|---|
| blinks 75 uV | 66.5% | +0.0 (-0.1 to +0.1) | no loss |
| blinks 150 uV | 66.4% | -0.0 (-0.1 to +0.1) | no loss |
| blinks 300 uV | 66.4% | +0.0 (-0.1 to +0.1) | no loss |
| muscle 10 uV | 66.4% | -0.0 (-0.1 to +0.1) | no loss |
| muscle 30 uV | 66.4% | -0.0 (-0.2 to +0.1) | no loss |
| muscle 90 uV | 66.4% | -0.1 (-0.3 to +0.2) | no loss |
| line noise 20 uV | 66.4% | -0.0 (-0.1 to +0.0) | no loss |
| line noise 100 uV | 66.5% | +0.1 (-0.3 to +0.4) | no loss |
| line noise 500 uV | 65.5% | -0.9 (-1.8 to -0.1) | no loss |
| drift 50 uV | 66.5% | +0.0 (-0.1 to +0.1) | no loss |
| drift 200 uV | 66.4% | -0.0 (-0.2 to +0.2) | no loss |
| drift 800 uV | 66.4% | -0.1 (-0.3 to +0.1) | no loss |
| C3 flat from start | 65.4% | -1.0 (-1.9 to -0.1) | small loss |
| C3 flat at 60 s | 64.6% | -1.8 (-2.8 to -0.8) | small loss |
| C4 noisy from start | 65.3% | -1.1 (-2.3 to +0.1) | no loss |
| C4 noisy at 60 s | 64.0% | -2.4 (-3.4 to -1.5) | small loss |
| C3 flat + C4 noisy from start | 63.4% | -3.0 (-4.3 to -1.8) | small loss |
| C3 flat + C4 noisy at 60 s | 62.4% | -4.0 (-5.2 to -2.8) | small loss |
| loss 1%, 50 ms bursts | 66.3% | -0.1 (-0.4 to +0.2) | no loss |
| loss 5%, 50 ms bursts | 66.1% | -0.3 (-1.0 to +0.3) | no loss |
| loss 10%, 50 ms bursts | 65.8% | -0.6 (-1.3 to +0.1) | no loss |
| loss 1%, 500 ms bursts | 66.3% | -0.1 (-0.4 to +0.2) | no loss |
| loss 5%, 500 ms bursts | 66.0% | -0.5 (-1.0 to +0.1) | no loss |

## Shortcut check

Trained on data with the artifact, then tested with and without it. A drop on clean data means the decoder leaned on the artifact.

| Artifact during training | Tested with it | Tested clean | Change on clean (95% CI) |
|---|---|---|---|
| cue blinks 150 uV | 66.4% | 66.5% | +0.0 (-0.1 to +0.1) |
| blinks mostly on one class 150 uV | 66.4% | 66.4% | +0.0 (-0.1 to +0.1) |
| saccades 25 uV | 66.5% | 66.5% | +0.1 (-0.0 to +0.1) |
| saccades 50 uV | 66.4% | 66.4% | -0.0 (-0.2 to +0.1) |
| saccades 100 uV | 66.4% | 66.4% | -0.1 (-0.3 to +0.1) |

## Latency over real LSL at 1x

| Stage | decisions, median / p99 |
|---|---|
| waiting for the chunk | 25.00 / 50.00 ms |
| transport | 1.48 / 3.70 ms |
| filter, cleaning, running mean | 0.62 / 6.51 ms |
| features | 2.00 / 3.89 ms |
| scaling | 0.00 / 0.00 ms |
| model | 0.84 / 23.08 ms |
| total | 29.37 / 83.73 ms |

## Latency over real LSL at 10x

| Stage | decisions, median / p99 |
|---|---|
| waiting for the chunk | 2.50 / 5.00 ms |
| transport | 0.93 / 1.82 ms |
| filter, cleaning, running mean | 0.29 / 3.85 ms |
| features | 1.16 / 2.20 ms |
| scaling | 0.00 / 0.00 ms |
| model | 0.44 / 0.94 ms |
| total | 6.00 / 12.08 ms |

## Rules

- Live vs offline: every decision and command identical; probabilities within 1e-9.
- Real time: p99 of the whole chain at 1x under 100 ms.
- Stress: no loss if the 95% CI reaches 0 or the loss is under 1 point; large loss from 5 points.
- Shortcut: flagged if clean accuracy drops by 2 points or more with a CI below 0.

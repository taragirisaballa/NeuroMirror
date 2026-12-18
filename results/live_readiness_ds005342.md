# Live-readiness report: band power + boosting

Dataset: OpenNeuro ds005342: sit-to-stand and stand-to-sit motor imagery vs idle, 17-channel EEG. 32 subjects, 7,679 trials, leave-subjects-out (10 folds). Subjects skipped: none. Conditions not run (channels missing): none.

| Check | Result | Details |
|---|---|---|
| Live output matches offline | **pass** | every decision identical in every check |
| Keeps up in real time | **pass** | p99 total latency 52.9 ms at 1x (budget 100 ms) |
| Better than chance | **pass** | 75.3% (CI 72.3% to 78.3%) |
| Holds up under stress | **flag** | muscle 10 uV: small loss, muscle 30 uV: large loss, muscle 90 uV: large loss, C4 noisy from start: large loss, C4 noisy at 60 s: large loss, C3 flat + C4 noisy from start: large loss, C3 flat + C4 noisy at 60 s: large loss |
| No shortcut through eye movements | **pass** | accuracy doesn't depend on the eye artifacts it was trained with |
| Self-paced commands beat random | **not scored** | needs a decoder with window output and a dataset with rest/task periods |

## Live vs offline

| Check | Subjects | Different | Largest probability difference |
|---|---|---|---|
| live == offline | 32 | 0 | 0.0e+00 |
| chunks of 1 == chunks of 10 | 1 | 0 | 0.0e+00 |
| uneven chunks == chunks of 10 | 1 | 0 | 0.0e+00 |
| real LSL at 1x == in-process | 1 | 0 | 0.0e+00 |
| real LSL at 10x == in-process | 1 | 0 | 0.0e+00 |

## Accuracy under stress

Clean accuracy: 75.3% (CI 72.3% to 78.3%). Gaps are paired against clean, in points.

| Condition | Accuracy | Gap (95% CI) | Verdict |
|---|---|---|---|
| blinks 75 uV | 75.5% | +0.2 (-0.1 to +0.5) | no loss |
| blinks 150 uV | 75.7% | +0.4 (-0.0 to +0.8) | no loss |
| blinks 300 uV | 76.0% | +0.7 (+0.2 to +1.2) | no loss |
| muscle 10 uV | 73.1% | -2.2 (-3.2 to -1.2) | small loss |
| muscle 30 uV | 68.0% | -7.3 (-9.2 to -5.5) | large loss |
| muscle 90 uV | 63.5% | -11.8 (-13.8 to -9.7) | large loss |
| line noise 20 uV | 75.3% | +0.0 (+0.0 to +0.0) | no loss |
| line noise 100 uV | 75.3% | +0.0 (+0.0 to +0.0) | no loss |
| line noise 500 uV | 75.3% | +0.0 (+0.0 to +0.0) | no loss |
| drift 50 uV | 75.3% | +0.0 (-0.0 to +0.0) | no loss |
| drift 200 uV | 75.2% | -0.1 (-0.1 to +0.0) | no loss |
| drift 800 uV | 75.4% | +0.1 (-0.1 to +0.3) | no loss |
| C3 flat from start | 74.3% | -1.0 (-2.0 to +0.0) | no loss |
| C3 flat at 60 s | 74.5% | -0.8 (-2.0 to +0.4) | no loss |
| C4 noisy from start | 61.9% | -13.4 (-15.5 to -11.3) | large loss |
| C4 noisy at 60 s | 62.9% | -12.4 (-14.4 to -10.4) | large loss |
| C3 flat + C4 noisy from start | 61.1% | -14.2 (-16.6 to -11.7) | large loss |
| C3 flat + C4 noisy at 60 s | 61.3% | -14.0 (-16.4 to -11.6) | large loss |
| loss 1%, 50 ms bursts | 75.3% | -0.0 (-0.4 to +0.4) | no loss |
| loss 5%, 50 ms bursts | 75.3% | +0.1 (-0.4 to +0.5) | no loss |
| loss 10%, 50 ms bursts | 75.1% | -0.2 (-0.9 to +0.4) | no loss |
| loss 1%, 500 ms bursts | 75.8% | +0.5 (+0.0 to +0.9) | no loss |
| loss 5%, 500 ms bursts | 75.1% | -0.2 (-0.8 to +0.5) | no loss |

## Shortcut check

Trained on data with the artifact, then tested with and without it. A drop on clean data means the decoder leaned on the artifact.

| Artifact during training | Tested with it | Tested clean | Change on clean (95% CI) |
|---|---|---|---|
| cue blinks 150 uV | 75.9% | 75.8% | +0.5 (-0.1 to +1.1) |
| blinks mostly on one class 150 uV | 76.0% | 76.1% | +0.8 (+0.2 to +1.3) |
| saccades 25 uV | 76.0% | 76.0% | +0.7 (+0.2 to +1.2) |
| saccades 50 uV | 75.6% | 75.6% | +0.3 (-0.3 to +0.8) |
| saccades 100 uV | 76.0% | 76.0% | +0.7 (+0.0 to +1.3) |

## Latency over real LSL at 1x

| Stage | decisions, median / p99 |
|---|---|
| waiting for the chunk | 16.00 / 32.00 ms |
| transport | 1.71 / 3.61 ms |
| filter, cleaning, running mean | 0.39 / 0.67 ms |
| features | 2.93 / 11.14 ms |
| scaling | 0.05 / 0.44 ms |
| model | 3.77 / 16.27 ms |
| total | 26.12 / 52.93 ms |

## Latency over real LSL at 10x

| Stage | decisions, median / p99 |
|---|---|
| waiting for the chunk | 1.60 / 3.20 ms |
| transport | 1.07 / 2.90 ms |
| filter, cleaning, running mean | 0.13 / 0.38 ms |
| features | 1.60 / 2.67 ms |
| scaling | 0.03 / 0.06 ms |
| model | 2.61 / 4.03 ms |
| total | 7.03 / 11.55 ms |

## Rules

- Live vs offline: every decision and command identical; probabilities within 1e-9.
- Real time: p99 of the whole chain at 1x under 100 ms.
- Stress: no loss if the 95% CI reaches 0 or the loss is under 1 point; large loss from 5 points.
- Shortcut: flagged if clean accuracy drops by 2 points or more with a CI below 0.


# Live-readiness report: re-centered tangent space

Dataset: OpenNeuro ds005342: sit-to-stand and stand-to-sit motor imagery vs idle, 17-channel EEG. 32 subjects, 7,679 trials, leave-subjects-out (10 folds). Subjects skipped: none. Conditions not run (channels missing): none.

| Check | Result | Details |
|---|---|---|
| Live output matches offline | **pass** | every decision identical in every check |
| Keeps up in real time | **pass** | p99 total latency 38.9 ms at 1x (budget 100 ms) |
| Better than chance | **pass** | 76.3% (CI 72.4% to 80.1%) |
| Holds up under stress | **flag** | muscle 10 uV: small loss, muscle 30 uV: large loss, muscle 90 uV: large loss, C3 flat from start: large loss, C3 flat at 60 s: small loss, C4 noisy from start: small loss, C4 noisy at 60 s: small loss, C3 flat + C4 noisy from start: large loss, C3 flat + C4 noisy at 60 s: large loss |
| No shortcut through eye movements | **pass** | accuracy doesn't depend on the eye artifacts it was trained with |
| Self-paced commands beat random | **not scored** | needs a decoder with window output and a dataset with rest/task periods |

## Live vs offline

| Check | Subjects | Different | Largest probability difference |
|---|---|---|---|
| live == offline | 32 | 0 | 0.0e+00 |
| chunks of 1 == chunks of 10 | 1 | 0 | 0.0e+00 |
| uneven chunks == chunks of 10 | 1 | 0 | 0.0e+00 |
| real LSL at 1x == in-process | 1 | 0 | 0.0e+00 |
| real LSL at 10x == in-process | 1 | 0 | 0.0e+00 |

## Accuracy under stress

Clean accuracy: 76.3% (CI 72.4% to 80.1%). Gaps are paired against clean, in points.

| Condition | Accuracy | Gap (95% CI) | Verdict |
|---|---|---|---|
| blinks 75 uV | 76.3% | +0.0 (-0.1 to +0.1) | no loss |
| blinks 150 uV | 76.3% | +0.0 (-0.1 to +0.1) | no loss |
| blinks 300 uV | 76.3% | +0.0 (-0.1 to +0.1) | no loss |
| muscle 10 uV | 71.5% | -4.8 (-6.2 to -3.4) | small loss |
| muscle 30 uV | 66.4% | -9.9 (-12.0 to -7.8) | large loss |
| muscle 90 uV | 63.6% | -12.7 (-15.0 to -10.3) | large loss |
| line noise 20 uV | 76.2% | -0.1 (-0.4 to +0.1) | no loss |
| line noise 100 uV | 75.9% | -0.4 (-1.2 to +0.4) | no loss |
| line noise 500 uV | 75.5% | -0.8 (-1.8 to +0.3) | no loss |
| drift 50 uV | 76.3% | +0.0 (+0.0 to +0.0) | no loss |
| drift 200 uV | 76.3% | +0.0 (+0.0 to +0.0) | no loss |
| drift 800 uV | 76.2% | -0.0 (-0.1 to +0.0) | no loss |
| C3 flat from start | 71.2% | -5.1 (-6.9 to -3.3) | large loss |
| C3 flat at 60 s | 71.3% | -4.9 (-6.7 to -3.2) | small loss |
| C4 noisy from start | 73.5% | -2.8 (-4.6 to -0.9) | small loss |
| C4 noisy at 60 s | 71.8% | -4.5 (-6.4 to -2.6) | small loss |
| C3 flat + C4 noisy from start | 67.9% | -8.3 (-10.6 to -6.1) | large loss |
| C3 flat + C4 noisy at 60 s | 66.9% | -9.4 (-11.7 to -7.1) | large loss |
| loss 1%, 50 ms bursts | 76.2% | -0.1 (-0.4 to +0.3) | no loss |
| loss 5%, 50 ms bursts | 76.0% | -0.3 (-0.8 to +0.2) | no loss |
| loss 10%, 50 ms bursts | 75.9% | -0.4 (-0.9 to +0.2) | no loss |
| loss 1%, 500 ms bursts | 76.2% | -0.0 (-0.3 to +0.3) | no loss |
| loss 5%, 500 ms bursts | 75.7% | -0.6 (-1.2 to +0.1) | no loss |

## Shortcut check

Trained on data with the artifact, then tested with and without it. A drop on clean data means the decoder leaned on the artifact.

| Artifact during training | Tested with it | Tested clean | Change on clean (95% CI) |
|---|---|---|---|
| cue blinks 150 uV | 76.3% | 76.2% | -0.0 (-0.1 to +0.1) |
| blinks mostly on one class 150 uV | 76.3% | 76.3% | +0.0 (-0.1 to +0.1) |
| saccades 25 uV | 76.2% | 76.1% | -0.2 (-0.4 to +0.0) |
| saccades 50 uV | 76.0% | 76.1% | -0.2 (-0.5 to +0.1) |
| saccades 100 uV | 75.9% | 76.1% | -0.2 (-0.5 to +0.2) |

## Latency over real LSL at 1x

| Stage | decisions, median / p99 |
|---|---|
| waiting for the chunk | 16.00 / 32.00 ms |
| transport | 1.52 / 3.21 ms |
| filter, cleaning, running mean | 0.39 / 2.96 ms |
| features | 2.13 / 3.84 ms |
| scaling | 0.00 / 0.00 ms |
| model | 0.72 / 2.40 ms |
| total | 21.16 / 38.90 ms |

## Latency over real LSL at 10x

| Stage | decisions, median / p99 |
|---|---|
| waiting for the chunk | 1.60 / 3.20 ms |
| transport | 0.79 / 1.42 ms |
| filter, cleaning, running mean | 0.06 / 0.82 ms |
| features | 0.68 / 0.94 ms |
| scaling | 0.00 / 0.00 ms |
| model | 0.34 / 0.42 ms |
| total | 3.74 / 5.82 ms |

## Rules

- Live vs offline: every decision and command identical; probabilities within 1e-9.
- Real time: p99 of the whole chain at 1x under 100 ms.
- Stress: no loss if the 95% CI reaches 0 or the loss is under 1 point; large loss from 5 points.
- Shortcut: flagged if clean accuracy drops by 2 points or more with a CI below 0.


# Live-readiness report: re-centered tangent space, bad-channel repair

Dataset: OpenNeuro ds005342: sit-to-stand and stand-to-sit motor imagery vs idle, 17-channel EEG. 32 subjects, 7,679 trials, leave-subjects-out (10 folds). Subjects skipped: none. Conditions not run (channels missing): none.

| Check | Result | Details |
|---|---|---|
| Live output matches offline | **pass** | every decision identical in every check |
| Keeps up in real time | **pass** | p99 total latency 38.9 ms at 1x (budget 100 ms) |
| Better than chance | **pass** | 76.0% (CI 72.2% to 79.9%) |
| Holds up under stress | **flag** | muscle 10 uV: small loss, muscle 30 uV: large loss, muscle 90 uV: large loss, line noise 500 uV: large loss, C3 flat + C4 noisy from start: small loss, C3 flat + C4 noisy at 60 s: large loss |
| No shortcut through eye movements | **pass** | accuracy doesn't depend on the eye artifacts it was trained with |
| Self-paced commands beat random | **not scored** | needs a decoder with window output and a dataset with rest/task periods |

## Live vs offline

| Check | Subjects | Different | Largest probability difference |
|---|---|---|---|
| live == offline | 32 | 0 | 0.0e+00 |
| chunks of 1 == chunks of 10 | 1 | 0 | 0.0e+00 |
| uneven chunks == chunks of 10 | 1 | 0 | 0.0e+00 |
| real LSL at 1x == in-process | 1 | 0 | 0.0e+00 |
| real LSL at 10x == in-process | 1 | 0 | 0.0e+00 |

## Accuracy under stress

Clean accuracy: 76.0% (CI 72.2% to 79.9%). Gaps are paired against clean, in points.

| Condition | Accuracy | Gap (95% CI) | Verdict |
|---|---|---|---|
| blinks 75 uV | 76.1% | +0.0 (-0.0 to +0.1) | no loss |
| blinks 150 uV | 76.1% | +0.1 (-0.0 to +0.1) | no loss |
| blinks 300 uV | 76.1% | +0.1 (-0.0 to +0.2) | no loss |
| muscle 10 uV | 71.4% | -4.7 (-6.0 to -3.3) | small loss |
| muscle 30 uV | 67.2% | -8.9 (-10.7 to -7.0) | large loss |
| muscle 90 uV | 65.6% | -10.5 (-12.4 to -8.5) | large loss |
| line noise 20 uV | 75.8% | -0.3 (-0.6 to +0.1) | no loss |
| line noise 100 uV | 75.1% | -0.9 (-2.4 to +0.5) | no loss |
| line noise 500 uV | 61.7% | -14.3 (-18.0 to -10.6) | large loss |
| drift 50 uV | 76.0% | +0.0 (+0.0 to +0.0) | no loss |
| drift 200 uV | 76.0% | +0.0 (-0.0 to +0.0) | no loss |
| drift 800 uV | 76.0% | +0.0 (-0.0 to +0.0) | no loss |
| C3 flat from start | 75.0% | -1.0 (-2.6 to +0.6) | no loss |
| C3 flat at 60 s | 74.6% | -1.4 (-3.0 to +0.2) | no loss |
| C4 noisy from start | 75.3% | -0.7 (-1.9 to +0.6) | no loss |
| C4 noisy at 60 s | 75.1% | -0.9 (-2.2 to +0.4) | no loss |
| C3 flat + C4 noisy from start | 71.2% | -4.9 (-7.0 to -2.8) | small loss |
| C3 flat + C4 noisy at 60 s | 70.5% | -5.5 (-7.7 to -3.4) | large loss |
| loss 1%, 50 ms bursts | 76.0% | -0.0 (-0.4 to +0.3) | no loss |
| loss 5%, 50 ms bursts | 75.7% | -0.3 (-0.7 to +0.2) | no loss |
| loss 10%, 50 ms bursts | 75.7% | -0.3 (-0.8 to +0.3) | no loss |
| loss 1%, 500 ms bursts | 76.1% | +0.0 (-0.3 to +0.3) | no loss |
| loss 5%, 500 ms bursts | 75.5% | -0.5 (-1.1 to +0.2) | no loss |

## Shortcut check

Trained on data with the artifact, then tested with and without it. A drop on clean data means the decoder leaned on the artifact.

| Artifact during training | Tested with it | Tested clean | Change on clean (95% CI) |
|---|---|---|---|
| cue blinks 150 uV | 76.1% | 76.0% | +0.0 (-0.1 to +0.1) |
| blinks mostly on one class 150 uV | 76.1% | 76.1% | +0.1 (-0.0 to +0.2) |
| saccades 25 uV | 76.1% | 75.9% | -0.1 (-0.3 to +0.1) |
| saccades 50 uV | 75.9% | 75.9% | -0.1 (-0.4 to +0.2) |
| saccades 100 uV | 75.7% | 75.9% | -0.1 (-0.5 to +0.2) |

## Latency over real LSL at 1x

| Stage | decisions, median / p99 |
|---|---|
| waiting for the chunk | 16.00 / 32.00 ms |
| transport | 1.55 / 3.05 ms |
| filter, cleaning, running mean | 0.39 / 3.98 ms |
| features | 2.08 / 2.95 ms |
| scaling | 0.00 / 0.00 ms |
| model | 0.72 / 1.11 ms |
| total | 21.39 / 38.88 ms |

## Latency over real LSL at 10x

| Stage | decisions, median / p99 |
|---|---|
| waiting for the chunk | 1.60 / 3.20 ms |
| transport | 0.83 / 1.39 ms |
| filter, cleaning, running mean | 0.07 / 1.04 ms |
| features | 0.62 / 1.13 ms |
| scaling | 0.00 / 0.00 ms |
| model | 0.33 / 0.54 ms |
| total | 3.65 / 6.08 ms |

## Rules

- Live vs offline: every decision and command identical; probabilities within 1e-9.
- Real time: p99 of the whole chain at 1x under 100 ms.
- Stress: no loss if the 95% CI reaches 0 or the loss is under 1 point; large loss from 5 points.
- Shortcut: flagged if clean accuracy drops by 2 points or more with a CI below 0.

# Live-readiness report: band power + boosting

Dataset: OpenNeuro ds003810: hand motor imagery vs rest, 15-channel low-cost EEG (runs 1-4). 10 subjects, 1,590 trials, leave-subjects-out (10 folds). Subjects skipped: none. Conditions not run (channels missing): none.

| Check | Result | Details |
|---|---|---|
| Live output matches offline | **pass** | every decision identical in every check |
| Keeps up in real time | **pass** | p99 total latency 79.6 ms at 1x (budget 100 ms) |
| Better than chance | **pass** | 56.5% (CI 52.7% to 60.3%) |
| Holds up under stress | **flag** | loss 5%, 500 ms bursts: small loss |
| No shortcut through eye movements | **pass** | accuracy doesn't depend on the eye artifacts it was trained with |
| Self-paced commands beat random | **not scored** | needs a decoder with window output and a dataset with rest/task periods |

## Live vs offline

| Check | Subjects | Different | Largest probability difference |
|---|---|---|---|
| live == offline | 10 | 0 | 0.0e+00 |
| chunks of 1 == chunks of 10 | 1 | 0 | 0.0e+00 |
| uneven chunks == chunks of 10 | 1 | 0 | 0.0e+00 |
| real LSL at 1x == in-process | 1 | 0 | 0.0e+00 |
| real LSL at 10x == in-process | 1 | 0 | 0.0e+00 |

## Accuracy under stress

Clean accuracy: 56.5% (CI 52.7% to 60.3%). Gaps are paired against clean, in points.

| Condition | Accuracy | Gap (95% CI) | Verdict |
|---|---|---|---|
| blinks 75 uV | 56.9% | +0.4 (-0.6 to +1.4) | no loss |
| blinks 150 uV | 57.7% | +1.2 (-0.9 to +3.3) | no loss |
| blinks 300 uV | 56.9% | +0.4 (-1.3 to +2.2) | no loss |
| muscle 10 uV | 56.5% | -0.0 (-1.0 to +1.0) | no loss |
| muscle 30 uV | 55.5% | -1.0 (-3.2 to +1.2) | no loss |
| muscle 90 uV | 57.4% | +0.9 (-1.7 to +3.5) | no loss |
| line noise 20 uV | 56.5% | +0.0 (+0.0 to +0.0) | no loss |
| line noise 100 uV | 56.5% | +0.0 (+0.0 to +0.0) | no loss |
| line noise 500 uV | 56.5% | +0.0 (+0.0 to +0.0) | no loss |
| drift 50 uV | 56.4% | -0.1 (-0.3 to +0.2) | no loss |
| drift 200 uV | 56.6% | +0.1 (-0.3 to +0.5) | no loss |
| drift 800 uV | 56.7% | +0.2 (-0.7 to +1.1) | no loss |
| C3 flat from start | 57.3% | +0.9 (-2.1 to +3.8) | no loss |
| C3 flat at 60 s | 56.5% | +0.1 (-2.5 to +2.6) | no loss |
| C4 noisy from start | 55.1% | -1.4 (-4.9 to +2.1) | no loss |
| C4 noisy at 60 s | 52.3% | -4.2 (-9.2 to +0.8) | no loss |
| C3 flat + C4 noisy from start | 54.5% | -2.0 (-6.1 to +2.1) | no loss |
| C3 flat + C4 noisy at 60 s | 53.1% | -3.4 (-7.5 to +0.7) | no loss |
| loss 1%, 50 ms bursts | 55.8% | -0.7 (-3.4 to +2.0) | no loss |
| loss 5%, 50 ms bursts | 54.4% | -2.1 (-5.8 to +1.6) | no loss |
| loss 10%, 50 ms bursts | 53.7% | -2.8 (-6.0 to +0.5) | no loss |
| loss 1%, 500 ms bursts | 56.8% | +0.3 (-1.9 to +2.5) | no loss |
| loss 5%, 500 ms bursts | 53.7% | -2.8 (-4.6 to -0.9) | small loss |

## Shortcut check

Trained on data with the artifact, then tested with and without it. A drop on clean data means the decoder leaned on the artifact.

| Artifact during training | Tested with it | Tested clean | Change on clean (95% CI) |
|---|---|---|---|
| cue blinks 150 uV | 57.4% | 58.3% | +1.9 (-0.4 to +4.1) |
| blinks mostly on one class 150 uV | 56.4% | 56.2% | -0.3 (-2.8 to +2.3) |
| saccades 25 uV | 57.3% | 57.3% | +0.8 (-1.8 to +3.4) |
| saccades 50 uV | 57.5% | 57.4% | +0.9 (-1.0 to +2.8) |
| saccades 100 uV | 56.3% | 56.3% | -0.2 (-1.9 to +1.4) |

## Latency over real LSL at 1x

| Stage | decisions, median / p99 |
|---|---|
| waiting for the chunk | 40.00 / 72.00 ms |
| transport | 1.55 / 3.43 ms |
| filter, cleaning, running mean | 0.39 / 0.50 ms |
| features | 1.66 / 3.05 ms |
| scaling | 0.04 / 0.08 ms |
| model | 3.26 / 5.06 ms |
| total | 45.45 / 79.62 ms |

## Latency over real LSL at 10x

| Stage | decisions, median / p99 |
|---|---|
| waiting for the chunk | 4.00 / 7.20 ms |
| transport | 1.18 / 3.04 ms |
| filter, cleaning, running mean | 0.20 / 0.39 ms |
| features | 1.36 / 2.10 ms |
| scaling | 0.03 / 0.06 ms |
| model | 2.83 / 3.87 ms |
| total | 9.36 / 14.33 ms |

## Rules

- Live vs offline: every decision and command identical; probabilities within 1e-9.
- Real time: p99 of the whole chain at 1x under 100 ms.
- Stress: no loss if the 95% CI reaches 0 or the loss is under 1 point; large loss from 5 points.
- Shortcut: flagged if clean accuracy drops by 2 points or more with a CI below 0.


# Live-readiness report: re-centered tangent space

Dataset: OpenNeuro ds003810: hand motor imagery vs rest, 15-channel low-cost EEG (runs 1-4). 10 subjects, 1,590 trials, leave-subjects-out (10 folds). Subjects skipped: none. Conditions not run (channels missing): none.

| Check | Result | Details |
|---|---|---|
| Live output matches offline | **pass** | every decision identical in every check |
| Keeps up in real time | **pass** | p99 total latency 79.5 ms at 1x (budget 100 ms) |
| Better than chance | **pass** | 73.2% (CI 67.2% to 79.1%) |
| Holds up under stress | **flag** | muscle 30 uV: small loss, muscle 90 uV: large loss, line noise 500 uV: large loss, C3 flat from start: large loss, C3 flat at 60 s: large loss, C4 noisy from start: large loss, C4 noisy at 60 s: large loss, C3 flat + C4 noisy from start: large loss, C3 flat + C4 noisy at 60 s: large loss, loss 1%, 50 ms bursts: small loss, loss 5%, 50 ms bursts: large loss, loss 10%, 50 ms bursts: large loss, loss 5%, 500 ms bursts: small loss |
| No shortcut through eye movements | **pass** | accuracy doesn't depend on the eye artifacts it was trained with |
| Self-paced commands beat random | **not scored** | needs a decoder with window output and a dataset with rest/task periods |

## Live vs offline

| Check | Subjects | Different | Largest probability difference |
|---|---|---|---|
| live == offline | 10 | 0 | 0.0e+00 |
| chunks of 1 == chunks of 10 | 1 | 0 | 0.0e+00 |
| uneven chunks == chunks of 10 | 1 | 0 | 0.0e+00 |
| real LSL at 1x == in-process | 1 | 0 | 0.0e+00 |
| real LSL at 10x == in-process | 1 | 0 | 0.0e+00 |

## Accuracy under stress

Clean accuracy: 73.2% (CI 67.2% to 79.1%). Gaps are paired against clean, in points.

| Condition | Accuracy | Gap (95% CI) | Verdict |
|---|---|---|---|
| blinks 75 uV | 73.2% | +0.1 (-0.1 to +0.2) | no loss |
| blinks 150 uV | 73.2% | +0.1 (-0.1 to +0.2) | no loss |
| blinks 300 uV | 73.1% | -0.0 (-0.3 to +0.3) | no loss |
| muscle 10 uV | 72.2% | -0.9 (-1.8 to -0.0) | no loss |
| muscle 30 uV | 70.9% | -2.3 (-3.4 to -1.2) | small loss |
| muscle 90 uV | 67.5% | -5.6 (-8.5 to -2.8) | large loss |
| line noise 20 uV | 73.1% | -0.1 (-0.5 to +0.4) | no loss |
| line noise 100 uV | 71.5% | -1.6 (-3.9 to +0.6) | no loss |
| line noise 500 uV | 63.4% | -9.8 (-14.0 to -5.5) | large loss |
| drift 50 uV | 73.2% | +0.0 (+0.0 to +0.0) | no loss |
| drift 200 uV | 73.2% | +0.0 (+0.0 to +0.0) | no loss |
| drift 800 uV | 73.2% | +0.0 (+0.0 to +0.0) | no loss |
| C3 flat from start | 66.5% | -6.7 (-9.6 to -3.8) | large loss |
| C3 flat at 60 s | 63.4% | -9.7 (-15.7 to -3.8) | large loss |
| C4 noisy from start | 63.2% | -9.9 (-12.2 to -7.7) | large loss |
| C4 noisy at 60 s | 64.9% | -8.3 (-11.7 to -4.8) | large loss |
| C3 flat + C4 noisy from start | 59.4% | -13.8 (-18.5 to -9.1) | large loss |
| C3 flat + C4 noisy at 60 s | 57.3% | -15.9 (-21.5 to -10.3) | large loss |
| loss 1%, 50 ms bursts | 70.3% | -2.9 (-5.1 to -0.7) | small loss |
| loss 5%, 50 ms bursts | 68.0% | -5.2 (-8.4 to -1.9) | large loss |
| loss 10%, 50 ms bursts | 64.8% | -8.4 (-12.3 to -4.5) | large loss |
| loss 1%, 500 ms bursts | 72.6% | -0.6 (-1.2 to +0.1) | no loss |
| loss 5%, 500 ms bursts | 70.9% | -2.3 (-3.5 to -1.0) | small loss |

## Shortcut check

Trained on data with the artifact, then tested with and without it. A drop on clean data means the decoder leaned on the artifact.

| Artifact during training | Tested with it | Tested clean | Change on clean (95% CI) |
|---|---|---|---|
| cue blinks 150 uV | 72.8% | 73.1% | -0.1 (-0.3 to +0.2) |
| blinks mostly on one class 150 uV | 73.1% | 73.1% | -0.1 (-0.3 to +0.2) |
| saccades 25 uV | 72.7% | 73.3% | +0.2 (-0.5 to +0.9) |
| saccades 50 uV | 72.5% | 72.5% | -0.7 (-1.6 to +0.2) |
| saccades 100 uV | 72.6% | 72.0% | -1.2 (-3.5 to +1.1) |

## Latency over real LSL at 1x

| Stage | decisions, median / p99 |
|---|---|
| waiting for the chunk | 40.00 / 72.00 ms |
| transport | 1.40 / 3.25 ms |
| filter, cleaning, running mean | 0.47 / 3.36 ms |
| features | 2.05 / 3.13 ms |
| scaling | 0.00 / 0.00 ms |
| model | 0.83 / 1.47 ms |
| total | 42.09 / 79.53 ms |

## Latency over real LSL at 10x

| Stage | decisions, median / p99 |
|---|---|
| waiting for the chunk | 4.00 / 7.20 ms |
| transport | 1.22 / 2.39 ms |
| filter, cleaning, running mean | 0.20 / 2.16 ms |
| features | 1.35 / 2.02 ms |
| scaling | 0.00 / 0.00 ms |
| model | 0.60 / 1.02 ms |
| total | 7.39 / 12.57 ms |

## Rules

- Live vs offline: every decision and command identical; probabilities within 1e-9.
- Real time: p99 of the whole chain at 1x under 100 ms.
- Stress: no loss if the 95% CI reaches 0 or the loss is under 1 point; large loss from 5 points.
- Shortcut: flagged if clean accuracy drops by 2 points or more with a CI below 0.


# Live-readiness report: re-centered tangent space, bad-channel repair

Dataset: OpenNeuro ds003810: hand motor imagery vs rest, 15-channel low-cost EEG (runs 1-4). 10 subjects, 1,590 trials, leave-subjects-out (10 folds). Subjects skipped: none. Conditions not run (channels missing): none.

| Check | Result | Details |
|---|---|---|
| Live output matches offline | **pass** | every decision identical in every check |
| Keeps up in real time | **pass** | p99 total latency 79.9 ms at 1x (budget 100 ms) |
| Better than chance | **pass** | 73.3% (CI 67.8% to 78.8%) |
| Holds up under stress | **flag** | muscle 10 uV: small loss, muscle 30 uV: small loss, muscle 90 uV: large loss, line noise 500 uV: large loss, C3 flat from start: large loss, C3 flat at 60 s: large loss, C4 noisy from start: large loss, C4 noisy at 60 s: large loss, C3 flat + C4 noisy from start: large loss, C3 flat + C4 noisy at 60 s: large loss, loss 1%, 50 ms bursts: small loss, loss 5%, 50 ms bursts: large loss, loss 10%, 50 ms bursts: large loss, loss 5%, 500 ms bursts: small loss |
| No shortcut through eye movements | **pass** | accuracy doesn't depend on the eye artifacts it was trained with |
| Self-paced commands beat random | **not scored** | needs a decoder with window output and a dataset with rest/task periods |

## Live vs offline

| Check | Subjects | Different | Largest probability difference |
|---|---|---|---|
| live == offline | 10 | 0 | 0.0e+00 |
| chunks of 1 == chunks of 10 | 1 | 0 | 0.0e+00 |
| uneven chunks == chunks of 10 | 1 | 0 | 0.0e+00 |
| real LSL at 1x == in-process | 1 | 0 | 0.0e+00 |
| real LSL at 10x == in-process | 1 | 0 | 0.0e+00 |

## Accuracy under stress

Clean accuracy: 73.3% (CI 67.8% to 78.8%). Gaps are paired against clean, in points.

| Condition | Accuracy | Gap (95% CI) | Verdict |
|---|---|---|---|
| blinks 75 uV | 73.3% | +0.0 (-0.2 to +0.2) | no loss |
| blinks 150 uV | 73.2% | -0.1 (-0.2 to +0.1) | no loss |
| blinks 300 uV | 73.3% | +0.0 (-0.3 to +0.3) | no loss |
| muscle 10 uV | 71.7% | -1.6 (-2.7 to -0.5) | small loss |
| muscle 30 uV | 69.2% | -4.1 (-5.4 to -2.8) | small loss |
| muscle 90 uV | 66.9% | -6.4 (-9.2 to -3.6) | large loss |
| line noise 20 uV | 73.3% | +0.1 (-0.5 to +0.6) | no loss |
| line noise 100 uV | 71.4% | -1.9 (-4.2 to +0.5) | no loss |
| line noise 500 uV | 61.8% | -11.4 (-16.2 to -6.7) | large loss |
| drift 50 uV | 73.3% | +0.0 (+0.0 to +0.0) | no loss |
| drift 200 uV | 73.3% | +0.0 (+0.0 to +0.0) | no loss |
| drift 800 uV | 73.2% | -0.1 (-0.2 to +0.1) | no loss |
| C3 flat from start | 65.8% | -7.5 (-11.4 to -3.5) | large loss |
| C3 flat at 60 s | 66.3% | -7.0 (-10.9 to -3.1) | large loss |
| C4 noisy from start | 66.6% | -6.7 (-9.5 to -3.8) | large loss |
| C4 noisy at 60 s | 65.5% | -7.8 (-10.5 to -5.1) | large loss |
| C3 flat + C4 noisy from start | 56.3% | -17.0 (-20.2 to -13.8) | large loss |
| C3 flat + C4 noisy at 60 s | 57.5% | -15.8 (-20.7 to -10.9) | large loss |
| loss 1%, 50 ms bursts | 69.2% | -4.1 (-6.2 to -2.0) | small loss |
| loss 5%, 50 ms bursts | 65.9% | -7.4 (-10.7 to -4.1) | large loss |
| loss 10%, 50 ms bursts | 64.0% | -9.3 (-13.2 to -5.4) | large loss |
| loss 1%, 500 ms bursts | 72.6% | -0.7 (-1.3 to -0.1) | no loss |
| loss 5%, 500 ms bursts | 69.6% | -3.7 (-5.2 to -2.2) | small loss |

## Shortcut check

Trained on data with the artifact, then tested with and without it. A drop on clean data means the decoder leaned on the artifact.

| Artifact during training | Tested with it | Tested clean | Change on clean (95% CI) |
|---|---|---|---|
| cue blinks 150 uV | 72.7% | 73.1% | -0.2 (-0.4 to +0.0) |
| blinks mostly on one class 150 uV | 73.0% | 73.2% | -0.1 (-0.4 to +0.3) |
| saccades 25 uV | 72.8% | 73.1% | -0.2 (-0.8 to +0.4) |
| saccades 50 uV | 72.4% | 72.9% | -0.4 (-1.4 to +0.6) |
| saccades 100 uV | 72.4% | 72.9% | -0.4 (-2.3 to +1.5) |

## Latency over real LSL at 1x

| Stage | decisions, median / p99 |
|---|---|
| waiting for the chunk | 40.00 / 72.00 ms |
| transport | 1.60 / 3.30 ms |
| filter, cleaning, running mean | 0.51 / 4.47 ms |
| features | 2.18 / 3.10 ms |
| scaling | 0.00 / 0.00 ms |
| model | 0.84 / 1.55 ms |
| total | 44.06 / 79.93 ms |

## Latency over real LSL at 10x

| Stage | decisions, median / p99 |
|---|---|
| waiting for the chunk | 4.00 / 7.20 ms |
| transport | 0.85 / 2.34 ms |
| filter, cleaning, running mean | 0.19 / 2.87 ms |
| features | 1.16 / 1.99 ms |
| scaling | 0.00 / 0.00 ms |
| model | 0.48 / 0.85 ms |
| total | 7.13 / 12.55 ms |

## Rules

- Live vs offline: every decision and command identical; probabilities within 1e-9.
- Real time: p99 of the whole chain at 1x under 100 ms.
- Stress: no loss if the 95% CI reaches 0 or the loss is under 1 point; large loss from 5 points.
- Shortcut: flagged if clean accuracy drops by 2 points or more with a CI below 0.

# Live-readiness report: band power + boosting

Dataset: PhysioNet EEG motor imagery, left/right fist (runs 4, 8, 12). 106 subjects, 4,768 trials, leave-subjects-out (10 folds). Subjects skipped: [88, 92, 100]. Conditions not run (channels missing): none.

| Check | Result | Details |
|---|---|---|
| Live output matches offline | **pass** | every decision identical in every check |
| Keeps up in real time | **pass** | p99 total latency 58.8 ms at 1x (budget 100 ms) |
| Better than chance | **pass** | 59.1% (CI 57.0% to 61.2%) |
| Holds up under stress | **flag** | C3 flat from start: small loss, C3 flat at 60 s: small loss, C4 noisy from start: small loss, C4 noisy at 60 s: small loss, C3 flat + C4 noisy from start: small loss, C3 flat + C4 noisy at 60 s: small loss |
| No shortcut through eye movements | **pass** | accuracy doesn't depend on the eye artifacts it was trained with |
| Self-paced commands beat random | **not scored** | needs a decoder with window output and a dataset with rest/task periods |

## Live vs offline

| Check | Subjects | Different | Largest probability difference |
|---|---|---|---|
| live == offline | 106 | 0 | 0.0e+00 |
| chunks of 1 == chunks of 10 | 3 | 0 | 0.0e+00 |
| uneven chunks == chunks of 10 | 3 | 0 | 0.0e+00 |
| real LSL at 1x == in-process | 3 | 0 | 0.0e+00 |
| real LSL at 10x == in-process | 3 | 0 | 0.0e+00 |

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
| transport | 1.46 / 3.09 ms |
| filter, cleaning, running mean | 0.37 / 0.55 ms |
| features | 1.92 / 3.62 ms |
| scaling | 0.04 / 0.07 ms |
| model | 3.12 / 4.54 ms |
| total | 32.39 / 58.77 ms |

## Latency over real LSL at 10x

| Stage | decisions, median / p99 |
|---|---|
| waiting for the chunk | 2.50 / 5.00 ms |
| transport | 1.15 / 2.48 ms |
| filter, cleaning, running mean | 0.19 / 0.37 ms |
| features | 1.39 / 2.50 ms |
| scaling | 0.03 / 0.06 ms |
| model | 2.44 / 3.69 ms |
| total | 7.85 / 11.88 ms |

## Rules

- Live vs offline: every decision and command identical; probabilities within 1e-9.
- Real time: p99 of the whole chain at 1x under 100 ms.
- Stress: no loss if the 95% CI reaches 0 or the loss is under 1 point; large loss from 5 points.
- Shortcut: flagged if clean accuracy drops by 2 points or more with a CI below 0.


# Live-readiness report: re-centered tangent space

Dataset: PhysioNet EEG motor imagery, left/right fist (runs 4, 8, 12). 106 subjects, 4,768 trials, leave-subjects-out (10 folds). Subjects skipped: [88, 92, 100]. Conditions not run (channels missing): none.

| Check | Result | Details |
|---|---|---|
| Live output matches offline | **pass** | every decision identical in every check |
| Keeps up in real time | **pass** | p99 total latency 60.7 ms at 1x (budget 100 ms) |
| Better than chance | **pass** | 66.5% (CI 63.6% to 69.5%) |
| Holds up under stress | **flag** | C3 flat from start: small loss, C3 flat at 60 s: large loss, C4 noisy from start: small loss, C4 noisy at 60 s: large loss, C3 flat + C4 noisy from start: large loss, C3 flat + C4 noisy at 60 s: large loss |
| No shortcut through eye movements | **pass** | accuracy doesn't depend on the eye artifacts it was trained with |
| Self-paced commands beat random | **pass** | 0.93 false/min: hits 13.0% (random 5.6%), wrong 3.7% (random 5.8%) |

## Live vs offline

| Check | Subjects | Different | Largest probability difference |
|---|---|---|---|
| live == offline | 106 | 0 | 8.9e-16 |
| chunks of 1 == chunks of 10 | 3 | 0 | 6.3e-14 |
| uneven chunks == chunks of 10 | 3 | 0 | 7.8e-14 |
| live commands == offline commands | 106 | 0 | 4,236 commands |
| real LSL at 1x == in-process | 3 | 0 | 3.6e-14 |
| real LSL at 10x == in-process | 3 | 0 | 0.0e+00 |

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

## Self-paced

CUSUM trigger, threshold picked on other subjects for each target false-alarm rate.

| Target | False alarms / min | Task periods hit | Random | Wrong class | Random | Median delay |
|---|---|---|---|---|---|---|
| 0.5 per minute | 0.45 | 7.8% | 3.4% | 2.0% | 3.3% | 3.00 s |
| 1 per minute | 0.93 | 13.0% | 5.6% | 3.7% | 5.8% | 2.55 s |
| 2 per minute | 1.84 | 22.7% | 10.6% | 8.7% | 10.7% | 2.20 s |

## Latency over real LSL at 1x

| Stage | decisions, median / p99 | windows, median / p99 |
|---|---|---|
| waiting for the chunk | 25.00 / 50.00 ms | 0.00 / 0.00 ms |
| transport | 1.68 / 3.39 ms | 1.61 / 3.41 ms |
| filter, cleaning, running mean | 0.53 / 5.48 ms | 0.00 / 0.00 ms |
| features | 2.33 / 3.52 ms | 3.19 / 4.40 ms |
| scaling | 0.00 / 0.00 ms | 0.00 / 0.00 ms |
| model | 0.78 / 1.23 ms | 0.81 / 1.22 ms |
| total | 30.59 / 60.74 ms | 5.61 / 8.43 ms |

## Latency over real LSL at 10x

| Stage | decisions, median / p99 | windows, median / p99 |
|---|---|---|
| waiting for the chunk | 2.50 / 5.00 ms | 0.00 / 0.00 ms |
| transport | 1.05 / 2.27 ms | 0.98 / 2.07 ms |
| filter, cleaning, running mean | 0.18 / 3.14 ms | 0.00 / 0.00 ms |
| features | 1.20 / 1.99 ms | 1.64 / 2.30 ms |
| scaling | 0.00 / 0.00 ms | 0.00 / 0.00 ms |
| model | 0.42 / 0.62 ms | 0.43 / 0.63 ms |
| total | 5.98 / 12.22 ms | 3.16 / 4.76 ms |

## Rules

- Live vs offline: every decision and command identical; probabilities within 1e-9.
- Real time: p99 of the whole chain at 1x under 100 ms.
- Stress: no loss if the 95% CI reaches 0 or the loss is under 1 point; large loss from 5 points.
- Shortcut: flagged if clean accuracy drops by 2 points or more with a CI below 0.


# Live-readiness report: re-centered tangent space, bad-channel repair

Dataset: PhysioNet EEG motor imagery, left/right fist (runs 4, 8, 12). 106 subjects, 4,768 trials, leave-subjects-out (10 folds). Subjects skipped: [88, 92, 100]. Conditions not run (channels missing): none.

| Check | Result | Details |
|---|---|---|
| Live output matches offline | **pass** | every decision identical in every check |
| Keeps up in real time | **pass** | p99 total latency 63.0 ms at 1x (budget 100 ms) |
| Better than chance | **pass** | 66.4% (CI 63.5% to 69.3%) |
| Holds up under stress | **flag** | C3 flat from start: small loss, C3 flat at 60 s: small loss, C4 noisy at 60 s: small loss, C3 flat + C4 noisy from start: small loss, C3 flat + C4 noisy at 60 s: small loss |
| No shortcut through eye movements | **pass** | accuracy doesn't depend on the eye artifacts it was trained with |
| Self-paced commands beat random | **pass** | 0.96 false/min: hits 12.4% (random 5.7%), wrong 3.6% (random 5.5%) |

## Live vs offline

| Check | Subjects | Different | Largest probability difference |
|---|---|---|---|
| live == offline | 106 | 0 | 8.9e-16 |
| chunks of 1 == chunks of 10 | 3 | 0 | 6.3e-14 |
| uneven chunks == chunks of 10 | 3 | 0 | 7.8e-14 |
| live commands == offline commands | 106 | 0 | 4,153 commands |
| real LSL at 1x == in-process | 3 | 0 | 8.7e-14 |
| real LSL at 10x == in-process | 3 | 0 | 4.8e-14 |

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

## Self-paced

CUSUM trigger, threshold picked on other subjects for each target false-alarm rate.

| Target | False alarms / min | Task periods hit | Random | Wrong class | Random | Median delay |
|---|---|---|---|---|---|---|
| 0.5 per minute | 0.52 | 7.4% | 3.3% | 2.0% | 3.4% | 2.95 s |
| 1 per minute | 0.96 | 12.4% | 5.7% | 3.6% | 5.5% | 2.70 s |
| 2 per minute | 1.91 | 22.4% | 10.5% | 8.4% | 10.5% | 2.25 s |

## Latency over real LSL at 1x

| Stage | decisions, median / p99 | windows, median / p99 |
|---|---|---|
| waiting for the chunk | 25.00 / 50.00 ms | 0.00 / 0.00 ms |
| transport | 0.89 / 3.48 ms | 0.90 / 3.71 ms |
| filter, cleaning, running mean | 0.49 / 7.91 ms | 0.00 / 0.00 ms |
| features | 0.95 / 3.82 ms | 1.10 / 4.89 ms |
| scaling | 0.00 / 0.00 ms | 0.00 / 0.00 ms |
| model | 0.37 / 1.88 ms | 0.32 / 1.49 ms |
| total | 28.38 / 62.98 ms | 2.31 / 9.21 ms |

## Latency over real LSL at 10x

| Stage | decisions, median / p99 | windows, median / p99 |
|---|---|---|
| waiting for the chunk | 2.50 / 5.00 ms | 0.00 / 0.00 ms |
| transport | 0.87 / 1.63 ms | 0.85 / 2.09 ms |
| filter, cleaning, running mean | 0.26 / 4.52 ms | 0.00 / 0.00 ms |
| features | 1.00 / 1.87 ms | 1.32 / 2.88 ms |
| scaling | 0.00 / 0.00 ms | 0.00 / 0.00 ms |
| model | 0.35 / 1.41 ms | 0.38 / 0.93 ms |
| total | 5.14 / 11.99 ms | 2.48 / 5.76 ms |

## Rules

- Live vs offline: every decision and command identical; probabilities within 1e-9.
- Real time: p99 of the whole chain at 1x under 100 ms.
- Stress: no loss if the 95% CI reaches 0 or the loss is under 1 point; large loss from 5 points.
- Shortcut: flagged if clean accuracy drops by 2 points or more with a CI below 0.

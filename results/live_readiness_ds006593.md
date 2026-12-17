# Live-readiness report: binned ERP + shrinkage LDA

Dataset: OpenNeuro ds006593: P300 single-character speller, target vs non-target flashes, 19-channel dry EEG. 21 subjects, 21,000 trials, leave-subjects-out (10 folds). Subjects skipped: none. Conditions not run (channels missing): none.

| Check | Result | Details |
|---|---|---|
| Live output matches offline | **pass** | every decision identical in every check |
| Keeps up in real time | **pass** | p99 total latency 34.1 ms at 1x (budget 100 ms) |
| Better than chance | **pass** | 61.9% (CI 58.8% to 65.1%) |
| Holds up under stress | **flag** | blinks 300 uV: small loss, drift 50 uV: large loss, drift 200 uV: large loss, drift 800 uV: large loss |
| No shortcut through eye movements | **pass** | accuracy doesn't depend on the eye artifacts it was trained with |
| Self-paced commands beat random | **not scored** | needs a decoder with window output and a dataset with rest/task periods |

## Live vs offline

| Check | Subjects | Different | Largest probability difference |
|---|---|---|---|
| live == offline | 21 | 0 | 5.8e-15 |
| chunks of 1 == chunks of 10 | 1 | 0 | 2.2e-16 |
| uneven chunks == chunks of 10 | 1 | 0 | 1.1e-16 |
| real LSL at 1x == in-process | 1 | 0 | 0.0e+00 |
| real LSL at 10x == in-process | 1 | 0 | 0.0e+00 |

## Accuracy under stress

Clean balanced accuracy: 61.9% (CI 58.8% to 65.1%). Gaps are paired against clean, in points.

| Condition | Accuracy | Gap (95% CI) | Verdict |
|---|---|---|---|
| blinks 75 uV | 61.7% | -0.2 (-0.6 to +0.2) | no loss |
| blinks 150 uV | 61.5% | -0.4 (-0.8 to +0.0) | no loss |
| blinks 300 uV | 60.9% | -1.0 (-1.6 to -0.5) | small loss |
| muscle 10 uV | 61.9% | +0.0 (-0.0 to +0.0) | no loss |
| muscle 30 uV | 61.9% | +0.0 (-0.0 to +0.0) | no loss |
| muscle 90 uV | 61.9% | +0.0 (-0.0 to +0.0) | no loss |
| line noise 20 uV | 61.9% | +0.0 (+0.0 to +0.0) | no loss |
| line noise 100 uV | 61.9% | +0.0 (+0.0 to +0.0) | no loss |
| line noise 500 uV | 61.9% | +0.0 (+0.0 to +0.0) | no loss |
| drift 50 uV | 56.7% | -5.2 (-7.1 to -3.3) | large loss |
| drift 200 uV | 51.8% | -10.1 (-13.3 to -6.9) | large loss |
| drift 800 uV | 50.5% | -11.4 (-14.9 to -7.9) | large loss |
| C3 flat from start | 62.1% | +0.2 (-0.1 to +0.4) | no loss |
| C3 flat at 60 s | 62.1% | +0.2 (-0.1 to +0.4) | no loss |
| C4 noisy from start | 62.0% | +0.0 (-0.7 to +0.8) | no loss |
| C4 noisy at 60 s | 61.9% | -0.0 (-0.7 to +0.7) | no loss |
| C3 flat + C4 noisy from start | 62.0% | +0.0 (-0.8 to +0.8) | no loss |
| C3 flat + C4 noisy at 60 s | 61.9% | -0.0 (-0.8 to +0.8) | no loss |
| loss 1%, 50 ms bursts | 62.1% | +0.1 (-0.2 to +0.4) | no loss |
| loss 5%, 50 ms bursts | 61.8% | -0.1 (-0.5 to +0.3) | no loss |
| loss 10%, 50 ms bursts | 61.3% | -0.7 (-1.2 to -0.1) | no loss |
| loss 1%, 500 ms bursts | 61.8% | -0.1 (-0.4 to +0.1) | no loss |
| loss 5%, 500 ms bursts | 61.7% | -0.2 (-0.7 to +0.2) | no loss |

## Shortcut check

Trained on data with the artifact, then tested with and without it. A drop on clean data means the decoder leaned on the artifact.

| Artifact during training | Tested with it | Tested clean | Change on clean (95% CI) |
|---|---|---|---|
| cue blinks 150 uV | 61.8% | 62.4% | +0.4 (-0.3 to +1.2) |
| blinks mostly on one class 150 uV | 66.8% | 60.6% | -1.4 (-2.6 to -0.2) |
| saccades 25 uV | 62.8% | 62.5% | +0.5 (+0.0 to +1.1) |
| saccades 50 uV | 63.7% | 62.6% | +0.7 (-0.1 to +1.4) |
| saccades 100 uV | 65.9% | 61.6% | -0.4 (-1.6 to +0.9) |

## Latency over real LSL at 1x

| Stage | decisions, median / p99 |
|---|---|
| waiting for the chunk | 13.33 / 30.00 ms |
| transport | 1.69 / 3.61 ms |
| filter, cleaning, running mean | 0.49 / 0.74 ms |
| features | 0.05 / 0.10 ms |
| scaling | 0.00 / 0.00 ms |
| model | 0.77 / 1.33 ms |
| total | 16.05 / 34.05 ms |

## Latency over real LSL at 10x

| Stage | decisions, median / p99 |
|---|---|
| waiting for the chunk | 1.33 / 3.00 ms |
| transport | 0.96 / 1.80 ms |
| filter, cleaning, running mean | 0.09 / 0.39 ms |
| features | 0.02 / 0.03 ms |
| scaling | 0.00 / 0.00 ms |
| model | 0.33 / 0.65 ms |
| total | 2.78 / 5.10 ms |

## Rules

- Live vs offline: every decision and command identical; probabilities within 1e-9.
- Real time: p99 of the whole chain at 1x under 100 ms.
- Stress: no loss if the 95% CI reaches 0 or the loss is under 1 point; large loss from 5 points.
- Shortcut: flagged if clean accuracy drops by 2 points or more with a CI below 0.

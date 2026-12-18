# Live-readiness report: binned ERP + shrinkage LDA

Dataset: OpenNeuro ds006593: P300 single-character speller, target vs non-target flashes, 19-channel dry EEG. 21 subjects, 21,000 trials, leave-subjects-out (10 folds). Subjects skipped: none. Conditions not run (channels missing): none.

| Check | Result | Details |
|---|---|---|
| Live output matches offline | **pass** | every decision identical in every check |
| Keeps up in real time | **pass** | p99 total latency 33.3 ms at 1x (budget 100 ms) |
| Better than chance | **pass** | 61.9% (CI 58.8% to 65.1%) |
| Holds up under stress | **flag** | blinks 300 uV: small loss, drift 50 uV: large loss, drift 200 uV: large loss, drift 800 uV: large loss |
| No shortcut through eye movements | **pass** | accuracy doesn't depend on the eye artifacts it was trained with |
| Letters better than chance | **pass** | 23.5% after 10 flashes (CI 19.5% to 27.5%), chance 10.0% |
| Self-paced commands beat random | **not scored** | needs a decoder with window output and a dataset with rest/task periods |

## Live vs offline

| Check | Subjects | Different | Largest probability difference |
|---|---|---|---|
| live == offline | 21 | 0 | 5.8e-15 |
| chunks of 1 == chunks of 10 | 1 | 0 | 2.2e-16 |
| uneven chunks == chunks of 10 | 1 | 0 | 1.1e-16 |
| live letters == offline letters | 21 | 0 | 18,900 letter decisions |
| chunks of 1 letters == chunks of 10 | 1 | 0 | 900 letter decisions |
| uneven chunks letters == chunks of 10 | 1 | 0 | 900 letter decisions |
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

## Letters

Evidence (log-likelihood ratio) summed per letter over the first k flashes of each inquiry, highest wins. 1,890 inquiries with a target, 10 candidate letters each (chance 10.0%), flashes 0.34 s apart. ITR is Wolpaw's, with the time per letter from the recordings. Each letter is flashed only once per inquiry here, so with fewer flashes the target often hasn't been shown yet: only the last row is a fair letter accuracy.

| Flashes | Letter accuracy (95% CI) | Seconds per letter | ITR, bits/min |
|---|---|---|---|
| 1 | 11.6% (10.4% to 12.9%) | 6.2 | 0.06 |
| 2 | 13.4% (11.5% to 15.3%) | 6.5 | 0.17 |
| 3 | 14.6% (12.6% to 16.5%) | 6.9 | 0.21 |
| 4 | 16.6% (14.6% to 18.7%) | 7.2 | 0.34 |
| 5 | 16.7% (14.1% to 19.2%) | 7.5 | 0.37 |
| 6 | 18.1% (14.9% to 21.3%) | 7.9 | 0.51 |
| 7 | 19.2% (15.9% to 22.4%) | 8.2 | 0.58 |
| 8 | 21.1% (17.2% to 24.9%) | 8.5 | 0.76 |
| 9 | 22.2% (18.2% to 26.1%) | 8.9 | 0.84 |
| 10 | 23.5% (19.5% to 27.5%) | 9.2 | 0.93 |

## Latency over real LSL at 1x

| Stage | decisions, median / p99 |
|---|---|
| waiting for the chunk | 13.33 / 30.00 ms |
| transport | 1.52 / 3.39 ms |
| filter, cleaning, running mean | 0.36 / 0.52 ms |
| features | 0.04 / 0.07 ms |
| scaling | 0.00 / 0.00 ms |
| model | 0.53 / 0.81 ms |
| total | 15.93 / 33.31 ms |

## Latency over real LSL at 10x

| Stage | decisions, median / p99 |
|---|---|
| waiting for the chunk | 1.33 / 3.00 ms |
| transport | 0.88 / 1.76 ms |
| filter, cleaning, running mean | 0.10 / 0.16 ms |
| features | 0.02 / 0.03 ms |
| scaling | 0.00 / 0.00 ms |
| model | 0.28 / 0.35 ms |
| total | 2.66 / 4.90 ms |

## Rules

- Live vs offline: every decision and command identical; probabilities within 1e-9.
- Real time: p99 of the whole chain at 1x under 100 ms.
- Stress: no loss if the 95% CI reaches 0 or the loss is under 1 point; large loss from 5 points.
- Shortcut: flagged if clean accuracy drops by 2 points or more with a CI below 0.

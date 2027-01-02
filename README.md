# NeuroMirror

NeuroMirror turns open neuroscience recordings into realistic live streams, so you can build and test real-time brain-computer interface (BCI) pipelines without a headset.

Plenty of EEG datasets are public, but nearly all of them are finished files. Real-time systems don't get finished files. They get samples as they happen, with no access to the future, and they have to deal with dropouts, artifacts and delay. A decoder that scores well offline often does worse live, and most people only find that out after they have hardware. NeuroMirror is meant to close that gap.

## What works now

**Recording reader** (`neuromirror/recording.py`)
- Opens EDF and FIF files (BDF, BrainVision and EEGLAB are wired up but not tested yet), and uses BIDS sidecar files (`_channels.tsv`, `_events.tsv`, `_eeg.json`) when they're there.
- Converts every recording to the same shape: cleaned channel names (originals kept), types, units, sampling rate, events, reference and line frequency.
- Never guesses silently. Anything missing or inconsistent goes in an `issues` list, and unreadable files are rejected with a reason.
- Reads signal in chunks, so long recordings don't have to fit in memory.

**Replay engine** (`neuromirror/clock.py`, `neuromirror/replay.py`)
- Streams a recording over [Lab Streaming Layer](https://labstreaminglayer.readthedocs.io) at its original timing, or faster or slower.
- Never delivers a sample before its own timestamp. Each chunk is released only when its last sample is due, and every sample is stamped individually.
- Deadlines come from the sample index, so there's no drift over long runs.
- Waits for a receiver before starting, so the beginning isn't lost.
- Reads ahead in a small fixed buffer, so memory stays flat no matter how long the recording is.
- Supports pause and resume without skipping samples, and sends events on a separate marker stream.

**Spikes and behavior** (`neuromirror/session.py`, `neuromirror/session_replay.py`, `neuromirror/spikes.py`)
- Reads NWB files: spikes, behavior and other time series, and trials, on one clock. Spike times become integer ticks so binning is exact.
- Streams spikes over LSL with watermarks, so a live decoder knows when a bin is really finished, plus behavior streams and trial events.
- Decodes hand velocity live (Wiener and Kalman filters), identical to offline on every bin. See step 17.
- Stress scenarios for spikes (dropout, missed and false spikes, merged units, rate drift, jitter, packet loss) and three fixes. See step 18.
- Live-readiness reports for spike decoders, same format as EEG. See step 19.
- A decoder as its own process: fit on the first part of a file, decode the live replay, publish the predictions as an LSL stream. See step 20.

**Command line** (`neuromirror/cli.py`)
- `neuromirror info`, `replay`, `decode` and `monitor`: check any EEG or NWB file, stream it (with packet loss if wanted) and watch the streams, without writing code. No hardware needed anywhere; a device is just another LSL stream.

**Live view** (`neuromirror/view.py`, `neuromirror/view.html`)
- `neuromirror view --open` serves a page on localhost that finds every NeuroMirror stream by itself and draws it live: EEG traces, behavior, a spike raster with the population rate, trial events (only on their own recording's panels), and how far behind each stream is running. Hover for values, 5/10/30 s window, pause, light and dark (`?theme=light`).
- Plain Python server and one HTML page, nothing to install, works offline. Restarted streams are picked up; a stream that can't be opened shows up as an error instead of silently missing.
- A running decoder gets drawn on top of the signal it predicts, one lane per channel, with its R² over the window, since the view saw it, and offline for comparison.

**Checking receiver** (`neuromirror/receiver.py`)
- Records everything that arrives and compares it with the source file: missing samples, exact values, timestamp gaps, early samples, delay and events.

### Compared with MNE-LSL's player

Same recording (PhysioNet S001R04, 125 s, 64 channels at 160 Hz), 10-sample chunks, separate receiver process:

| | MNE-LSL 1.15 player | NeuroMirror |
|---|---|---|
| Samples lost | 80 (the first 0.5 s) | 0 |
| Values bit-exact | yes | yes |
| Samples delivered before their timestamp | nearly all (up to 61 ms early) | 0 |
| Timestamp drift | none | none |
| Memory | loads the whole file | flat: 1-hour and 2-minute files both peak around 210 MB |

## Phase 1: does a decoder hold up live?

The first research question: **how much accuracy does a left/right motor imagery decoder lose going from standard offline evaluation to live processing, and which change costs the most?**

Each change is measured on its own, on the same subjects:

1. Offline: zero-phase filtering, whole trials, statistics from the whole recording
2. Causal filtering (past samples only)
3. Sliding decision windows
4. Running normalization
5. The same pipeline fed through NeuroMirror, which should match step 4 exactly
6. Stress: dropouts, dead channels, artifacts

The decoder is a gradient boosting model on the top 10 band-power features, with CSP + LDA as a reference. It's evaluated leave-subjects-out on the PhysioNet motor imagery dataset. The offline baseline (step 1) is in `experiments/offline_baseline.py`.

### Offline baseline (step 1)

106 subjects, 4,768 left/right imagery trials. Subjects 88, 92 and 100 are left out because they were recorded at 128 Hz with different trial timing. Chance is 50%.

| Decoder | Across subjects (10-fold, unseen subjects) | Within subjects (5-fold) |
|---|---|---|
| Gradient boosting, top 10 features | 58.6% (95% CI 56.5-60.7%) | 56.6% (95% CI 54.4-58.8%) |
| CSP + LDA | 60.4% (95% CI 58.0-62.9%) | 59.3% (95% CI 56.2-62.4%) |

Individual subjects range from 29% to 96%. The features chosen most often are mu and beta power over C3, C4, CP3 and CP4, the sensorimotor areas you'd expect for hand imagery.

### Causal filtering (step 2)

Same 4th-order Butterworth band-pass, run forward and backward (offline) or forward only (live). Everything else is unchanged, so the only difference is whether the filter can see the future. A test confirms the causal filter's output never changes when future samples do. Across subjects, from `experiments/filter_comparison.py`:

| | Gradient boosting | CSP + LDA |
|---|---|---|
| MNE default FIR (step 1) | 58.6% | 60.4% |
| Butterworth, zero-phase | 59.8% | 61.7% |
| Butterworth, causal | 59.9% | 61.7% |
| Causal minus zero-phase, all 106 subjects | +0.1% (95% CI -1.1 to +1.3) | -0.0% (95% CI -1.2 to +1.1) |
| Same, subjects above chance with both filters | -0.2% (95% CI -2.5 to +2.0, 33 subjects) | -0.8% (95% CI -2.8 to +1.3, 38 subjects) |

Going causal costs nothing measurable. These features are band power over 3-second windows, and a causal Butterworth only shifts timing by tens of milliseconds without changing how much power is in each band.

The above-chance subgroup is chosen by each subject's average over both filters. Choosing it by the zero-phase score alone made the gap look like -1.7% and -2.2%, but that was selection bias: subjects picked for a high score in one condition tend to score lower in any other, whatever the filter.

### Shorter windows and timing (step 3)

Causal filter throughout, from `experiments/window_length.py`. Every window starts 0.5 s after the cue and only the length changes, so the 3 s window is exactly step 2 (same 4,768 trials, same scores).

| Window after the cue | Gradient boosting | CSP + LDA |
|---|---|---|
| 0.5-1.0 s | 55.9% (-4.0 vs 3 s) | 64.4% (+2.8) |
| 0.5-1.5 s | 56.5% (-3.4) | 64.9% (+3.3) |
| 0.5-2.5 s | 58.1% (-1.8) | 62.0% (+0.4) |
| 0.5-3.5 s | 59.9% | 61.7% |

Shorter windows cost gradient boosting a few points, but CSP does *better* on short early windows, because most of the left/right information is in the first 1.5 s after the cue and the later part dilutes it. A sliding 1 s window shows the same thing: CSP peaks at 64.1% for 0.5-1.5 s and falls to 56.7% by 3-4 s.

An early peak is a warning sign for motor imagery. In this dataset the target appears on the left or right of the screen, so eye movements or visual responses to the cue could look like decodable "imagery". `experiments/channel_regions.py` decodes the same 1 s windows from three groups of 5 channels each:

| Window | Eye area (Fp1, Fpz, Fp2, AF7, AF8) | Visual area (O1, Oz, O2, PO7, PO8) | Motor area (C3, Cz, C4, CP3, CP4) |
|---|---|---|---|
| CSP + LDA, 0-1 s | 55.3% | 55.7% | 61.1% |
| CSP + LDA, 0.5-1.5 s | 51.8% | 54.8% | 64.5% |
| CSP + LDA, 2-3 s | 51.8% | 49.9% | 57.5% |
| Gradient boosting, 0-1 s | 58.1% | 54.4% | 57.5% |
| Gradient boosting, 2-3 s | 53.5% | 51.9% | 55.3% |

So the cue does leak in: in the first second, eye channels decode about as well as motor channels for gradient boosting (which also uses slow theta activity, where eye movements show up), and visual channels are slightly above chance. But the motor channels carry the most information at every window, and they stay above chance long after the eye and visual channels fall to roughly chance. The decoders are mostly reading motor imagery, with some contamination from the cue in the first second.

From here on the main measurement uses the 21 sensorimotor channels (FC, C and CP rows), with all 64 as a comparison.

### Running normalization (step 4)

Gradient boosting's features were z-scored per subject using all of that subject's trials, including ones that wouldn't exist yet in a live session. `experiments/running_normalization.py` compares three versions on the same test trials, with the scaling done inside each cross-validation fold:

- whole session: stats from all of a subject's trials (the offline advantage)
- running: trial n uses only trials 1 to n-1; the first 5 trials use stats from the training subjects
- none: no per-subject scaling

Sensorimotor channels, causal filter, 0.5-3.5 s window:

| Scaling | All trials | Trials 1-5 | 6-15 | 16-30 | 31-45 |
|---|---|---|---|---|---|
| Whole session | 59.9% | 55.7% | 61.2% | 58.4% | 61.9% |
| Running | 60.0% | 55.3% | 62.2% | 59.4% | 60.6% |
| None | 55.8% | 54.7% | 55.4% | 55.3% | 57.0% |

Running minus whole session is +0.1% (95% CI -1.3% to +1.5%): the offline advantage was worth nothing, and a few past trials are enough. Dropping per-subject scaling altogether costs 4.1 points (CI -6.0% to -2.2%), so it matters, it just doesn't need the future. The first 5 trials are weak in every version, so that dip is partly the start of the session itself, not only the missing history. CSP + LDA on the same channels gets 60.8% (all 64: 61.7%).

With all 64 channels the whole-session and running rows are identical. That's not a bug: in every fold, the 10 features gradient boosting keeps are all sensorimotor ones, so it builds the same model either way. Without scaling it picks some other channels and gets 56.1%.

### The decoder on a live stream (step 5)

Steps 1-4 never touched the streaming engine. `experiments/live_decoding.py` does: for each subject, a separate sender process replays the three runs over LSL, and a `LiveDecoder` (`neuromirror/online.py`) decodes them using only what arrives:

- a Butterworth filter run chunk by chunk with its state carried over (`StreamingBandpass`), bit-identical to filtering the whole file
- common average reference per chunk, into a fixed-size ring buffer that refuses to return samples it has already overwritten
- cue markers matched to their exact sample by timestamp
- when a trial's last sample arrives: features, running z-scoring with Welford's algorithm, and the step-4 model for that subject's fold

The test is differential: every live prediction must equal the offline one.

| Run | Subjects | Decisions | Different from offline |
|---|---|---|---|
| Real time (1x) | 1, 42, 104 | 133 | 0 |
| 10x speed | all 106 | 4,768 | 0 |

The 1x and 10x predictions for subjects 1, 42 and 104 are also identical, so replay speed doesn't change anything. The offline reference itself reproduces step 4 (60.0%).

Getting to exact took three fixes, each found by this test:

- scipy's `welch` rounds slightly differently when given several trials at once (about 1e-15), so a trial's features depended on which other trials were in the batch. Live there's only ever one. `band_features` now computes each trial on its own, and step 4 reran with 0 of 3,392 scores changed.
- `HistGradientBoostingClassifier` starts 11 threads for every predict call: 5.1 ms for one trial, versus 0.45 ms on one thread. Invisible offline, where everything is predicted at once. The live decoder runs single-threaded.
- Closing LSL inlets before destroying them sets off liblsl's reconnect machinery (and can crash, per mne-lsl's own notes), so inlets are now destroyed without closing.

Latency from a trial's last sample being due to the decision being made, in real time (1x):

| Stage | Median | p99 | Max |
|---|---|---|---|
| Waiting for the chunk | 25.0 ms | 50.0 ms | 50.0 ms |
| Transport | 1.2 ms | 3.1 ms | 3.5 ms |
| Filter + reference | 0.37 ms | 0.64 ms | 0.67 ms |
| Features | 1.9 ms | 4.1 ms | 7.9 ms |
| Scaling | 0.04 ms | 0.08 ms | 0.15 ms |
| Model | 2.8 ms | 5.1 ms | 8.2 ms |
| Total | 30.9 ms | 59.0 ms | 59.9 ms |

Most of the delay is the chunk size itself: 10 samples at 160 Hz is 62.5 ms, so the last sample of a trial waits on average half that for the rest of its chunk. Processing is about 5 ms. "Waiting for the chunk" counts from the trial's last sample to the newest sample in the pull that delivered it, so if the receiver falls behind and one pull returns several chunks it includes that backlog too.

The first run of this (before the fix in the next section) had the same medians but a worse tail: max 79 ms total, with transport up to 24 ms and features up to 35 ms, because the sender occasionally stalled (max 111 ms late at 1x, 155 ms at 10x). After the fix, sender lateness over the whole rerun was 0.007 ms at p99 at 1x (max under 0.05 ms) and 0.003 ms at p99 at 10x, with one 9.9 ms outlier in 84 minutes. The 10x run's total latency was 6.5 ms median, 11.9 ms p99.

### Sender stalls and real-time scheduling

Instrumenting the sender showed the stalls weren't in NeuroMirror's code: in the same instant a 0.6 ms file read took 18 ms and a 0.3 ms sleep overshot by 16 ms, so the OS had paused the whole process. Saturating the CPU with 11 busy processes reproduced it (max 119 ms late at 10x).

The fix is what audio software does. `neuromirror/realtime.py` puts the send thread on macOS's time-constraint scheduling policy (Mach `thread_policy_set`; `SCHED_FIFO` on Linux), declaring its period, computation and deadline so the scheduler runs it ahead of ordinary work. That alone cut the worst case to 29 ms, and the rest was priority inversion: the normal-priority read-ahead thread got paused while holding Python's interpreter lock, and the real-time sender had to wait for it. Promoting the reader as well, and having it read one-second blocks instead of every 10-sample chunk, removed it.

Sender lateness with all 11 cores busy, S001R04:

| | Max late | Chunks over 5 ms |
|---|---|---|
| Normal threads, 10x | 102.8 ms | 47 |
| Real-time sender only, 10x | 28.6 ms | 8 |
| Real-time sender and reader, 10x (two runs) | under 0.05 ms | 0 |
| Real-time sender and reader, 1x | under 0.05 ms | 0 |

`Replay(realtime=True)` is the default; if the OS refuses, it falls back to normal priority and `replay.realtime_active` says so.

### Stress scenarios and artifact cleaning (step 6)

`neuromirror/scenarios.py` adds documented corruptions on top of a recording: blinks (frontal, spread by distance from the eyes using real electrode positions, random onsets with a refractory gap), muscle bursts (20-60 Hz at the temporal sites), line noise, slow drift, and flat or noisy channels. Each one is reproducible from a seed, keeps a ground-truth list of what it added and where, and gives the same output whatever chunk size it's applied in, so the same corruption can be streamed live or applied to a file and compared exactly. A test confirms it arrives over the stream exactly as applied offline.

`neuromirror/asr.py` is artifact subspace reconstruction (Mullen et al. 2015, the cleaning step used in most real-time EEG pipelines). It calibrates on clean data, then in sliding windows finds components whose power is too far above calibration and reconstructs them from the rest. It can run fully causal or with a short lookahead, and its output doesn't depend on chunk size. On a synthetic burst it removes 87% causal (all of the leftover is in the first 0.1 s) and 100% with 0.1 s lookahead, and it agrees with meegkit's implementation.

`experiments/stress_scenarios.py` trains the step 4 decoders on clean data, then tests them on corrupted data, for all 106 subjects (leave-subjects-out, 10 folds). ASR is calibrated on each subject's eyes-open baseline run (R01) with the same corruption applied. Gap vs the clean, uncleaned decoder:

| Condition | Gradient boosting | CSP + LDA |
|---|---|---|
| Clean | 60.0% | 60.8% |
| Blinks 300 µV | -0.0% (-0.7 to +0.7) | +0.0% (-0.1 to +0.1) |
| Muscle 90 µV | -0.1% (-1.1 to +0.9) | -0.1% (-0.3 to +0.1) |
| Line noise 500 µV | +0.0% (0.0 to 0.0) | -0.9% (-1.6 to -0.2) |
| Drift 800 µV | +0.1% (-0.2 to +0.5) | +0.0% (0.0 to 0.0) |
| C3 flat | -2.3% (-3.6 to -1.0) | -8.7% (-11.1 to -6.3) |
| C4 noisy | -2.8% (-4.4 to -1.2) | -3.4% (-5.2 to -1.6) |
| C3 flat + C4 noisy | -5.3% (-7.1 to -3.5) | -9.0% (-11.4 to -6.5) |

The weaker levels (blinks 75 and 150 µV, muscle 10 and 30, line noise 20 and 100, drift 50 and 200) were all within a point of clean too.

Even at levels well above real recordings, artifacts barely touched either decoder. That's because of how they're built, not luck: both only use the sensorimotor channels, gradient boosting only uses mu and beta power, and CSP only sees 8-30 Hz. Blinks and drift are mostly below that band, line noise is above it, and muscle sits on temporal sites the decoders don't read. The one leak is 500 µV line noise getting through CSP's filter. One caveat: the simulated blinks happen at random times, while real people tend to blink right after a cue, so a blink can line up with a class and fake a signal. That version isn't tested yet.

Bad channels are what hurt, CSP more than gradient boosting: losing C3 cost CSP almost 9 points, close to chance, probably because its spatial filters lean hard on C3, while gradient boosting picks from per-channel features and can fall back on others (not checked yet).

ASR didn't fix any of it:

| Cleaning | Gradient boosting, clean | CSP, clean | GB, C3 flat + C4 noisy | CSP, C3 flat + C4 noisy |
|---|---|---|---|---|
| None | 60.0% | 60.8% | -5.3% | -9.0% |
| ASR k=20, causal | +1.3% (0.0 to +2.5) | -0.7% (-1.6 to +0.3) | -5.4% | -8.7% |
| ASR k=20, 0.1 s lookahead | -0.1% (-1.3 to +1.1) | +0.1% (-0.6 to +0.8) | -5.0% | -8.0% |
| ASR k=10, 0.1 s lookahead | +0.3% (-0.9 to +1.4) | +1.4% (+0.2 to +2.6) | -4.6% | -9.9% |

There was nothing for it to fix on the artifacts, and it isn't built for bad channels: calibration sees the broken channel too and learns it as normal. The ASR k=10 CSP gain (+1.4%) shows up under every artifact condition, but those all share the same underlying data, so it's really one result with a lower bound of +0.2%, out of 128 comparisons. Worth a follow-up, not a claim yet.

On real data I also checked ASR against strong 300 µV blinks directly. Neither this implementation nor meegkit's removes them at the usual cutoffs, even though both remove 100% of a synthetic burst. The eyes-open baseline already contains natural blinks (45 µV RMS at Fpz), so ASR calibrates to treat blinks as normal. ASR removes rare bursts, not blinks.

So for this decoder the thing to handle live is bad channels, not artifacts: detecting a channel that goes flat or noisy mid-session and repairing or dropping it.

### Catching and repairing bad channels live (step 7)

`neuromirror/bad_channels.py` watches every channel and repairs the ones that break, as the data streams in.

- **Repair** is spherical spline interpolation (Perrin et al. 1989): a broken channel is rebuilt from a smooth surface fit through the others. Matches MNE's implementation to 2e-11.
- **Detection** asks whether each channel still agrees with what its neighbors predict, in 1 s windows every 0.25 s. Predicting every channel from all the others would mean 64 spline fits per window, but there's a closed-form shortcut for leave-one-out (the same identity used for kernel ridge regression), so it's one matrix. Checked against refitting.
- **Deciding** uses CUSUM (Page 1954) on the Fisher-transformed correlation: each channel builds up evidence it's broken, and gets flagged only when the evidence crosses a limit, then needs sustained good evidence to be released. One odd window can't flip a channel.
- Runs before CAR, so a noisy channel doesn't get averaged into every other channel. Doesn't look ahead, output doesn't depend on chunk size, and `LiveDecoder(cleaner=...)` runs it live with the same exact live-equals-offline test as step 5.

What didn't work: PREP's amplitude test (Bigdely-Shamlo et al. 2015) flagged every blink as a broken channel when used on 1 s windows instead of a whole recording. Blinks are big but neighbors agree with them, so agreement is the better signal. A fixed yes/no rule per window flipped channels 4-14 times a minute on clean data, which is why it's CUSUM now. I tuned the CUSUM limits on 6 subjects (1, 2, 3, 10, 50, 77) and the detection numbers below leave them out.

`experiments/bad_channel_repair.py`, all 106 subjects, gap vs clean without repair:

| Condition | Gradient boosting | | CSP + LDA | |
|---|---|---|---|---|
| | no repair | repair | no repair | repair |
| Clean | | -0.4% (-1.6 to +0.7) | | +0.6% (-0.8 to +2.0) |
| C3 flat from start | -2.3% | -0.9% | -8.7% | -0.9% |
| C3 flat at 60 s | -2.0% | -0.4% | -4.2% | -0.0% |
| C4 noisy from start | -2.8% | -1.4% | -3.4% | -0.5% |
| C4 noisy at 60 s | -3.0% | -2.4% | -1.6% | -0.9% |
| Both from start | -5.3% | -2.6% | -9.0% | -0.9% |
| Both at 60 s | -4.7% | -1.8% | -4.5% | -1.0% |

Repair gets CSP back to within a point of clean in every case, and it costs nothing on clean data. Gradient boosting gets about half its loss back.

Detection, on the 100 subjects not used for tuning:

| | Caught | Median delay | 95th percentile | Max |
|---|---|---|---|---|
| C3 goes flat at 60 s | 300 / 300 | 2.5 s | 3.3 s | 10.8 s |
| C4 goes noisy at 60 s | 292 / 300 | 3.3 s | 11.5 s | 58.3 s |

Noisy channels are slower to catch when the channel was already loud: the added noise hurts agreement with neighbors less. On clean data it flags about 2 channels a minute, mostly T10, T9, Ft8, T8 and F8. Those are edge and eye-adjacent electrodes that often really are poor in this dataset (subject 5 has its whole lateral ring flagged), but Fc6 shows up too, which is a sensorimotor channel.

Is the leftover loss from detection or from the repair itself? As a one-off check, I repaired the known-bad channel from the first sample with no detection at all. That gave C3 flat -0.9% (GB) / -1.0% (CSP) and C4 noisy -1.4% / +0.2%, the same as live detection. So detection isn't the bottleneck anymore. What's left is information the interpolation can't bring back, which hurts gradient boosting more because its features are per channel.

One bug the benchmark caught: the first version capped flagged channels at 25%, and when a subject hit the cap it threw away the whole update, so a newly broken C4 could never be added and nothing could be released. Recoveries now always go through and new channels queue by evidence.

#### Can a better decoder get the rest back?

`experiments/missing_channels.py` tries the two standard ways to make a decoder cope with a missing input, on every one of the 21 sensorimotor channels lost (one at a time) plus C3 and C4 together:

- **Dropout training**: train on the clean data plus a copy where a random channel has been interpolated, so the model learns not to lean on any one channel.
- **Reduced models**: when a channel is lost, use a model trained without that channel's features at all. Saar-Tsechansky & Provost (2007) found this generally beats filling in the missing values.

Paired against plain interpolation with the normal model (106 subjects):

| | Any one channel lost (average) | C3 | C4 | C3 + C4 |
|---|---|---|---|---|
| Plain interpolation, gap vs clean | -0.2% | -0.9% | -1.4% | -2.0% |
| Dropout training vs plain | -0.4% (-1.4 to +0.7) | -0.2% | -0.6% | -0.8% |
| Reduced model vs plain | +0.0% (-0.2 to +0.2) | -0.4% | +1.2% (-0.1 to +2.5) | -0.6% |
| CSP: reduced vs plain | | +0.9% (-0.4 to +2.2) | -0.1% | +0.3% |

Neither beats plain interpolation. Losing any of 19 of the 21 channels costs gradient boosting 0.6 points or less; only C3 and C4, over the hand areas, cost more. So what's left really is information only those two electrodes carry, and the decoder can't get it back from the neighbors. The live pipeline keeps plain interpolation.

### Can the decoder cheat with eye movements? (step 8)

The step 6 blinks happened at random times, so they couldn't carry information about the class. Real eyes aren't like that: people blink right after a cue, and in this dataset the target appears on the left or right of the screen, so they also glance toward it. Step 3 already saw eye channels decode about as well as motor channels in the first second. A decoder that's quietly reading eyes looks fine offline and fails the moment the user holds their gaze still.

Two new scenarios in `scenarios.py`, both placed relative to the recording's own cues:

- `CueBlinks`: a blink 0.3-0.6 s after a cue, with a probability that can differ by class.
- `Saccades`: a glance toward the target side (left for T1, right for T2) 0.15-0.3 s after the cue, held through the trial and back. The field is a horizontal dipole across the eyes that fades with distance, set so central sites get about 10% of what F7/F8 get, in line with measured eye-movement propagation (Croft & Barry 2000).

`experiments/eye_confounds.py` puts the confound in the whole dataset, training and test, like a real recording would have it. Two numbers per decoder: how much accuracy goes up (did the confound help?) and how much it falls when the same model is then tested on clean data (has it come to depend on the confound?). It also adds gradient boosting on all 64 channels, and a 0-3 s window starting at the cue next to the usual 0.5-3.5 s.

| Window | Condition | Decoder | Trained and tested with it | Then tested on clean |
|---|---|---|---|---|
| 0-3 s | Blinks mostly on T1 (80/20) | GB, all channels | -0.8% (-3.2 to +1.6) | **-6.6% (-8.3 to -5.0)** |
| 0-3 s | Blinks mostly on T1 | GB, sensorimotor | +0.0% | -0.5% (-1.2 to +0.2) |
| 0-3 s | Blinks mostly on T1 | CSP, sensorimotor | +0.0% | -0.0% |
| 0.5-3.5 s | Blinks mostly on T1 | GB (both) | -0.1% | -0.6% (-1.1 to -0.1) |
| either | Blinks on every cue, same for both classes | all | within a point | within 0.2 |
| either | Saccades 25-100 µV | all | within 0.5 | within 0.1 |

The first row is the one to remember. Its accuracy looks normal, 60.7% against 61.4% clean, so nothing seems wrong. But the model has swapped motor features for blink features, and on clean data it loses 6.6 points. Accuracy alone would never catch it; testing on the confound-free version does. Keeping the decoders to sensorimotor channels mostly prevents it, and starting the window at 0.5 s cuts it further, though a small dependence (-0.6%) is still there because some blinks run into the window.

Saccades didn't matter at all, even at 100 µV inside the window. All the features are 4 Hz and up, and a filtered eye movement is almost entirely below that. A decoder using slow potentials (below 4 Hz) would be exposed; this one isn't.

### Dropped samples and stalls (step 9)

Wireless EEG loses packets, in bursts, and streams sometimes freeze and then dump their backlog. `neuromirror/network.py` models both:

- **Loss** follows a Gilbert-Elliott channel (Gilbert 1960, Elliott 1963): packets switch between a good and a bad state as a two-state Markov chain, so losses come in bursts like real radio links. You set the overall loss rate and the mean burst length; the transition probabilities follow from those. Checked on long runs: 1.00 ± 0.05% loss and 0.50 ± 0.01 s bursts for a 1% / 0.5 s target.
- **Stalls** hold every chunk that comes due during the stall, then release them all at once.
- `Replay(network=...)` applies both over LSL. Lost samples are never sent, everything that is sent keeps its true timestamp, and every fault is logged.

The step 5 decoder assumed samples were contiguous. A dropped burst would have shifted every later trial window by the size of the gap, with no error. `LiveDecoder` now finds gaps from the timestamps, fills them by linear interpolation between the last sample before and the first after (it only learns about a gap once the next sample arrives, so this doesn't look ahead), reports how much of each trial was filled, and can abstain past a set fraction. It still matches offline exactly: a test with 8% bursty loss, including a stream whose first samples never arrive, gets identical features to the offline pipeline run on what the receiver actually got. Out-of-order samples are refused.

`experiments/network_dropouts.py`, all 106 subjects, accuracy with abstentions counted as chance:

| Loss | Ignore gaps (old behavior) | Fill | Fill, abstain over 10% missing |
|---|---|---|---|
| None | 60.0% | 60.0% | 60.0% |
| 1%, 50 ms bursts | 60.2% (98.8% decided) | 60.4% | 60.5% |
| 5%, 50 ms bursts | 59.2% (95.3% decided) | 60.5% | 59.1% (93.2% decided) |
| 10%, 50 ms bursts | 58.1% (89.8% decided) | 59.3% | 56.0% (57.0% decided) |
| 1%, 500 ms bursts | 59.9% (99.1% decided) | 60.4% | 59.6% (96.7% decided) |
| 5%, 500 ms bursts | 59.4% (94.8% decided) | 60.0% | 58.2% (84.0% decided) |

Filling is best everywhere and loses less than a point even at 10% loss. Band power over 3 s just isn't sensitive to a few short bridged gaps. Ignoring gaps mostly loses trials rather than accuracy: when the cue's own sample is dropped, the old decoder can't place the trial at all. The misalignment itself barely matters here, because a 0.1-0.3 s shift doesn't change 3 s of band power, but a decoder that depends on exact timing (an ERP speller, say) would be hurt. Abstaining throws away more than it saves for this decoder.

### Self-paced decoding (step 10)

Everything so far was cue-paced: the decoder was told when a trial started and only had to say left or right. A real user doesn't get cues, so the decoder has to work out on its own when something is happening. `neuromirror/self_paced.py` decodes 1 s windows every 0.25 s as rest, left or right, and turns the stream of probabilities into commands with either CUSUM on the log-likelihood ratio against rest (the same sequential test as the bad-channel detector) or a dwell rule (probability over a level for 1 s). Each fires at most once per second.

`experiments/self_paced.py` scores it the way asynchronous BCIs are scored: a hit is a correct command during a task period (plus 1 s), wrong class is a wrong one, and anything during rest is a false alarm, per minute of rest. Thresholds are picked on other subjects for a target false-alarm rate, and every result is compared with random commands at the same rate.

| Trigger | False alarms / min | Task periods hit | Random | Wrong class | Random |
|---|---|---|---|---|---|
| CUSUM | 0.83 | 7.0% | 4.7% | 4.5% | 4.6% |
| CUSUM | 1.80 | 14.0% | 9.3% | 9.6% | 9.1% |
| CUSUM | 3.33 | 22.4% | 14.5% | 16.4% | 14.5% |
| Dwell | 1.13 | 10.2% | 6.3% | 5.9% | 6.3% |
| Dwell | 2.49 | 19.0% | 11.8% | 12.1% | 11.8% |

This decoder isn't ready for self-paced use. It fires during task periods somewhat more than chance, but when it fires it can't tell left from right any better than random. Checking why: on 1 s windows, rest vs task has an AUC of only 0.63 (0.61 to 0.65), and left vs right is 55.5% (54.2 to 56.9), down from 60% on full 3 s trials. Weak evidence on half-rest data means the model mostly says rest. The step 5 number (60% cue-paced) said nothing about this; you only see it by decoding without cues.

### A better decoder: Riemannian geometry and re-centering (step 11)

Band power throws away how channels move together. A covariance matrix keeps it, but covariance matrices don't live in a flat space: they sit on a curved manifold (symmetric positive definite matrices), where averaging or subtracting them like ordinary vectors gives the wrong answer. `neuromirror/riemann.py` does the geometry from scratch: the affine-invariant distance, the Karcher mean (fixed-point iteration), geodesics, and the tangent space map that flattens the matrices around a reference point so a linear classifier can use them (Barachant et al. 2012). Everything is checked against pyriemann in the tests, and against the textbook properties (the mean is affine-invariant, whitening by the mean centers the data at the identity).

The bigger idea is re-centering (Zanini et al. 2018). Most of what makes subjects look different is their own baseline covariance (head shape, impedances, how strong their rhythms are). Whitening each subject's matrices by that subject's own mean puts everyone at the identity, so a model trained on other people transfers better. It needs no labels, so it can run live: the reference is a running Riemannian mean of every 1 s window so far, updated by stepping along the geodesic toward each new window with weight 1/n (the recursive Karcher estimator, Ho et al. 2013). A trial uses the reference as it stands when the trial is decided, so nothing looks ahead.

`experiments/decoder_comparison.py`, all 106 subjects, leave-subjects-out (10 folds), everything causal-filtered, sensorimotor channels, logistic regression on the tangent vectors. The band-power baseline here reproduces the step 10 numbers exactly; its trial accuracy (59.1%) is a bit under step 4's 60.0% because the whole recording is causal-filtered here.

| Decoder | Trials, left/right | 1 s windows, rest/left/right | Rest vs task (AUC) | 1 s windows, left/right |
|---|---|---|---|---|
| Band power + boosting (before) | 59.1% | 50.2% | 0.627 | 55.0% |
| Tangent space, 8-30 Hz | 63.3% | 49.2% | 0.659 | 59.7% |
| Tangent space, 8-30 Hz, re-centered | **66.5%** | 54.3% | 0.689 | **61.7%** |
| Tangent space, 5-band filter bank, re-centered | 64.7% | 54.3% | **0.695** | 61.2% |

Paired against the old decoder, re-centered 8-30 Hz gains +7.5 points on trials (CI +5.3 to +9.7) and +6.7 on 1 s left/right (+5.2 to +8.3). Geometry alone gives about half of that; re-centering the other half.

Self-paced, same scoring as step 10, CUSUM trigger:

| Decoder | False alarms / min | Task periods hit | Random | Wrong class | Random |
|---|---|---|---|---|---|
| Band power (before) | 1.80 | 14.0% | 9.3% | 9.6% | 9.1% |
| Re-centered 8-30 Hz | 1.84 | 22.7% | 10.6% | 8.7% | 10.7% |
| Re-centered filter bank | 1.80 | 27.2% | 12.7% | 11.3% | 12.4% |
| Re-centered 8-30 Hz | 0.93 | 13.0% | 5.6% | 3.7% | 5.8% |
| Re-centered filter bank | 0.90 | 16.4% | 7.4% | 5.9% | 7.5% |

This is the first decoder that actually does something without cues: about twice the random hit rate, and wrong-class commands now below random instead of equal to it, so when it fires it mostly picks the right hand. It's still far from usable (a quarter of task periods caught at almost two false alarms a minute), but the direction is clear. The filter bank finds more of the task periods; the single 8-30 Hz band is better at left vs right.

### The new decoder on a live stream (step 12)

`LiveRiemannDecoder` (`neuromirror/online.py`) runs the re-centered 8-30 Hz decoder on the stream. Every 0.25 s it takes the newest 1 s window, computes its covariance and steps the running mean toward it; the mean carries over from run to run, like the offline version. When a trial's last sample arrives it computes the trial covariance and maps it to the tangent space at the reference *as it was at that sample*, even if a big chunk has already brought newer windows. Gap filling, bad-channel repair and abstention come along for free: both live decoders now share one streaming core (`StreamDecoder`) and only differ in how they classify.

A unit test checks the live tangent vectors bit for bit against an offline computation, over two runs and chunk sizes of 1, 7 and 50 samples, including a trial that ends exactly on a window boundary. Then the same real-LSL test as step 5 (`experiments/live_riemannian.py`):

| Run | Subjects | Decisions | Different from offline |
|---|---|---|---|
| Real time (1x) | 1, 42, 104 | 133 | 0 |
| 10x speed | all 106 | 4,768 | 0 |

The offline reference reproduces step 11 (66.5%), and 1x and 10x agree. Latency at 1x, next to the band-power decoder from step 5's rerun:

| Stage | Band power, median / p99 | Re-centered, median / p99 |
|---|---|---|
| Waiting for the chunk | 25.0 / 50.0 ms | 25.0 / 50.0 ms |
| Transport | 1.5 / 3.4 ms | 1.3 / 3.4 ms |
| Filter + reference (+ running mean for the new one) | 0.45 / 0.70 ms | 0.49 / 4.6 ms |
| Features | 1.8 / 4.5 ms | 2.0 / 3.5 ms |
| Model | 3.0 / 5.9 ms | 0.7 / 2.2 ms |
| Total | 32.1 / 61.4 ms | 29.8 / 58.6 ms |

So the better decoder costs nothing in speed: covariances cost about the same as band power, the linear model is faster than boosting, and both are tiny next to the chunk wait. The p99 of the "filter + reference" stage is the running mean update, which happens every 40 samples, so it lands in some chunks and not others.

Building this turned up a bug from step 9: the live decoder got a `speed` setting so it can tell a gap from fast replay, but `live_decoding.py` never passed it, so its 10x run would have stopped with an "out of order" error. The tests set speed themselves, so they didn't notice. Fixed, the error now asks whether speed matches the replay, and step 5 was rerun: identical predictions at 1x and 10x, 0 mismatches.

### The stress tests again, on the new decoder (step 13)

`experiments/riemann_stress.py` reruns steps 6-9 on the re-centered decoder, 51 conditions, all 106 subjects. Everything goes through `LiveRiemannDecoder` itself (streamed in-process in 10-sample chunks, faults and all), recording the exact tangent vectors it computes, so there's no second copy of the pipeline that could quietly differ. Models are trained on clean data from other subjects (with repair on, if the test has repair on). Check first: the clean condition reproduces step 12 exactly for every subject (66.5%).

- **Artifacts** (blinks, muscle, drift up to 800 µV): no effect, all within ±0.1. Only 500 µV line noise costs anything, -0.9 (CI -1.8 to -0.0), the same as CSP in step 6.
- **Eye confounds**: no cheating. Trained on blinks that mostly come with left-hand trials, then tested on clean data: +0.0 in the 0.5-3.5 s window, -0.1 in the 0-3 s window. Saccades nothing either. Covariances at 8-30 Hz just don't see eye movements.
- **Dropouts**: gap filling holds it within 0.6 points at 10% loss. Ignoring gaps costs more than it did for band power (-3.3 at 10%, 50 ms bursts), so filling stays on.
- **Bad channels** are the weak spot:

| Condition | Old: boosting / CSP | New, no repair | New, repair on |
|---|---|---|---|
| Clean | 60.0% / 60.8% | 66.5% | 66.3% |
| C3 flat from start | 57.6% / 52.0% | 63.8% | 65.9% |
| C3 flat at 60 s | 58.0% / 56.6% | 61.3% | 64.8% |
| C4 noisy from start | 57.1% / 57.3% | 62.5% | 65.5% |
| C4 noisy at 60 s | 57.0% / 59.1% | **54.7%** | 63.9% |
| Both from start | 54.6% / 51.8% | 59.5% | 63.8% |
| Both at 60 s | 55.2% / 56.3% | **52.2%** | 62.7% |

(Old columns are step 7 without repair, except clean.) Without repair, a channel that fails partway through hurts the new decoder more than the old one: -11.8 and -14.3 points. A noisy channel bends the whole covariance matrix, not just its own features, and the re-centering reference is still built from the healthy part of the session. When the channel is bad from the start, re-centering soaks most of it up, which is why "from start" is milder. In this test the channel fails 60 s into every run and is fine again at the start of the next, so the geometry flips back and forth three times per subject.

I tried two fixes for the stale reference: forgetting (cap the update weight at 1/N, so the mean tracks roughly the last 30, 60 or 120 s), and restarting the mean's count whenever the bad-channel detector changes something. Neither is a clear win. A 30 s memory gets C4 noisy at 60 s from -11.8 to -9.9 but costs a little on clean data and on the from-start cases, and the restart helps some conditions and hurts others about equally. All of them are in `results/riemann_stress.json` under "variants"; the default stays the plain running mean.

So the rule is: run this decoder with bad-channel repair on. It costs nothing on clean data (-0.2, CI -0.9 to +0.5), and with it the new decoder beats the old one in every condition here, worst case 62.7% against the old decoder's 60%-ish on clean data.

### Self-paced decoding live (step 14)

`LiveRiemannDecoder` can now also run step 11's self-paced decoder on the stream. Every 0.25 s, right after it updates the running mean, it maps the newest 1 s window to the tangent space at that mean, gets rest/left/right probabilities from a second model and feeds them to the CUSUM trigger, which may fire a command. The cue-paced trial decisions keep running next to it from the same stream.

A unit test checks the window vectors and commands against an offline run of the same trigger, for chunk sizes of 1, 10 and 50 samples. Then over real LSL (`experiments/live_self_paced.py`), at the 1 false alarm per minute setting. Each subject's threshold is picked on the other subjects, exactly as in step 11:

| Run | Subjects | Windows | Commands | Different from offline |
|---|---|---|---|---|
| Real time (1x) | 1, 42, 104 | 4,357 | 76 | 0 |
| 10x speed | all 106 | 156,030 | 1,195 | 0 |

Trial decisions didn't change either, and 1x and 10x gave identical commands. The offline side reproduces step 11 (0.93 false alarms/min, 13.0% of task periods hit, 3.7% wrong class), and so do the live commands at 10x, since they're the same commands. (The 1x run's own rates, 1.41/min and 27.8%, are just those 3 subjects.)

Latency per window at 1x, from when the window's last sample was due:

| Stage | Median / p99 |
|---|---|
| Waiting for the chunk | 0 / 0 ms |
| Transport | 1.8 / 3.7 ms |
| Covariance, running mean, tangent vector | 4.1 / 5.4 ms |
| Model + trigger | 1.0 / 1.7 ms |
| Total | 7.0 / 10.1 ms |

There's no chunk wait because windows end every 40 samples and chunks are 10, so a window always ends on a chunk's last sample. A command goes out about 7 ms after the sample that triggered it, well inside the 250 ms between windows. One 10x window took 1.4 s (p99 there is 5.7 ms). That's a single stall in an 84-minute run; the commands still matched exactly, because the decoder catches up from the buffer instead of skipping.

## The live benchmark (step 15)

Steps 5-14 were each their own script, written for one decoder. `neuromirror/benchmark.py` turns all of it into one run: give it a dataset and a decoder, and it trains leave-subjects-out, streams every subject through the decoder live under 29 conditions, checks live against offline and writes a live-readiness report (`results/live_readiness.md`).

A decoder (`neuromirror/decoders.py`) has to provide:

- `prepare(runs, task)`: whatever it needs from a subject for training, computed offline. This runs once per subject in parallel and gets cached, so 10 folds don't redo the work.
- `fit(prepared)`: train on the training subjects.
- `stream(fitted, channels, task)`: a live decoder that takes samples and events as they arrive.
- `offline(fitted, prepared)`: the same decoder run offline, used as the reference the live version has to match.

A dataset (`neuromirror/datasets.py`) lists subjects, gives each subject's runs and says which events are classes and which are rest. PhysioNet was the only one at this point; step 16 adds four from OpenNeuro.

What a run does:

1. **Live vs offline**: every subject live (10-sample chunks) against the offline reference; 3 subjects again in chunks of 1 and in uneven chunks (1, 7, 50, 3, 23, 160); the same 3 over real LSL at 1x and 10x. Decisions and commands have to be identical. Probabilities can differ in the last digits: averaging across channels for a 1-sample chunk adds the numbers in a different order than for a 10-sample chunk, so the rounding changes around 1e-13. The report shows the largest difference.
2. **Stress**: blinks, muscle, line noise and drift (3 sizes each), C3/C4 failing from the start or at 60 s, and 5 network loss patterns, each scored as a paired gap against clean.
3. **Shortcut check**: trained with cue-locked blinks or saccades, tested on clean data.
4. **Self-paced**: if the decoder scores windows, CUSUM thresholds are picked on other subjects for 0.5, 1 and 2 false alarms a minute, then scored against random commands.
5. **Latency**: per stage, over real LSL at 1x and 10x.

The report turns these into pass/flag lines with the rules written out: live must match offline exactly, p99 latency under 100 ms at 1x, accuracy CI above chance, no condition losing more than 1 point (CI below 0), no shortcut losing 2 points or more.

Check first: the benchmark is new code doing what steps 5-14 did, so it has to give the same answers. `experiments/live_benchmark.py` runs it for three decoders and compares 40 numbers against the earlier results. All 40 match: step 12's offline accuracy for every subject, every step 13 condition (with and without repair), step 14's self-paced commands for every subject, and step 5's band-power accuracy for every subject when run with step 5's folds. A few summary numbers differ in the last digit (about 1e-16) because the old scripts added subjects up in fold order. The trial counts are identical.

| | Band power | Re-centered | Re-centered + repair |
|---|---|---|---|
| Live matches offline | pass | pass | pass |
| p99 latency at 1x | 70.1 ms | 63.8 ms | 64.8 ms |
| Clean accuracy | 59.1% | 66.5% | 66.3% |
| Worst stress condition | -4.3 (both bad, from start) | -14.3 (both bad, at 60 s) | -3.6 (both bad, at 60 s) |
| Shortcut through eye movements | none | none | none |
| Self-paced at ~1 false alarm/min | not supported | 13.0% hit (random 5.6%) | 12.5% hit (random 5.6%) |

The whole run takes about 25 minutes for band power and 40-45 minutes for the re-centered decoders on this laptop, including 20 minutes of real-time LSL each. Adding a decoder means writing those four methods; adding a dataset means listing subjects and runs.

## More datasets from OpenNeuro (step 16)

Everything up to step 15 ran on PhysioNet, so the obvious question was whether any of it holds up on other recordings. I went through the EEG datasets on OpenNeuro (487 of them) and picked four that each test something different:

| Dataset | What it is | Why it's here |
|---|---|---|
| ds003810 | motor imagery vs rest, 10 people, 15-channel low-cost headset at 125 Hz | cheap hardware, sparse montage, 50 Hz mains |
| ds004362 | the same PhysioNet recordings, converted to BIDS (EEGLAB files) | same data, different format: results should be identical |
| ds006593 | P300 speller, 21 people, 19-channel dry headset at 300 Hz | a completely different kind of BCI (flashes, not imagery) |
| ds005342 | sit/stand motor imagery, one 64-minute recording per person | long recordings, and the original BCI's own online decisions are in the events |

`neuromirror/openneuro.py` downloads them. OpenNeuro's S3 bucket only gives about 33-75 KB/s per connection from here, so it opens 16 at once and resumes partial files.

### What broke

Running new data through the benchmark found real bugs, which was kind of the point:

- **Blank units.** ds003810's EDF files leave the unit field empty, so the reader took them as volts and every channel came out around 100 V. Now the reader falls back to the sidecar's unit when the header says nothing, and flags any recording whose amplitude isn't plausible EEG. (A first version of this fix scaled EEGLAB files twice, since MNE already converts those. Caught by the same amplitude check.)
- **Decimal commas.** ds005342's events.tsv writes onsets like `5,004`, so every event was skipped. Parsed now, with one issue in the report.
- **Off-by-one trials.** At 125 Hz the offline trial end rounded to 438 samples and the live one to 437, so the re-centered decoder disagreed with itself on 7 of 10 subjects. PhysioNet's 160 Hz hid it. The trial length is rounded once now.
- **Half-sample cues.** Cues that land exactly halfway between two samples rounded one way offline and the other way live, because live compares float timestamps (0.0039999999 vs 0.0040000001). Both now use the same rule. Only a handful of trials on two subjects, but live == offline is supposed to be exact.
- **PhysioNet assumptions.** The muscle scenario only knew PhysioNet's temporal channel names, line noise was always 60 Hz, and the cue-locked blink scenario looked for PhysioNet's labels (T1/T2), so on every other dataset it added nothing at all and the shortcut check was testing clean data. All three follow the dataset now.
- **LSL discovery.** One run died because the receiver never found a stream. LSL finds streams over UDP, and one lost packet was enough. The benchmark retries discovery now.

After all of that, PhysioNet still reproduces the earlier steps exactly (33 of 33 checks; see the repair change below for why it's 33 now).

### Results

| | ds003810 (low-cost) | ds004362 (PhysioNet in BIDS) | ds006593 (P300) |
|---|---|---|---|
| Live matches offline | pass, all 10 subjects | pass | pass, all 21 subjects |
| p99 latency at 1x | 80 ms | 59-64 ms | 33 ms |
| Band power | 56.5% | 59.1% | |
| Re-centered | 73.2% | 66.5% | |
| Re-centered + repair | 73.2% | 66.4% | |
| ERP (shrinkage LDA) | | | 61.9% balanced per flash, 23.5% letters (chance 10%) |

- **ds004362 matches the PhysioNet EDF run on all 90 comparisons**, every subject and every condition. Same recordings, different file format, same answers. Good sign the reader is doing its job.
- **The re-centered decoder does better on the cheap headset (73%) than on PhysioNet (66%).** Different task though: imagery vs rest is easier than left vs right.
- **Bad channels hurt more on 15 channels.** C3 or C4 failing costs 7-10 points and both together 14-17, with or without repair. A flat channel is always detected, so this isn't the detector: rebuilding C3 from neighbours 6 cm away just doesn't recover a focal mu rhythm. On PhysioNet's 64 channels repair got most of it back.
- **Muscle and line noise matter here** (up to -6 and -11 points at the biggest sizes), where on PhysioNet they cost nothing. Fewer channels to average them out, and the decoder uses all 15 instead of a sensorimotor subset.

### Bad-channel repair on a sparse headset

The first ds003810 run had repair costing 4 points on clean data (69.0% vs 73.2%). The detector predicts each channel from the others and flags it when the correlation drops, with fixed thresholds tuned on PhysioNet. On 15 channels the edge electrodes (F7, F8, T3, T4) are far from everything, so even healthy ones only correlate about 0.55-0.9 with their prediction, and they kept getting flagged on and off. Cutting PhysioNet down to the same 15 channels showed the same thing, so it's the montage, not the headset.

Fix: the detector now learns each channel's normal correlation from the training subjects (5th percentile) and only flags a big drop below that. Central channels keep the old thresholds. It still catches the real problems (subject 9's Pz is nearly dead and gets flagged 99.8% of the time).

- ds003810: repair now costs nothing (73.2%, same as without).
- PhysioNet, all 106 subjects, paired against the old detector: every one of 23 conditions within half a point, every CI includes 0, clean +0.1. Band power and plain re-centered came out bit-identical, as they should.

The 7 reproduction checks that compared repair against step 13 were dropped, since step 13 used the old detector.

### The P300 speller

New decoder for this one: band-pass 0.5-12 Hz (causal), average each channel in 50 ms bins over 0-0.8 s after the flash, shrinkage LDA with equal priors (Blankertz et al. 2011). Only 1 in 11 flashes is a target, so the benchmark scores balanced accuracy here; plain accuracy would give 91% for always saying "not a target".

A speller doesn't decide per flash: it adds up the evidence for each letter over the inquiry and picks the best one. The benchmark does that too, and live picks exactly the same letters as offline (18,900 letters). 23.5% after a full inquiry against 10% chance, about 0.9 bits/min. Low, but this is a dry headset with no calibration on the person, trained on everyone else. This dataset only flashes each letter once per inquiry, so the "fewer flashes" rows in the report mostly measure whether the target has been shown yet.

What the stress tests say about it: slow drift wrecks it (-5 to -11 points), because the P300 is slow, so the filter has to let low frequencies through. Blinks barely matter (-1 point at 300 uV), and network loss doesn't matter.

### Sit/stand (ds005342)

32 people, imagining standing up or sitting down vs staying idle. The first try ran the laptop out of memory (64-minute recordings, copied into every worker), so this dataset runs with 4 workers.

| | Band power | Re-centered | Re-centered + repair |
|---|---|---|---|
| Clean | 75.3% | 76.3% | 76.0% |
| Live matches offline | all 32 | all 32 | all 32 |
| p99 latency at 1x | 53 ms | 39 ms | 39 ms |

- **C4 going noisy costs band power 13 points**, the re-centered decoder 3, and with repair nothing (-0.7). Same pattern as PhysioNet: repair earns its keep when a channel goes bad.
- **Muscle is the big one**: -10 to -13 points at 90 uV for every decoder, repair included.

### Training on the person, then decoding their online trials

This dataset is the only one here with a real online session. Each person did 90 cued trials per movement to calibrate the original BCI, then 30 online trials where it was controlling things. So instead of training on other people, I trained on each person's own 90 offline trials per movement and decoded their 30 online ones, live and offline.

| | Band power | Re-centered |
|---|---|---|
| Online accuracy | 79.8% (77.0-82.7) | 84.1% (80.6-87.6) |
| Sit-to-stand / stand-to-sit | 80.4% / 79.3% | 83.5% / 84.7% |
| Subjects above chance (binomial p < 0.05) | 32 of 32 | 30 of 32 |
| Live matches offline | all 32, largest difference 0 | all 32, largest difference 0 |

Training on the person beats training on everyone else (84% vs 76% for re-centered). Not surprising, but nice to see it hold up on trials recorded later, under a different setup (online, with feedback).

### Comparing with the original BCI

The plan was to line our decisions up against the original BCI's, trial by trial. That doesn't work. Its markers only log the first correct output: 1,919 online trials, 95.6% of them get a correct marker (median 3.7 s), 4.4% time out at 15 s, and 0 wrong outputs are logged anywhere. The paper (Triana-Guzman et al. 2022) reports 94.7% and 96.6% online accuracy, which is the same number: correct within 15 s.

That's a different kind of number. Their BCI labels a 0.2 s window at a time and issues a command once it sees the same label 5 times in a row, and it keeps going until it gets the right one or runs out of time. Under that rule even a coin flip scores well. With about 12 s of windows (exact calculation, in `experiments/online_comparison.py`):

| Per-window accuracy | Any 5 in a row | 5 in one 1 s epoch |
|---|---|---|
| 50% (guessing) | 62% | 32% |
| 60% | 89% | 62% |
| 70% | 99% | 89% |
| 80% | 100% | 99% |

The paper doesn't say whether the 5 have to fit in one epoch, so it's somewhere between the two columns. Either way, 95% means roughly 65-75% per window, a normal motor imagery decoder. Not a knock on the paper, but it's why a live score needs chance worked out under the same rule. The benchmark's self-paced scoring does that (commands vs random commands).

So there's nothing to fix on our side, and the fair comparison is the one above: same training data (their offline trials), same test trials.

### Line noise fooling the detector

The first sit/stand run had repair losing 14 points under heavy line noise (500 uV), while the same decoder without repair lost under 1. The decoder filters to 8-30 Hz before the detector sees anything, but a 4th-order Butterworth only takes 60 Hz down by about 39 dB, which leaves around 6 uV, about as big as the EEG itself. The scenario gives every channel its own phase, so that leftover doesn't line up across channels, and the detector (which predicts each channel from its neighbours) decided healthy channels were broken and started replacing them.

Fix: the detector now notches out the mains frequency on its own copy of the data before judging channels, and still repairs the real data. That's what PREP does too (remove line noise before looking for bad channels). The decoder's input doesn't change, so the steps 11-14 reproduction checks still apply. New tests check that line noise alone isn't flagged, that a dead channel is still caught through it, and that the notch doesn't care about chunk size.

Repair reran on all four motor imagery datasets; band power and plain re-centered are untouched (bit-identical).

| Repair under 500 uV line noise | Before | After |
|---|---|---|
| ds005342 (sit/stand) | -14.3 | -1.1 |
| ds003810 (low-cost) | -11.4 | -10.0 |
| PhysioNet | -0.9 | -1.0 |

Nothing else moved by more than 0.6 points. PhysioNet still reproduces 33 of 33 earlier checks, and ds004362 still matches it on 90 of 90.

The -10 on ds003810 is left over from the decoder itself (plain re-centered loses 9.8 there too). At 125 Hz the 50 Hz mains sits much closer to the filter's 30 Hz edge. A notch in the decoder would fix that, but it would change every earlier result, so for now it's a documented weak spot rather than a quiet change.

## Spikes and behavior (step 17)

Everything so far was EEG: one regular stream of samples. Intracortical data is a different shape. Spikes are events at irregular times, behavior comes at its own rate, and trials are intervals. This is also what SomatoSense needs, so it was the next thing to build. Data: Area2_Bump from the Neural Latents Benchmark (DANDI 000127), a monkey reaching with a manipulandum while 65 units in somatosensory area 2 were recorded. On about half the trials the arm gets bumped first.

`neuromirror/session.py` reads NWB files into one session: spikes, every time series it can find (here hand position and velocity, forces, joint angles and 39 muscle lengths, all at 1 kHz), and the trials table. It flags unsorted or duplicate spikes, irregular timestamps and spike times that aren't on any grid. Area2_Bump came out clean: no issues, no NaNs inside trials.

### Two problems EEG never had

- **Bin edges.** Every spike time in this dataset is a whole millisecond, so with 5 ms bins a fifth of all spikes sit exactly on a bin edge. In floating point 0.015 / 0.005 is 2.9999999999999996, so a spike can land in the wrong bin, and land differently live than offline. Same family as the half-sample cue bug from step 16, but on 20% of the data. Spikes are stored as integer ticks on the finest grid the file is exactly on (1 ms here), bins are integer division, and the live stream sends the tick numbers themselves instead of trusting float timestamps.
- **Knowing a bin is finished.** With EEG, a sample arriving means time passed. With spikes, nothing arriving could mean an empty bin or a slow network. Every chunk on the spike stream ends with a watermark, "every spike before tick T has been sent", the same idea stream processing systems use (Akidau et al. 2015). The live binner only closes a bin once a watermark passes its end. A missing watermark also shows exactly which stretch of time could have lost spikes.

### Decoding hand velocity live

Two classic decoders, both causal: a Wiener filter (ridge regression on the last 200 ms of spike counts) and a Kalman filter (Wu et al. 2006). 20 ms bins, the 49 units NLB doesn't hold out, trained on NLB's train trials and scored on its val trials, -100 to +500 ms around movement onset, active and bumped trials separately (like NLB).

| | Wiener | Kalman |
|---|---|---|
| Active trials (R2) | 0.64 | 0.41 |
| Bumped trials (R2) | 0.27 | -0.02 |
| Live matches offline, whole session at 10x | 111,172 of 111,172 bins | 111,172 of 111,172 bins |
| Live matches offline, 5 min at 1x | 15,000 of 15,000 | 15,000 of 15,000 |

- **Bin closed to decoded: 1.1 ms median, 1.9 ms p99** at 1x (worst 30 ms). No spike ever arrived after its bin had closed.
- **The Kalman filter is weak here, especially on bumps.** Its smooth dynamics model can't follow a sudden push. I left it as is rather than tuning it until it looks good; it's there as a second reference.
- **Area 2 lags the movement.** Decoding velocity from a little in the past helps the Wiener filter steadily: 0.46 for now, 0.51 for 40 ms ago, 0.54 for 100 ms ago. That makes sense for sensory cortex (it responds to the movement), and for a live limb-state estimate it's a real tradeoff between accuracy and delay. That's a question for SomatoSense.

```bash
pip install -e ".[nwb]"
python experiments/area2_live.py
```

The NWB file goes in `data/raw/dandi/000127/` (from https://dandiarchive.org/dandiset/000127, 1.8 GB).

## Spike stress tests (step 18)

Same idea as step 6, but for implanted arrays, which fail differently than EEG caps. Each scenario is a seeded change to the spike list, so offline and live see exactly the same corruption:

- **Unit dropout**: the most useful units go silent 60 s in (ranked by how much the Wiener filter leans on them).
- **Missed spikes**: the sorter misses a fraction of every unit's spikes.
- **False spikes**: noise crossings add Poisson spikes to every unit.
- **Merged units**: the sorter lumps two neurons into one; the second unit goes empty.
- **Rate drift**: each unit's rate slowly scales by its own random gain (log-normal) over the session, like an electrode shifting in tissue. Extra spikes are copies of the unit's own spikes nudged by up to 10 ms, so they keep its tuning.
- **Timing jitter**: every spike moves by Gaussian noise.
- **Packet loss**: whole 10 ms packets of the spike stream (spikes plus watermark) never arrive, in bursts. The receiver finds the gaps from the watermarks alone, since each packet covers exactly one period.

The decoders are trained on the clean recording, like a decoder calibrated before the array started misbehaving.

### Three fixes

- **Running normalization**: each unit's counts are z-scored with an exponentially weighted mean and variance (60 s half-life), started from the training stats. The decoder is trained on normalized counts.
- **Silence guard**: a unit is called dead once it's been silent long enough that it would be very unlikely at its training rate (P < 1e-6 under Poisson). Then the Wiener filter re-solves its ridge regression without that unit's columns, from the training XᵀX and Xᵀy it kept, so no retraining data is needed; the Kalman filter drops it from its observation model. A spike brings it back.
- **Gap awareness**: bins hit by a lost packet are marked incomplete. The Kalman filter predicts through them without an update, and the Wiener filter drops them from its 200 ms history the same way it drops dead units.

All of them run bin by bin, the same code live and offline.

### Results

Velocity R2, mean of active and bumped val trials. "Flagged" is the fraction of unit-bins the guard calls silent.

| Scenario | Wiener | + guard | + normalized | + both | Kalman | + guard | + normalized | + both | Flagged |
|---|---|---|---|---|---|---|---|---|---|
| Clean | 0.46 | 0.45 | 0.45 | 0.44 | 0.19 | 0.20 | 0.19 | 0.20 | 0.7% |
| Top 5 units die | 0.09 | **0.35** | 0.22 | 0.34 | -0.31 | -0.03 | **0.04** | -0.02 | 10% |
| Top 10 units die | -0.47 | **0.29** | 0.13 | 0.28 | -1.56 | -0.14 | **0.00** | -0.15 | 20% |
| Top 20 units die | -0.19 | **0.23** | 0.08 | 0.22 | -1.40 | -0.21 | **-0.03** | -0.24 | 40% |
| 10% missed | 0.44 | 0.44 | 0.42 | 0.42 | 0.18 | 0.19 | 0.18 | 0.19 | 0.8% |
| 30% missed | 0.42 | 0.42 | 0.39 | 0.39 | 0.12 | 0.14 | 0.17 | **0.18** | 1.4% |
| 50% missed | 0.35 | 0.35 | 0.34 | 0.32 | -0.06 | -0.05 | 0.13 | **0.14** | 2.8% |
| 2 Hz false spikes | 0.24 | 0.24 | **0.39** | 0.39 | 0.12 | 0.13 | 0.19 | **0.20** | 0.1% |
| 5 Hz false spikes | -0.08 | -0.08 | **0.34** | 0.34 | -0.09 | -0.08 | **0.20** | 0.20 | 0% |
| 10 Hz false spikes | -0.72 | -0.72 | **0.27** | 0.27 | -0.76 | -0.76 | **0.17** | 0.17 | 0% |
| 5 merged pairs | 0.41 | 0.40 | **0.45** | 0.44 | 0.19 | 0.18 | 0.18 | 0.19 | 11% |
| 10 merged pairs | 0.16 | 0.10 | **0.37** | 0.36 | 0.08 | -0.15 | **0.18** | 0.06 | 21% |
| 20 merged pairs | -0.19 | -0.02 | 0.15 | **0.17** | -0.26 | -0.31 | **0.01** | -0.12 | 41% |
| Drift, sd 0.25 | 0.42 | 0.41 | **0.44** | 0.43 | 0.12 | 0.13 | 0.18 | **0.19** | 0.8% |
| Drift, sd 0.5 | 0.34 | 0.33 | **0.42** | 0.41 | 0.03 | 0.03 | 0.17 | **0.18** | 0.8% |
| Drift, sd 1 | -0.25 | -0.37 | **0.41** | 0.40 | -0.68 | -0.78 | 0.16 | **0.17** | 1.1% |
| Jitter 2 ms | 0.45 | 0.44 | 0.45 | 0.44 | 0.19 | 0.20 | 0.19 | 0.20 | 0.7% |
| Jitter 5 ms | 0.45 | 0.44 | 0.45 | 0.44 | 0.19 | 0.20 | 0.19 | 0.20 | 0.7% |
| Jitter 20 ms | 0.43 | 0.42 | 0.43 | 0.43 | 0.19 | 0.19 | 0.20 | 0.20 | 0.7% |

- **Rate changes are what break these decoders, and normalization fixes them.** False spikes, drift and merges all shift a unit's baseline or gain, and a decoder trained on raw counts reads that as movement. 10 Hz of false spikes takes the Wiener filter from 0.46 to -0.72; normalized, it stays at 0.27. Drift with gains up to about e^±1 goes from -0.25 to 0.41.
- **The guard is as good as retraining.** With the top 10 units dead, a Wiener filter retrained from scratch without them gets 0.27; the guard gets 0.29, live, without any retraining. Same for the Kalman filter (-0.14 both ways), which tells me the Kalman filter just can't decode area 2 from what's left. It catches every dead unit and wrongly flags 0.5% of live unit-bins.
- **Normalization "beats" the guard for the Kalman filter, but for a dull reason.** Once a dead unit's running mean drops to zero, its normalized count is 0, which reads as "firing at its usual rate". For this Kalman filter that happens to be better than dropping the unit. Not something to rely on.
- **The guard hurts with merged units.** The emptied unit gets dropped, which is right, but the unit that absorbed it is still wrong, and the Kalman filter loses the cancelling error. The guard only knows about silence.
- **Missed spikes and jitter barely matter** for the Wiener filter. Even half the spikes gone costs 0.11, and 20 ms of jitter costs 0.03. Sorting quality matters a lot less than sorting stability.

### Packet loss

| Packets lost | Bins hit | Wiener | gap aware | Kalman | gap aware |
|---|---|---|---|---|---|
| 0% | 0% | 0.456 | | 0.192 | |
| 1% | 1.3% | 0.454 | 0.455 | 0.191 | 0.192 |
| 5% | 5.9% | 0.443 | 0.442 | 0.170 | 0.171 |
| 20% | 24% | 0.413 | 0.408 | 0.122 | 0.130 |

Bursts average 50 ms. Losing a fifth of the stream costs the Wiener filter only 0.04, and gap awareness doesn't help. On a synthetic population that loses whole bins it does (Wiener 0.78 to 0.81, Kalman 0.79 to 0.83 at 20%), but here a lost 10 ms packet only empties half of a 20 ms bin, and treating the bin as unknown throws away the half that arrived. Scaling up partial bins would be the better fix.

### Live

Seven scenarios replayed over LSL at 10x, every decoder variant at once:

| Scenario | Matches offline | Bin closed to decoded (median / p99 / max) |
|---|---|---|
| Top 10 units die | 111,172 of 111,172 bins | 0.52 / 0.79 / 46 ms |
| 30% missed | 111,172 of 111,172 | 0.49 / 1.98 / 19 ms |
| 5 Hz false spikes | 111,172 of 111,172 | 0.45 / 0.68 / 18 ms |
| 10 merged pairs | 111,172 of 111,172 | 0.52 / 0.78 / 26 ms |
| Drift, sd 0.5 | 111,172 of 111,172 | 0.48 / 0.80 / 50 ms |
| Jitter 5 ms | 111,172 of 111,172 | 0.49 / 3.09 / 204 ms |
| 5% packet loss | 111,172 of 111,172 | 0.34 / 0.80 / 34 ms |

Under packet loss the receiver found 2,217 gaps and marked 6,524 bins incomplete, exactly the bins the offline version marks. The 204 ms worst case in the jitter run is a single stall on my laptop (p99 was 3 ms); the same scenario in an earlier run had a p99 of 0.75 ms.

```bash
python experiments/spike_stress.py
```

## Spikes in the live benchmark (step 19)

The live benchmark only knew EEG: many subjects, trials, accuracy. `neuromirror/spike_benchmark.py` gives spike decoders the same treatment and the same kind of report (`results/live_readiness_area2.md`): a task (any NWB session with spikes, a behavior target and NLB-style train/val trials), decoders, every step 18 scenario plus packet loss, and the live checks.

- **One session, so no subjects to average over.** Confidence intervals come from a paired bootstrap over the 92 test trials (2,000 resamples, active and bumped trials resampled separately). Clean and corrupted runs use the same resampled trials, so the gap's interval is the real uncertainty of the difference.
- **The spike version of "chunks of 1 == chunks of 10"**: the whole session streamed in 1 ms and 50 ms packets gives exactly the same bins and outputs as offline.
- **Hardened decoders**: normalization, silence guard and gap awareness all switched on.
- **It reproduces steps 17 and 18 exactly**: clean scores and all 21 conditions, for every decoder, to 1e-12.

| | Wiener | Wiener, hardened | Kalman | Kalman, hardened |
|---|---|---|---|---|
| Clean R2 (95% CI) | 0.456 (0.386 to 0.503) | 0.444 | 0.192 (0.085 to 0.261) | 0.197 |
| Conditions with no / small / large loss | 6 / 4 / 11 | 5 / 6 / 10 | 7 / 0 / 14 | 13 / 2 / 6 |
| Live == offline (1 ms and 50 ms packets, LSL at 10x, 10x with 5% loss, 1x) | all bins | all bins | all bins | all bins |

The verdicts compare each decoder with its own clean score, so the hardened Wiener filter still shows 10 large losses even though it recovers most of the way (step 18 has the numbers side by side). Losing the top units is still a large loss for every decoder; nothing fixes missing information.

Latency at 1x with all four decoders running on every bin: bin closed to decoded 1.77 ms median, 3.0 ms p99, 46 ms worst, inside the 20 ms budget except for that one bin.

### The stalls were the garbage collector

The first run of this benchmark had a 679 ms worst bin (p99 10 ms), step 18 had a 204 ms one, and the live view once froze for almost 2 s. Timing every packet of the decode loop next to every garbage collection found it: the slowest packet took 27 ms and 27 ms of that was one full collection. Python's full collection walks every container object in the process (about 180,000 here, mostly from importing MNE, pynwb and scikit-learn, plus whatever the benchmark is holding), and it holds the lock every Python thread needs, so the sender and the receiver both stop.

The fix (`quiet_gc` in `neuromirror/realtime.py`): collect once before a live loop starts, then freeze everything that exists, so collections during the loop only look at new objects. It unfreezes when the last loop ends, so a long benchmark doesn't keep garbage forever. The EEG and spike replays, the live spike decoder and the view all use it. Rerunning the benchmark: worst bin 679 ms to 46 ms, p99 10 ms to 3 ms, and every score and live check identical. What's left of the worst case is in transport (45 ms), which looks like the OS, not Python.

```bash
python experiments/spike_benchmark.py
```

## A decoder on its own stream (step 20)

Until now the live decoder lived inside the benchmark. `neuromirror decode` makes it a separate program, like a real one would be: it fits on the first part of an NWB file (two thirds by default), waits for the spike stream, bins and decodes it live, and publishes the predicted hand velocity as `NeuroMirror-decoded-<model>`. Each prediction is stamped with the end of the bin it describes, so the delay on that stream is the whole trip from spikes to prediction. Several decoders can run at once.

It fits on continuous data this time, not trial windows, because that's what it decodes live. Area2, fit on 0-1482 s, scored on the 37,066 bins after that:

| | Offline R² on the unseen third |
|---|---|
| Wiener | 0.445 |
| Wiener, hardened | 0.444 |
| Kalman | -0.151 |
| Kalman, hardened | -0.131 |

- **Wiener holds up.** 0.445 continuous, against 0.64 / 0.27 on active / bumped trial windows in step 17. Live in the view it read 0.39 to 0.43 since the start and 0.3 to 0.45 over 10 s windows, which is the same thing seen through a smaller sample.
- **Kalman is worse than predicting zero on continuous data.** Not a bug: it's -0.16 on its own training data too. My guess (not tested yet): between trials the hand is mostly still, and its smooth dynamics model keeps carrying motion the spikes don't support. Step 17 already showed it was the weaker one here.
- **Fast.** 0.1 ms median per bin, predictions land about 2 ms after their bin ends.
- **Joining late works.** Start the decoder after the replay and it begins at the next whole bin instead of guessing at a half-seen one.
- The tests check every prediction on the stream against the offline prediction exactly, for a replay that starts at zero and one that starts partway in, and that the timestamps sit exactly on bin ends.

Bugs found on the way, all fixed:
- the decoder gave up after 5 s of quiet even when the replay simply hadn't started yet; now that limit only counts once spikes have arrived (and the test fails without the fix)
- on a 2x screen (any Mac) the plots showed only their top half, stretched
- an EEG and an NWB replay both make a `NeuroMirror-events`; the view tracked streams by name, so one hid the other. Now it's name plus source file
- errors stayed on the page after their stream was gone, and ended streams never left
- joining a replay partway counted everything before as one lost-packet gap, in the view and in `monitor`
- the first chunk after connecting (whatever queued up meanwhile) showed as a ~600 ms delay spike
- an error while searching for streams would silently stop the view from finding new ones; it now shows the error and keeps trying

## An encoding model for the simulator (step 21)

First piece of the closed-loop simulator. A decoder turns spikes into movement; the simulator needs the opposite, something that turns an intended movement into spikes, so a simulated user can "drive" a decoder. The question for this step: how much of real motor cortex does a simple tuning model actually capture, and is it close enough to trust?

Data is MC_RTT (DANDI 000129): a monkey reaching to random targets, 130 units from motor cortex, 649 s. Everything is fit on the NLB train chunks and checked on the val chunks.

The model: each unit's rate in a 20 ms bin is Poisson, with log rate = baseline + tuning to hand velocity, speed and position (Moran & Schwartz 1999 style), plus a few shared hidden factors that drift slowly and push groups of units up and down together. The factors are fit with factor analysis on what the tuning model leaves over, and each one gets its own timescale.

### Results

Neurons lead the hand by **160 ms** (best lag on the train chunks), which is about what you'd expect for motor cortex.

| Features | Bits per spike (val) | Units above 0.05 |
|---|---|---|
| Velocity | 0.022 | 22 |
| Velocity + speed | 0.068 | 61 |
| Velocity + speed + position | 0.089 | 77 |

Velocity alone barely does anything here. The hand is still 42% of the time in this task, and speed is what tells a unit "moving or not". The simulator uses all three.

Simulated spikes vs real on the val chunks (117 units with 50+ val spikes, 5 seeds):

| Shared factors | Mean rate, sim / real | Fano factor (real 1.11) | Noise correlation (real 0.039) | Noise pattern match | Wiener R², sim → sim | sim → real |
|---|---|---|---|---|---|---|
| 0 | 1.01 | 1.05 | 0.000 | 0.00 | 0.39 | 0.29 |
| 1 | 1.02 | 1.08 | 0.032 | 0.63 | 0.35 | 0.31 |
| 4 | 1.01 | 1.10 | 0.031 | 0.65 | 0.32 | 0.33 |
| 8 (chosen) | 1.01 | 1.11 | 0.031 | 0.66 | 0.33 | 0.34 |

A Wiener filter trained and tested on the real data gets **0.40**.

- **Rates and variability match.** Mean rates correlate 0.997 with the real ones, and with 8 factors the Fano factor is right on.
- **Who-fires-with-whom mostly matches.** The real noise correlation pattern only agrees with itself at 0.57 across the two halves of the val data, so the best any model could score against it is about 0.85. The simulation gets 0.66.
- **With shared noise, simulated spikes are harder to decode than real ones**: 0.33 vs 0.40. Without it they're about as easy (0.39), but then there are no noise correlations at all, which isn't real either. My guess (not tested yet): in real cortex a lot of the shared variability sits in directions that don't get in the way of the movement signal, and factor analysis matches which units move together without matching that. Practically, closed-loop scores from the simulator will be on the pessimistic side.
- **A decoder trained on simulated spikes works on real ones** (0.34), better than one trained on simulated spikes with no shared noise (0.29).
- 8 factors was picked by 5-fold cross-validation on the train chunks; 4 to 16 are all within a hair of each other.

The simulator doesn't use exactly this model any more: step 33 puts speed on a log curve and moves the lag to 120 ms, and steps 31-32 add a dead time.

Bugs found on the way, all fixed and tested:
- the first version said the shared noise changed about twice as fast as it does, because the factor estimates are noisy and that eats into their correlation from one window to the next. Using the ratio of the lag-2 to lag-1 correlation cancels the noise (recovers 0.975-0.978 on synthetic data where the truth is 0.98, was 0.959)
- a unit firing at 0.08 Hz got a huge shared-noise gain (its loading is mostly noise, then divided by the square root of its tiny rate), and one seed made it fire 181 spikes in one 20 ms bin. That single burst dragged a real-trained decoder's R² on simulated data to -0.62. Units under 1 Hz (37 of 130) now get no shared noise
- plain Poisson spikes have no refractory period. The real data never has 4+ spikes from one unit in a 20 ms bin; the simulation did that about once a second across the array. A simulated unit now never fires more in a bin than it did in the real recording

```bash
python experiments/encoding_model.py
```

The NWB file goes in `data/raw/dandi/000129/` (from https://dandiarchive.org/dandiset/000129, 50 MB).

## A simulated user (step 22)

The other half of the loop. In a real BCI session a person looks at the cursor, tries to move it toward the target, sees where it actually went, and corrects, 50 times a second. The encoding model turns an intention into spikes; this is the thing that has the intention. The question for this step: can a simple feedback controller with a visual delay reach the way the real monkey does?

MC_RTT is a hand-control session (the cursor follows the finger), so it doubles as ground truth for what reaching looks like with a perfect decoder. The task rules came out of the data too: an 8x8 grid of 15 mm square targets, and a target counts once the cursor has stayed on it for 450 ms (99.4% of real reaches end inside a 15 mm square, after a 458-477 ms final stay).

The user, every 20 ms:
- sees the cursor as it was 120 ms ago and adds up its own commands since then to guess where the cursor is now (an internal forward model, Wolpert et al. 1995)
- pushes toward the target like a spring, and damps the motion it *sees* (more on why below)
- reacts to a new target after a reaction time drawn fresh for each one
- aims a little off at first, by an amount that grows with distance, and corrects as it goes
- has motor noise that grows with how hard it's pushing (Harris & Wolpert 1998), plus a small constant tremor

Eight parameters, fit by matching the real reaches on the first half of the session (272 reaches) and checked on the second half (273). The visual delay stays at 120 ms: with a perfect decoder the forward model is exact, so hand control can't tell you the delay. It'll matter once the decoder makes mistakes.

### Results

Second half of the session, never used for fitting:

| | Real | Simulated |
|---|---|---|
| Reaction time (speed past 5 cm/s), median | 0.26 s | 0.24 s |
| Reaction time p10 / p90 | 0.20 / 0.34 s | 0.20 / 0.30 s |
| Time until it enters the target, median | 0.64 s | 0.68 s |
| Same, p10 / p90 | 0.46 / 0.96 s | 0.50 / 0.88 s |
| Peak speed per metre of reach distance | 3.0 | 3.1 |
| Peak speed, median | 0.24 m/s | 0.18 m/s |
| Straightness up to entering the target, median / p10 | 0.945 / 0.73 | 0.941 / 0.85 |
| Hand wander while holding on the target | 8 mm | 8 mm |
| First-movement direction error, median / p90 | 13° / 41° | 8° / 21° |
| Time per target | 1.10 s | 1.10 s |

Fitted: reaction 236 ± 41 ms, aim error 25% of the distance fading with a 218 ms time constant, stiffness 67 /s², damping 16.9 /s.

- **Timing and the hold match well**, and every simulated target was acquired. The hold matters a lot here: in a BCI, selecting a target means sitting still on it, and a user who sat perfectly still would make every decoder look better at that than it is.
- **The monkey is faster and sloppier.** Its first movement is off by more (13° vs 8°, and a long tail of big misses), its peak speed is a third higher, and it corrects more, which lands it on the target in about the same time. The model settles on slower and better aimed. I'm leaving that rather than adding parameters until it fits; it means the simulated user is a bit too tidy.
- The fit and test halves come out the same, so it isn't memorizing the first half.

Things that were wrong on the way:
- the first version damped its own intended velocity. With a decoder that has a constant bias, that leaves the cursor sitting 9 mm off target forever (more than half a target width), because to cancel a bias you have to keep pushing and the damping keeps pulling the push back to zero. A person damps the motion they see. Fixed, and there's a test with a biased decoder
- my straightness measure first counted the hold: a real hand wanders 8 mm during a hold, the first simulated one sat perfectly still, so the real reaches looked curvier than they are (0.86 vs 0.94 once you stop at the target edge). That's also what showed the user needed tremor
- the first fit had one fixed reaction time, so every simulated reach started at exactly 300 ms

This user pushes the same way whatever the decoder does with it. Step 34 adds the option for it to learn the decoder.

```bash
python experiments/simulated_user.py
```

## Closing the loop (step 23)

Everything together: every 20 ms the simulated user looks at the cursor and decides where to push, the encoding model turns that push into spikes from 130 units, a decoder turns the spikes into a velocity, and the cursor moves by that velocity. Nothing in the loop knows what the user wanted except through the spikes.

Like a real session it starts with calibration: 5 minutes where the cursor follows the user's intention perfectly while the "implant" records, then the decoder is fit on that and takes over. Offline R² is the decoder on 2 more minutes of calibration-style data; closed-loop performance is 5 minutes of the decoder actually driving.

The task is a grid: hold the cursor on any square for 440 ms and that square is selected, right or wrong, then a new target lights up (10 s timeout). The real task's 450 ms is 22.5 steps of 20 ms, so the simulator uses 22; that's been the hold since step 22, which I only noticed in step 27. The score is achieved bitrate, log2(N-1) x (correct - wrong) / time (Nuyujukian et al. 2015). A square you just selected can't be selected again until the cursor leaves it; without that, a slow cursor that couldn't get out of a square within 440 ms got charged a wrong selection, and on the 4x4 grid that was 104 of 158 "errors".

The question for this step is the one Cunningham et al. (2011) asked with their own closed-loop simulator, where real people drove a cursor through simulated neurons: does offline accuracy predict how well a decoder actually works in closed loop? Here the person is simulated too, which makes it cheap to run thousands of sessions but means everything rests on how good the simulated user is.

### Results

Mean of 3 seeds, 5 min each, with the encoder's dead time (steps 31-32) and speed tuning that levels off (step 33). Same 12 cm workspace, cut into more or fewer squares:

| Grid | Hand control | Wiener (200 ms) | Kalman |
|---|---|---|---|
| 8x8, 15 mm squares (MC_RTT's) | 5.34 bits/s | 2.13 | 0.04 |
| 6x6, 20 mm | 4.87 | 2.26 | 0.47 |
| 4x4, 30 mm | 3.96 | 1.77 | 1.45 |

Hand control gets the most out of many small targets, and so does the Wiener filter: its best grid is MC_RTT's own (132 right, 25 wrong in 5 minutes). The Kalman filter goes the other way, close behind Wiener on 4x4 and nearly nothing on 8x8 (55 right, 62 wrong). It isn't too slow for small squares (its cursor averages 7.4 cm/s there, Wiener's 6.8); it lags more (step 34 measures 140-160 ms against Wiener's 80 ms), and a lagging cursor overshoots a 15 mm square.

Before step 33 this table said decoders need big targets (Wiener 0.19 on 8x8). That came from the encoder: its decoders barely moved for slow pushes, so the small corrections a user makes to settle on a target did almost nothing. Step 33 has the numbers.

Seven decoders on the 4x4 grid, same calibration data:

| Decoder | Offline R² | Bits/s | By seed | Cursor speed |
|---|---|---|---|---|
| Wiener, 200 ms history | 0.399 | 1.77 | 1.30, 1.78, 2.21 | 8.0 cm/s |
| Wiener, 400 ms history | 0.389 | 1.51 | 1.38, 1.61, 1.54 | 8.1 |
| Wiener, 100 ms history | 0.383 | 1.75 | 1.77, 1.65, 1.82 | 7.5 |
| Wiener, 200 ms, heavy ridge | 0.348 | 0.00 | 0, 0, 0 | 5.5 |
| Wiener, 60 ms history | 0.344 | 1.05 | 0.82, 1.17, 1.15 | 6.9 |
| Wiener, 20 ms history | 0.202 | 0.00 | 0, 0, 0 | 4.8 |
| Kalman | 0.133 | 1.45 | 1.35, 1.55, 1.46 | 8.8 |

- **Offline R² gets the rough order right** (rank correlation 0.71, and the best offline decoder is also the best in closed loop), **but misses the big differences.**
- **Heavy ridge** is a hair better offline than the 60 ms Wiener (0.348 vs 0.344) and gets nothing at all (124 right, 149 wrong). Heavy regularization shrinks the output, so the cursor crawls. R² barely notices; a user feels it right away.
- **Kalman** is worse offline than everything but the 20 ms Wiener (0.133) and fourth of seven in closed loop, ahead of the 60 ms Wiener, because its smoothing keeps the cursor steady enough to hold.
- **400 ms vs 200 ms history**: about the same offline, 15% fewer bits on average, since the longer history adds lag. Not on every seed though (seed 0: 1.38 vs 1.30).
- Heavy ridge getting nothing and Kalman beating the 60 ms Wiener both hold in every seed.

**Why a slow cursor scores nothing.** A square gets selected once the cursor has sat on it for 440 ms, so on the 4x4 grid any cursor slower than 30 mm / 0.44 s = 6.8 cm/s stays long enough on a square it's only passing through to select it. Both decoders that score zero average under that (4.8 and 5.5 cm/s), the 60 ms Wiener sits right on it (6.9) and loses about a third of its selections to wrong ones, and everything from 7.5 cm/s up does fine. Wrong selections are mostly squares on the way or next to the target (in the seed-0 session, 57% on the straight path to the target and 81% next to it). So bits/s on a hold-to-select grid has a cliff in it, and a decoder near the edge can fall off from a small slowdown (step 25).

So in simulation too, offline accuracy misses gain, lag and jitter at rest, and those decide how usable a decoder is. Which is the case for testing decoders in a loop at all.

### The visual delay

| User's visual delay | 60 ms | 120 ms (used above) | 180 ms | 240 ms |
|---|---|---|---|---|
| Bits/s, Wiener 200 ms, 4x4 | 2.54 | 1.77 | 1.53 | 0.85 |

That's the one parameter I took from the literature instead of the data, because hand control can't tell you the delay (step 22). The user's spring and damping were fit to hand control, where the delay doesn't matter; with a noisy cursor and a longer delay it overcorrects. It mattered more before step 33 (240 ms stopped the decoder completely). My guess was that a real person slows down or adjusts when the cursor is hard to control, and this user doesn't; step 34 tests that with a user who learns the decoder, and it loses much less to the delay. Until then, the absolute bits/s here lean on that 120 ms, and comparisons between decoders at the same delay are the trustworthy part.

Bugs found on the way, all fixed and tested:
- with a sluggish decoder the user kept adding to its push and reached 2 m/s, 8x the fastest real reach, which also pushed the encoder far outside the speeds it was fit on. The user now tops out at 0.44 m/s, the 99.9th percentile of the monkey's real finger speed
- the square-lock above, and a timeout used to clear the lock, which let a frozen cursor re-select its square after every timeout
- the cursor could leave the screen (found in step 25, where one session sent it 4.3 m away). It now stops at the edge of the 12 cm workspace like a real cursor would. The numbers in this section are from after that fix; it moved most of them a little and didn't change any conclusion

```bash
python experiments/closed_loop.py
```

## ReFIT (step 24)

Step 23's decoders move the cursor slower than the user means (a quarter to three quarters of the intended speed, depending on how hard it pushes), they jitter, and the Kalman filter lags. ReFIT (Gilja et al. 2012) is the standard fix, and it's a clever one: run the decoder in closed loop once, then assume that at every moment the user was trying to go *toward the target*. Take each decoded velocity, keep its speed, turn it to point at the target (zero while the cursor is on the target), and retrain the decoder on the closed-loop spikes against those corrected intentions. It learns from what the user meant instead of what the cursor did.

One thing the paper's headline doesn't separate: retraining on closed-loop data at all might be what helps, correction or not. So there's a control, the same closed-loop data retrained without the correction.

Each seed: calibrate as in step 23, 5 min of closed loop with the original decoder (ReFIT's data), retrain, then score every version on the same 5-minute sessions step 23 used. 3 seeds.

### Results

Bits per second on the 4x4 grid:

| | Original | Retrained, no correction | ReFIT | ReFIT, skipping the reaction time |
|---|---|---|---|---|
| Kalman | 1.45 (1.35, 1.55, 1.46) | 1.60 (1.48, 1.72, 1.60) | **1.91** (1.80, 2.06, 1.88) | 1.87 (1.81, 1.97, 1.82) |
| Wiener, 200 ms | 1.77 (1.30, 1.78, 2.21) | **1.94** (1.94, 1.95, 1.91) | 0.00 (0, 0, 0) | 0.07 (0, 0.22, 0) |

And on the smaller squares:

| | Kalman | Kalman, ReFIT | Wiener | Wiener, retrained | Wiener, ReFIT |
|---|---|---|---|---|---|
| 6x6 | 0.47 | 1.95 | **2.26** | 2.11 | 0.00 |
| 8x8 | 0.04 | 1.14 | 2.13 | **2.21** | 0.43 |

- **ReFIT makes the Kalman filter better**, 1.45 to 1.91 on 4x4, which is the direction Gilja et al. found in monkeys. Its offline R² more than doubles (0.133 to 0.319). The smaller the squares, the more it helps: 0.47 to 1.95 on 6x6, 0.04 to 1.14 on 8x8.
- **Retraining on closed-loop data helps a bit on its own** (1.60), **and the correction adds more**: ReFIT beats plain retraining on every seed.
- That last point flipped once already, when the cursor got a screen edge (step 25). Before, cursors could wander off screen, plain retraining reached 0.85 and ReFIT 1.21, and I wrote that most of the gain was just retraining. A conclusion that turns over on a detail like that wasn't solid, so treat the split between the two as fragile. It has held since, through the dead time (step 32) and the speed tuning (step 33).
- **ReFIT wrecks the Wiener filter**: 1.77 to 0.00 on 4x4, nothing on 6x6, 0.43 on 8x8. The paper only did Kalman, so nothing promised otherwise, but I wanted to know why:
  - after each new target the user sits still for about 240 ms while it reacts, and ReFIT labels those bins "moving toward the new target". Dropping the first 300 ms after every target change from the retraining helps a little on every grid (0.00 to 0.07, 0.00 to 0.34, 0.43 to 1.00), but nowhere near enough.
  - the rest of the gap: ReFIT keeps the *decoded* speed, so its labels are as slow as the decoder was, and retraining on slow labels makes a slower decoder. Its cursor averages 4.7 cm/s on 4x4 (was 8.0), under step 23's 6.8 cm/s line, so it selects squares on its way (89 right, 175 wrong). ReFIT slows the Kalman filter's cursor too (8.8 to 7.3 cm/s), but that stays above the line.
- **Plain retraining is the best thing for the Wiener filter** on 4x4 and 8x8 (1.94 and 2.21), and a little worse on 6x6. For Kalman it's ReFIT, but even then Kalman only beats the plain Wiener filter on 4x4 (1.91 vs 1.77); on smaller squares Wiener stays well ahead.

Not done: the original ReFIT-KF also treats the cursor's position as known instead of estimating it. These Kalman filters only track velocity, so that half of ReFIT isn't in here.

On the way I first read the Wiener failure as extra jitter while the user holds still (4.8 vs 2.9 cm/s); that was a single 2-minute session. Over the full 5-minute sessions the jitter is the same before and after ReFIT, so that wasn't it.

```bash
python experiments/refit.py
```

## Faults in the loop (step 25)

Step 18 asked what implant faults do to a decoder's R². The question that matters for a user: what do they cost in control, and does the offline damage tell you that?

Same faults as step 18, now applied bin by bin between the "implant" and the decoder while the loop runs, plus one only closed loop can feel:

- **top 10 units die**: the ones the Wiener filter leans on most (same ranking as step 18)
- **20% of units die**: a random fifth
- **30% missed spikes**, **5 Hz false spikes**, **10 merged pairs**
- **rate drift**: each unit's rate scales toward its own random gain (log-normal, sd 0.5) over the session
- **10% packet loss**: bursty, whole 20 ms bins never arrive
- **100 ms added delay**: every decoded velocity reaches the cursor 100 ms late

200 ms Wiener on the 4x4 grid, calibrated on clean data, then 5 minutes with the fault on from the start. Plain vs hardened (step 18's running normalization, silence guard and gap awareness). Offline R² is the same fault applied to the held-out calibration data. 3 seeds.

### Results

| Fault | Offline R², plain | hardened | Bits/s, plain | hardened | Cursor speed, plain / hardened |
|---|---|---|---|---|---|
| none | 0.399 | 0.398 | 1.77 (1.30, 1.78, 2.21) | 1.54 (1.55, 1.43, 1.63) | 8.0 / 7.4 cm/s |
| top 10 units die | 0.196 | 0.300 | **0.00** (0, 0, 0) | 0.16 (0, 0.48, 0) | 4.0 / 6.5 |
| 20% of units die | 0.266 | 0.360 | 0.58 (0, 1.15, 0.60) | 0.75 (0, 1.26, 0.98) | 6.0 / 7.0 |
| 30% missed spikes | 0.319 | 0.328 | **0.03** (0, 0.09, 0) | 0.11 (0, 0.27, 0.05) | 6.2 / 6.4 |
| 5 Hz false spikes | -0.330 | 0.172 | 0.20 (0, 0.34, 0.27) | 0.03 (0, 0.10, 0) | 9.7 / 6.6 |
| 10 merged pairs | 0.320 | 0.380 | 1.03 (0, 1.76, 1.33) | 1.07 (0.48, 1.33, 1.39) | 7.4 / 7.1 |
| rate drift, sd 0.5 | 0.378 | 0.380 | 1.64 (1.29, 1.88, 1.76) | 1.00 (0.90, 1.30, 0.79) | 8.4 / 7.2 |
| 10% packet loss | 0.366 | 0.380 | 1.10 (1.09, 1.12, 1.09) | **1.41** (1.21, 1.67, 1.35) | 7.5 / 7.2 |
| 100 ms added delay | 0.137 | 0.136 | 1.08 (0.94, 0.94, 1.37) | 0.69 (0.70, 0.63, 0.73) | 8.5 / 7.7 |

- **What costs the most**: losing the 10 most-used units (the plain decoder selects nothing at all), 30% missed spikes (-98%), false spikes (-89%) and 20% of units dying (-67%). Merged pairs, packet loss and the delay each cost about 40%; drift 7%.
- **Most of that is step 23's speed line.** On this grid a cursor slower than 6.8 cm/s sits long enough on squares it's only crossing to select them. The faults that take nearly everything all slow the cursor under that line (top 10 units 4.0 cm/s, missed spikes 6.2, 20% dead 6.0). False spikes are the exception: that cursor is fast (9.7 cm/s) and breaks control with noise instead.
- **Missed spikes are the clearest case.** Offline R² drops 20% and closed loop drops 98%. The decoder still works, just 30% weaker, and the cursor slows from 8.0 to 6.2 cm/s, just under the line. In the seed-0 session wrong selections go from 77 to 151, and they're the same kind as without the fault (54% on the straight path to the target, 70% next to it), just twice as many. Before step 33 this fault cost 48%, so on a hold-to-select grid a small change in the decoder's speed can be the whole story.
- **Offline damage misleads in both directions.**
  - the delay costs offline R² two thirds of its value (0.399 to 0.137) and the loop 39%, since the user keeps correcting
  - missed spikes are the other way round, -20% offline and -98% in the loop
  - for false spikes, hardening looks like a rescue offline (-0.33 to 0.17), and in the loop it's worse than plain (0.03 vs 0.20)
- **Hardening isn't free.** It costs 13% when nothing is wrong (1.54 vs 1.77; it also slows the cursor, 7.4 vs 8.0 cm/s), and it's worse than plain under drift (1.00 vs 1.64) and the delay (0.69 vs 1.08). It's better under packet loss (1.41 vs 1.10, every seed), and when units die it keeps the cursor faster (7.0 vs 6.0 cm/s with 20% dead), but that's only worth a little now (0.75 vs 0.58; with the top 10 gone it selects anything on one seed of three). Step 18 found the opposite offline: normalization rescued drift. My guess (not tested yet): the user already corrects slow drift on its own, the way it corrected a biased decoder in step 22, so normalization only adds its own noise. Drift costing the plain decoder only 7% fits that.
- Under the 100 ms delay, hardened was well ahead before step 33 (1.25 vs 0.64) and is now well behind (0.69 vs 1.08), on every seed both times. Nothing in hardening touches timing, so I don't trust that gap in either direction yet.

Faults change one at a time here and stay on the whole session. A fault that hits mid-session is in step 29, and a user adapting to it in step 34.

A bug this step found: the cursor could leave the screen. One false-spike session sent it 4.3 m off a 12 cm workspace, the simulated user's believed position went with it, and the encoder's position tuning turned that into a firing rate numpy refused to draw from. The cursor now stops at the edge of the screen, and steps 23 and 24 are rerun with that (see the note there; one step 24 conclusion flipped).

```bash
python experiments/loop_faults.py
```

## A live session you can steer and rewind (step 26)

Steps 23-25 ran fixed 5-minute sessions from start to finish. A live app needs a session you can poke while it runs: kill units now, turn hardening on 20 seconds later, switch decoders, then go back and look at the moment it fell apart. That's `neuromirror/simulator.py`.

- **Calibration**: fits the decoders once from a 5-minute calibration run, the same way the experiments do: Wiener (200 ms), Kalman, each plain or hardened, and ReFIT Kalman. It also scores each one offline on 2 more minutes, so the app can show offline R² next to the live bitrate.
- **Session**: one closed loop that takes commands at any 20 ms step: a fault on or off, a different decoder, hardening on or off. Faults stack, and each runs on its own clock from when it was switched on (rate drift ramps over 60 s here instead of the whole session, so you can see it happen). A decoder switched in mid-session gets the last second of spikes first, so it doesn't start from an empty history. Every command that changes something is logged with its step.
- **Timeline**: everything is seeded, so a session is fully determined by its seed and its command log. The timeline keeps a snapshot every 30 s, so it can jump to any step, replay a window of steps, or rewind and let you do something different from there, which forks the history.

### Checks

- **The live engine and the published experiments are the same code.** With the same seeds, a live session reproduces the per-seed bitrates from steps 23, 24 and 25 exactly: 33 of 33 for Wiener, Kalman, ReFIT, and the top-units, missed-spike, false-spike and delay faults, plain and hardened, 3 seeds. The other four faults (random dead units, merged pairs, drift, packet loss) are built from a seed that includes the step they're switched on at, so they can start any time, and the live drift ramps over 60 s; those aren't meant to match the experiment's draws. One of the matching checks is a test that runs whenever the MC_RTT file is around.
- A session rebuilt from its command log matches the original on every step, and so does one rebuilt from a snapshot. Looking back doesn't touch the live session, and rewinding then doing something else gives a history that replays exactly too. The snapshot tests fail if snapshots stop being real copies (checked by breaking them on purpose).
- A Wiener filter switched in mid-session decodes exactly as if it had been running all along.

### Costs

| | |
|---|---|
| Startup: neuron model, calibration, all 5 decoders | 7.4 s |
| One 20 ms step | median 0.09 ms (Wiener) to 0.19 ms (Kalman), worst 0.25 ms, about 1% of the time budget |
| 30 minutes of history | 61 snapshots, about 22 MB |
| Jump anywhere in 30 minutes | at most 0.14 s |

Two things this turned up:
- the first snapshots were 16 MB each, because each one copied the fitted Wiener filter's 1301x1301 Gram matrix. Fitted decoders never change after calibration, so snapshots now share them (about 0.36 MB each)
- fitting decoders only when first asked for froze one step for up to 2.1 s (ReFIT runs its own 5-minute session to get training data). Everything is fit at startup now

And one finding for later: the hardened Wiener filter re-solves its weights without the units it thinks are silent. Under packet loss, a few dozen bins in a 5-minute session take 10-25 ms to decode, more than the 20 ms bin. On a real implant those would be missed deadlines, so it belongs in the latency breakdown.

## The live server and its messages (step 27)

The server runs one session in real time and talks to the browser over a WebSocket at `ws://127.0.0.1:8770/live`. Every message is one JSON object with a `type`. Positions are in meters, velocities in m/s, the workspace is 12 cm square.

### From the server

**`session`**, on connect and whenever the session is replaced (reset or rewind):

```json
{"type": "session", "protocol": 1, "mode": "simulate", "seed": 0, "dt": 0.02,
 "workspace": {"low": [-0.06, 0.0], "high": [0.06, 0.12]},
 "grid": {"n": 4, "spacing": 0.03, "hold": 0.44, "timeout": 10.0, "targets": [[-0.045, 0.015], "..."]},
 "units": 130,
 "decoders": [{"id": "wiener", "label": "Wiener filter, 200 ms", "hardening": true,
               "offline_r2": {"plain": 0.400, "hardened": 0.400}}, "..."],
 "adapting": false,
 "neurons": "mc-rtt", "neuron_choices": [{"id": "crossings", "label": "96 electrodes, every threshold crossing"}, "..."],
 "keyboard": null, "layouts": [{"id": "qwerty", "label": "QWERTY"}, "..."],
 "faults": [{"id": "top-units", "label": "top 10 units die", "part": "implant", "unit": "units",
             "low": 0, "high": 60, "step": 1, "default": 10, "ramp_s": 0}, "..."],
 "lanes": [{"commands": [[2100, {"type": "fault", "id": "top-units", "on": true}]]}]}
```

Each fault comes with everything its slider needs (step 40). In a typing session `grid` is null and `keyboard` says where every key is (step 41). `neurons` is which neurons are being simulated (steps 42 and 43); with an electrode array, `units` is the number of electrodes or sorted neurons and `faults` has two more in it.

That's the simulator's; a replay's is a little different (step 30). There's one lane, or two in a race (step 29). Each lane's `commands` is its log so far: each command that changed something, with the step it took effect on. Hand moves are logged too but left out here, since there's one per step while someone drives.

**`state`**, on connect and whenever a control changes:

```json
{"type": "state", "step": 2100, "paused": false, "speed": 1.0, "loading": false, "done": false, "fitting": null}
```

`done` turns true when a replay reaches the end of its recording, or a probe game or test is over; the server pauses there. `fitting` is the twin being made, if any (step 39). A probe game's or test's state also has `saved` (the file it was saved as, or null) and `save error`.

**`frame`**, one per 20 ms step per lane:

| Field | What it is |
|---|---|
| `lane` | 0, or 0 and 1 in a race (lane 0's frame comes first) |
| `step`, `time` | steps since the start, and that times 0.02 s; the frame describes the step that just ended |
| `cursor` | the cursor after this step |
| `driver` | `"simulated"` or `"human"` (Drive mode, step 28) |
| `believed` | where the user thinks the cursor is: its 120 ms old view plus what it has pushed since (for a human, the cursor they were shown) |
| `aim` | the point the simulated user is aiming at: the target plus its aim error (null for a human) |
| `intended` | the velocity the user meant |
| `decoded` | the velocity the decoder read from the spikes |
| `applied` | the velocity that moved the cursor: `decoded`, held back by any added delay |
| `target` | the current target, an index into `grid.targets` |
| `held`, `hold` | the square the cursor is holding (null if none) and how much of the 440 ms hold is done, 0 to 1 |
| `ended`, `outcome` | when a trial ends this step: its target, and `"correct"`, `"wrong"` or `"timeout"`; otherwise null |
| `counts` | spikes per unit in this 20 ms bin, after faults |
| `lost` | this bin never reached the decoder (packet loss) |
| `faults`, `decoder`, `hardened` | what's active, faults in the order they were switched on |
| `fault_levels` | for each active fault: its `strength`, the step it was switched on (`since`), and how far along it is (`level`, 0 to 1, for the ones that build up; 1 for the rest) |
| `belief` | what an adapting simulated user (step 34) thinks the decoder does: `gain` (2x2, cursor velocity per intended velocity), `bias` (m/s) and `lag_s`; null if the user doesn't adapt or a human drives |
| `commands` | commands that took effect at the start of this step, usually none |
| `score` | `correct`, `wrong`, `timed_out`, `bits_per_second` for the whole session and `recent_bits_per_second` for the last 60 s |
| `typing` | typing sessions only (step 41): the `phrase`, what's `typed`, the key it `wanted` next, `errors` on screen, `phrases` finished, and the key `pressed` this step or null. `score` also gets `characters_per_minute` and `recent_characters_per_minute` |
| `timing` | ms this step spent in each stage: `user`, `encoder`, `faults`, `decoder`, `task`, and `late`, how far behind schedule the step started |

**`history`**, the answer to a history request: `{"type": "history", "lanes": [[...frames...]]}`, one list per lane. These frames are recomputed from the timeline, so they have no `timing`.

**`error`**: `{"type": "error", "message": "...", "request": {...}}`, sent only to whoever sent the bad request. Nothing changes.

**`twin`**, to everyone, while a twin is being made from a probe game (step 39): `{"type": "twin", "status": "started", "session": "probe-1", "device": "trackpad", "done": 0, "total": null}`, then `"running"` with `done` and `total` at most twice a second, then one of `"done"` (with `path` and the whole `report`), `"failed"` (with `message`) or `"stopped"` (the server shut down).

**`twins`**, the answer to a twins request, only to whoever asked: every saved probe game with its twin report if there is one, every saved test, which devices have a trained twin, and the twin being made. A file that can't be read is listed with an `error` instead of left out (step 39).

### To the server

| Message | What it does |
|---|---|
| `{"type": "fault", "id": "top-units", "on": true, "strength": 20}` | switch a fault on or off, in every lane unless it says `"lane": 0` or `1`; `strength` is optional, and sending a new one while it's on moves the slider (step 40) |
| `{"type": "decoder", "name": "kalman"}` | `wiener`, `kalman` or `kalman refit`, for lane 0 unless it says `"lane": 1` |
| `{"type": "hardening", "on": true}` | hardening for that lane's decoder (ReFIT has none) |
| `{"type": "driver", "name": "human"}` | `human` or `simulated`: who supplies the intention |
| `{"type": "hand", "move": [0.001, -0.0005]}` | while a human drives: how far the hand moved since the last message, in workspace meters |
| `{"type": "source", "name": "simulator"}` | replay only: decode with the decoder fit on the `recording` or on the `simulator` |
| `{"type": "pause"}`, `{"type": "resume"}` | |
| `{"type": "step"}` | while paused, run exactly one step |
| `{"type": "speed", "value": 2}` | 0.25x to 8x real time |
| `{"type": "save"}` | try saving a finished probe game or test again, after a `save error` |
| `{"type": "twins"}` | list the saved games, twins and tests |
| `{"type": "twin", "session": "probe-1", "device": "trackpad"}` | make a twin from a saved game (`device` is `trackpad`, `mouse` or `none` and needs that trained twin); one at a time, and not while a probe game or test is running |
| `{"type": "history", "first": 2000, "last": 2400}` | frames with those step numbers, inclusive, at most 3000; the live session isn't touched |
| `{"type": "rewind", "step": 2000}` | go back to step 2000 (every lane) and pause; whatever happens next is a new history |
| `{"type": "reset", "mode": "simulate", "seed": 1, "grid": 6, "decoder": "wiener", "hardened": false, "driver": "simulated", "adapting": false, "source": "recording", "race": {"decoder": "wiener", "hardened": true}}` | start over, every field optional; `mode` is `simulate`, `replay`, `probe` (step 38) or `test` (step 39, with `condition` and optionally `report`, the probe game whose twin it checks, like `"probe-1"`); `adapting` makes the simulated user learn how the decoder behaves (step 34; every lane; a replay refuses it); `typing` swaps the grid for a keyboard, like `{"layout": "opti-ii", "phrase": "hello there", "hold": 0.44}`, everything in it optional, or `null` for the grid (step 41; simulator only); `neurons` is `mc-rtt`, `mc-rtt memory`, `crossings` or `sorted` (steps 42 and 43; only used in `simulate` mode, and the first time each takes a few seconds longer); `race` adds a second lane (`null` takes it away); a new seed or grid needs a new calibration (about 6 s, `loading` is true meanwhile), and so does the first replay |

The first six are the session's commands: they take effect at the start of the next step and go in the log, so a rebuilt session replays them exactly. The rest control the server and aren't part of the session. Every connected browser sees the same session.

```bash
neuromirror simulate                     # needs the MC_RTT file; --seed, --grid, --decoder, --hardened, --adapting, --typing, --phrase, --neurons, --array, --paused, --replay, --probe, --port
```

### Checks

The tests run the server in-process with a small synthetic neuron model: the frames it sends are exactly the engine's frames for the same commands, history is the same frames again, rewind replays from that step, bad requests (wrong ids, hardened ReFIT, NaN, binary, out-of-range steps or speeds) get an error and change nothing, a reset recalibrates and every connected client sees it, and a failed calibration tells everyone loading stopped. The pacer is tested with a fake clock, not wall time.

Then the real thing, the server on MC_RTT with a separate WebSocket client:

| | |
|---|---|
| Startup | 8.5 s |
| 32 s of frames at 1x | every step in order, interval p99 22 ms, worst 37 ms |
| Work per step | median 1.0 ms, worst 1.7 ms |
| Frame size | about 1.3 KB, so 64 KB/s |
| History of 500 / 3000 frames | 0.10 s / 0.35 s, live frames keep coming meanwhile (worst gap 39 ms) |
| History vs what was streamed live | identical, 500 of 500 |
| Rewind | forks the history: a fault switched on after the rewind point is gone |

Problems found on the way:
- a step's work sometimes took 6-14 ms instead of under 1 ms, which is macOS putting the process on a slow footing. The server's thread now asks for real-time scheduling, the same fix step 3 used for the replay sender (worst step went from 13.7 ms to 1.1 ms)
- a history request blocked the live stream for half a second; it's now computed in 50-step slices with live steps running in between
- 450 ms isn't a whole number of 20 ms steps, so the hold has been 440 ms all along. The code now says 0.44 so it matches what it does; no result changed
- the pacer counted steps with a plain `int()`, and (15.00 - 14.98) / 0.02 is 0.99999..., so it was occasionally one step short
- if a new calibration failed, other browsers were never told loading had stopped

Still open: the hardened Wiener filter's re-solves (step 26) show up live. With the top 10 units dead and 10% packet loss, 15 steps in 30 s took longer than 20 ms to decode (worst 37 ms) and the stream fell up to 19 ms behind. The results don't change, since simulated time doesn't depend on the wall clock; the screen just hiccups.

## Drive mode (step 28)

The point of the whole simulator: you steer the cursor yourself, through simulated neurons and a real decoder, and feel what the decoder does to you. Cunningham et al. (2011) did this with a tracked hand; here it's a trackpad.

- **Your hand is the intention.** The browser sends how far the pointer moved, already converted to workspace meters. Every 20 ms step, everything that arrived since the last step becomes the intended velocity, which the encoding model turns into spikes for 130 units, which the decoder turns back into a velocity, which is what you see. Sending distances instead of velocities keeps it right however unevenly the browser's pointer events come in.
- **Capped at 0.44 m/s**, the monkey's 99.9th percentile finger speed, so the encoding model never has to extrapolate past what it was fit on (step 23 showed that goes badly).
- **The position the neurons see is the cursor you were shown.**
- **The decoders are still calibrated on the simulated user.** A real BCI would calibrate on you, but 5 minutes of that before a demo is too much. So you're driving a decoder fit to someone else's movements, which real decoders also have to survive.
- **You can take over and hand back mid-session** (`driver` command). When the simulated user gets the cursor back, its memory of what it saw is cleared, since it wasn't watching.
- **Your moves go in the command log**, one per step, so rewinding and replaying works on your own driving too. Snapshots no longer carry the log (the timeline keeps it once), otherwise a long drive would copy a growing log into every snapshot.

### Checks

- Two moves in one step add up, the intention is exactly distance / 20 ms, the cap holds, and no move means no push
- hand moves while the simulated user drives change nothing and aren't logged
- a scripted hand that takes over at step 30 and hands back at step 330 replays exactly: from the log, from snapshots, and after a rewind (and after a rewind, leaving out a move gives a different step, as it should)
- over the real server, a scripted hand that just steers straight at each target from the frames it receives (8x the distance per second, capped at 0.3 m/s) drove 60 s at 1x, answering frames as they came (2,999 of 3,000 both times; when two frames land together it only answers the newer one), with steps at most 1.7 ms late (p99):

| 60 s on the 4x4 grid | Wiener | Kalman |
|---|---|---|
| scripted hand, over the WebSocket | 2.67 bits/s (49 right, 8 wrong) | 2.60 (43, 3) |
| simulated user, same session | 1.37 (36, 15) | 1.76 (31, 4) |

The scripted hand has no 120 ms visual delay and no noise, so it's not a stand-in for a person; it just shows the whole path works. Its score also moves from run to run, because which frames it manages to answer depends on timing. The simulated user's half runs inside the server and comes out the same every time. A minute is also too short to rank decoders: here Kalman beats Wiener for the simulated user, the other way round from the 5-minute sessions in step 23.

## Race mode (step 29)

Two decoders side by side. In closed loop they can't share one neural stream: as soon as their cursors differ, each user pushes differently and the spikes differ. So a race gives both lanes the same start instead: same calibration, same simulated user with the same seed, same targets, and faults that hit both lanes on the same step. Everything after that is down to the decoder. Each lane is its own session, so history and rewind work on both, and rewinding a race rewinds both lanes to the same step.

Only simulated users race. One person can only watch one cursor, so a human driver and a second lane would never be a fair race.

### Checks

- each lane's frames over the server are exactly a separate engine session's with the same commands; both lanes start with the same intention and target, then drift apart
- a fault without a lane lands in both lanes on the same step; a decoder or hardening change only touches its own lane
- history and rewind cover both lanes; driving, hand moves and out-of-range lanes are refused in a race
- the pitch's demo on MC_RTT: plain vs hardened Wiener on 4x4 at 4x speed, the top 10 units killed at 90 s:

| | First 90 s | The 180 s after the top 10 units die |
|---|---|---|
| plain Wiener | 1.65 bits/s (56 right, 18 wrong) | 0.00 (21 right, 78 wrong) |
| hardened Wiener | 1.13 (53, 27) | 0.00 (62, 106) |

Step 25 had this fault on from the start and found 0 for both on this seed, so the same thing happens when it hits mid-session. The kill is sent over the WebSocket, so it lands on step 4502 or 4503 depending on timing; before step 33 that alone moved the hardened decoder's score after it (0.33 vs 0.26). This run it landed on 4502. Two lanes at 4x kept time exactly (67.5 s for 270 s of simulation, steps at most 0.7 ms late at p99).

## Replay mode (step 30)

Everything in steps 26-29 runs on simulated neurons. Replay mode streams the real thing instead: MC_RTT's own spikes, played back at their original 20 ms pace through the same server, with the monkey's real hand next to what the decoder reads from them. It's open loop (the monkey's cursor doesn't care what our decoder says), so there are no trials or bits/s here, just decoded vs real velocity.

- **Only the last third plays.** The decoders are fit on the first two thirds, so nothing you watch was in their training data (216 s, from 432.7 s in).
- **Two sets of decoders.** `recording` is fit on the real first two thirds; `simulator` is the one calibrated on the simulated user. Switching between them mid-replay (`source`) shows how far a decoder fit on simulated neurons gets on real ones.
- **Faults work the same**, on the real spikes. Killing the top 10 units picks the units the recording's own Wiener filter leans on most.
- **The score is a running R2** of the velocity that moved the cursor against the real hand velocity, over the last 30 s. The bins where the hand signal is missing (5 in the replayed part) are left out and come through as null.
- **A race shares the spikes exactly**, since open loop nothing feeds back. Two decoders on identical input is the fairest race there is.
- Snapshots, history, rewind, commands at any step: all the same as a simulated session. When the recording runs out the server pauses and says `done`; rewind to keep going.

A replay's `session` message has `"mode": "replay"`, the 8x8 grid MC_RTT's targets sit on (15 mm squares, no hold or timeout), `recording` (where the replay starts, in seconds, and how many steps it has), `sources`, and each decoder's offline R2 for both sources. Its frames:

| Field | What it is |
|---|---|
| `step`, `time` | steps since the replay started, and that times 0.02 s |
| `recording_time` | where this bin is in the original recording, in seconds |
| `hand`, `velocity`, `cursor` | the monkey's finger position, finger velocity and on-screen cursor (null in the gaps) |
| `target` | the monkey's target, an index into `grid.targets` |
| `decoded`, `applied` | the decoder's velocity and the one that would move a cursor after any delay fault |
| `counts`, `lost`, `faults`, `decoder`, `hardened`, `commands` | as in the simulator |
| `source` | `recording` or `simulator` |
| `r2` | the running 30 s R2 (null until there's enough) |
| `done` | this was the last bin |
| `timing` | `faults`, `decoder` and `late` |

Driving and ReFIT aren't there: there's nobody to drive, and ReFIT needs a closed loop to learn from.

### Checks

- live decoding over the whole replay is exactly the offline prediction, all 10,819 steps, for every decoder, plain and hardened, from both sources
- the decoders never see the replayed part: changing those spikes doesn't change the fit (and the test fails if the split is broken on purpose)
- the running R2 equals R2 over the last 1500 steps; gaps come through as null and stay out of it
- the top-units fault silences exactly those 10 units from its step on; a delay holds the applied velocity back; switching source or decoder warm-starts from the last 50 bins (the test fails without the warm start)
- frames over the server are exactly a separate replay engine's, in both race lanes; at the end the server pauses, refuses step and resume, and rewinding keeps going
- driving, hand moves, ReFIT and a `source` outside replay are refused

Problem found on the way: a missing position (NaN) counted as square 0. Turning NaN into an integer gives 0 on Apple Silicon (and a huge negative number on Intel, which is off the grid), so the 15 bins with no target all "had" target 0, but only on my laptop. A position that isn't a number is now on no square. Steps 23-25 never had a NaN cursor: rerunning them gives byte-identical results.

Offline R2 on the held-out third:

| | Wiener | Kalman |
|---|---|---|
| fit on the recording | 0.51 (hardened 0.51) | 0.12 (hardened 0.13) |
| fit on the simulator | 0.19 (0.18) | 0.36 (0.36) |

The Kalman filter fit on the recording is weak even on its own training data (0.13), so it's the model, not overfitting; step 17 saw the same thing on Area2. Oddly, the Kalman filter calibrated on the simulated user does better on the real spikes than the one fit on the real ones. I don't know why yet.

Over the real server: a race of plain vs hardened Wiener (both fit on the recording) through the whole held-out third at 8x, with the top 10 units killed 72 s in:

| | R2, first 72 s | R2, the 144 s after the top 10 die |
|---|---|---|
| plain Wiener | 0.486 | 0.361 |
| hardened Wiener | 0.488 | 0.408 |

Both lanes got identical spikes on every step, 10,819 steps took 27.0 s (exactly 216 s / 8), and the server paused itself on the last one. So on real neurons too, hardening holds on to more when the best units die, though less dramatically than in closed loop (step 29), where the user's corrections fall apart along with the decoder.

## Can you tell real spikes from simulated ones? (step 31)

Step 21 checked the encoder one statistic at a time: mean rates, Fano factor, noise correlations. Each one looked close. This step asks the harder version: give a classifier everything at once. Can it tell a second of real MC_RTT spikes from a second the encoder made for the exact same hand movements? If it can't, the simulated neurons are as good as real ones as far as any decoder could tell. If it can, whatever it uses is what the encoder is missing.

How it's set up:
- **Every fake is held out.** The session is cut into 5 contiguous blocks (about 130 s each). Each block's fakes come from an encoder fit on the other 4, with the recipe the simulator had at the time (160 ms lag, velocity + speed + position, 8 shared factors; step 33 later changed the speed part, and that version is in the table too). So no fake was made by a model that saw the real spikes it's being compared to.
- **Same movements on both sides.** Each real 1 s window has a fake twin made from the same kinematics, so the classifier can't win by noticing different behavior. 644 windows of each.
- **Features**, per unit (130): spikes in the window, Fano factor across its 20 ms bins, most spikes in one bin, lag-1 autocorrelation. For the population: total spikes, population Fano factor, mean pairwise correlation, and how the population rate's power splits across 1-4, 4-8, 8-13 and 13-25 Hz. A second, stricter version also gets the model's prediction for the window and two features per unit built from it: how far the count is from the prediction, and how closely the bins follow it.
- **Classifier**: gradient boosting, default settings, trained on 4 blocks and scored on the 5th (ROC AUC, 0.5 is chance). 5 seeds for the fakes.
- **Check that the pipeline doesn't leak**: two sets of fakes from the same encoder with different seeds should be impossible to tell apart.

### Results

| Encoder | Spikes only | Given the movement |
|---|---|---|
| no dead time | 0.993 | 0.993 |
| no shared factors | 0.995 | 0.995 |
| no cap on spikes per bin | 0.994 | 0.994 |
| velocity tuning only | 0.993 | 0.993 |
| **with a 7.65 ms dead time** | **0.799** (0.79-0.81 over seeds) | **0.818** (0.81-0.82) |
| dead time and speed on a log curve (step 33, what the simulator uses now) | 0.765 (0.75-0.78) | 0.790 (0.77-0.80) |
| fake vs fake (should be 0.5) | 0.482 (0.47-0.50) | 0.482 (0.45-0.50) |

The encoder without a dead time is caught almost every time. And none of its parts (shared factors, the cap, position tuning) make any difference to that, because one thing gives it away before any of them matter.

**It's how regular the spikes are inside a 20 ms bin.** The Fano factor across bins alone scores 0.988. Real units are steadier than Poisson: for the faster units, a real window has a Fano factor around 0.8 and the fake about 1.0, and the 15+ Hz units have a third fewer bins with 2+ spikes at the same mean rate (3.8% vs 5.7%). Going down to the spike times (they're stored to the microsecond):

| Gap between two spikes of one unit (units 5+ Hz) | Real | Poisson at the unit's rate |
|---|---|---|
| 0-2 ms | 0 | 4,717 |
| 2-5 ms | 0 | 6,864 |
| 5-10 ms | 9,219 | 10,903 |

Not one unit in the file ever fires twice within 5.9 ms (median shortest gap 7.5 ms). Across all units, gaps are almost absent below 7 ms, half as common as usual at 7.5 ms and back to normal by 8.5 ms. A real neuron's refractory period is more like 1-2 ms, so this is probably how the spikes were detected (something like a lockout after each spike) rather than biology. The file doesn't say, but step 43 found good evidence that it is the recorder. Either way, every unit in this recording has it, so a simulator meant to stream data like this one should too.

**The fix: a dead time in the encoder.** After each spike the unit can't fire for τ, simulated in continuous time so it carries across bin edges, with the rate scaled up while it can fire so the mean stays the same. τ comes from the spike gaps, not from the classifier: the dead time that removes as many short gaps as the data are missing, 7.65 ms (the same from every fold's training blocks, 7.65-7.67). With it, 2+ spike bins match (about 0.4% of unit-bins in both), and detection drops from 0.99 to 0.80.

As a check that 7.65 ms isn't arbitrary, sweeping τ (2 seeds each, spikes only):

| Dead time | 0 | 2 ms | 4 ms | 6 ms | 8 ms | 10 ms | 12 ms |
|---|---|---|---|---|---|---|---|
| AUC | 0.994 | 0.972 | 0.928 | 0.836 | 0.794 | 0.866 | 0.942 |

The fakes are hardest to catch between 6 and 8 ms, right where the gaps put it, and too long a dead time gets caught again.

**The encoder itself**, fit on NLB's train chunks and tested on its val chunks (0.6 s windows, since val comes in 600 ms pieces, 269 windows): 0.96 without the dead time, 0.68 with it, and 0.62 with step 33's speed tuning as well. Cross-fitted 0.6 s windows on all the data give 0.98, 0.77 and 0.73, so cross-fitting isn't what makes the fakes easy to catch.

### What still gives it away

With the dead time, the top features (spikes only, shuffling each type on the held-out block):
- **pairwise correlation** (shuffling it drops the AUC by 0.14): within a 1 s window, real units fire together more bin to bin (mean correlation 0.012 vs 0.007)
- **lag-1 autocorrelation** (0.08): real units carry more from one 20 ms bin to the next (one unit 0.10 vs 0.03, another 0.04 vs -0.04, where the dead time pushes the fake below zero)
- **population Fano factor** (0.007): the real population count swings more within a second (2.13 vs 1.59), with more of its power at 1-4 Hz (52% vs 42%)
- given the movement, how far each unit is from its prediction, and how closely it follows it, add a little (0.04 each)

So the remaining gap looks like fast shared variability: real units move together on a 20-100 ms scale, and the encoder's 8 shared factors are slow (fit on 100 ms windows). That's my guess for the next thing to add, not tested yet.

With step 33's speed tuning it's the same picture, a little harder to catch: pairwise correlation counts for less (0.07; the fake's goes from 0.007 to 0.008 against the real 0.012, since units that all respond to speed now move together a bit more), and lag-1 autocorrelation becomes the top giveaway (0.11).

These numbers are from rerunning this step in step 33, where the windows only come from bins usable at both the old 160 ms and the new 120 ms lag. That moved every AUC by 0.016 or less.

Two things I checked weren't the reason. The units drift a bit over the session (a block's real rates are 5-10% off what the other blocks predict, median per unit), but spike counts alone only score 0.60-0.65. And the dead time doesn't change mean rates: fake/real mean count per block is 0.95-1.08 with or without it, the same drift.


Tests: the window features against hand-built spike trains (Fano, autocorrelation, a 10 Hz rhythm landing in the 8-13 Hz band, synchrony), the classifier scoring chance on identical data and near the best possible AUC on a known difference, a held-out block never being trained on, and the dead time against theory (mean rate kept, long-run Fano factor (1 - λd)², at most 1 + 1/d spikes per bin, live identical to batch, the gap estimate recovering a hard edge and a ramp). Taking out the rate correction or forgetting the dead time at bin edges makes those tests fail.

```bash
python experiments/real_or_fake.py    # about 15 minutes
```

## The dead time, switched on (step 32)

The encoder in the simulator now has the dead time. `fit_encoder` estimates it from the spike gaps in NLB's train chunks, the same data the rest of the encoder is fit on (7.64 ms). Steps 23-30 were rerun with it, then step 33 changed the speed tuning and they were rerun again, so the numbers up there now include both. The table here is the picture at step 32. Step 22 doesn't use the encoder and came out byte-identical. Step 21 stays as it was, since it's the encoder before any of this.

A few headline numbers, before and after:

| 4x4 grid, bits/s | No dead time | Dead time |
|---|---|---|
| Wiener 200 ms | 1.75 | 1.64 |
| Kalman | 0.41 | 0.54 |
| ReFIT Kalman | 1.26 | 1.48 |
| Wiener after ReFIT | 0.16 | 0.51 |
| hardened Wiener, nothing wrong | 1.46 | 1.54 |
| hardened Wiener, top 10 units dead | 0.34 | 0.74 |
| plain Wiener, rate drift | 1.45 | 1.69 |

What changed:
- rate drift no longer costs the plain decoder anything, and packet loss now costs about what its offline R² says
- hardening costs 6% when nothing is wrong (was 17%)
- ReFIT still hurts the Wiener filter, but 3x instead of 10x
- the simulated user in the Drive check scores higher: 1.69 to 2.21 bits/s with the Wiener filter, 0.98 to 1.24 with Kalman (the same check run on the old and new code). The 0.00 the README used to show for Kalman came from an earlier version of that check that I couldn't rebuild exactly, so don't compare against it

What held: offline R² still gets the rough order right (rank correlation 0.86 both times) and still misses the big differences; ReFIT helps the Kalman filter and hurts the Wiener filter; the correction does most of ReFIT's work; nothing rescues the small grids; losing the top 10 units still stops the plain decoder; the visual delay sweep looks the same. Offline R² went up for the two main decoders (Wiener 0.361 to 0.374, Kalman 0.161 to 0.196 on 4x4). My guess is that spikes with a dead time are more regular, so there's less noise to decode through; the jitter while holding still didn't change (3.4 to 3.5 cm/s for Wiener on 8x8).

Added later: step 43 shows this pause belongs to the electrode, not the neuron. Two different neurons on the same electrode never fire close together either. Here every neuron gets its own pause, which is right for one neuron's spikes but misses that neighbours on an electrode share it. The electrode array in step 43 does it properly.

The dead time costs about 20 µs per step (31 vs 10 µs for the encoder) and about 1 s of startup (fitting the encoder now takes 2.0 s, was 0.9 s, since it reads every spike time to measure the gaps). The live engine still reproduces the experiments exactly (step 26), and the server still keeps time (steps 27-30).

While rewriting, I found step 23's offline R² column was out of date: every row was a little off from the results file it came from (Kalman 0.148 where the file said 0.161, the 20 ms Wiener 0.157 for 0.159, and so on), probably left over from before the screen edge. The bits/s were right. It also meant the old line "Kalman is worse offline than the 20 ms Wiener" was really a tie (0.161 vs 0.159). Every number in steps 23-25 now comes straight from the results files, and steps 26-30 from fresh runs of the same checks.

## Speed tuning that levels off (step 33)

The adapting user (step 34) turned this up. Once the simulated user learned how weak a decoder was and pushed harder, its scores stopped making sense: killing the 10 best units raised its score, and letting it push harder lowered it. The cause was the encoder. Its log rate is linear in speed, so the harder you push the harder every unit fires, with no limit. Real MC_RTT units don't do that.

The whole population's firing relative to rest, on the val chunks, by hand speed:

| Hand speed | Bins | Real | Raw speed (step 21) | Speed on a log curve |
|---|---|---|---|---|
| 0.02-0.10 m/s | 1,978 | 1.44x | 1.10x | 1.44x |
| 0.10-0.20 | 857 | 1.78 | 1.35 | 1.78 |
| 0.20-0.30 | 500 | 1.82 | 1.76 | 1.98 |
| 0.30-0.38 | 114 | 1.91 | 2.30 | 2.15 |
| 0.38-0.44 | 14 | 1.76 | 2.71 | 2.18 |
| over 0.44 | 2 | 2.30 | 3.23 | 2.24 |

Real firing jumps as soon as the hand moves at all, then levels off around 1.8-1.9x. The raw-speed model is too flat at slow speeds and keeps climbing at fast ones.

The fix: the encoder sees speed through a log curve, s → c·log(1 + s/c), and the velocity vector is shrunk by the same factor so its direction stays the same. Nothing else about the model changes. I picked c and the lag together on the train chunks, the way step 21 picked the lag (bits per spike):

| Lag | Raw speed | c = 0.5 mm/s | 1 mm/s | 2 mm/s | 5 mm/s | 2 cm/s |
|---|---|---|---|---|---|---|
| 80 ms | 0.0815 | 0.1225 | 0.1222 | 0.1213 | 0.1185 | 0.1106 |
| 100 ms | 0.0881 | 0.1293 | 0.1291 | 0.1284 | 0.1260 | 0.1184 |
| **120 ms** | 0.0936 | 0.1319 | **0.1320** | 0.1315 | 0.1297 | 0.1231 |
| 140 ms | 0.0977 | 0.1307 | 0.1309 | 0.1308 | 0.1297 | 0.1246 |
| 160 ms | 0.1000 | 0.1266 | 0.1270 | 0.1272 | 0.1267 | 0.1231 |
| 180 ms | 0.1001 | 0.1206 | 0.1212 | 0.1215 | 0.1215 | 0.1191 |

- **120 ms and c = 1 mm/s.** The val chunks agree on the lag (0.1175 at 120 ms, 0.1172 at 140) and are flat from 0.5 to 2 mm/s. 1 mm/s sits between the hand's 5th and 10th percentile speed, so for anything but a still hand this is basically log(speed).
- **Held-out fit: 0.089 to 0.118 bits per spike** (step 21's model to this one, +31%). Raw speed at 120 ms is 0.084.
- **The log curve beats the other shapes I tried** (val, at 120 ms): the best power law gets 0.116 (speed^0.2) and the best saturating curve 0.114 (tanh with a 5 cm/s scale).
- With raw speed the best lag was 160 ms; with the log curve it's 120. The lag was making up for part of the wrong shape.
- Feature sets come out in the same order as step 21 (velocity 0.030, + speed 0.096, + position 0.118), and 8 shared factors is still the cross-validated pick.
- **Firing by speed** (the last column above): within 2% of the real data up to 0.2 m/s, 7-10% high between 0.2 and 0.38 m/s, and above that there are only 16 bins to check against.

### Does it matter for decoding?

Nothing in that fit looks at a decoder, so this is a separate check. A Wiener filter fit on the real spikes (NLB train), reading real and simulated spikes for the same val movements, decoded speed by real hand speed:

| Hand speed | 0.6 | 4.9 | 14.6 | 24.2 | 32.9 | 40.1 | 44.5 cm/s |
|---|---|---|---|---|---|---|---|
| real spikes | 3.5 | 5.8 | 8.9 | 10.9 | 10.2 | 12.5 | 14.9 |
| simulated, raw speed | 3.7 | 4.4 | 6.6 | 10.4 | 14.1 | 15.6 | 25.4 |
| simulated, log curve | 3.4 | 5.7 | 8.6 | 10.9 | 11.9 | 11.2 | 14.3 |

(The first column is the decoder's noise while the hand is still.) With the log curve a decoder reads simulated spikes the way it reads real ones, within 0.3 cm/s up to 24 cm/s. With raw speed it read slow movements as too slow and fast ones as 25-40% too fast.

The same thing for the decoder the simulator actually uses (Wiener calibrated on the simulated user, seed 0, 4x4), output per unit of intended velocity:

| Intended speed | 5 cm/s | 10 | 20 | 30 | 44 | Speed while holding still |
|---|---|---|---|---|---|---|
| raw speed (x / y) | 0.12 / 0.32 | 0.14 / 0.33 | 0.27 / 0.39 | 0.31 / 0.53 | 0.45 / 0.82 | 3.6 cm/s |
| log curve | 0.68 / 0.73 | 0.47 / 0.51 | 0.33 / 0.36 | 0.27 / 0.29 | 0.22 / 0.24 | 2.9 cm/s |

That's the whole story of what changes below. With raw speed, the small pushes a user makes to settle on a target barely moved the cursor, and only hard pushes got anywhere. Now it's the other way round, like the real decoder above.

Also: a Wiener filter trained on simulated spikes and tested on real ones gets R² 0.343 (was 0.327; real on real is 0.402), and the real-or-fake classifier (step 31) gets 0.765 instead of 0.799, and 0.62 instead of 0.68 on NLB's val chunks.

### What it changed

Steps 23-30 are rerun with it (above), and step 31 has it as its own row. Headline numbers, 4x4 grid unless it says otherwise:

| Bits/s | Raw speed (step 32) | Log curve |
|---|---|---|
| Wiener 200 ms | 1.64 | 1.77 |
| Wiener 200 ms, 8x8 grid | 0.19 | 2.13 |
| Kalman | 0.54 | 1.45 |
| ReFIT Kalman | 1.48 | 1.91 |
| Wiener after ReFIT | 0.51 | 0.00 |
| hardened Wiener, nothing wrong | 1.54 | 1.54 |
| hardened Wiener, top 10 units dead | 0.74 | 0.16 |
| plain Wiener, 30% missed spikes | 0.85 | 0.03 |
| Wiener with a 240 ms visual delay | 0.00 | 0.85 |
| Rank correlation, offline R² vs bits/s | 0.86 | 0.71 |

What held: the best offline decoder is still the best in closed loop and offline R² still misses the big differences, ReFIT still helps the Kalman filter and hurts the Wiener filter, the correction still does more for Kalman than plain retraining, and losing the top 10 units still stops the plain decoder.

What changed: small grids are now the Wiener filter's best instead of out of reach, the Kalman filter is much closer to Wiener, the visual delay matters less, hardening no longer gets much out of a decoder that lost its top 10 units, and missed spikes went from a moderate cost to nearly all of it (step 25 has why). Startup and step times barely moved (step 26).

Wrong on the way: I first picked c with the lag fixed at 160 ms (best there was 2 mm/s). But 160 ms was picked for raw speed, and picking both together moves the lag to 120 ms. Since the lag and the shape trade off, they have to be chosen together.

Tests: the curve keeps direction and puts speed on c·log(1 + s/c), NaN passes through, the input isn't changed in place, and compressing needs to know which columns are velocity. On synthetic spikes with tuning that levels off, the compressed fit beats raw speed on held-out data and live simulation matches batch. The MC_RTT encoder is checked for 120 ms and 1 mm/s. Fitting with the curve and simulating without it makes a test fail.

```bash
python experiments/speed_tuning.py    # about 40 s
```

## A user who learns the decoder (step 34)

The simulated user from step 22 never changes: it pushes the same way whatever the decoder does with that push. Real BCI users don't work like that. They learn the decoder they're driving and re-aim to make up for its quirks (Chase, Kass & Schwartz 2012), and monkeys behave as if they had an internal model of the decoder, whose mismatches with the real one explain much of their errors (Golub, Yu & Chase 2015). So: once the user adapts, do the conclusions from steps 23-25 still hold?

How it works:
- **It's off by default**, so nothing above changes. `adapting` turns it on in a session, over the server (`reset`), in races, after a rewind, and with `neuromirror simulate --adapting`. Every frame carries what the user currently believes in `belief`.
- **What it learns.** Every step it takes how the cursor it sees moved over the last 0.3 s and the pushes it sent before that, and fits an internal model of the decoder: a 2x2 gain, a bias, and a lag (0-400 ms, whichever explains the movement best). Least squares that forgets with a 15 s window, starting from "the decoder does what I mean" and letting go of that at the same rate.
- **What it does with it.** It uses the model twice: to guess where the cursor is now (the cursor it sees plus what its last pushes should still do, a Smith predictor), and to re-aim (the push the model says gives the velocity it wants).
- **How hard it can push**: capped at the monkey's 99.9th percentile hand speed (0.44 m/s), so a weak decoder can't be rescued by superhuman effort.
- An axis pinned against a wall isn't learned from, and neither is a step with a missing value. It draws no random numbers, so everything else in a session stays the same.

### Checks on decoders I built

No neurons here: the push goes through a known transform straight to the cursor, so I know what there is to learn. 4x4 grid, 2 minutes each:

| Decoder | Plain user | Adapting user | What it learned |
|---|---|---|---|
| perfect | 3.91 bits/s | 3.91 | the identity, no lag |
| weak and lopsided (gain 0.21 and 0.39, cross-talk 0.03 and 0.05) | 0.00 | 3.00 | 0.21 and 0.40, cross-talk 0.03 and 0.05 |
| same, plus a bias (1.0, -0.5 cm/s), 100 ms late | 0.00 | 2.67 | bias 0.99, -0.49 cm/s, lag 100 ms |
| rotated 34°, 100 ms late | 0.13 | 3.52 | the rotation (0.83 and -0.55 against 0.83 and -0.56), lag 100 ms |
| perfect, smoothed over 100 ms | 3.78 | 3.58 | gain 0.93-0.94, lag 80 ms |
| perfect, smoothed over 300 ms | 2.15 | 3.26 | gain 0.65-0.68, lag 160 ms |
| dead | 0.00 | 0.00 | |
| mirrored left-right | 0.00 | 0.00 | not learned |

- It recovers gain, cross-talk, bias, rotation and delay, and gets most of the way to perfect with decoders the plain user can't use at all.
- **Its model can't do smoothing.** A gain plus a pure delay is the wrong shape for a smoothed decoder, so it settles on a lower gain and a middling lag. It still helps a lot on heavy smoothing (2.15 to 3.26) and costs a little on light smoothing (3.78 to 3.58).
- **It can't learn a mirrored decoder.** A person eventually can, so that's a limit of this user.

### What it learns from the real decoders

4x4 grid, 3 seeds, compared with the decoder's open-loop response to a steady 0.6 s push:

| Decoder | Learned gain (x, y) | Open-loop, 0.1 m/s push | Open-loop, 0.44 m/s push | Learned lag | Time pushing at the cap |
|---|---|---|---|---|---|
| Wiener, 200 ms | 0.25, 0.25 | 0.53, 0.65 | 0.34, 0.38 | 80 ms | 43% |
| Kalman | 0.30, 0.31 | 0.63, 0.74 | 0.30, 0.34 | 140-160 ms | 36% |
| Wiener, heavy ridge | 0.16, 0.18 | 0.33, 0.39 | 0.20, 0.22 | 80-100 ms | 72% |
| Wiener, 20 ms | 0.11, 0.11 | 0.24, 0.27 | 0.15, 0.16 | 20 ms | 88% |

- **The lags make sense**: the Kalman filter is the laggy one, the 20 ms Wiener has almost none.
- **The learned gains sit below both open-loop numbers.** Partly the encoder (step 33): the decoder's gain falls as you push harder, and this user spends a lot of time at its cap. The rest is the smoothing limit above, the same thing that turns a perfect 300 ms-smoothed decoder into a gain of about 0.67. So the belief is a working model of what the decoder does in the loop, not a measurement of it.

### Steps 23-25 again, with the adapting user

4x4 grid unless it says otherwise, 3 seeds, everything else the same:

| | Plain user | Adapting user |
|---|---|---|
| Wiener 200 ms | 1.77 | 2.37 |
| Wiener 100 ms | 1.75 | 2.30 |
| Wiener 400 ms | 1.51 | 2.22 |
| Wiener 60 ms | 1.05 | 1.56 |
| Wiener, heavy ridge | 0.00 | 0.51 |
| Wiener 20 ms | 0.00 | 0.00 |
| Kalman | 1.45 | 2.10 |
| Wiener 200 ms, 6x6 / 8x8 | 2.26 / 2.13 | 2.47 / 1.96 |
| Kalman, 6x6 / 8x8 | 0.47 / 0.04 | 1.33 / 0.20 |
| ReFIT Kalman, 4x4 / 6x6 / 8x8 | 1.91 / 1.95 / 1.14 | 2.14 / 2.17 / 2.33 |
| ReFIT Wiener | 0.00 | 0.00 |
| Visual delay 60 / 120 / 180 / 240 ms | 2.54 / 1.77 / 1.53 / 0.85 | 2.64 / 2.37 / 2.20 / 2.04 |

Faults (step 25), plain / hardened Wiener:

| Fault | Plain user | Adapting user |
|---|---|---|
| none | 1.77 / 1.54 | 2.37 / 2.11 |
| top 10 units die | 0.00 / 0.16 | 0.00 / 0.43 |
| 20% of units die | 0.58 / 0.75 | 1.19 / 1.32 |
| 30% missed spikes | 0.03 / 0.11 | 1.00 / 0.74 |
| 5 Hz false spikes | 0.20 / 0.03 | 0.72 / 0.23 |
| 10 merged pairs | 1.03 / 1.07 | 1.48 / 1.76 |
| rate drift | 1.64 / 1.00 | 2.16 / 1.74 |
| 10% packet loss | 1.10 / 1.41 | 2.00 / 1.78 |
| 100 ms added delay | 1.08 / 0.69 | 1.91 / 1.16 |

What held:
- **The decoder ranking.** The rank correlation between offline R² and bits/s is the same (0.71), the best offline decoder is still the best in closed loop, and every decoder keeps its place except heavy ridge, which now gets something.
- **ReFIT still wrecks the Wiener filter** (0.00), and the Kalman filter still does worst on the smallest squares.
- **Losing the top 10 units still stops the plain decoder.** No amount of re-aiming gets anything out of it.
- **Hardening still costs something when nothing's wrong** (11%) and still loses to plain under drift and the delay.

What changed:
- **It scores higher with every decoder that works at all**, by a third for the Wiener filter and almost half for Kalman.
- **It gets over step 23's speed line.** When the cursor is slow it pushes harder, so missed spikes go from 0.03 to 1.00 (its cursor averages 7.8 cm/s with that fault, the plain user's 6.2) and heavy ridge from 0 to 0.51 (5.5 to 6.5 cm/s, still a little under the line). Missed spikes cost 98% with the plain user and 58% here.
- **The visual delay mostly stops mattering**: 240 ms costs 14% instead of 52%. That's the guess from step 23, and it holds: a user who knows the decoder's lag makes up for its own.
- **ReFIT for Kalman is only worth it on small squares** now: on 4x4 the adapting user already gets 2.10 out of the original (2.14 after ReFIT), on 8x8 ReFIT takes it from 0.20 to 2.33, past the Wiener filter (1.96).
- **On 8x8 the adapting user doesn't help the Wiener filter** (2.13 to 1.96), and a lower cap doesn't change that (below). My guess: pushing harder overshoots 15 mm squares.

### How much it depends on the settings

The 15 s window and the 0.44 m/s cap are my choices; I didn't find a published number for how fast people re-learn a decoder on this timescale. Bits/s for each window and cap (the 95th, 99th and 99.9th percentile of the monkey's hand speed):

| | Plain user | 5 s: 0.24 / 0.33 / 0.44 m/s | 15 s: 0.24 / 0.33 / 0.44 | 45 s: 0.24 / 0.33 / 0.44 |
|---|---|---|---|---|
| Wiener 200 ms, 4x4 | 1.77 | 1.72 / 2.06 / 2.49 | 1.56 / 2.15 / 2.37 | 1.61 / 2.08 / 2.19 |
| Kalman, 4x4 | 1.45 | 1.94 / 1.91 / 2.17 | 2.13 / 1.95 / 2.10 | 1.72 / 1.75 / 1.68 |
| Wiener, heavy ridge, 4x4 | 0.00 | 0.00 / 0.16 / 0.47 | 0.00 / 0.05 / 0.51 | 0.00 / 0.10 / 0.40 |
| Wiener 200 ms, 8x8 | 2.13 | 1.99 / 2.20 / 1.95 | 1.69 / 2.03 / 1.96 | 1.86 / 1.72 / 1.66 |

- **The cap matters more than the window** for the Wiener filter: capped at 0.24 m/s the adapting user is no better than the plain one, and the full 0.44 m/s gives the most on every window. For heavy ridge the cap is everything.
- **The Kalman filter gains at every setting** (1.68-2.17 against 1.45).
- **A slower learner (45 s)** is worse than 5 or 15 s for Kalman everywhere, and at the full cap for every decoder; otherwise it's mixed.
- **On 8x8 nothing beats the plain user by much.** Small squares want small, careful pushes, and this user's answer to a weak decoder is to push harder.

### A fault mid-session

Plain and hardened Wiener on 4x4, the top 10 units killed at 150 s, and the same sessions with no fault for comparison. Bits/s per 30 s window, mean of 3 seeds:

| | 0-30 s | 30-60 | 60-90 | 90-120 | 120-150 | 150-180 | 180-210 | 210-240 | 240-270 | 270-300 |
|---|---|---|---|---|---|---|---|---|---|---|
| plain decoder, plain user | 2.13 | 2.17 | 1.91 | 1.91 | 0.87 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| same, no fault | | | | | | 1.56 | 1.69 | 1.65 | 1.56 | 2.21 |
| plain decoder, adapting user | 1.26 | 2.52 | 2.17 | 2.73 | 2.91 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| same, no fault | | | | | | 2.21 | 2.56 | 2.34 | 2.34 | 2.60 |
| hardened, plain user | 1.87 | 1.56 | 1.61 | 1.91 | 0.91 | 0.13 | 0.04 | 0.13 | 0.30 | 0.17 |
| same, no fault | | | | | | 1.52 | 2.08 | 0.74 | 1.00 | 2.17 |
| hardened, adapting user | 1.43 | 2.34 | 2.30 | 2.65 | 2.52 | 0.35 | 0.87 | 0.17 | 0.30 | 0.43 |
| same, no fault | | | | | | 1.74 | 2.43 | 2.04 | 2.26 | 1.43 |

(The first five windows are the same sessions with or without the fault.)

- **Single 30 s windows are noisy.** The dip at 120-150 s is there with no fault at all, and so is the 0.74 at 210-240 s. A few wrong selections in 30 s move the number a lot, so compare rows, not windows.
- **Learning costs something at the start**: the adapting user's first 30 s are worse (1.26 against 2.13), while it gets from "the decoder is perfect" to what it really does.
- **It notices the fault right away.** Its learned gain for the plain decoder more than halves on x within 10 s of the kill (0.26 to 0.11) and is down to about 0.07 on x and 0.12 on y by 50 s. For the hardened decoder it only drops from about 0.21 to 0.17, which fits that decoder keeping more of its output.
- **Noticing doesn't save the plain decoder** (0.00 after the kill with either user). With the hardened decoder it gets nearly three times what the plain user does after the kill (0.42 against 0.15 on average), still far below no fault.

### What this doesn't tell you

- The adaptation speed and the effort cap are assumptions (above), and so is the shape of the internal model. The twin (next) is where these get measured on a person.
- Real users also change their strategy, not just their aim: slowing down near small targets, for example. This one doesn't, which is probably what happens on 8x8.

Tests: the learner recovers a weak lopsided decoder and gets better scores with it, recovers rotation, bias and delay, leaves a perfect decoder alone, follows a decoder that gets weaker, respects the effort cap, gets nothing from a dead decoder, ignores an axis against a wall and steps with missing values, keeps what it learned through a reset, and draws no random numbers. An adapting session replays exactly from its log, from snapshots and after a rewind, and its belief survives a human taking over. Over the server it works in one lane and in a race, and a replay refuses it. Breaking the alignment between pushes and what they did, the wall handling, the lag search or the missing-value check each make a test fail.

```bash
python experiments/adapting_user.py    # about 40 minutes
```

## A digital twin, part 1: the probe game (step 35)

The plan: fit the simulated user to a real person instead of the monkey, so any decoder can be tested against "simulated you" thousands of times. The catch is that plain mouse play hides most of what a twin needs. Step 22 already ran into it: with a perfect cursor you can't see the visual delay at all. So the probe game changes how the hand moves the cursor, in controlled ways, and every change is there to show one or two of the user's settings.

`neuromirror/probe.py` has the game. It runs at the simulator's 20 ms steps, so a person and a simulated user play exactly the same code. Targets sit on the same 4x4 layout as the BCI grid (plus up to 5 mm of jitter) on the 12 cm screen, so the reaches are as long as the grid's: median 6 cm, 90th percentile 9.5 cm. That matters, because a person only shows their top speed on long reaches, and top speed changes BCI bits/s. A target is a 2 cm square, and it counts once the cursor has stayed on it for 440 ms (same hold as the simulator; 5 s and it moves on).

| Block | Trials | What changes | What it shows |
|---|---|---|---|
| warm-up | 20 | nothing | (practice, not used) |
| baseline | 60 | a quarter of the reaches get a cursor jump, and a quarter a target jump | stiffness, damping, aim, noise, speed; tremor from the holds |
| | | target jump: the target turns 45 degrees around the reach start the moment you start moving | how fast you correct mid-reach |
| | | cursor jump: a third of the way there, the cursor shifts 1.5 cm sideways | visual delay, from how fast you correct |
| gain | 40 | the cursor moves at 0.6x your hand | how hard you push, how fast you learn |
| gain washout | 20 | back to normal | the after-effect |
| rotation | 50 | the cursor turns 30 degrees | learning over trials, cross-talk |
| rotation washout | 20 | back to normal | the after-effect |
| lag | 30 | the cursor runs 100 ms behind your hand | whether you learn a lag (decoders add one) |
| lag washout | 15 | back to normal | |
| slow cursor (added in step 38) | 40 | the cursor moves at 0.15x your hand | how hard you can push |

The jumps are mixed into ordinary reaches so you can't see them coming, and a target jump can't come in the first 100 ms of a trial. The whole game takes the simulated user about 5 minutes (6-7 with step 38's block).

People correct a target that moves mid-reach much faster than they react to a new one: about 110-170 ms against 290-350 ms (Brenner & Smeets 1997; Prablanc & Martin 1992; Day & Lyon 2000 for the corrections, Wong et al. 2017 and Honda et al. 2012 for the reaction times). The simulated user had one reaction time for both, so it now takes an optional `correction` time, used when the target changes before it has arrived (more than 1 cm from where it was going). It's off by default and nothing earlier changes.

The session file is the game's own log: every step's cursor, target, hand command, the cursor velocity it caused, the trial and any jump, plus the trial plan and outcomes. `probe.check` replays the commands through a fresh game and refuses the file if anything doesn't match, so a session can't be edited or come from a different version of the game without it showing.

First thing it showed: with the cursor running 100 ms behind, the plain simulated user times out on 24-28 of the 30 trials (three game seeds), and the adapting one from step 34 gets all 30. A lag is exactly what the adapting user was built to learn, so the lag block should tell the two apart.

## A digital twin, part 2: does the fit work? (step 36)

Before anyone real plays, the fitting has to prove itself on people whose settings I know. So: draw simulated people with hidden settings, let each one play the probe game, fit a twin from the game alone, and check the twin against the truth. The pass criteria were written into `experiments/twin_recovery.py` and pushed before the run (commit 3a1f676), so they couldn't be bent to fit the results.

### How the fit works

- **The settings and their ranges.** 13 settings, each with a range drawn from published studies (a research pass for values with page numbers): reaction time 180-450 ms (initial reaction times are about 290-350 ms; Wong et al. 2017, Honda et al. 2012), correction time 80-300 ms (corrections to a moved target come at about 110-170 ms; Brenner & Smeets 1997, Prablanc & Martin 1992, Day & Lyon 2000), visual delay 60-260 ms in 20 ms steps (corrections to a cursor jump come at about 117-160 ms; Saunders & Knill 2003 and 2005, Franklin et al. 2014), plus stiffness, damping, aim error and how fast it fades, two kinds of motor noise, top speed, how hard it pushes, and the learning window (2-100 s).
- **What it measures from a game.** 197 numbers: reaction-time percentiles, speed, path straightness, overshoot and hold jitter from plain reaches; the average sideways hand movement every 20 ms for half a second after each kind of jump; and learning curves in bins of 5 trials through the gain, rotation and lag blocks and their washouts.
- **The fit.** 4,000 simulated people play the game, and a gradient-boosted regression learns to go from the 197 measurements back to the 13 settings. The ranges come from 800 more people it never trained on: for a new person, take the 100 of those whose fitted settings look most like theirs, and use how wrong the fit was for them (the residuals, kept together so settings that trade off stay linked). This is regression-adjusted simulation-based inference (Beaumont et al. 2002) with a boosted regression instead of a linear one. It's also where a twin's random draws come from.
- **A model check.** The twin plays the game 10 times. If the person's measurements sit far outside the twin's spread (average squared z-score above the 95th percentile of people who fit the model), the twin says it doesn't look like them.

### Results: 200 hidden people

| Setting | Recovered (R²) | 90% range holds the truth |
|---|---|---|
| reaction time | 0.97 | 93% |
| reaction time spread | 0.69 | 88% |
| correction time | 0.90 | 93% |
| visual delay | 1.00 | 100% |
| stiffness (as a frequency) | 0.98 | 92% |
| damping | 0.95 | 88% |
| aim error | 0.65 | 91% |
| how fast aim error fades | 0.25 | 92% |
| signal-dependent noise | 0.08 | 92% |
| tremor | 0.93 | 96% |
| top speed | 0.40 | 90% |
| learning window | 0.90 | 86% |
| how hard it pushes | -0.01 | 86% |

Everything that matters for bits/s comes back well except top speed. The ones that don't come back are the ones that barely matter, and their ranges say so (they stay wide). The visual delay is recovered exactly every time, which makes its range too cautious rather than too tight.

The real test is predicting a person's BCI performance. For 100 of the hidden people: three 2-minute sessions as themselves, three more as themselves on other seeds (the noise floor: how much a person differs from themselves), three as their twin, and three as each generic user NeuroMirror had before (the step 22 user, and the adapting step 34 one), all through decoders calibrated the usual way on the 4x4 grid.

| Condition | Mean bits/s | Twin's error | Noise floor | Generic users' error | Twin vs truth, rank correlation |
|---|---|---|---|---|---|
| Wiener | 1.53 | 0.14 | 0.13 | 0.74 / 0.67 | 0.93 |
| Kalman | 0.94 | 0.18 | 0.13 | 0.55 / 0.94 | 0.88 |
| Wiener, 30% missed spikes | 1.02 | 0.24 | 0.10 | 0.93 / 0.60 | 0.87 |

(errors are the median absolute difference in bits/s, means of three sessions)

- **With clean decoders the twin is as good as it can be**: its error is about the same as the person's own session-to-session noise, and 3-5 times smaller than assuming everyone is the generic user. It also puts people in the right order.
- **With missed spikes it's 2.4 times the noise floor.** Still 2.5 times better than the generic users, but it fails the criterion. Step 37 shows why: with missed spikes, top speed and how hard you push decide most of the score, and those are the two settings the game can't pin down.
- **The twin's own 90% ranges for a session** (from 20 random draws) hold a real session 83-86% of the time: a little too narrow.
- **Game length barely matters.** Half the game (128 trials, about 2.5 minutes) predicts almost as well (errors 0.20 / 0.18 / 0.21), and twice the game no better (0.17 / 0.17 / 0.28).
- The model check flags 6% of people who fit the model (criterion: at most 10%).

### People the model doesn't describe

Real people won't match the model, so 30 each of eight kinds were built differently, and the twin (still the plain model) was fit to them:

| Kind of person | Twin's error, Wiener / Kalman / missed spikes | Model check flags |
|---|---|---|
| getting tired (tremor doubles and top speed drops 20% over 5 minutes) | 0.14 / 0.17 / 0.15 | 20% |
| attention lapses (1 in 10 targets, an extra 0.5-1.5 s) | 0.37 / 0.18 / 0.36 | 7% |
| two learning speeds (Smith et al. 2006) | 0.33 / 0.30 / 0.40 | 37% |
| learning that stops halfway (uses half of what it learns) | 1.12 / 0.48 / 0.80 | 33% |
| moving in bursts (a new push every 100 ms) | 1.25 / 0.62 / 0.98 | 97% |
| mouse: 125 Hz, 0.17 mm pixels | 0.35 / 0.22 / 0.42 | 30% |
| trackpad: 60 Hz, 0.17 mm pixels, 20% late frames | 0.46 / 0.15 / 0.55 | 73% |
| coarse: 60 Hz, 0.5 mm pixels, 20% late frames | 0.39 / 0.20 / 0.41 | 93% |

What that says:
- **Tiredness is harmless.**
- **Bursts break the twin, but the check nearly always catches it**, mostly from how quickly speed peaks.
- **Learning that stops halfway is the worst case: the twin thinks they'll do about 1 bit/s better than they do, and the check catches only a third.** That matters, because it's what people actually do. The automatic part of adapting to a rotation stops at about 12-25 degrees however big the rotation is (Morehead et al. 2017; Kim et al. 2018), and people make up the rest by deliberately aiming off. The model needs a setting for how much of what it learns it uses.
- **Attention lapses double the error and the check misses them.** A blind spot.
- **The input device matters.** Pixel steps, the input rate and late frames make the twin 2.5-3.5 times worse on the Wiener decoder, because the twin was trained on people with perfect input. A twin has to be trained on simulated players that go through the same device as the person.

```bash
python experiments/twin_recovery.py    # about 2 hours on 10 cores
```

## A digital twin, part 3: fixing what broke (step 37)

Step 36 left three problems: people whose learning stops partway, attention lapses, and real input devices. And one unexplained failure: missed spikes. `experiments/twin_fixes.py` and its criteria (the same as step 36's) were pushed before it ran (commit b818a7b).

What changed:
- **Two new settings in the simulated user, both off by default** (earlier results stay byte-identical; the step 36 experiment was rerun against the committed code to check):
  - `share`: how much of what it learns it actually uses (1 = all of it, 0.5 = half). Range 0.3-1.
  - `lapse`: the chance, per new target, of an extra pause of 0.5-1.5 s. Range 0-0.2.
- **Input devices.** A simulated player can go through a device: the hand is read at the device's own rate (60 Hz for a trackpad), in whole pixels (0.17 mm when the 12 cm screen is 720 px wide), and 20% of the time the screen still shows the last step's cursor. A twin can now be trained on players that go through the same device as the person.

### Which settings matter

Each setting at the low and high end of its range, everything else typical, 5 two-minute sessions each:

| Setting | Wiener | Kalman | Wiener, 30% missed spikes |
|---|---|---|---|
| typical person | 2.33 | 1.71 | 1.35 |
| stiffness low (4 /s) | 0.82 | 1.27 | 0.19 |
| damping high (1.6) | 1.24 | 1.30 | 0.89 |
| learning window 100 s | 1.03 | 0.27 | 0.28 |
| visual delay 260 ms | 1.46 | 1.16 | 0.98 |
| reaction time 450 ms | 2.01 | 1.54 | 1.19 |
| top speed 0.2 / 0.8 m/s | 1.84 / 2.28 | 1.67 / 1.61 | 0.24 / 2.06 |
| how hard it pushes, 1x / 3x | 2.17 / 2.42 | 1.75 / 1.63 | 1.04 / 2.07 |
| learning share 0.3 | 0.58 | 0.33 | 0.00 |
| lapses 0.2 | 1.81 | 1.21 | 1.08 |

(the settings not in the table, reaction-time spread, correction time, aim error, how fast it fades, signal-dependent noise and tremor, move bits/s by at most 0.22 either way; the other end of each setting shown is in `results/twin_fixes.json`)

That explains the missed-spikes failure in step 36. With clean decoders, top speed and how hard you push hardly matter, but with missed spikes they decide everything: 0.24 against 2.06 bits/s from top speed alone. Missed spikes slow the cursor (step 23), and whoever can push harder gets back over the hold's speed line. Those are exactly the two settings the probe game can't pin down. The game needs a block that makes people use their limits, something like a slow cursor with long reaches.

It also shows a quirk in the step 34 learner. It picks up the decoder's lag within about 10 s whatever its learning window (80-100 ms by 10 s for windows of 15, 60 and 300 s), but the gain only as fast as the window (after 2 minutes a 300 s learner still thinks the gain is 0.78, against 0.20 for a 15 s one). So a slow learner thinks the decoder is fast and late, guesses the cursor is further along than it is, slows down, and falls under the speed line: 0.51 bits/s with a 300 s window, against 1.62 for the same person not learning at all. The twin's learning window stops at 100 s. Stark-Inbar et al. 2017 measured a learning rate of about 0.13 per trial, which I work out as a window of roughly 8 trials, so 100 s leaves plenty of room. Making the lag learn at the same pace as the gain would fix the quirk, but that changes step 34, so it's left for later.

### Results

Two twins, each trained on 4,000 simulated players with all 15 settings: one with perfect input as in step 36, one through the trackpad. Tested on people playing through the trackpad: 100 drawn from all the ranges, 30 whose learning stops halfway, and 30 who lapse on 1 target in 10.

| Group | Condition | Mean bits/s | Twin, perfect-input training | Twin, trackpad training | Noise floor | Generic users |
|---|---|---|---|---|---|---|
| everyone | Wiener | 0.63 | 0.29 | 0.15 | 0.09 | 1.05 / 1.55 |
| everyone | Kalman | 0.40 | 0.17 | 0.10 | 0.05 | 0.94 / 1.54 |
| learning stops halfway | Wiener | 0.17 | 0.16 | 0.04 | 0.04 | 1.36 / 1.92 |
| learning stops halfway | Kalman | 0.26 | 0.15 | 0.08 | 0.12 | 1.04 / 1.60 |
| lapses | Wiener | 0.45 | 0.16 | 0.12 | 0.11 | 1.18 / 1.86 |
| lapses | Kalman | 0.18 | 0.02 | 0.02 | 0.01 | 1.06 / 1.69 |

(median absolute error in bits/s, means of three sessions)

- **Training on the same device halves the error**, and the settings come back far better: stiffness R² 0.96 against 0.36, tremor 0.52 against -0.36, top speed 0.36 against 0.04.
- **A twin trained on perfect input is confidently wrong about a trackpad user**: its 90% range for stiffness holds the truth 21% of the time, tremor 27%. The trackpad-trained twin's ranges hold it 89-99% of the time for all 15 settings (14 of 15 pass; the visual delay, at 99%, is still too cautious).
- **Halfway learners and lapses are fixed**: with the new settings, the twin is at the noise floor for both, where step 36's twin was off by 1.12 bits/s for halfway learners.
- **The general group still misses the criterion**: 1.7x the noise floor with Wiener and 2x with Kalman (allowed: 1.5x), though 7-15 times better than the generic users. Its people score lower (learning share and lapses drawn across their whole ranges, plus the trackpad), so the noise floor is small too.
- **Missed spikes doesn't test anything here**: with share and lapses drawn across their ranges, most of these people score 0 bits/s with missed spikes, so every error is 0. It needs a group of people who can still use it, and the probe block for top speed and effort.
- The model check flags 6% of the people who fit the model (allowed 10%).

```bash
python experiments/twin_fixes.py    # about 85 minutes on 10 cores
```

## A digital twin, part 4: how hard you push, and Drive's speed limit (step 38)

Step 37 left the probe game unable to measure how hard someone pushes, which is what decides missed spikes. Looking into it turned up a mistake of mine too. This step fixes both and finishes the twin's backend: a twin can now be trained once and saved, a person can play the probe game over the server, and one command turns that game into a twin with predictions. `experiments/twin_limits.py` and its criteria were pushed before it ran (commit e13d4ef).

What changed:
- **A slow-cursor block at the end of the game**: 40 reaches with the cursor at 0.15x your hand. I picked 0.15 by measuring what a typical adapting user learns about the real decoders after two minutes (three seeds, `--gains`): a gain of 0.19-0.22 with Wiener and 0.23-0.24 with Kalman, and 0.13-0.17 with 30% missed spikes. So BCI users have to push 4-8 times harder than they mean to, and the gain block's 0.6 never got anyone near their limit. In the tests, the block reads a fast learner's push limit to within 0.1%. The game now takes a typical simulated player 6-7 minutes.
- **The hand limit I'd left out.** Drive mode caps a person's hand at 0.44 m/s (the encoder isn't checked above that, step 33). The twins in steps 36 and 37 had no cap, so a simulated person could push at up to 2.4 m/s (top speed times effort), which no one can do in Drive. The probe game and the twin's BCI sessions now both use Drive's cap (the game logs the real hand, so speeds above it still show). The cap matters most exactly where step 37 said pushing matters:

| Condition | Mean bits/s, no cap | With Drive's cap |
|---|---|---|
| Wiener | 0.58 | 0.46 |
| Kalman | 0.36 | 0.35 |
| Wiener, 30% missed spikes | 0.20 | 0.07 |
| Wiener, 20% of units die | 0.17 | 0.06 |

  So step 37's missed-spike sensitivity leaned on pushes nobody can make in Drive. Steps 36 and 37 are pinned to the game they used and still give the same outputs (checked against the commit before this one).
- **Seven BCI conditions instead of three**: Wiener and Kalman, both with 30% missed spikes, 100 ms of added delay, 20% of units dying (the same units every time), and MC_RTT's own 8x8 grid.
- **The twin as a tool**: `twin.train` simulates players and saves a training file (plain arrays, no pickles; loading refits the same model and refuses a file made with different setting ranges). The model check's cutoff now comes from the twin's own held-out training players, so it's set when the twin is trained instead of from the people being tested. `twin.predict` gives each condition the twin's mean over three sessions and a 90% range from 20 twins drawn from its uncertainty.
- **The probe game over the server** (`neuromirror simulate --probe`, or a reset with `"mode": "probe"`). It starts paused and takes only `hand` moves. Stepping, speeding up, history and rewind are refused, because they'd fake the timing the twin measures. A pause marks the trial it interrupted, and that trial is left out of the measurements. The game pauses itself when the last page disconnects. Each finished game is saved as `data/twin/sessions/probe-N.json`, with how often the page sent moves and how big they were. Its frames: step, time, cursor, target, trial number out of the total, hold progress, any jump that step, the trial's outcome when it ends, and where the game was saved.

New criteria, both written down before the run:
- The visual delay is in whole 20 ms steps, and the twin gets it exactly, so its range is a single value that holds the truth 99% of the time. That counted as "too cautious" in step 37. A range narrower than 5% of its setting's span now only has to reach the lower bound.
- A 90% prediction range has to hold a real session 85-95% of the time.

### Results

Trained on 8,000 simulated players through the trackpad. Tested on 100 people drawn from every range, playing through the trackpad, three 2-minute sessions per condition.

| Condition | Mean bits/s | Score zero | Twin error | Noise floor | Rank correlation | Generic users |
|---|---|---|---|---|---|---|
| Wiener | 0.46 | 34% | 0.087 | 0.076 | 0.87 | 1.14 / 1.62 |
| Kalman | 0.35 | 33% | 0.065 | 0.054 | 0.83 | 0.92 / 1.53 |
| Wiener, 30% missed spikes | 0.07 | 73% | 0.000 | 0.000 | 0.79 | 0.03 / 0.42 |
| Kalman, 30% missed spikes | 0.14 | 66% | 0.000 | 0.000 | 0.65 | 0.64 / 1.19 |
| Wiener, 100 ms added delay | 0.16 | 54% | 0.011 | 0.000 | 0.85 | 0.56 / 1.15 |
| Wiener, 20% of units die | 0.06 | 76% | 0.000 | 0.000 | 0.87 | 0.00 / 0.36 |
| Wiener, 8x8 grid | 0.30 | 48% | 0.050 | 0.033 | 0.71 | 1.66 / 1.43 |

(median absolute error in bits/s, means of three sessions)

Against the criteria:
- **Setting ranges: all 15 pass.** The visual delay passes under the new rule for exact settings.
- **Near the noise floor: 6 of 7.** Wiener and Kalman are now 1.1-1.2x the floor (step 37: 1.7x and 2x). Added delay fails, 0.011 against 0.
- **Beats the generic users: 7 of 7.**
- **Prediction ranges: 5 of 7 hold a real session 85-95% of the time** (90-95% for the five). Kalman with missed spikes (97%) and dying units (96%) are over. Most of those ranges are exactly 0 to 0 around people who score 0.
- **Model check: flags 2%** of people who fit the model (allowed 10%).

The catch: when more than half the people score 0, the median error and the noise floor are both 0, so the "pass" for missed spikes and dying units says nothing, and the added-delay "fail" is 0.011 against 0. The rank correlations (0.65-0.87) show the twin still orders people well there. So I added a check after the run, labelled as such and not one of the criteria. It looks only at the people who actually score, against the noise floor I'd expect from their own three sessions:

| Condition | Twin right about who scores 0 | People who score | Their twin error | Their expected noise floor |
|---|---|---|---|---|
| Wiener | 81% | 66 | 0.21 | 0.14 |
| Kalman | 85% | 67 | 0.19 | 0.13 |
| Wiener, 30% missed spikes | 90% | 27 | 0.22 | 0.15 |
| Kalman, 30% missed spikes | 89% | 34 | 0.17 | 0.13 |
| Wiener, 100 ms added delay | 88% | 46 | 0.14 | 0.15 |
| Wiener, 20% of units die | 92% | 24 | 0.10 | 0.15 |
| Wiener, 8x8 grid | 76% | 52 | 0.23 | 0.16 |

(mean absolute error in bits/s)

So among people who score, the twin is about 1.4-1.5x their own session-to-session noise, and under it for added delay and dying units. That's the honest number. The median criterion looked better for the clean decoders because a third of the people score 0 both ways.

**What the slow-cursor block bought.** Here are two twins, each trained on 4,000 players, one on the old game and one on the new. The block pins down the learning share (R² 0.53 to 0.93) and top speed (0.37 to 0.51). It also lifts the rank correlation with missed spikes from 0.51 to 0.74 (Wiener) and from 0.45 to 0.72 (Kalman). The push limit, top speed times effort, goes from R² 0.12 (median error 0.25 m/s) without the block to 0.56 (0.11 m/s) for the main 8,000-player twin. Median bits/s errors barely move, within the noise of 100 people. The effort multiplier by itself is still weak (R² 0.25), because under the cap only the product of top speed and effort matters, and the twin gets that.

**More simulated players don't help much.** Going from 2,000 to 4,000 to 8,000 training players changes most settings' R² by a few hundredths. Lapses (0.38 to 0.57) and the learning window (0.83 to 0.91) gain the most. The bits/s errors bounce around within the noise. What's left comes from what the game can see, not from the size of the training set.

### The groups the model doesn't describe

| Group (30 each) | Wiener: twin / floor | Kalman: twin / floor | Flagged by the model check |
|---|---|---|---|
| learning stops halfway (share 0.5) | 0.011 / 0.022 | 0.000 / 0.000 | 0% |
| attention lapses (1 in 10 targets) | 0.076 / 0.114 | 0.136 / 0.081 | 3% |
| two learning speeds | 0.092 / 0.136 | 0.098 / 0.043 | 13% |
| getting tired | 0.157 / 0.092 | 0.098 / 0.081 | 0% |
| moving in bursts | 0.081 / 0.000 | 0.000 / 0.000 | 87% |

- **Halfway learners pass every condition.**
- **Lapses miss with Kalman (1.7x) and on the 8x8 grid (1.5x).**
- **Two learning speeds miss with Kalman (2.3x)**, and the model check only catches 13% of them.
- **Getting tired misses with Wiener (1.7x), and the check can't see it at all.** Tiredness builds over 5 minutes, and a 6-minute game doesn't show enough of it.
- **Bursts are still caught** (87%). Most of them score 0 anyway.

### What this doesn't tell you

- Everyone here is simulated. A third of them score 0 even with a clean Wiener decoder. My guess, not tested, is that Drive's cap plus the hold's speed cliff (step 33) stops the slow and the half-learning. Real people may sit mostly in the upper part of these ranges. The real test is a person playing the probe game, the twin writing down its prediction, and then that person playing Drive.
- The step 34 learner's quirk (it learns a lag fast and a gain slowly) is still there.

```bash
python experiments/twin_limits.py              # about 5 hours on 10 cores
python experiments/twin_limits.py --scorers    # the check on people who score, from the saved results
python experiments/twin_limits.py --gains      # what a typical user learns about each decoder (about 2 minutes)
```

## The twin, ready for a page (step 39)

Step 38 finished the twin's backend, but nothing had used it the way a page will. So I went through every piece a page touches, as if I were writing the page, and found bugs, plus two pieces still missing: a way to check a twin against the person it copies, and a way for the page to make a twin without the command line. None of steps 21-38's results change. Probe sessions and the twin's predictions come out byte-identical to the commit before this one (checked with the old code actually imported, which my first try at it didn't do).

### Bugs fixed

- **A failed save stopped the server.** A finished game saves itself in its last step. If that failed (a full disk, a folder it can't write to), the error killed the server's loop, and the game said it had been saved to a file that didn't exist. Now the failure goes in `save error`, the game stays finished, and the page can send `save` to try again.
- **A save could leave half a file.** Probe games, twin reports and trained twins are written to a `.part` file first and then renamed, so a crash leaves the old file or the new one, never half of one.
- **Moves sent while paused counted as input.** They never moved the cursor, but they went into the hand messages per second the session records about the device. Now any move that hasn't been used when the game pauses is dropped, including one sent just before the pause (at most 20 ms of movement).
- **A pause right as a trial started didn't count.** A pause only marked the trial it landed in if that trial had already run a step. But the frame that starts a trial already shows its new target, so someone pausing there could look at the target for as long as they liked and then react unrealistically fast. Now a pause marks whichever trial's target is on screen, once the game has started.
- **Drive mode jumped after a pause.** Same problem outside the probe game: moves sent while paused queued up and all landed on the first step after resume. They're dropped now too.
- **A fault command with a list for its `id` dropped the page's connection** (since step 27) instead of answering with an error. The same went for a reset's new `condition`. Both are errors now.
- **A page that reconnected couldn't tell the game had been saved.** The file name was only in the game's last frame. It's in `state` now.
- **Unfinished and broken session files.** A twin would fit a game that stopped partway, and a broken file gave a raw Python error. Now a twin needs the whole game ("this session stops after 120 of its 295 trials"), a log that runs past the end of its game or lists paused trials the game doesn't have is refused, and anything else malformed is "not a complete probe session file".

### A test of the twin

`"mode": "test"` is Drive mode fixed to one of the twin's seven conditions: the same decoder, grid and fault, and for "20% of units die", the very same units the twin's predictions used. It lasts 2 minutes, the length of the twin's predicted sessions, and like the probe game it runs in real time, only takes hand moves, can't be stepped, sped up or rewound, and pauses when the last page disconnects.

Reset with `"report": "probe-1"` and the test carries that twin's prediction for its condition, with the report's hash and the time it was made. The seed is taken from the report, because a different seed means different neurons, and a test that asks for another one is refused. When the test ends it's saved as `test-N.json` next to the games: the score, every hand move, the prediction, and whether the score landed inside the twin's 90% range. `twin.check_test` replays the hand moves and refuses a file whose score doesn't match them.

So the order for a real person is: play the probe game, make the twin (its report says when it was made), then play the test.

### Making a twin from the page

`{"type": "twin", "session": "probe-1"}` does what `neuromirror twin fit` does, in the background, and sends progress while it works. One twin at a time. It's refused while a probe game or test is running, and a paused one can't resume until the twin is done, because the fit uses all but one core and would slow the game down. Shutting the server down stops it and writes nothing: in under a second once it's running (0.7 s measured), but up to about 25 s right after it starts, because loading the trained twin can't be interrupted. It used to wait for every worker to finish starting up and finish its session, about a minute. The report goes in the same `probe-1-twin.json` the command writes; the command and the server now share one function for it, so they can't drift apart. It needs a trained twin for the device (`neuromirror twin train`), and the error says so if there isn't one.

`{"type": "twins"}` lists every saved game with its twin report, every test with its score and whether it landed in range, and which devices have a trained twin. A file that can't be read shows up with its error instead of disappearing.

### What a page needs to do

- A probe game's and test's `session` message has `"hand": {"meters per pixel": 0.000167, "limit": 0.44}`. Draw the 12 cm workspace 720 pixels across and send each pointer movement times `meters per pixel`. That's the pixel size the trackpad twin was trained with. The cursor's speed is capped at `limit`, like Drive.
- Send each pointer movement as its own `hand` message, as it happens, not batched. The session records how often they come.
- Send `pause` when the tab is hidden. The server pauses by itself when the last page disconnects.

### Checks

- **A simulated person played everything through the real `neuromirror simulate --probe`**, over the WebSocket the way a page will. It sent its moves through the trackpad model (60 Hz, pixel steps), paused at trial 100, disconnected and came back, finished the game (6 minutes), had the page make its twin, and played the 2-minute Wiener test. Every step did what the messages above say:
  - the game kept time (frames 20.0 ms apart, 99% within 22 ms)
  - a move sent while paused was dropped
  - a reconnecting page found the game paused, and later saved
  - the twin took 100 s, with progress throughout
  - the report's hashes match the game and the trained twin, and it left out the paused trial
  - the saved test replays to the same score with the real calibration, and one with moves cut is refused
- **That person's twin got all 15 of its hidden settings inside their ranges**, and it predicted 1.74 bits/s (1.04-2.05) for the test. The person scored 1.66. That's one simulated person, so it shows the pieces fit together, not that the twin works on people (step 38 has the numbers for that).
- **The run found two of the bugs above**: the pause at a trial's start and the slow Ctrl+C. It also showed that the server has to be started from the NeuroMirror folder, or the twin's workers can't find `results/`. The error now says that.
- **Code review**, then a deliberate break of every fix, one at a time. All 36 breaks fail a test. Four didn't at first: two because the test checked too little (a fake disk failure that wrote nothing, and no report whose predictions were a string), and two because I'd pointed them at the wrong test.
- **The same probe sessions and twin predictions** as the commit before this, byte for byte.

## Faults with sliders, and 11 new ones (step 40)

Step 25's eight faults were switches with one fixed strength each. That says whether 30% missed spikes breaks a decoder, not how many it takes. Now every fault has a strength you can change while it's on, and there are 19 of them.

- **Moving a slider changes the same fault.** Going from 20% to 30% dead units kills more of the same list, it doesn't draw a new one, and a fault that builds up keeps its clock. So what you see when you drag it is the strength, not luck.
- **Every frame says** how strong each fault is, when it started and how far along it is, and the command log has every slider move, so a session still rebuilds and rewinds exactly.
- **Leave the strength out and nothing changed.** 38 sessions (every old fault, live and in replay, plain, hardened and with the learning user) come out identical to the code before this.

The new ones:

| Fault | Where | What it does |
|---|---|---|
| units die one by one | implant | the share that will be gone after 2 minutes, in a random order |
| tuning drift | implant | each unit's preferred direction turns toward its own random angle over 60 s |
| shuffled units | recording | a share of the units trade places, like a connector put back wrong |
| noise bursts | recording | 0.2 s bursts where every channel fires an extra 100 Hz at once |
| saturated units | recording | stuck at the highest count they reached in calibration |
| spike jitter | recording | each spike arrives late by a random amount |
| outages | link | like packet loss, but the link is gone for about a second at a time |
| tired user | user | moves slower and shakier, building up over 2 minutes |
| distracted user | user | on some targets, notices 0.5-1.5 s late |
| cursor speed, cursor direction | cursor | the decoder's output gets scaled or turned |

A replay can't have the tuning drift or the two user faults, since its spikes and its hand are already recorded, and it says so. If a person is driving, the user faults do nothing.

### How much does it take?

4x4 grid, 6 seeds. The fault is on from the start, 2 minutes for it to build up, then 5 minutes scored. This is the strength where bits/s falls to half of that decoder's own clean score, read off a line between the five strengths I ran:

| Fault | Wiener | Wiener, hardened | Kalman | Wiener, learning user |
|---|---|---|---|---|
| *no fault, bits/s* | *1.75* | *1.24* | *1.38* | *2.49* |
| busiest units die | 1.0 units | 3.7 units | 4.0 units | 1.6 units |
| random units die | 14% | 33% | 24% | 23% |
| missed spikes | 16% | 19% | 37% | 29% |
| false spikes | 3.2 Hz | 1.4 Hz | 3.6 Hz | 4.2 Hz |
| merged pairs | 11 pairs | 18 pairs | 15 pairs | 20 pairs |
| rate drift | sd 0.64 | sd 0.36 | sd 0.42 | sd 0.70 |
| packet loss | 16% | 25% | 30% | 26% |
| added delay | 106 ms | 113 ms | 30 ms | 184 ms |
| units die one by one | 9% | 24% | 16% | 17% |
| tuning drift | 39° | 33° | 44° | 50° |
| shuffled units | 6% | 6% | 9% | 8% |
| noise bursts | 23 a minute | 1.6 a minute | 20 a minute | 27 a minute |
| saturated units | 1.2% | 1.7% | 1.6% | 1.4% |
| spike jitter | 135 ms | 76 ms | 38 ms | 240 ms |
| 1 s outages | 21% | 25% | 21% | 24% |
| tired user | 32% | 29% | 41% | 37% |
| distracted user | 50% | 72% | 44% | 59% |
| cursor turned | 30° | 26° | 17° | never |

- **Two units out of 130 stop the plain Wiener filter** (1.75 to 0.04 bits/s). I didn't believe that, so I ran those sessions again and measured the decoder itself. Losing them cuts how strongly it answers the user by half (0.32 to 0.17 cm/s per cm/s meant) and adds a steady 1.7 cm/s push to one side. Holding the two units at their average instead of zero removes the push, and it still fails (0.21), so for Wiener it's the lost strength. The Kalman filter is the other way round: without the push it's nearly back to normal (1.31 of 1.38).
- **Saturated units are far worse than dead ones.** About 1.5% of units stuck high (2 of 130) does what it takes 14-33% of them dying to do. A dead unit says nothing. A stuck one keeps saying something wrong.
- **Hardening has a hole: noise bursts.** Three a minute take it from 1.24 to 0.05, when the plain filter barely notices (1.52 of 1.75). The running normalization sees the bursts, decides every unit got noisier, and turns everything down (0.28 to 0.19), which puts the cursor under step 33's speed line. It's still the better choice when units die.
- **A learning user rides out a turned cursor completely**, 2.32 bits/s at 90 degrees against 2.49 with no turn. The plain user is stuck by 45. It also handles delay and jitter better. It barely helps with losing the busiest units.
- **Kalman is the one to have for missed spikes and packet loss, and the worst for delay** (halved by 30 ms).

The cursor's speed doesn't fit in that table because more isn't worse:

| Cursor speed | 0.4x | 0.6x | 0.8x | **1x** | 1.5x | 2.5x |
|---|---|---|---|---|---|---|
| Wiener | 0.00 | 0.01 | 0.64 | 1.75 | 2.29 | 0.79 |
| Wiener, hardened | 0.00 | 0.00 | 0.00 | 1.24 | 2.39 | 1.20 |
| Kalman | 0.00 | 0.89 | 1.27 | 1.38 | 0.87 | 0.13 |
| Wiener, learning user | 0.00 | 0.31 | 1.80 | 2.49 | 2.37 | 0.60 |

**Every Wiener setup has been running too slow.** Turning the output up 1.5x takes plain Wiener from 1.75 to 2.29 and the hardened one from 1.24 to 2.39, past it. The decoders are fit to predict velocity with the least error, which makes them timid, and on a hold-to-select grid a slow cursor picks squares on the way. So much of what hardening costs (29% here on 6 seeds; step 25 said 13% on 3) is really that it makes the cursor slower. Real BCIs tune this gain for each person. I haven't changed any decoder, because that would change all those results, but it's the cheapest improvement I've found.

The strengths aren't comparable across rows (30% missed spikes and 30% dead units aren't equally likely to happen), the 2-minute build-up means the slow faults are scored at full strength, and "halved at" comes from five points per fault, so read it as roughly where, not exactly.

```bash
python experiments/fault_strengths.py           # 39 minutes on 5 cores
python experiments/fault_strengths.py causes    # just the two-unit and noise-burst check, 2 minutes
```

## Typing with the cursor (step 41)

Bits per second means nothing to most people. Characters per minute does, so now the simulator can type: a keyboard instead of the grid, a phrase to copy, hold on a key to press it, delete to fix mistakes.

```bash
neuromirror simulate --typing qwerty
neuromirror simulate --typing opti-ii --phrase "hello world"
```

I copied the setup from a well-known typing study, [Pandarinath et al. 2017](https://doi.org/10.7554/eLife.18554) (three people with paralysis, BrainGate): its seven sentences, its keyboards (QWERTY, OPTI-II, which puts common letters in the middle and has two spaces, and ABCDEF), and its score. **Correct characters per minute** = (presses - 2 x deletes) / time, because a wrong letter costs itself and the delete that fixes it. Errors still on the line are shown separately.

The simulated user reads what's typed, and if something's wrong it goes to delete before carrying on. It works in live sessions, races, Drive, rewind, and the twin's predictions and tests.

### How long should a press take?

Too short and the cursor types whatever it crosses, too long and it can't stay put. I tried 21 pairs of hold and repeat times on 6 seeds I didn't use for anything else. Best on average is **0.44 s to press and 1 s to repeat the same key** (17.1 a minute; 0.2 s holds get under 4, 1 s holds about 8). Repeating as fast as pressing costs a third of the speed (11.1), from accidental doubles.

### How fast does it type?

8 seeds, 5 minutes each. "By hand" has no decoder, the simulated user just moves the cursor:

| Correct characters a minute | QWERTY | ABCDEF | OPTI-II | OPTI-II, QWERTY-size keys |
|---|---|---|---|---|
| by hand | 55.8 | 56.4 | 61.5 | 61.3 |
| Wiener | 17.2 | 17.4 | 33.6 | 15.5 |
| Wiener, hardened | 18.1 | 18.9 | 32.7 | 14.4 |
| Kalman | 3.3 | 3.4 | 10.2 | 2.7 |
| ReFIT Kalman | 13.8 | 16.1 | 28.0 | 14.5 |
| Wiener, learning user | 8.4 | 9.9 | 33.0 | 7.8 |
| Kalman, learning user | 5.9 | 4.8 | 21.1 | 4.5 |

- **Key size matters more than letter order.** OPTI-II nearly doubles the Wiener decoder's speed on QWERTY, but not because its letters are in better places. Shrink its keys from 20 mm to QWERTY's 12 mm and the gain is gone (15.5 against 17.2). It's faster because 30 keys in 5 rows leaves room for bigger ones.
- **The learning user types worse on QWERTY** (8.4 against 17.2). It pushes harder, so the cursor is faster, and it flies over the small keys: it visits the key it wants 11 times for every press.
- **Reaction time barely matters.** Halving it takes Wiener on QWERTY from 17.2 to 17.8. By hand it's 55.8 to 62.8, so the decoder is what's holding the typing back, not the user.

That's step 33's speed cliff from the other side. On the grid, a slow cursor picks squares it's only crossing. On small keys, a fast one can't stop. So the best cursor speed depends on the size of what you're aiming at:

| Cursor speed | 0.6x | 0.8x | 1.0x | 1.25x | 1.5x |
|---|---|---|---|---|---|
| Wiener, QWERTY | 20.4 | 21.6 | 17.2 | 8.5 | 3.9 |
| Wiener, OPTI-II | 19.1 | 28.2 | 33.6 | 29.0 | 21.2 |
| Wiener, learning user, QWERTY | 24.9 | 18.4 | 8.4 | 3.9 | 1.1 |
| Wiener, learning user, OPTI-II | 31.9 | 36.7 | 33.0 | 23.4 | 13.9 |

On QWERTY both users type faster with the cursor slowed down (the learning one triples at 0.6x), on OPTI-II they're close to right already, and in step 40 the 30 mm grid wanted it sped up 1.5x.

### Against real people

In the study, T6 typed 23.9 characters a minute on QWERTY and 31.6 on OPTI-II, T5 36.1 and 39.2 (Figure 2). Mine get 17.2 and 33.6. Same range, and OPTI-II wins for both, but don't read more into it: those people used different decoders, and two of them selected with a decoded click. A monkey's neurons and a simulated user landing nearby is reassuring, not proof.

### Does the twin know how fast you'd type?

Same test as step 38, on 100 hidden simulated people with their simulated trackpads:

| | QWERTY | OPTI-II |
|---|---|---|
| average person, characters a minute | 4.9 | 9.0 |
| twin's error (median) | 1.17 | 1.83 |
| the same person playing again | 1.17 | 1.33 |
| guessing with the generic user | 10.8 | 21.9 |
| 90% range holds a real session | 84.3% | 84.7% |

The guesses pass. The ranges just miss: I wanted 85-95%, so they're slightly too narrow for typing. These people are much slower than the user above, because they're drawn from a wide range of abilities, most of them worse than that user's.

### What's missing

There's no decoded click. Two of the study's three people selected by imagining a squeeze, which is faster than waiting. MC_RTT has no click in it, so I'd have to invent the neurons for one, and then any speed it gave would be something I made up.

```bash
python experiments/typing_speed.py           # 15 minutes
python experiments/typing_speed.py speeds    # just the cursor speed table
python experiments/twin_typing.py            # 28 minutes, needs neuromirror twin train first
```

## Neurons with a memory of the movement (step 42)

Real motor cortex doesn't just follow the hand moment by moment. Churchland et al. (2012) lined up monkeys' neurons on the start of each reach and found the whole population turning like a slow wheel. My neurons are tuning curves: each one only looks at the movement at one instant (120 ms ahead). So do they turn too, and if not, what's missing?

### What I tried

**First guess: the missing part is in the shared noise.** I replaced the 8 independent shared factors with ones that push each other around (a latent linear dynamical system), which could turn. On held-out data it barely helps (log-likelihood per 100 ms -133.71 to -133.67 with 8 factors), and a version that isn't allowed to turn does as well (-133.67). So whatever turns, it isn't the noise.

**What worked: a memory.** Each neuron also gets slow averages of the recent movement (velocity and speed, fading over 50, 150 and 500 ms). That's all. It's still one Poisson regression per neuron.

| | Tuning only | With memory | Real |
|---|---|---|---|
| held-out fit, bits/spike | 0.118 | **0.141** | |
| rotation R² on 530 reaches | 0.18 (0.15-0.21 over 10 fakes) | **0.28** (0.26-0.31) | 0.30 |
| share of the real average response explained | 51% | 59% | |
| real or fake, spikes only (AUC) | 0.767 | 0.741 | 0.5 would be perfect |
| real or fake, given the movement | 0.788 | 0.767 | |
| a decoder fit on real spikes, R² | 0.39 | 0.43 | 0.40 |

Rotation R² is how much of the population's change from moment to moment a pure turn explains, in the top 6 dimensions after taking out what all reach directions share (the same idea as their jPCA). With the reach directions shuffled, the real neurons drop to 0.06, so it isn't built into the method. Resampling the same reaches for both, real minus tuning only is 0.12 (0.07 to 0.18), and real minus memory is 0.04 (-0.004 to 0.09): with a memory the gap is small, and I can't rule out that it's zero.

So most of the turning comes from the movement itself. A reach speeds up and slows down, neurons that remember different amounts of it peak at different times, and a population peaking in sequence looks like it's turning. That doesn't say real cortex works this way, only that you don't need more than this to get the picture in this recording.

### What it still gets wrong

- The classifier still tells them apart (0.74).
- A decoder fit on real spikes does slightly *better* on the memory neurons than on real ones, so they're a little too clean.
- The best settings on the training data were 140 ms with four memories (40, 100, 250 and 600 ms), at 0.1604 bits/spike. I kept 120 ms with three (0.1589), which loses 1% and changes one thing at a time.

One trap: the train chunks are about 0.6 s long, and starting each neuron's memory from nothing at every cut made the fit worse (0.152 instead of 0.159). The memory now starts from the 2.5 s of movement before each chunk. Only the movement is read from there, never the spikes.

```bash
python experiments/neural_dynamics.py    # 7 minutes
neuromirror simulate --neurons "mc-rtt memory"
```

## An electrode array that gets old (step 43)

Every simulated neuron so far came neatly sorted, one clean neuron per channel. A real implant is a grid of electrodes. Each one hears a few neurons plus a murmur of distant ones, a spike counts when the voltage crosses a threshold, and over weeks the electrodes stop hearing the same neurons. Many BCIs skip the sorting and decode raw threshold crossings. So I built that: `neuromirror/electrodes.py`.

It's fit on one real session from the same monkey as MC_RTT (`indy_20170131_02`, from the Zenodo dataset MC_RTT was cut from, two days earlier). Each of the 96 electrodes gets its real neurons, its real unsorted spikes, and its real spike sizes. All the neurons on an electrode share one detector. You can read it two ways: `crossings` (96 channels, every spike) or `sorted` (157 neurons).

### The 7.6 ms pause was the recorder

Step 32 gave every neuron a 7.64 ms dead time, and step 31 guessed it came from how spikes were detected. It did:

- In MC_RTT, 61 pairs of neurons share an electrode, and no two of their spikes are ever closer than 5.9 ms. For pairs on different electrodes, 4% of spikes have one from the other neuron within 4 ms. Two neurons can't know to wait for each other. A detector that goes deaf after each spike explains it.
- Across 16 sessions of this monkey the pause is about 2.5 ms up to June 2016, about 7.5 ms from September, and 4.8 ms in the very last one. Neurons don't do that. My read is that somebody changed a setting.

### Do you even need to sort?

On real data, no. A Wiener filter on raw crossings beats one on sorted neurons in 15 of 16 sessions (R² 0.49 vs 0.46 on average). About 40% of the spikes never got sorted, and throwing them away costs more than mixing neurons together. Chestek et al. (2011) also found threshold crossings good enough to hold performance for years.

My array gets this backwards: sorted does better there (0.55 vs 0.51). My guess is that its sorting is perfect and the real one isn't, which is why there's a sorting mistakes fault.

Against the real session (fit on the first 75%, tested on the rest):

| R², velocity | Crossings | Sorted |
|---|---|---|
| fit on real, tested on real | 0.52 | 0.49 |
| fit on real, tested on simulated | 0.44 | 0.50 |
| the same without step 42's memory | 0.39 | 0.44 |
| fit on simulated, tested on real | 0.42 | 0.42 |

### How an implant ages

I compared every pair of the 16 sessions, April 2016 to January 2017. For anything about firing rates I only used the 69 pairs recorded with the same pause, or the settings change would pass for aging.

- **Most of the change comes in the first week or two, then it levels off.** How loud each channel is (spread of its log rate between two days) changes by 0.66 within 15 days and 0.72-0.80 after that. Within one session it's 0.11.
- **Channels that stay tuned keep their direction**: 8-11 degrees of change (median), against 6 within one session.
- **Spikes shrink about 3% a month**, but that's shaky: resampling the days gives 0.3% to 4.3%, and with the spring sessions included it's under 1%. Chestek et al. (2011) measured 2.4% a month in three monkeys.

So the `implant-age` fault does three things: shrinks the spikes, so fewer cross the threshold; changes how loud each neuron is; and swaps some neurons for others. I picked the last two from a grid, to match real sessions at least 45 days apart: 30% swapped and a loudness spread of 0.9, with most of it inside about 5 days.

| | Real, under 15 days | Simulated, 1 week | Real, 2-4 months | Simulated, 3 months |
|---|---|---|---|---|
| log rate change, spread | 0.66 | 0.72 | 0.80 | 0.80 |
| tuning strength, correlation | 0.59 | 0.65 | 0.44 | 0.56 |
| old decoder, R² | 0.20 | 0.15 | 0.12 | 0.04 |
| old decoder with rates rescaled, R² | 0.36 | 0.35 | 0.25 | 0.25 |
| fresh decoder, R² | 0.50 | 0.50 | 0.44 | 0.48 |

One monkey and one array, so this is how one implant aged, not how implants age.

### In the loop

A decoder fit on day one and used a week later is finished. Nearly every setup scores 0.00 (the best is 0.13), plain or hardened, with or without the learning user.

Offline it looks weak but alive (Wiener R² 0.12 on crossings after a week, from 0.49). The reason is a steady push. The channels that got louder or quieter no longer cancel out, so the decoder reads 4-7 cm/s in some direction while the user isn't asking for anything. In the loop the cursor slides to the edge of the screen and gets stuck: 42-69% of the time for the plain decoders, against 1-11% on day one. Hardening follows slow changes in the rates, so it sticks less (14-18%), but it doesn't bring control back.

The implant itself is fine. Refit the decoder on the aged implant and it works, even at 6 months:

| Crossings, 4x4 grid, bits/s | Day one | 1 week, old decoder | 1 week, refit | 6 months, refit |
|---|---|---|---|---|
| Wiener | 0.46 | 0.00 | 0.18 | 0.20 |
| Wiener, cursor 1.5x faster | 1.60 | 0.00 | 1.42 | 1.23 |
| Kalman | 1.37 | 0.00 | 0.81 | 0.88 |

So this implant doesn't need a tougher decoder, it needs a fresh calibration at least every week. Decoders that recalibrate themselves are the obvious thing to test next. (Why Wiener wants the faster cursor is step 44.)

Sorting mistakes: giving 20% of spikes to a neighbour on the same electrode takes Wiener from 0.62 to 0.16 and Kalman from 1.47 to 1.08. At 40% both are close to zero (0.00 and 0.08).

### Not in it

Electrical noise that crosses the threshold by itself is only there as the real session's unsorted spikes, it doesn't grow with age. Electrodes don't die outright (`random-units` does that). And the sizes come from one session, so an aged electrode never hears a brand new *kind* of neuron, just another one from the same array.

```bash
python experiments/electrode_array.py    # 3 minutes, needs the Zenodo sessions
python experiments/implant_aging.py      # 4 minutes, same
neuromirror simulate --neurons crossings    # then switch on "implant 6 months older"
```

## Do the conclusions depend on the neurons? (step 44)

Steps 23-41 all used the same simulated neurons. Now there are four kinds, so I reran the main comparisons on all of them: 2,376 sessions, 6 seeds each, 5 minutes scored after 2 to settle.

| 4x4 grid, bits/s | MC_RTT (the default) | MC_RTT + memory | Crossings | Sorted |
|---|---|---|---|---|
| Wiener | 1.75 | 0.72 | 0.46 | 0.62 |
| Wiener, hardened | 1.24 | 0.19 | 0.39 | 0.34 |
| Kalman | 1.38 | 1.16 | 1.37 | 1.47 |
| ReFIT Kalman | 1.74 | 1.11 | 0.86 | 1.12 |
| Wiener, learning user | 2.49 | 1.47 | 0.78 | 1.30 |
| Kalman, learning user | 2.35 | 1.83 | 2.09 | 2.31 |
| *offline R², Wiener / Kalman* | 0.39 / 0.10 | 0.40 / 0.12 | 0.49 / 0.29 | 0.47 / 0.30 |

**One big conclusion flips: with more realistic neurons, Kalman beats Wiener on the 4x4 grid.** Offline, Wiener still looks much better everywhere. That's the main point of this project showing up again, offline R² picking the wrong decoder.

**It's the speed cliff (step 23).** On this grid a cursor slower than 6.8 cm/s selects squares it's only crossing. With these neurons Wiener's cursor slows from 7.9 cm/s to 6.8-7.4, right onto that line, and 39-43% of its picks are wrong (23% with the default neurons). Speed the cursor up and it comes back:

| Cursor speed | MC_RTT | + memory | Crossings | Sorted |
|---|---|---|---|---|
| Wiener, 1x | 1.75 | 0.72 | 0.46 | 0.62 |
| Wiener, 1.5x | 2.29 | 1.73 | 1.60 | 1.81 |
| Wiener, 2x | 1.56 | 1.33 | 1.63 | 1.47 |
| Kalman, 1x | 1.38 | 1.16 | 1.37 | 1.47 |
| Kalman, 1.5x | 0.87 | 0.63 | 1.30 | 1.10 |

With each decoder at its best speed (I tried 1x to 3x) Wiener wins on all four. So neither decoder is simply better: an untuned Wiener is fragile, and one number, the cursor speed, matters more than which decoder you pick.

**What held on all four:**
- the learning user beats the plain one with both decoders on the 4x4 grid
- OPTI-II types faster than QWERTY with every decoder
- Wiener beats Kalman on the 8x8 grid (1.17-2.06 vs 0.00-0.39) and on QWERTY
- losing the 10 busiest units stops everything, and so does 10% of units stuck on
- on the grids, hardening costs Wiener something when nothing is wrong. At 1.5x speed that cost is mostly gone

**What didn't:**
- on the 4x4 grid, ReFIT helps Kalman with the default neurons (1.38 to 1.74) and hurts it with the other three. On both keyboards it still helps on all four
- hardening saves Wiener from 20% dead units with the default neurons (0.44 to 0.76) and barely does with the others (0.14 at best)
- Wiener with realistic neurons survives almost no fault at 1x speed. It starts on the edge of the cliff, so anything pushes it off

Ranking all 81 conditions the way the default neurons do, the others agree at 0.89 (memory), 0.76 (crossings) and 0.82 (sorted). The broad picture is the same, and single comparisons can flip.

The default is still the plain MC_RTT neurons, so every number before step 42 still describes what you get. The twin (steps 35-39) was trained and checked on those too.

```bash
python experiments/which_neurons.py           # 45 minutes
python experiments/which_neurons.py causes    # 20 minutes: cursor speeds, old and refit decoders
```

## Getting started

Needs Python 3.10 or newer.

```bash
git clone git@github.com:taragirisaballa/NeuroMirror.git
cd NeuroMirror
python3 -m venv ~/.venvs/neuromirror
source ~/.venvs/neuromirror/bin/activate
pip install -e ".[dev]"
pytest
```

Download the PhysioNet motor imagery runs (left/right fist imagery, runs 4, 8 and 12):

```bash
python -c "
import mne
for s in range(1, 110):
    mne.datasets.eegbci.load_data(s, [4, 8, 12], path='data/physionet', update_path=False)
"
```

The quickest way in is the `neuromirror` command. It works on EEG files (EDF, FIF, ...) and NWB sessions:

```bash
neuromirror info data/physionet/MNE-eegbci-data/files/eegmmidb/1.0.0/S001/S001R04.edf
neuromirror replay data/physionet/MNE-eegbci-data/files/eegmmidb/1.0.0/S001/S001R04.edf --speed 5 --loss 0.05
neuromirror monitor
```

The electrode array (step 43) needs one real session from Zenodo (209 MB):

```bash
mkdir -p data/raw/zenodo/3854034
curl -L -o data/raw/zenodo/3854034/indy_20170131_02.mat "https://zenodo.org/records/3854034/files/indy_20170131_02.mat?download=1"
```

To see a decoder live, run the view, then the decoder, then a replay of the part it wasn't fit on:

```bash
neuromirror view --open
neuromirror decode data/raw/dandi/000127/sub-Han_desc-train_behavior+ecephys.nwb
neuromirror replay data/raw/dandi/000127/sub-Han_desc-train_behavior+ecephys.nwb --signals hand_vel --start 1482
```

The closed-loop simulator (steps 26-30) is its own server, for the browser:

```bash
neuromirror simulate             # simulated user on the grid
neuromirror simulate --typing qwerty --phrase "hello there"    # typing (step 41); leave out --phrase for the study's sentences
neuromirror simulate --neurons crossings    # 96 electrodes that age (step 43); needs the Indy recording below
neuromirror simulate --replay    # the real MC_RTT recording's last third instead
neuromirror simulate --probe     # the probe game for a digital twin; each finished game goes in data/twin/sessions/
```

Making a twin (step 38):

```bash
neuromirror twin train                                  # once per device, about 80 minutes on 10 cores -> data/twin/trackpad.npz
neuromirror twin fit data/twin/sessions/probe-1.json    # the twin's settings, a model check, predicted Drive mode bits/s
```

`twin train` takes `--device trackpad|mouse|none`, `--people` and `--workers`. `twin fit` needs the MC_RTT file too; `--calibration-seed` picks the simulated neurons its predictions are for (a test, step 39, takes it from the report), and it writes everything, with the time it was made and hashes of the session and training files, to a `-twin.json` next to the session. Both `data/twin/` folders are ignored by git, because a session is a recording of a person.

The server can do both of the last two from the page (step 39): `{"type": "twin", "session": "probe-1"}` makes the twin once `twin train` has made `data/twin/trackpad.npz`, and a reset to `{"mode": "test", "condition": "wiener", "report": "probe-1"}` plays the 2-minute test of it. Tests are saved as `data/twin/sessions/test-N.json`.

`decode` takes `--model wiener|kalman`, `--hardened`, `--target` and `--fit-until`. It warns if the replay overlaps the part it was fit on.

`info` lists what's in the file and every issue the reader found. `replay` streams it over LSL once something connects (`--speed`, `--loss` and `--burst` for packet loss; for NWB, `--signals hand_vel ...`, `--start`, `--stop`). liblsl's own log lines are switched off (set `NEUROMIRROR_LSL_LOG=0` to get them back, and an `lsl_api.cfg` of your own is left alone). `monitor`, in another terminal, finds every NeuroMirror stream and prints rates, delay and lost-packet gaps once a second. `neuromirror view --open` shows the same streams as live plots in the browser. Any LSL app (a decoder, OpenViBE, LabRecorder) can connect instead.

Or from Python, stream a recording in one terminal:

```python
from neuromirror import open_recording
from neuromirror.replay import Replay

recording = open_recording("data/physionet/MNE-eegbci-data/files/eegmmidb/1.0.0/S001/S001R04.edf")
print(recording.issues)
Replay(recording).run()
```

Receive it in another:

```python
from neuromirror.receiver import receive

received = receive()
print(received.data.shape, len(received.events))
```

Run the offline baseline:

```bash
python experiments/offline_baseline.py
```

## Layout

```
neuromirror/
  recording.py      reader and common recording shape
  clock.py          replay schedule and precise waiting
  replay.py         streaming engine
  realtime.py       real-time thread scheduling
  scenarios.py      reproducible stress scenarios (blinks, muscle, line noise, drift, bad channels, cue-locked blinks and saccades)
  receiver.py       receiving and checking a stream
  motor_imagery.py  PhysioNet trial loading
  features.py       band-power features
  decoding.py       decoders and evaluation
  online.py         live decoding: streaming filter, ring buffer, running stats
  asr.py            artifact subspace reconstruction (causal or with lookahead)
  bad_channels.py   live bad-channel detection and spherical spline repair
  network.py        packet loss (Gilbert-Elliott) and stalls
  self_paced.py     sliding-window decoding and command triggers (CUSUM, dwell)
  riemann.py        covariance geometry: Karcher mean, tangent space, running re-centering
  datasets.py       datasets for the benchmark (PhysioNet and four OpenNeuro datasets)
  openneuro.py      parallel downloader for OpenNeuro datasets
  decoders.py       benchmark decoders: band power, re-centered tangent space, ERP
  speller.py        letter-level scoring for P300 spellers
  benchmark.py      the live benchmark: training, streaming under stress, live vs offline checks
  report.py         live-readiness report
  session.py        NWB reader: spikes as integer ticks, behavior signals, trials
  session_replay.py spikes, behavior and trial events over LSL, with watermarks
  spikes.py         spike binning and the live binner and decoder loop
  kinematics.py     Wiener and Kalman velocity decoders, running normalization, silence guard
  cli.py            the neuromirror command: info, replay, decode, monitor, view
  live_decoder.py   a decoder fit on part of a file that decodes the live replay and publishes its predictions
  view.py           live view server: finds streams, keeps the last 30 s, serves view.html
  spike_scenarios.py reproducible spike stress scenarios (dropout, sorting errors, drift, jitter)
  spike_benchmark.py the live benchmark for spike decoders: tasks, conditions, bootstrap CIs, live checks
  encoding.py       encoding model for the simulator: Poisson tuning (speed on a log curve) plus shared slow factors, a dead time and an optional memory of the movement, fit and simulate
  user.py           simulated BCI user: delayed vision, forward model, feedback control, reaction time, aim error, noise, and optionally learning the decoder it drives
  tasks.py          target and grid selection tasks with a hold, achieved bitrate, reach measurements
  closed_loop.py    the loop: simulated user -> encoding model -> decoder -> cursor -> task, every 20 ms
  refit.py          ReFIT: retrain a decoder on closed-loop data with intentions pointed at the target
  loop_faults.py    21 faults with adjustable strengths, in the implant, the recording, the link, the user and the cursor (2 need an electrode array)
  electrodes.py     a 96-electrode array: several neurons per electrode, one detector each, threshold crossings or sorted neurons, aging
  keyboard.py       on-screen keyboards (QWERTY, OPTI-II, ABCDEF) and the copy-typing task
  mc_rtt.py         MC_RTT loading and the fitted encoding model the simulator uses
  simulator.py      live sessions: calibration, commands at any step, snapshots, rewind and replay
  playback.py       replaying the real recording through the same session machinery
  real_or_fake.py   window features and the classifier test for telling real spikes from simulated ones
  server.py         the live server: paces a session in real time and talks to the browser over a WebSocket; runs probe games and tests and makes twins in the background
  probe.py          the probe game for fitting a twin: reaches with jumps, gain, rotation, lag and slow-cursor blocks, the live version the server runs, session files and their checks
  twin.py           fitting a twin from probe games: measurements, human-like ranges, the fit learned from simulated players, ranges, model check, saved twins, predicted bits/s for seven BCI conditions, reports, the live test of a twin, the list of saved games and tests
experiments/        runnable analyses
tests/
```

## Roadmap

- Closed-loop simulator: a simulated user and a neural encoding model fit on real motor cortex, so a decoder can be tested driving a cursor without a subject
- Time-travel debugging: rewind to the exact sample where a decoder went wrong and step through it
- Interactive replay: pick the next real trial based on what the decoder just did
- Latency breakdown: how long each sample spends at each stage of a pipeline
- A Raspberry Pi that shows up as a real EEG board over USB, replaying open data
- Phase 2: generating realistic signal variations, tested on the Phase 1 platform
- A local app: import a dataset, get a data report, suggested projects and a live-readiness score

## Data

PhysioNet EEG Motor Movement/Imagery Dataset:
- Schalk, G., McFarland, D.J., Hinterberger, T., Birbaumer, N., Wolpaw, J.R. (2004). BCI2000: A General-Purpose Brain-Computer Interface (BCI) System. *IEEE Transactions on Biomedical Engineering*, 51(6), 1034-1043.
- Goldberger, A.L., et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. *Circulation*, 101(23), e215-e220.

OpenNeuro datasets used in the benchmark (all CC0):
- ds003810: Peterson, V., Galvan, C.M., Hernández, H.S., Spies, R. Motor Imagery vs Rest - Low-Cost EEG System. doi:10.18112/openneuro.ds003810.v1.0.0. Paper: https://www.sciencedirect.com/science/article/pii/S240584402030270X
- ds004362: the PhysioNet dataset above, in BIDS. doi:10.18112/openneuro.ds004362.v1.0.1
- ds005342: Triana-Guzman, N., Orjuela-Cañon, A.D., Jutinico, A.L., Mendoza-Montoya, O., Antelis, J.M. (2022). Decoding EEG rhythms offline and online during motor imagery for standing and sitting based on a brain-computer interface. *Frontiers in Neuroinformatics*, 16, 961089. doi:10.18112/openneuro.ds005342.v1.0.2
- ds006593: Celik, B., Memmott, T., Lawhead, M., Ananthoju, S., Erdogmus, D. cBCI Matrix Multimodal Dataset. doi:10.18112/openneuro.ds006593.v1.0.0

The P300 decoder follows Blankertz, B., Lemm, S., Treder, M., Haufe, S., Müller, K.-R. (2011). Single-trial analysis and classification of ERP components: a tutorial. *NeuroImage*, 56(2), 814-825.

Area2_Bump (DANDI 000127, CC-BY-4.0): Chowdhury, R.H., Glaser, J.I., Miller, L.E. (2020). Area 2 of primary somatosensory cortex encodes kinematics of the whole arm. *eLife*, 9, e48198. Packaged by the Neural Latents Benchmark: Pei, F., et al. (2021). Neural Latents Benchmark '21. arXiv:2109.04463.

MC_RTT (DANDI 000129, CC-BY-4.0): O'Doherty, J.E., Cardoso, M.M.B., Makin, J.G., Sabes, P.N. (2017). Nonhuman primate reaching with multichannel sensorimotor cortex electrophysiology. Zenodo. doi:10.5281/zenodo.3854034. Makin, J.G., O'Doherty, J.E., Cardoso, M.M.B., Sabes, P.N. (2018). Superior arm-movement decoding from cortex with a new, unsupervised-learning algorithm. *Journal of Neural Engineering*, 15(2), 026010. Packaged by the Neural Latents Benchmark (Pei et al. 2021, above).

The electrode array (step 43) is fit on session `indy_20170131_02` of the same Zenodo dataset (doi:10.5281/zenodo.3854034, CC-BY-4.0), and its aging on 16 sessions of the same monkey, April 2016 to January 2017.

The rotation measure in step 42 follows Churchland, M.M., Cunningham, J.P., Kaufman, M.T., Foster, J.D., Nuyujukian, P., Ryu, S.I., Shenoy, K.V. (2012). Neural population dynamics during reaching. *Nature*, 487(7405), 51-56.

The aging comparison in step 43 is with Chestek, C.A., et al. (2011). Long-term stability of neural prosthetic control signals from silicon cortical arrays in rhesus macaque motor cortex. *Journal of Neural Engineering*, 8(4), 045005.

ReFIT is from Gilja, V., Nuyujukian, P., Chestek, C.A., Cunningham, J.P., Yu, B.M., Fan, J.M., Churchland, M.M., Kaufman, M.T., Kao, J.C., Ryu, S.I., Shenoy, K.V. (2012). A high-performance neural prosthesis enabled by control algorithm design. *Nature Neuroscience*, 15(12), 1752-1757.

The closed-loop question follows Cunningham, J.P., Nuyujukian, P., Gilja, V., Chestek, C.A., Ryu, S.I., Shenoy, K.V. (2011). A closed-loop human simulator for investigating the role of feedback control in brain-machine interfaces. *Journal of Neurophysiology*, 105(4), 1932-1949. Achieved bitrate is from Nuyujukian, P., Fan, J.M., Kao, J.C., Ryu, S.I., Shenoy, K.V. (2015). A high-performance keyboard neural prosthesis enabled by task optimization. *IEEE Transactions on Biomedical Engineering*, 62(1), 21-29.

The simulated user's forward model follows Wolpert, D.M., Ghahramani, Z., Jordan, M.I. (1995). An internal model for sensorimotor integration. *Science*, 269(5232), 1880-1882. Its motor noise follows Harris, C.M., Wolpert, D.M. (1998). Signal-dependent noise determines motor planning. *Nature*, 394(6695), 780-784.

The encoding model's tuning follows Moran, D.W., Schwartz, A.B. (1999). Motor cortical representation of speed and direction during reaching. *Journal of Neurophysiology*, 82(5), 2676-2692.

The Kalman decoder follows Wu, W., Gao, Y., Bienenstock, E., Donoghue, J.P., Black, M.J. (2006). Bayesian population decoding of motor cortical activity using a Kalman filter. *Neural Computation*, 18(1), 80-118. Watermarks: Akidau, T., et al. (2015). The Dataflow Model. *Proceedings of the VLDB Endowment*, 8(12), 1792-1803.

OpenNeuro ds005385 (resting state, eyes open/closed) is also used for testing the reader.

## Earlier version

The first version, an EEG observatory with a browser dashboard, is on the [`observatory-v1`](https://github.com/taragirisaballa/NeuroMirror/tree/observatory-v1) branch.

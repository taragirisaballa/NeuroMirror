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

Stream a recording in one terminal:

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
  receiver.py       receiving and checking a stream
  motor_imagery.py  PhysioNet trial loading
  features.py       band-power features
  decoding.py       decoders and evaluation
experiments/        runnable analyses
tests/
```

## Roadmap

- Phase 1: finish the offline-to-live comparison above
- Stress scenarios: repeatable dropouts, bad channels and artifacts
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

OpenNeuro ds005385 (resting state, eyes open/closed) is also used for testing the reader.

## Earlier version

The first version, an EEG observatory with a browser dashboard, is on the [`observatory-v1`](https://github.com/taragirisaballa/NeuroMirror/tree/observatory-v1) branch.

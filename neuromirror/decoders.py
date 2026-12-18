import time

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .bad_channels import BadChannelRepair, calibrate
from .decoding import gradient_boosting
from .features import band_features, running_standardize
from .motor_imagery import bandpass
from .online import TIE, LiveDecoder, LiveRiemannDecoder, StreamDecoder
from .riemann import RunningMean, covariances, tangent_vectors
from .self_paced import window_ends, window_labels

SENSORIMOTOR = [p + s for p in ("Fc", "C", "Cp") for s in ("5", "3", "1", "z", "2", "4", "6")]


def linear():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def cue_sample(onset, rate):
    return int(np.floor(onset * rate + 0.5 + TIE))


def cue_samples(run, classes, rate, stop):
    cues = []
    for event in run.events:
        onset = cue_sample(event.onset, rate)
        if event.label in classes and onset + stop <= run.n_samples:
            cues.append((onset, classes[event.label]))
    return cues


class Decoder:
    name = "decoder"
    self_paced = False
    calibrated = False

    def __init__(self, picks=SENSORIMOTOR, rate=160.0, trial=(0.5, 3.5)):
        self.picks, self.rate, self.trial = list(picks), rate, trial
        self.start = round(trial[0] * rate)
        self.stop = self.start + round((trial[1] - trial[0]) * rate)

    def cleaner(self, channels):
        return None

    def filtered(self, run, band, cleaner=None):
        data = bandpass(run.data, self.rate, band, "causal")
        if cleaner is not None:
            data = cleaner.apply(data)
        return (data - data.mean(axis=0))[[run.names.index(c) for c in self.picks]]

    def live_outputs(self, live, classes):
        trials = [(classes[d["label"]], d["prediction"]) for d in live.decisions]
        windows = [(w["run"], w["sample"], w["proba"]) for w in getattr(live, "windows", [])]
        return {"trials": trials, "windows": windows}


class BandPowerDecoder(Decoder):
    name = "band power + boosting"

    def prepare(self, runs, task):
        rows, labels = [], []
        for run in runs:
            data = self.filtered(run, (1.0, 40.0), self.cleaner(run.names))
            cues = cue_samples(run, task.classes, self.rate, self.stop)
            if cues:
                trials = np.stack([data[:, c + self.start : c + self.stop] for c, _ in cues])
                rows.append(band_features(trials, self.rate, self.picks)[0])
                labels += [label for _, label in cues]
        return {"rows": np.vstack(rows), "labels": np.array(labels)}

    def fit(self, prepared):
        X = np.vstack([p["rows"] for p in prepared])
        prior = (X.mean(axis=0), X.std(axis=0))
        scaled = np.vstack([running_standardize(p["rows"], *prior) for p in prepared])
        model = gradient_boosting().fit(scaled, np.concatenate([p["labels"] for p in prepared]))
        return model, prior

    def offline(self, fitted, prepared):
        model, prior = fitted
        predictions = model.predict(running_standardize(prepared["rows"], *prior))
        return {"trials": [(int(y), int(p)) for y, p in zip(prepared["labels"], predictions)],
                "windows": []}

    def stream(self, fitted, channels, task, speed=1.0, **options):
        model, prior = fitted
        return LiveDecoder(model, *prior, channels, self.picks,
                           lambda t: band_features(t, self.rate, self.picks)[0], self.rate,
                           tmin=self.trial[0], tmax=self.trial[1], labels=tuple(task.classes),
                           cleaner=self.cleaner(channels), speed=speed, **options)


class RecenteredDecoder(Decoder):
    self_paced = True

    def __init__(self, band=(8.0, 30.0), window=1.0, step=0.25, repair=False, **options):
        super().__init__(**options)
        self.band, self.repair, self.calibrated = band, repair, repair
        self.window, self.step = round(window * self.rate), round(step * self.rate)
        self.name = "re-centered tangent space" + (", bad-channel repair" if repair else "")

    def cleaner(self, channels, fitted=None, line_frequency=None):
        if not self.repair or fitted is None:
            return None
        return BadChannelRepair(self.rate, channels, normal=fitted[2], line_frequency=line_frequency)

    def prepare(self, runs, task, fitted=None):
        running = RunningMean(len(self.picks))
        line = getattr(task, "line_frequency", None)
        out = {"trials": [], "labels": [], "windows": [], "window_labels": [], "window_ends": [], "survey": []}
        for run in runs:
            if self.repair and fitted is None:
                out["survey"].append(BadChannelRepair(self.rate, run.names, line_frequency=line).survey(
                    bandpass(run.data, self.rate, self.band, "causal")))
            data = self.filtered(run, self.band, self.cleaner(run.names, fitted, line))
            ends = window_ends(run.n_samples, self.window, self.step)
            references = []
            window_covs = covariances(np.stack([data[:, e - self.window : e] for e in ends]))
            for c in window_covs:
                running.update(c)
                references.append(running.value)
            out["windows"].append(np.stack([tangent_vectors(c, r) for c, r in zip(window_covs, references)]))
            if task.states is not None:
                out["window_labels"].append(window_labels(ends, self.window, self.rate, run.events,
                                                          states=task.states))
            out["window_ends"].append(ends)
            for cue, label in cue_samples(run, task.classes, self.rate, self.stop):
                k = np.searchsorted(ends, cue + self.stop, side="right") - 1
                trial = covariances(data[None, :, cue + self.start : cue + self.stop])[0]
                out["trials"].append(tangent_vectors(trial, references[k]))
                out["labels"].append(label)
        out["trials"], out["labels"] = np.stack(out["trials"]), np.array(out["labels"])
        return out

    def fit(self, prepared):
        trials = linear().fit(np.vstack([p["trials"] for p in prepared]),
                              np.concatenate([p["labels"] for p in prepared]))
        normal = calibrate([s for p in prepared for s in p["survey"]]) if self.repair else None
        if not prepared[0]["window_labels"]:
            return trials, None, normal
        X = np.vstack([w for p in prepared for w in p["windows"]])
        y = np.concatenate([w for p in prepared for w in p["window_labels"]])
        return trials, linear().fit(X[y >= 0], y[y >= 0]), normal

    def offline(self, fitted, prepared):
        trials, windows = fitted[:2]
        predictions = trials.predict(prepared["trials"])
        out = []
        for run, (rows, ends) in enumerate(zip(prepared["windows"], prepared["window_ends"])):
            if windows is None:
                break
            out += [(run, int(e), p) for e, p in zip(ends, windows.predict_proba(rows))]
        return {"trials": [(int(y), int(p)) for y, p in zip(prepared["labels"], predictions)],
                "windows": out}

    def stream(self, fitted, channels, task, speed=1.0, **options):
        trials, windows = fitted[:2]
        line = getattr(task, "line_frequency", None)
        return LiveRiemannDecoder(trials, channels, self.picks, self.rate, band=self.band,
                                  window=self.window / self.rate, step=self.step / self.rate,
                                  window_model=windows, tmin=self.trial[0], tmax=self.trial[1],
                                  labels=tuple(task.classes), cleaner=self.cleaner(channels, fitted, line),
                                  speed=speed, **options)


def binned(trials, width):
    n = trials.shape[-1] // width * width
    return trials[..., :n].reshape(*trials.shape[:-1], -1, width).mean(axis=-1).reshape(len(trials), -1)


def decide(model, rows):
    proba = model.predict_proba(rows)
    return model.classes_[proba.argmax(axis=1)].astype(int), proba


class LiveErpDecoder(StreamDecoder):
    def __init__(self, model, channels, picks, rate, featurize, **options):
        super().__init__(model, channels, picks, rate, **options)
        self.featurize = featurize
        self.run = -1

    def start_run(self):
        super().start_run()
        self.run += 1

    def _classify(self, data, stop):
        t0 = time.perf_counter()
        row = self.featurize(data[None])
        t1 = time.perf_counter()
        prediction, proba = decide(self.model, row)
        t2 = time.perf_counter()
        return int(prediction[0]), {"run": self.run, "sample": stop, "proba": proba[0],
                                    "features_ms": (t1 - t0) * 1e3, "scale_ms": 0.0, "model_ms": (t2 - t1) * 1e3}


class ErpDecoder(Decoder):
    name = "binned ERP + shrinkage LDA"

    def __init__(self, band=(0.5, 12.0), bin_width=0.05, **options):
        super().__init__(**options)
        self.band, self.width = band, round(bin_width * self.rate)

    def featurize(self, trials):
        return binned(trials, self.width)

    def prepare(self, runs, task):
        rows, labels, keys = [], [], []
        for k, run in enumerate(runs):
            data = self.filtered(run, self.band, self.cleaner(run.names))
            cues = cue_samples(run, task.classes, self.rate, self.stop)
            if cues:
                rows.append(self.featurize(np.stack([data[:, c + self.start : c + self.stop] for c, _ in cues])))
                labels += [label for _, label in cues]
                keys += [(k, c + self.stop) for c, _ in cues]
        return {"rows": np.vstack(rows), "labels": np.array(labels), "keys": keys}

    def fit(self, prepared):
        y = np.concatenate([p["labels"] for p in prepared])
        classes = np.unique(y)
        model = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto",
                                           priors=np.full(len(classes), 1 / len(classes)))
        return model.fit(np.vstack([p["rows"] for p in prepared]), y)

    def offline(self, fitted, prepared):
        predictions, proba = decide(fitted, prepared["rows"])
        return {"trials": [(int(y), int(p)) for y, p in zip(prepared["labels"], predictions)],
                "windows": [(k, s, p) for (k, s), p in zip(prepared["keys"], proba)]}

    def stream(self, fitted, channels, task, speed=1.0, **options):
        return LiveErpDecoder(fitted, channels, self.picks, self.rate, self.featurize, band=self.band,
                              tmin=self.trial[0], tmax=self.trial[1], labels=tuple(task.classes),
                              cleaner=self.cleaner(channels), speed=speed, **options)

    def live_outputs(self, live, classes):
        made = [d for d in live.decisions if d["prediction"] is not None]
        return {"trials": [(classes[d["label"]], d["prediction"]) for d in live.decisions],
                "windows": [(d["run"], d["sample"], d["proba"]) for d in made]}

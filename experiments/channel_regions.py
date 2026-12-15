import json
import sys
from pathlib import Path

import mne
import numpy as np

from neuromirror.decoding import across_subjects_by_position, csp_lda, gradient_boosting, summarize
from neuromirror.features import band_features, standardize
from neuromirror.motor_imagery import crop, load_dataset

RATE = 160.0
STARTS = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
REGIONS = {
    "eye": ["Fp1", "Fpz", "Fp2", "Af7", "Af8"],
    "visual": ["O1", "Oz", "O2", "Po7", "Po8"],
    "motor": ["C3", "Cz", "C4", "Cp3", "Cp4"],
}


def boosting_positions(trials, names):
    per_position = [[] for _ in STARTS]
    for t in trials:
        blocks = [band_features(crop(t, RATE, start, 1.0), RATE, names)[0] for start in STARTS]
        stacked = standardize(np.vstack(blocks))
        for i, block in enumerate(np.split(stacked, len(STARTS))):
            per_position[i].append(block)
    return [np.vstack(p) for p in per_position]


def main():
    mne.set_log_level("error")
    wide, labels, subjects, channels, _ = load_dataset((1.0, 40.0), "causal", tmin=0.0, tmax=4.0)
    narrow, _, _, _, _ = load_dataset((8.0, 30.0), "causal", tmin=0.0, tmax=4.0)
    y, groups = np.concatenate(labels), np.concatenate(subjects)
    all_narrow = np.concatenate(narrow)
    print(f"{len(np.unique(groups))} subjects, {len(y)} trials, 1 s windows, 5 channels per region")

    results = {}
    for decoder in ("gradient boosting", "CSP + LDA"):
        results[decoder] = {}
        for region, names in REGIONS.items():
            picks = [channels.index(name) for name in names]
            if decoder == "gradient boosting":
                positions = boosting_positions([t[:, picks] for t in wide], names)
                model = gradient_boosting()
            else:
                positions = [crop(all_narrow[:, picks], RATE, start, 1.0) for start in STARTS]
                model = csp_lda(4)
            by_time = across_subjects_by_position(model, positions, y, groups)
            results[decoder][region] = {f"{s:.1f}-{s + 1.0:.1f}": v for s, v in zip(STARTS, by_time)}

    for decoder, regions in results.items():
        print(f"\n{decoder}")
        print("  window      " + "".join(f"{region:>18}" for region in REGIONS))
        for start in STARTS:
            key = f"{start:.1f}-{start + 1.0:.1f}"
            cells = []
            for region in REGIONS:
                s = summarize(regions[region][key])
                cells.append(f"{s['mean']:.1%} ±{(s['ci95'][1] - s['ci95'][0]) / 2:.1%}")
            print(f"  {key:10}" + "".join(f"{cell:>18}" for cell in cells))

    output = Path("results/channel_regions.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    sys.exit(main())

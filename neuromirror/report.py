BUDGET_MS = 100.0
SMALL, LARGE = 0.01, 0.05
CHEAT = 0.02
STAGE_NAMES = {"chunk_wait_ms": "waiting for the chunk", "transport_ms": "transport",
               "clean_ms": "filter, cleaning, running mean", "features_ms": "features",
               "scale_ms": "scaling", "model_ms": "model", "total_ms": "total"}


def loss_level(gap):
    mean, (low, high) = gap["mean"], gap["ci95"]
    if high >= 0 or mean > -SMALL:
        return "no loss"
    return "large loss" if mean <= -LARGE else "small loss"


def assess(report, budget_ms=BUDGET_MS):
    checks = report["checks"]
    equal = all(not c["different"] for c in checks.values())
    latency = report["latency"].get("1x", {})
    worst = max((t["total_ms"]["p99"] for t in latency.values()), default=None)
    chance = report.get("chance", 0.5)
    clean = report["clean"]
    levels = {name: loss_level(c["gap"]) for name, c in report["conditions"].items()}
    cheats = [name for name, c in report["cheating"].items()
              if c["dependence"]["ci95"][1] < 0 and c["dependence"]["mean"] <= -CHEAT]
    rows = [
        ("Live output matches offline", "pass" if equal else "fail",
         "every decision identical in every check" if equal else "see the checks below"),
        ("Keeps up in real time", "not measured" if worst is None else ("pass" if worst < budget_ms else "fail"),
         "" if worst is None else f"p99 total latency {worst:.1f} ms at 1x (budget {budget_ms:g} ms)"),
        ("Better than chance", "pass" if clean["ci95"][0] > chance else "fail",
         f"{clean['mean']:.1%} (CI {clean['ci95'][0]:.1%} to {clean['ci95'][1]:.1%})"),
        ("Holds up under stress", "pass" if all(v == "no loss" for v in levels.values()) else "flag",
         ", ".join(f"{n}: {v}" for n, v in levels.items() if v != "no loss") or "no condition costs accuracy"),
        ("No shortcut through eye movements", "flag" if cheats else "pass",
         ", ".join(cheats) or "accuracy doesn't depend on the eye artifacts it was trained with"),
    ]
    if "letters" in report:
        letters = report["letters"]
        k, last = list(letters["curve"].items())[-1]
        full = last["accuracy"]
        rows.append(("Letters better than chance", "pass" if full["ci95"][0] > letters["chance"] else "fail",
                     f"{full['mean']:.1%} after {k} flashes (CI {full['ci95'][0]:.1%} to {full['ci95'][1]:.1%}), "
                     f"chance {letters['chance']:.1%}"))
    if "self-paced" in report:
        entry = report["self-paced"]["1 per minute"]
        better = entry["hit_rate"] > entry["random_hit_rate"] and entry["wrong_rate"] < entry["random_wrong_rate"]
        rows.append(("Self-paced commands beat random", "pass" if better else "fail",
                     f"{entry['false_per_minute']:.2f} false/min: hits {entry['hit_rate']:.1%} "
                     f"(random {entry['random_hit_rate']:.1%}), wrong {entry['wrong_rate']:.1%} "
                     f"(random {entry['random_wrong_rate']:.1%})"))
    else:
        rows.append(("Self-paced commands beat random", "not scored",
                     "needs a decoder with window output and a dataset with rest/task periods"))
    return rows


def gap_text(gap):
    return (f"{gap['mean'] * 100:+.1f} ({gap['ci95'][0] * 100:+.1f} to {gap['ci95'][1] * 100:+.1f})")


def render(report, budget_ms=BUDGET_MS):
    lines = [f"# Live-readiness report: {report['decoder']}", "",
             f"Dataset: {report['dataset']}. {report['subjects']} subjects, {report['trials']:,} trials, "
             f"leave-subjects-out ({report.get('folds', 10)} folds). Subjects skipped: {report['skipped'] or 'none'}. Conditions not run "
             f"(channels missing): {report.get('not run (channels missing)') or 'none'}.", "",
             "| Check | Result | Details |", "|---|---|---|"]
    lines += [f"| {a} | **{b}** | {c} |" for a, b, c in assess(report, budget_ms)]
    lines += ["", "## Live vs offline", "", "| Check | Subjects | Different | Largest probability difference |",
              "|---|---|---|---|"]
    for name, c in report["checks"].items():
        if "largest probability difference" in c:
            extra = f"{c['largest probability difference']:.1e}"
        elif "letters" in c:
            extra = f"{c['letters']:,} letter decisions"
        else:
            extra = f"{c['commands']:,} commands"
        lines.append(f"| {name} | {c['subjects']} | {len(c['different'])} | {extra} |")
    lines += ["", "## Accuracy under stress", "",
              f"Clean {report.get('metric', 'accuracy')}: {report['clean']['mean']:.1%} (CI {report['clean']['ci95'][0]:.1%} to "
              f"{report['clean']['ci95'][1]:.1%}). Gaps are paired against clean, in points.", "",
              "| Condition | Accuracy | Gap (95% CI) | Verdict |", "|---|---|---|---|"]
    for name, c in report["conditions"].items():
        lines.append(f"| {name} | {c['accuracy']['mean']:.1%} | {gap_text(c['gap'])} | {loss_level(c['gap'])} |")
    lines += ["", "## Shortcut check", "",
              "Trained on data with the artifact, then tested with and without it. A drop on clean data "
              "means the decoder leaned on the artifact.", "",
              "| Artifact during training | Tested with it | Tested clean | Change on clean (95% CI) |",
              "|---|---|---|---|"]
    for name, c in report["cheating"].items():
        lines.append(f"| {name} | {c['same']['mean']:.1%} | {c['on clean']['mean']:.1%} | "
                     f"{gap_text(c['dependence'])} |")
    if "letters" in report:
        letters = report["letters"]
        lines += ["", "## Letters", "",
                  f"Evidence (log-likelihood ratio) summed per letter over the first k flashes of each inquiry, "
                  f"highest wins. {letters['inquiries']:,} inquiries with a target, {letters['candidates']:g} "
                  f"candidate letters each (chance {letters['chance']:.1%}), flashes "
                  f"{letters['flash spacing']:.2f} s apart. ITR is Wolpaw's, with the time per letter from the "
                  f"recordings." + (" Each letter is flashed only once per inquiry here, so with fewer flashes "
                  f"the target often hasn't been shown yet: only the last row is a fair letter accuracy."
                  if letters.get("repetitions", 2) <= 1 else ""), "",
                  "| Flashes | Letter accuracy (95% CI) | Seconds per letter | ITR, bits/min |", "|---|---|---|---|"]
        for k, e in letters["curve"].items():
            a = e["accuracy"]
            lines.append(f"| {k} | {a['mean']:.1%} ({a['ci95'][0]:.1%} to {a['ci95'][1]:.1%}) | "
                         f"{e['seconds per letter']:.1f} | {e['itr']['mean']:.2f} |")
    if "self-paced" in report:
        lines += ["", "## Self-paced", "",
                  "CUSUM trigger, threshold picked on other subjects for each target false-alarm rate.", "",
                  "| Target | False alarms / min | Task periods hit | Random | Wrong class | Random | Median delay |",
                  "|---|---|---|---|---|---|---|"]
        for target, e in report["self-paced"].items():
            delay = "-" if e["median_delay"] is None else f"{e['median_delay']:.2f} s"
            lines.append(f"| {target} | {e['false_per_minute']:.2f} | {e['hit_rate']:.1%} | "
                         f"{e['random_hit_rate']:.1%} | {e['wrong_rate']:.1%} | {e['random_wrong_rate']:.1%} | {delay} |")
    for speed, tables in report["latency"].items():
        lines += ["", f"## Latency over real LSL at {speed}", "",
                  "| Stage | " + " | ".join(f"{k}, median / p99" for k in tables) + " |",
                  "|---|" + "---|" * len(tables)]
        for stage in next(iter(tables.values())):
            cells = [f"{t[stage]['p50']:.2f} / {t[stage]['p99']:.2f} ms" for t in tables.values()]
            lines.append(f"| {STAGE_NAMES[stage]} | " + " | ".join(cells) + " |")
    lines += ["", "## Rules", "",
              "- Live vs offline: every decision and command identical; probabilities within 1e-9.",
              f"- Real time: p99 of the whole chain at 1x under {budget_ms:g} ms.",
              f"- Stress: no loss if the 95% CI reaches 0 or the loss is under {SMALL * 100:g} point; large loss "
              f"from {LARGE * 100:g} points.",
              f"- Shortcut: flagged if clean accuracy drops by {CHEAT * 100:g} points or more with a CI below 0.", ""]
    return "\n".join(lines)


def r2_text(s):
    return f"{s['mean']:.3f} ({s['ci95'][0]:.3f} to {s['ci95'][1]:.3f})"


def assess_spikes(report):
    checks = report["checks"]
    equal = all(c["different"] == 0 and c.get("same bins marked as offline", True) for c in checks.values())
    timing = report["latency"].get("1x", {}).get("bin closed to decoded")
    budget = report["bin width ms"]
    levels = {name: loss_level(c["gap"]) for name, c in report["conditions"].items()}
    return [
        ("Live output matches offline", "pass" if equal else "fail",
         "every bin identical in every check" if equal else "see the checks below"),
        ("Keeps up in real time", "not measured" if timing is None else ("pass" if timing["p99"] < budget else "fail"),
         "" if timing is None else f"p99 bin closed to decoded {timing['p99']:.2f} ms at 1x (budget: one {budget} ms bin)"),
        ("Better than chance", "pass" if report["clean"]["ci95"][0] > 0 else "fail",
         f"R2 {r2_text(report['clean'])}; 0 is predicting the mean"),
        ("Holds up under stress", "pass" if all(v == "no loss" for v in levels.values()) else "flag",
         ", ".join(f"{n}: {v}" for n, v in levels.items() if v != "no loss") or "no condition costs accuracy"),
    ]


def render_spikes(report):
    groups = ", ".join(f"{k} {v:.3f}" for k, v in report["groups"].items())
    lines = [f"# Live-readiness report: {report['decoder']}", "",
             f"Dataset: {report['dataset']}. {report['units']} units, {report['bins']:,} bins of "
             f"{report['bin width ms']} ms, trained on {report['train trials']} trials, scored on "
             f"{report['test trials']} ({groups}). Score: {report['metric']}; 95% CIs from a paired bootstrap "
             f"over test trials.", "", "| Check | Result | Details |", "|---|---|---|"]
    lines += [f"| {a} | **{b}** | {c} |" for a, b, c in assess_spikes(report)]
    lines += ["", "## Live vs offline", "", "| Check | Bins | Different | Largest difference |", "|---|---|---|---|"]
    for name, c in report["checks"].items():
        extra = f" (found {c['incomplete bins found']:,} incomplete bins, same as offline: " \
                f"{'yes' if c['same bins marked as offline'] else 'no'})" if "incomplete bins found" in c else ""
        lines.append(f"| {name}{extra} | {c['bins']:,} | {c['different']} | {c['largest difference']:.1e} |")
    lines += ["", "## Accuracy under stress", "", f"Clean R2: {r2_text(report['clean'])}. Gaps are paired against clean.",
              "", "| Condition | R2 | Gap (95% CI) | Verdict |", "|---|---|---|---|"]
    for name, c in report["conditions"].items():
        gap = c["gap"]
        lines.append(f"| {name} | {c['score']['mean']:.3f} | {gap['mean']:+.3f} ({gap['ci95'][0]:+.3f} to "
                     f"{gap['ci95'][1]:+.3f}) | {loss_level(gap)} |")
    if "1x" in report["latency"]:
        lines += ["", "## Latency over real LSL at 1x", "",
                  "Every decoder runs on each bin as it closes, so these times cover all of them together.", "",
                  "| Stage | median | p99 | max |", "|---|---|---|---|"]
        for stage, t in report["latency"]["1x"].items():
            lines.append(f"| {stage} | {t['p50']:.2f} ms | {t['p99']:.2f} ms | {t['max']:.1f} ms |")
        lines.append(f"\nSpikes that arrived after their bin closed: {report['latency']['late spikes']}.")
    lines += ["", "## Rules", "",
              "- Live vs offline: every bin's output identical, and under packet loss the same bins marked incomplete.",
              "- Real time: p99 from a bin closing to its output under one bin width at 1x.",
              f"- Stress: no loss if the 95% CI reaches 0 or the R2 loss is under {SMALL:g}; large loss from {LARGE:g}.",
              ""]
    return "\n".join(lines)

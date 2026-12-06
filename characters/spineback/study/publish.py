"""Publish the two-part local report, measured videos and reproducible training release."""

import hashlib
from html import escape
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from study.metrics import ACTIONS, analyze, summary
from study.train import CONDITIONS, LEGACY, OUT, name_for
from study.films import film, jump_comparison

REPORT = Path("../../runs/physics-session").resolve()
LABELS = {
    "anymove": "AnyMimic residual",
    "default": "ProtoMotions Mimic",
    "v5": "v5 · live loads",
    "v5-off": "v5 · masked loads",
}


def label(c):
    model, regime = c.rsplit("-", 1)
    return LABELS[model] + " · " + regime


def table(headers, rows):
    def tr(tag, row):
        return (
            "<tr>"
            + "".join(f"<{tag}>{escape(str(item))}</{tag}>" for item in row)
            + "</tr>"
        )

    return (
        '<div class="wide"><table><thead>'
        + tr("th", headers)
        + "</thead><tbody>"
        + "".join(tr("td", row) for row in rows)
        + "</tbody></table></div>"
    )


def clocks(condition, seed):
    paths = []
    if seed == 0 and condition in LEGACY:
        paths.append(Path("results", LEGACY[condition]))
    paths.append(Path("results", name_for(condition, seed)))
    points = {}
    for root in paths:
        for file in sorted(
            root.rglob("events.out.tfevents.*"), key=lambda p: p.stat().st_mtime
        ):
            ev = EventAccumulator(str(file), size_guidance={"scalars": 0}).Reload()
            if "times/last_epoch_seconds" in ev.Tags()["scalars"]:
                points.update(
                    {p.step: p.value for p in ev.Scalars("times/last_epoch_seconds")}
                )
    return points


def records(epochs):
    results = {}
    reflex = torch.load(
        "comparison/spineback_minibrain_v5.pt", map_location="cpu", weights_only=False
    )["model_state_dict"]
    for c in CONDITIONS:
        results[c] = {}
        for seed in (0, 1, 2):
            run = name_for(c, seed)
            result = results[c][seed] = {}
            times = clocks(c, seed)
            for epoch in epochs:
                d = OUT / run / str(epoch)
                actions = analyze(d)
                rec = summary(actions)
                assert set(range(1, epoch + 1)) <= times.keys(), (
                    run,
                    epoch,
                    "missing times",
                )
                rec["learner_minutes"] = sum(times[i] for i in range(1, epoch + 1)) / 60
                rec["median_update_seconds"] = float(
                    np.median([times[i] for i in range(epoch - 63, epoch + 1)])
                )
                rec["actions"] = {
                    a: dict(
                        clean_error_m=float(
                            np.median([r["mean_error_m"] for r in actions[a]["clean"]])
                        ),
                        speed_m_s=float(
                            np.median([r["speed_m_s"] for r in actions[a]["clean"]])
                        ),
                        clean_flight_s=float(
                            np.median([r["airtime_s"] for r in actions[a]["clean"]])
                        ),
                        fixed_upright=sum(
                            r["panel_upright"] for r in actions[a]["fixed"]
                        ),
                        heldout_upright=sum(
                            r["panel_upright"] for r in actions[a]["heldout"]
                        ),
                    )
                    for a in ACTIONS
                }
                ck = Path("results", run, f"epoch_{epoch}.ckpt")
                state = torch.load(ck, map_location="cpu", weights_only=False)
                assert state["epoch"] == epoch and state["step_count"] == 32768 * epoch
                if c.startswith("v5"):
                    assert all(
                        torch.equal(v, state["model"]["_actor.minibrain." + k])
                        for k, v in reflex.items()
                    )
                with ck.open("rb") as f:
                    rec["checkpoint_sha256"] = hashlib.file_digest(
                        f, "sha256"
                    ).hexdigest()
                result[epoch] = rec
    return results


def vals(results, c, epoch, key):
    return np.asarray([results[c][s][epoch][key] for s in (0, 1, 2)])


def evaluate_fixed_policies(results, epoch):
    from study.finish import evaluate

    for condition in ("v5-clean", "v5-drops"):
        for seed in (0, 1, 2):
            evaluate(condition, seed, (epoch,), mask_at_inference=True)
            name = name_for(condition, seed)
            original = OUT / name / str(epoch)
            masked = OUT / (name + "-mask-at-inference") / str(epoch)
            for action in ACTIONS:
                with (
                    np.load(original / f"{action}.npz") as live,
                    np.load(masked / f"{action}.npz") as off,
                ):
                    assert bool(off["mask_at_inference"])
                    assert all(
                        np.array_equal(live[key], off[key])
                        for key in ("starts", "drops", "lateral", "masses", "radii")
                    )
            results[condition][seed][epoch]["same_checkpoint_masked"] = json.loads(
                (masked / "summary.json").read_text()
            )


def figures(results, epochs):
    fig, ax = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    colors = ["#17685a", "#c48a12", "#3268a5", "#a14673"]
    for c in CONDITIONS:
        model, regime = c.rsplit("-", 1)
        style = "-" if regime == "drops" else "--"
        color = colors[list(LABELS).index(model)]
        for pane, k, title in zip(
            ax.flat,
            ("error_m", "fixed_upright", "heldout_upright", "jump_m"),
            (
                "Clean mean link error (m)",
                "Upright under fixed drops / 64",
                "Upright under novel drops / 64",
                "Unperturbed jump clearance (m)",
            ),
        ):
            y = [np.mean(vals(results, c, e, k)) for e in epochs]
            pane.plot(epochs, y, marker="o", ls=style, color=color, label=label(c))
            pane.set(title=title, xlabel="PPO iteration", xticks=epochs)
            pane.grid(axis="y", alpha=0.2)
    ax[0, 0].legend(fontsize=7, ncol=2)
    fig.savefig(REPORT / "media/study-curves.png", dpi=145)
    plt.close(fig)


def write_results(results, epochs, gate):
    last = epochs[-1]

    def mean(c, k, e=last):
        return float(np.mean(vals(results, c, e, k)))

    def raw(a):
        return " / ".join(f"{v:+.0f}" for v in a)

    best_quality = min(CONDITIONS, key=lambda c: mean(c, "error_m"))
    best_balance = max(CONDITIONS, key=lambda c: mean(c, "heldout_upright"))
    parts = [
        f'<p class="lead">At {last:,} updates, {label(best_quality)} had the lowest average clean tracking error ({mean(best_quality, "error_m"):.3f} m). {label(best_balance)} had the most upright finishes under held-out drops ({mean(best_balance, "heldout_upright"):.1f}/64 averaged over the three training seeds).</p>'
    ]
    interpretation = OUT / "interpretation.html"
    if interpretation.is_file():
        parts.append(interpretation.read_text())
    triggered = [
        label(k)
        for k, v in gate["by_condition"].items()
        if any(len(seeds) >= 2 for seeds in v.values())
    ]
    parts.append(
        "<p>All eight conditions ran for three seeds. The 320-to-640 gate "
        + (
            "triggered a matched extension to 1,280. Qualifying conditions were "
            + ", ".join(triggered)
            if gate["extend"]
            else "kept the endpoint at 640. No condition met the registered improvement threshold on two seeds"
        )
        + ".</p>"
    )
    parts.append(
        f"<p>Each final checkpoint represents {last * 32768:,} environment transitions. Across the 24 training histories the matched endpoint represents {24 * last * 32768:,} transitions, including the reused pilot experience.</p>"
    )
    for epoch in [640, last] if last != 640 else [640]:
        rows = []
        for c in CONDITIONS:
            q = vals(results, c, epoch, "heldout_upright")
            rows.append(
                [
                    label(c),
                    f"{mean(c, 'error_m', epoch):.3f}",
                    f"{mean(c, 'clean_pass', epoch):.1f}",
                    f"{mean(c, 'fixed_upright', epoch):.1f}",
                    f"{q.mean():.1f} ({q.min()}–{q.max()})",
                    f"{mean(c, 'jump_m', epoch):.2f}",
                    f"{mean(c, 'learner_minutes', epoch):.1f}",
                ]
            )
        parts += [
            f"<h3>Quality and cost at {epoch:,} updates</h3>",
            table(
                [
                    "Training recipe",
                    "Error (m)",
                    "Clean tracking / 64",
                    "Fixed upright / 64",
                    "Held-out upright / 64 (range)",
                    "Jump (m)",
                    "PPO min",
                ],
                rows,
            ),
        ]
    parts += [
        '<p class="note">Rows average three independent training seeds. Within a seed, clean error averages the four action medians of per-trial mean world-space link error. A clean tracking pass requires every link to stay within 0.5 m throughout. Upright requires pelvis height above 0.85 m and tilt below 60° at the common panel horizon. Upright finishes can include missed motion targets.</p>',
        '<figure><img src="media/study-curves.png" alt="Clean tracking error, fixed and held-out balance, and jump clearance against training updates"><figcaption>Solid lines use drop training, dashed lines use clean training. Each point averages the same three seeds, weighted equally.</figcaption></figure>',
        "<h3>Do local loads help the shared reflex?</h3>",
    ]
    for regime in ("clean", "drops"):
        on = "v5-" + regime
        off = "v5-off-" + regime
        novel = vals(results, on, last, "heldout_upright") - vals(
            results, off, last, "heldout_upright"
        )
        # Clean/full motion and impact horizons differ for gaits. Use a paired clean
        # panel at the same horizon for the interaction estimate.
        paired = []
        for s in (0, 1, 2):
            control = []
            for c in (on, off):
                a = analyze(OUT / name_for(c, s) / str(last))
                control.append(
                    sum(
                        r["panel_upright"]
                        for action in a.values()
                        for r in action["clean"]
                    )
                )
            paired.append(novel[s] - (control[0] - control[1]))
        accuracy = mean(on, "error_m") - mean(off, "error_m")
        judgment = (
            "All three seeds favored live loads on this disturbance measure."
            if (novel > 0).all()
            else "All three seeds favored masking on this disturbance measure."
            if (novel < 0).all()
            else "The three seeds did not show a consistent directional advantage on this measure."
        )
        parts.append(
            f"<p>With <b>{regime} training</b>, switching the reflex from masked to live loads changed held-out upright finishes by <b>{raw(novel)}</b> per 64 for seeds 0, 1 and 2. After subtracting the same-seed difference on unperturbed controls at the same horizon, the changes were {raw(paired)}. Clean tracking error changed by {accuracy:+.3f} m. {judgment}</p>"
        )
        strike_gain = vals(results, on, last, "heldout_strike_f1") - vals(
            results, off, last, "heldout_strike_f1"
        )
        slip_change = 100 * (
            vals(results, on, last, "heldout_slip_m_s")
            - vals(results, off, last, "heldout_slip_m_s")
        )
        parts.append(
            f"<p>Under novel drops, live loads changed gait touchdown timing F1 by {strike_gain.mean():+.3f} and stance slip by {slip_change.mean():+.1f} cm/s, averaged across paired seeds. A higher F1 means the paws touched down closer to the authored footfall sequence. Lower slip means firmer contact. Either measure can also change when a trial ends in a fall.</p>"
        )
    parts += [
        "<p>The intervention replaces the eight explicit joint-load channels with their frozen pretraining means during both training and inference. It preserves the other 38 reflex inputs, whole-body load observations, rewards and all pretrained weights. The result isolates access to these eight channels within this v5 recipe. All v5 variants share a joint controller, so this comparison cannot establish an independent benefit from weight sharing itself.</p>",
        "<h3>Foot placement, recovery and training speed</h3>",
    ]
    fixed_rows = []
    for c in ("v5-clean", "v5-drops"):
        runs = [results[c][s][last] for s in (0, 1, 2)]
        for key, title, fmt in (
            ("error_m", "Clean error (m)", ".3f"),
            ("heldout_upright", "Held-out upright / 64", ".1f"),
            ("heldout_strike_f1", "Held-out strike timing F1", ".3f"),
            ("heldout_slip_m_s", "Held-out stance slip (m/s)", ".3f"),
        ):
            diffs = [r[key] - r["same_checkpoint_masked"][key] for r in runs]
            fixed_rows.append(
                [
                    label(c),
                    title,
                    format(np.mean([r[key] for r in runs]), fmt),
                    format(
                        np.mean([r["same_checkpoint_masked"][key] for r in runs]), fmt
                    ),
                    " / ".join(format(v, "+" + fmt) for v in diffs),
                ]
            )
    parts[-1:-1] = [
        "<h3>What happens if the same trained policy loses the signal?</h3>",
        "<p>As a follow-up diagnostic, each live-trained v5 checkpoint was replayed twice with identical weights, starting phases, sphere release times and aim offsets. Masking the eight inputs only at inference measures immediate reliance on those signals. During the primary ablation each controller could adapt throughout training.</p>",
        table(
            [
                "Original training",
                "Measure",
                "Live",
                "Masked at inference",
                "Live minus masked, seeds 0–2",
            ],
            fixed_rows,
        ),
    ]
    trade = []
    for c in CONDITIONS:
        rec = sum(results[c][s][last]["heldout_recovered"] for s in (0, 1, 2))
        elig = sum(results[c][s][last]["heldout_eligible"] for s in (0, 1, 2))
        recovered_times = []
        times = []
        for s in (0, 1, 2):
            for e in epochs:
                r = results[c][s][e]
                if r["clean_pass"] >= 48 and r["fixed_upright"] >= 32:
                    times.append(f"{e} ({r['learner_minutes']:.1f})")
                    break
            else:
                times.append("unreached")
            for action in analyze(OUT / name_for(c, s) / str(last)).values():
                for row in action["heldout"]:
                    recovered_times.extend(
                        ev["recovery_s"]
                        for ev in row["events"]
                        if ev["hit"] and ev["pre_stable"] and ev["stable_again"]
                    )
        trade.append(
            [
                label(c),
                f"{mean(c, 'clean_slip_m_s') * 100:.1f}",
                f"{mean(c, 'clean_strike_f1'):.2f}",
                f"{rec}/{elig}",
                f"{np.median(recovered_times):.2f}" if recovered_times else "—",
                f"{np.mean([results[c][s][640]['median_update_seconds'] for s in (1, 2)]):.2f}",
                ", ".join(times),
            ]
        )
    parts += [
        table(
            [
                "Training recipe",
                "Stance slip (cm/s)",
                "Strike timing F1",
                "Stable again / eligible hits",
                "Median recovery (s)",
                "Steady update (s)",
                "First quality checkpoint (PPO min), seeds 0–2",
            ],
            trade,
        ),
        '<p class="note">Slip measures the horizontal speed of the lowest contacting material point on the paw. Strike timing matches reference touchdowns within two control frames. Recovery is measured for verified held-out impacts on a previously stable character. It requires six consecutive upright frames with mean root-relative pose error below 0.20 m and horizontal root velocity error below 0.65 m/s. Observation stops at the next release or clip end. Recovery times include zero when stable tracking continues. The quality threshold is 48/64 clean tracking passes plus 32/64 fixed-drop upright finishes. The first passing sampled checkpoint bounds the true crossing time. Steady update time averages the per-seed median for iterations 577–640 on the two fresh training seeds.</p>',
        "<h3>How the four motions look</h3>",
    ]
    fastest = min(
        CONDITIONS,
        key=lambda c: np.mean(
            [results[c][s][640]["median_update_seconds"] for s in (1, 2)]
        ),
    )
    seconds = np.mean(
        [results[fastest][s][640]["median_update_seconds"] for s in (1, 2)]
    )
    parts.insert(
        -1,
        f"<p>{label(fastest)} had the shortest steady update time ({seconds:.2f} s for 32,768 environment steps). The time-to-quality column shows whether that throughput translated into earlier accurate and stable motion.</p>",
    )
    for group, title in (
        ("clean", "Unperturbed tracking"),
        ("heldout", "Novel sphere timing and aim"),
    ):
        parts.append(
            f'<figure><video controls preload="metadata" src="media/study-{group}-{last}.mp4"></video><figcaption>{title} at update {last:,}. Each row shows the same controller trained clean on the left and with drops on the right. The bottom two rows isolate live and masked loads in v5. Seed 0 and the first starting phase were selected before comparing performance. Orange contact labels mark measured airborne impulses near a character collider.</figcaption></figure>'
        )
    if last > 640:
        parts.append(
            '<p>Compare the same starts and sphere releases halfway through training.</p><div class="links"><a href="media/study-clean-640.mp4">640-update clean replay</a><a href="media/study-heldout-640.mp4">640-update held-out replay</a></div>'
        )
    actionrows = []
    for c in CONDITIONS:
        actionrows.append(
            [label(c)]
            + [
                f"{np.mean([results[c][s][last]['actions'][a]['heldout_upright'] for s in (0, 1, 2)]):.1f}"
                for a in ACTIONS
            ]
        )
    parts.append(
        table(["Held-out upright / 16", "Walk", "Run", "Stalk", "Jump"], actionrows)
    )
    parts.append("<h3>What changes when spheres are present during training?</h3>")
    for model in ("anymove", "default", "v5"):
        clean, drops = model + "-clean", model + "-drops"
        change = {
            k: mean(drops, k) - mean(clean, k)
            for k in ("heldout_upright", "error_m", "jump_m")
        }
        parts.append(
            f"<p><b>{LABELS[model]}.</b> Adding drop training changed upright finishes on novel drops by {change['heldout_upright']:+.1f} per 64. On unperturbed clips, tracking error changed by {change['error_m']:+.3f} m and jump clearance by {change['jump_m']:+.2f} m. These differences average the three paired seeds.</p>"
        )
    motionrows = []
    parts.append(
        "<p>Over the full authored clips, forward speeds are 1.34 m/s for walk, 3.61 m/s for run and 0.67 m/s for stalk. The authored jump reaches 0.709 m at the lowest corner of the four paw colliders. The simulated values below use the test windows and the same definition of clearance.</p>"
    )
    for condition in CONDITIONS:
        rows = [results[condition][s][last]["actions"] for s in (0, 1, 2)]
        motionrows.append(
            [
                label(condition),
                *(
                    f"{np.mean([r[a]['speed_m_s'] for r in rows]):.2f}"
                    for a in ACTIONS[:3]
                ),
                f"{mean(condition, 'jump_m'):.2f}",
                f"{np.mean([r['jump']['clean_flight_s'] for r in rows]):.2f}",
            ]
        )
    parts.append(
        table(
            [
                "Clean motion",
                "Walk (m/s)",
                "Run (m/s)",
                "Stalk (m/s)",
                "Jump height (m)",
                "Airborne (s)",
            ],
            motionrows,
        )
    )
    for metric, description, pick in (
        ("error_m", "lowest clean tracking error", min),
        ("heldout_upright", "most upright finishes under novel drops", max),
    ):
        leaders = []
        for e in epochs:
            values = {c: mean(c, metric, e) for c in CONDITIONS}
            score = pick(values.values())
            leaders.append(
                f"{e:,} updates — "
                + ", ".join(label(c) for c, v in values.items() if v == score)
            )
        parts.append(
            f"<p>Leaders by {description}, including ties. "
            + ". ".join(leaders)
            + ".</p>"
        )
    parts.append(
        "<p>The AnyMimic controller includes per-motion feedforward support and three PPO minibatch passes. ProtoMotions Mimic uses one pass and learns direct joint targets. V5 reuses a pretrained per-joint network, adds a critic warm-up and uses different rewards. Differences between these complete approaches include their initialization, action law and optimization. PPO minutes sum logged active epoch durations and exclude the gap before a resumed checkpoint. The timer includes periodic evaluation inside training. Character authoring, reflex pretraining, separate checkpoint tests and rendering are outside it. Shared GPU evaluation or rendering can affect throughput.</p>"
    )
    parts.append(
        "<p>Every condition used the same rig, four trained clips, 1,024 environments and 32 control frames per update. The two impact panels use the same 1,250 kg mass, 0.30 m radius and 1.75 m release height. The fixed schedule repeats the pilot. Held-out releases vary time by four or six frames and lateral offset by 0.18–0.32 m. The test covers novel disturbances on these four motions. Three seeds give a first view of training variation. The initial pilot and long study use different simulation batch layouts, so the paired study contrasts below each budget are the appropriate comparison.</p>"
    )
    parts.append(
        '<div class="links"><a href="data/long-study.json">Per-seed measurements and checkpoint hashes</a><a href="data/study-protocol.json">Registered protocol</a><a href="data/extension-decision.json">Extension decision by seed</a><a href="bundles/spineback-long-study.tar.gz">Long-study checkpoints, raw trials and replay code</a></div>'
    )
    parts.append(
        "<p>For local replay, extract the Spineback comparison bundle and the long-study bundle into the same directory. In the resulting <code>spineback</code> folder, <code>study/evaluate study-v5-drops-s0 640</code> replays the 640-update v5 drop-trained policy using the pinned runtime. Append <code>mask-reflex</code> to replay that same checkpoint with its eight reflex load channels masked. Set <code>PROTO_PYTHON</code> and <code>PROTOMOTIONS_ROOT</code> to your local paths. The evaluator reuses existing trial files. Move the corresponding epoch folder inside <code>reports/long-study</code> aside to record a fresh trajectory.</p><p>To repeat training, start from a clean copy of the comparison bundle plus the study code, keeping the five original pilot checkpoints. Run <code>study/launch study/train.py 640</code>, then <code>study/launch study/finish.py</code> from the Spineback folder. The second command scores the milestones and applies the recorded extension rule. Rebuilding the full three-character report also uses the AnyMove workspace and its media assets.</p>"
    )
    parts.append(
        "<p>Seed zero resumed the five available pilot training states. The two matched v5 masked-load controls also restarted at update 160. The new AnyMimic drop-training run and both additional seeds started from scratch. Every checkpoint records 32,768 environment steps per training iteration. ProtoMotions can skip an actor update after its internal evaluation.</p>"
    )
    return "\n".join(parts)


def bundle(epochs, records):
    """Ship evaluated checkpoints once; expose last.ckpt as a relative symlink."""
    dest = REPORT / "bundles/spineback-long-study.tar.gz"
    temp = dest.with_suffix(".part")
    with (
        temp.open("wb") as f,
        subprocess.Popen(
            ["pigz", "-p", "5", "-3"], stdin=subprocess.PIPE, stdout=f
        ) as gz,
    ):
        with tarfile.open(fileobj=gz.stdin, mode="w|") as tar:

            def add(file):
                tar.add(file, arcname="spineback/" + str(file), recursive=False)

            for file in Path("study").iterdir():
                if file.is_file():
                    add(file)
            for file in ("session.html", "full-mimic-report.html", "report.py", "verify_report.py"):
                add(Path("comparison", file))
            for file in (OUT / "decision.json", OUT / "results.html"):
                add(file)
            if (OUT / "interpretation.html").is_file():
                add(OUT / "interpretation.html")
            for c in CONDITIONS:
                for seed in (0, 1, 2):
                    name = name_for(c, seed)
                    root = Path("results", name)
                    for p in root.rglob("*"):
                        if not p.is_file():
                            continue
                        if p.name.startswith("epoch_") and p.name not in {
                            f"epoch_{e}.ckpt" for e in epochs
                        }:
                            continue
                        if (
                            p.name in ("last.ckpt", "score_based.ckpt")
                            or "best" in p.name
                        ):
                            continue
                        add(p)
                    last = tarfile.TarInfo("spineback/" + str(root / "last.ckpt"))
                    last.type = tarfile.SYMTYPE
                    last.linkname = f"epoch_{epochs[-1]}.ckpt"
                    tar.addfile(last)
                    for e in epochs:
                        for p in (OUT / name / str(e)).iterdir():
                            if p.suffix in (".json", ".npz"):
                                add(p)
                    for p in (OUT / name).glob("*"):
                        if p.is_file() and p.suffix in (".jsonl", ".log"):
                            add(p)
                    if c in ("v5-clean", "v5-drops"):
                        diagnostic = (
                            OUT / (name + "-mask-at-inference") / str(epochs[-1])
                        )
                        for p in diagnostic.iterdir():
                            if p.suffix in (".json", ".npz"):
                                add(p)
        gz.stdin.close()
        if gz.wait():
            raise RuntimeError("Could not compress release archive")
    # Verify the actual archived checkpoint payloads before publishing the bundle.
    hashes = {}
    with tarfile.open(temp, "r|gz") as tar:
        for ent in tar:
            p = Path(ent.name)
            if p.name.startswith("epoch_") and p.suffix == ".ckpt":
                hashes[(p.parent.name, int(p.stem.split("_")[1]))] = (
                    hashlib.file_digest(tar.extractfile(ent), "sha256").hexdigest()
                )
    for c in CONDITIONS:
        for s in (0, 1, 2):
            for e in epochs:
                assert (
                    hashes[name_for(c, s), e] == records[c][s][e]["checkpoint_sha256"]
                )
    temp.replace(dest)


def archive_report():
    dest = REPORT.parent / "anymimic.zip"
    temp = dest.with_suffix(".part.zip")
    with zipfile.ZipFile(temp, "w", allowZip64=True) as archive:
        for p in REPORT.rglob("*"):
            if p.is_file():
                archive.write(p, Path(REPORT.name) / p.relative_to(REPORT))
    with zipfile.ZipFile(temp) as archive:
        assert archive.testzip() is None
    temp.replace(dest)
    # Preserve previously shared download links to the same verified file.
    legacy = REPORT.parent / "anymove-physics-session.zip"
    alias = legacy.with_suffix(".link")
    alias.unlink(missing_ok=True)
    alias.hardlink_to(dest)
    alias.replace(legacy)
    return dest


def main():
    import shutil

    gate = json.loads((OUT / "decision.json").read_text())
    epochs = [160, 320, 640] + ([1280] if gate["extend"] else [])
    results = records(epochs)
    evaluate_fixed_policies(results, epochs[-1])
    data = REPORT / "data"
    (data / "long-study.json").write_text(
        json.dumps(results, indent=2, allow_nan=False)
    )
    shutil.copy2(OUT / "decision.json", data / "extension-decision.json")
    figures(results, epochs)
    for epoch in epochs[2:]:
        for test in ("clean", "heldout"):
            film(test, epoch, REPORT / "media")
    if epochs[-1] == 1280:
        jump_comparison(REPORT / "media")
    (OUT / "results.html").write_text(write_results(results, epochs, gate))
    bundle(epochs, results)
    subprocess.run([sys.executable, "comparison/report.py"], check=True)
    subprocess.run([sys.executable, "comparison/verify_report.py"], check=True)
    dest = archive_report()
    print(
        f"Verified final report {REPORT / 'index.html'} and portable archive {dest}",
        flush=True,
    )


if __name__ == "__main__":
    main()

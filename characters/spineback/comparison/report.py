"""Build the illustrated, offline session report from the saved experiment records."""

import json
import os
import shutil
import subprocess
from html import escape
from pathlib import Path

import jinja2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from measure import ACTIONS, BASE, RUNS
from render_report import render_markdown

ROOT = Path.cwd().parents[1]
REPORT = ROOT / "runs/physics-session"
TROLL = ROOT / "characters/cave_troll_meshy"
JAB = ROOT / "characters/classic_jabberwocky"
SPINE = Path.cwd()
LABEL = {
    "spineback": "AnyMimic residual",
    "default-clean": "ProtoMotions Mimic · clean",
    "v5-clean": "v5 · clean",
    "default-drops": "ProtoMotions Mimic · drop-trained",
    "v5-drops": "v5 · drop-trained",
}
ASSETS = {}


def asset(source, name):
    ASSETS[Path(source).resolve()] = name
    dest = REPORT / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and os.path.samefile(source, dest):
        return name
    if dest.exists():
        dest.unlink()
    try:
        os.link(source, dest)
    except OSError:
        shutil.copy2(source, dest)
    return name


def link(source, name, label):
    return f'<a href="{asset(source, name)}">{escape(label)}</a>'


def links(items):
    return '<div class="links">' + "".join(link(*row) for row in items) + "</div>"


def table(headers, rows):
    head = "".join(f"<th>{escape(str(h))}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(str(c))}</td>" for c in row) + "</tr>"
        for row in rows
    )
    return f'<div class="wide"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def character(title, description, image, video, files):
    slug = title.split()[0].lower()
    concept = asset(image, f"media/{slug}-concept.png")
    preview = asset(video, f"media/{slug}-physics.mp4")
    poster = f"media/{slug}-poster.jpg"
    thumbnail(preview, poster, 0.6)
    return (
        f'<h3 id="{slug}">{title}</h3><div class="pair"><figure><a href="{concept}"><img loading="lazy" src="{concept}" alt="{title} concept"></a>'
        f'<figcaption>Selected concept</figcaption></figure><figure><video controls preload="metadata" poster="{poster}" src="{preview}"></video>'
        f"<figcaption>Measured physics rollout</figcaption></figure></div><p>{description}</p>{links(files)}"
    )


def thumbnail(video, destination, at):
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            str(at),
            "-i",
            str(REPORT / video),
            "-frames:v",
            "1",
            "-q:v",
            "2",
            str(REPORT / destination),
        ],
        check=True,
    )


def learning_plot(results):
    colors = ["#28576c", "#996320", "#0e7562", "#a74262"]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.9), constrained_layout=True)
    for ax, field, title in zip(
        axes,
        ["episode_steps", "tracking_terminations"],
        ["Episode length (control steps)", "Tracking terminations per step (%)"],
    ):
        for name, color in zip(RUNS, colors):
            values = np.array(results[name]["train"]["series"][field])
            avg = np.convolve(values, np.ones(5) / 5, "valid") * (
                100 if field == "tracking_terminations" else 1
            )
            ax.plot(
                np.arange(5, len(values) + 1), avg, label=LABEL[name], color=color, lw=2
            )
        ax.set(title=title, xlabel="PPO update", xlim=(1, 160))
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.24)
    axes[0].legend(fontsize=8, frameon=False)
    fig.savefig(REPORT / "media/learning.png", dpi=165)
    plt.close(fig)


def main():
    results = json.loads((BASE / "measurements.json").read_text())
    report_text = json.loads((BASE / "interpretation.json").read_text())
    for condition in ("clean", "impacts"):
        media = asset(
            BASE / f"spineback-{condition}.mp4", f"media/comparison-{condition}.mp4"
        )
        thumbnail(
            media,
            f"media/{'impact' if condition == 'impacts' else 'clean'}-poster.jpg",
            1.05,
        )
    learning_plot(results)
    impact_rows, clean_rows, train_rows, panel_rows = [], [], [], []
    for name in (*RUNS, "spineback"):
        data = results[name]
        panel = data["panel"]
        panel_rows.append(
            [
                LABEL[name],
                *[
                    f"{panel[a]['control_upright']} → {panel[a]['impact_upright']}"
                    for a in ACTIONS
                ],
                f"{sum(x['verified_hits'] for x in panel.values())}/176",
            ]
        )
        im = data["impacts"]
        impact_rows.append(
            [
                LABEL[name],
                sum(r["upright"] for r in im.values()),
                f"{sum(r['hits'] for r in im.values())}/11",
                *[f"{im[a]['end_tilt_deg']:.0f}°" for a in ACTIONS],
            ]
        )
        for a in ACTIONS:
            c = data["clean"][a]
            clean_rows.append(
                [
                    LABEL[name],
                    a,
                    f"{c['upright']}/16",
                    f"{c['within_05']}/16",
                    f"{c['mean_error_m']:.3f}",
                    f"{c['speed_m_s']:.2f}" if a != "jump" else "—",
                    f"{c['peak_clearance_m']:.2f}" if a == "jump" else "—",
                ]
            )
        if name == "spineback":
            continue
        t = data["train"]
        lengths = t["series"]["episode_steps"]
        rew = t["series"]["reward"]
        train_rows.append(
            [
                LABEL[name],
                f"{t['minutes']:.2f}",
                f"{np.mean(lengths[:10]):.1f} → {np.mean(lengths[-10:]):.1f}",
                f"{np.mean(rew[:10]):.2f} → {np.mean(rew[-10:]):.2f}",
                f"{t.get('releases', 0):,}",
                f"{t.get('airborne_impulses', 0):,}",
            ]
        )
    cards = []
    tr = ROOT / "runs/cave_troll_meshy"
    cards.append(
        character(
            "Cave troll",
            "A Nano Banana concept became the Meshy troll. AnyMove captured two-view takes and trained a 27-landmark pose reader on 2,113 training samples with 89 validation samples. After 20 epochs the mean validation errors were 3.68 front-view pixels and 5.65 side-view pixels. The authored walk, run, stand and display became native motions. The physics pilot used the walk. Its one-update checkpoint reloaded after a directory move with the original path absent. The 4,271 kg rig has 22 bodies and 63 driven hinges. The selected update-100 controller took 3.13 PPO minutes and walked 26.14 m in 15.83 s on average, passing 10/10 trials. At update 280 it still passed 10/10, with slightly higher stance slip. Reference-only PD and disabled-drive controls both fell in the paired test.",
            TROLL / "source/reference.png",
            TROLL / "reports/troll_walk.mp4",
            [
                (
                    ROOT / "assets/cave_troll_meshy/model.glb",
                    "models/troll-mesh.glb",
                    "Meshy source GLB",
                ),
                (
                    tr / "locomotion/walk-and-angry-run.mp4",
                    "media/troll-authored.mp4",
                    "Authored walk and angry run",
                ),
                (
                    tr / "reader.pt",
                    "models/troll-pose-reader.pt",
                    "Trained pose reader",
                ),
                (tr / "takes.csv", "data/troll-takes.csv", "Captured take scores"),
                (tr / "mesh-task.json", "data/troll-mesh-task.json", "Meshy job"),
                (
                    tr / "videos/walk/s31/local_h3.mp4",
                    "media/troll-source-walk.mp4",
                    "Walk capture source",
                ),
                (
                    tr / "videos/angry_run/s47/local_h3.mp4",
                    "media/troll-source-run.mp4",
                    "Run capture source",
                ),
                (
                    tr / "videos/threat_display/s23/local_h3.mp4",
                    "media/troll-source-display.mp4",
                    "Display capture source",
                ),
                (
                    tr / "dataset_samples.jpg",
                    "media/troll-reader-samples.jpg",
                    "Pose-reader training samples",
                ),
                (
                    TROLL / "reports/troll_walk_colliders.mp4",
                    "media/troll-colliders.mp4",
                    "Physics collider reel",
                ),
                (
                    TROLL / "reports/troll_contacts.mp4",
                    "media/troll-contacts.mp4",
                    "Contact and reference overlay",
                ),
                (
                    TROLL / "reports/troll_walk.glb",
                    "models/troll-walk.glb",
                    "Physics GLB",
                ),
                (
                    TROLL / "reports/portability.json",
                    "data/troll-portability.json",
                    "Relocation proof",
                ),
                (
                    TROLL / "reports/check100.json",
                    "data/troll-trials.json",
                    "Scored trials",
                ),
                (
                    tr / "physics/cave_troll_meshy.tar.gz",
                    "bundles/troll.tar.gz",
                    "Full rig and checkpoint",
                ),
            ],
        )
    )
    cards.append(
        character(
            "Classic Jabberwocky",
            "The neutral-pose review moved the design from a dinosaur-like silhouette toward the supplied classic illustration. The approved GPT Image concept went through Meshy, then skinning. Its 2,949 kg physics rig has 36 bodies and 105 hinges. Across 16 starts per action the 180-update policy walked 9.64 m in 12.97 s, turned its head through 130°, whipped its tail through 112°, and cleared the ground with both feet by 1.79 m in the median jump. All jumps landed upright. Tail and wing tracking exceeded 1 m during the whip and jump. PPO took 8.66 minutes for 5,898,240 transitions.",
            JAB / "source/classic-neutral-02.png",
            JAB / "exports/physics-motions.mp4",
            [
                (
                    ROOT / "assets/jabberwocky/concepts/classic-reference.png",
                    "media/classic-reference.png",
                    "Supplied illustration",
                ),
                (
                    JAB / "source/mesh-task.json",
                    "data/jabberwocky-mesh-task.json",
                    "Meshy job",
                ),
                (
                    JAB / "source/meshy.glb",
                    "models/jabberwocky-mesh.glb",
                    "Meshy source GLB",
                ),
                (
                    JAB / "exports/jabberwocky.glb",
                    "models/jabberwocky-authored.glb",
                    "Authored four-action GLB",
                ),
                (
                    JAB / "exports/authored-motions.mp4",
                    "media/jabberwocky-authored.mp4",
                    "Authored motion reel",
                ),
                (
                    JAB / "exports/physics-motions-colliders.mp4",
                    "media/jabberwocky-colliders.mp4",
                    "Physics collider reel",
                ),
                (
                    JAB / "exports/jabberwocky-physics.glb",
                    "models/jabberwocky-physics.glb",
                    "Physics GLB",
                ),
                (
                    JAB / "reports/measured.json",
                    "data/jabberwocky-measured.json",
                    "Action measurements",
                ),
                (
                    ROOT / "runs/classic_jabberwocky/classic-jabberwocky.tar.gz",
                    "bundles/jabberwocky.tar.gz",
                    "Full rig and checkpoint",
                ),
            ],
        )
    )
    cards.append(
        character(
            "Spineback",
            "The supplied concept became a four-metre Meshy quadruped. Its 27-body rig weighs 1,304 kg and has 78 torque-limited hinges. The original residual controller took 6.04 PPO minutes. All 64 unperturbed starts finished upright. Median speeds were 1.34 m/s walking, 3.61 running and 0.68 stalking. The stalk carried its pelvis about 25 cm lower than the walk. The median jump cleared all four paws by 0.55 m. The 500 kg drops hit 11/11 times and all four actions finished upright. At 1,250 kg, all 11 again hit, but only stalk and jump finished upright. Each heavy sphere is about 96% of the character’s mass.",
            SPINE / "source/supplied.png",
            SPINE / "exports/physics-motions.mp4",
            [
                (
                    SPINE / "source/mesh-task.json",
                    "data/spineback-mesh-task.json",
                    "Meshy job",
                ),
                (
                    SPINE / "source/model.glb",
                    "models/spineback-mesh.glb",
                    "Meshy source GLB",
                ),
                (
                    SPINE / "exports/spineback-authored.glb",
                    "models/spineback-authored.glb",
                    "Authored four-action GLB",
                ),
                (
                    SPINE / "exports/authored-motions.mp4",
                    "media/spineback-authored.mp4",
                    "Authored motion reel",
                ),
                (
                    SPINE / "exports/physics-motions-colliders.mp4",
                    "media/spineback-colliders.mp4",
                    "Physics collider reel",
                ),
                (
                    SPINE / "exports/spineback-physics.glb",
                    "models/spineback-physics.glb",
                    "Original physics GLB",
                ),
                (
                    SPINE / "exports/spineback-heavy-sphere-drops.mp4",
                    "media/spineback-500.mp4",
                    "500 kg drops",
                ),
                (
                    SPINE / "exports/spineback-sphere-drops-1250kg.mp4",
                    "media/spineback-1250.mp4",
                    "Original 1,250 kg test",
                ),
                (
                    SPINE / "reports/release/summary.json",
                    "data/spineback-original.json",
                    "Original scores",
                ),
            ],
        )
    )
    downloads = [
        (ROOT / "docs/anymimic/controller-training.png", "media/controller-training.png", "Controller learning time and tracking accuracy"),
        (ROOT / "docs/anymimic/study-curves.png", "media/study-curves.png", "Training-time comparison including SuperMimic"),
        (ROOT / "docs/anymimic/study-curves.json", "data/study-curves.json", "Training-time chart data"),
        (ROOT / "docs/anymimic/supermimic-pilot.mp4", "media/supermimic-pilot.mp4", "SuperMimic pilot replay"),
        (SPINE / "reports/supermimic/pilot.json", "data/supermimic-pilot.json", "SuperMimic pilot measurements"),
        (SPINE / "reports/supermimic/training.txt", "data/supermimic-training.txt", "SuperMimic training log"),
        (SPINE / "supermimic_adapter/runtime.lock", "data/supermimic-runtime.json", "SuperMimic runtime revisions"),
        (
            BASE / "measurements.json",
            "data/comparison.json",
            "All comparison measurements",
        ),
        (SPINE / "runtime.lock", "data/runtime.json", "Runtime versions"),
        (SPINE / "study/protocol.json", "data/study-protocol.json", "Long-study design and extension rule"),
        (
            SPINE / "motions/library.yaml",
            "data/motion-library.yaml",
            "Native motion index",
        ),
        (
            SPINE / "assets/spineback.xml",
            "data/spineback.xml",
            "Collision and inertial model",
        ),
        (SPINE / "assets/drives.json", "data/drives.json", "Joint drives"),
        (
            BASE / "spineback-comparison.tar.gz",
            "bundles/spineback-comparison.tar.gz",
            "Spineback bundle with all five controllers",
        ),
    ]
    timed = SPINE / "reports/supermimic/time-budget.json"
    if timed.exists():
        downloads.extend([
            (timed, "data/supermimic-time-budget.json", "SuperMimic time-budget results"),
            (SPINE / "reports/supermimic/portable-check.json", "data/supermimic-portable-check.json", "SuperMimic portable replay check"),
            (SPINE / "reports/supermimic/time-budget-metrics.jsonl", "data/supermimic-time-budget-metrics.jsonl", "SuperMimic training metrics"),
            (SPINE / "reports/supermimic/time-budget-training.txt", "data/supermimic-time-budget-training.txt", "SuperMimic full training log"),
            (SPINE / "supermimic_adapter/time-budget-protocol.json", "data/supermimic-time-budget-protocol.json", "SuperMimic time-budget protocol"),
            (SPINE / "supermimic_adapter/README.md", "data/supermimic-setup.md", "SuperMimic setup and replay commands"),
            (ROOT / "docs/anymimic/supermimic-learning.png", "media/supermimic-learning.png", "SuperMimic learning curves"),
        ])
        for minutes in json.loads(timed.read_text())["checkpoints"]:
            name = f"supermimic-{float(minutes):06.3f}min.mp4"
            downloads.append((ROOT / "docs/anymimic" / name, "media/" + name,
                              f"SuperMimic replay at {float(minutes):g} minutes"))
        for name in ("actor.pt", "world_model.pt", "run.json", "result.json"):
            downloads.append((SPINE / "pretrained/supermimic-clean" / name,
                              "models/supermimic-clean/" + name, "SuperMimic " + name))
        if json.loads(timed.read_text()).get("comparison_video"):
            movie = json.loads(timed.read_text())["comparison_video"].get("file", "supermimic-comparison.mp4")
            for suffix in ("mp4", "jpg"):
                name = str(Path(movie).with_suffix("." + suffix))
                downloads.append((ROOT / "docs/anymimic" / name, "media/" + name,
                                  "SuperMimic controller comparison " + suffix))
    readiness = SPINE / "reports/supermimic/readiness.json"
    if readiness.exists():
        for name in ("readiness.json", "readiness-pilot-score.json", "readiness-pilot-audit.json",
                     "readiness-legacy-score.json", "readiness-integration.json", "readiness-metrics.jsonl"):
            downloads.append((readiness.with_name(name), "data/supermimic-" + name,
                              "SuperMimic " + name))
    three_hour = SPINE / "reports/supermimic/three-hour.json"
    if three_hour.exists():
        evidence = json.loads(three_hour.read_text())
        for name in ("three-hour.json", "three-hour-audit.json", "three-hour-portable-check.json", "three-hour-run-diagnostic.json",
                     "three-hour-metrics.jsonl", "three-hour-training.txt"):
            downloads.append((three_hour.with_name(name), "data/supermimic-v2-" + name,
                              "SuperMimic evidence: " + name))
        for record in evidence["checkpoints"].values():
            name = record["score_file"]
            downloads.append((three_hour.with_name(name), "data/supermimic-v2-" + name,
                              "SuperMimic checkpoint measurements: " + name))
            name = record["video"]
            downloads.append((ROOT / "docs/anymimic" / name, "media/" + name,
                              "SuperMimic replay at " + str(record["training"]["target_minutes"]) + " minutes"))
        for name in ("supermimic-v2-training.png", "supermimic-v2-180min-comparison.mp4",
                     "supermimic-v2-180min-comparison.jpg"):
            downloads.append((ROOT / "docs/anymimic" / name, "media/" + name,
                              "SuperMimic " + ("training curve" if name.endswith(".png") else "four-controller comparison")))
        for name in ("actor.pt", "world_model.pt", "run.json", "result.json"):
            downloads.append((SPINE / "pretrained/supermimic-v2" / name,
                              "models/supermimic-v2/" + name, "SuperMimic " + name))
    for skill in ["rig", "physics-rig", "motion-library", "physics-train"]:
        downloads.append(
            (
                ROOT / f"skills/anymove-{skill}/SKILL.md",
                f"skills/anymove-{skill}.md",
                f"{'AnyMove' if skill == 'rig' else 'AnyMimic'} {skill} skill",
            )
        )
    study = SPINE / "reports/long-study"
    study_results = study / "results.html"
    study_section = study_results.read_text() if study_results.exists() else (
        "<p>Training and evaluation are in progress. The registered design covers eight conditions, three seeds and matched 160-, 320- and 640-update checkpoints. Results from the earlier 160-update pilot appear below.</p>"
    )
    if not (study / "decision.json").exists():
        pilot_rows = []
        for regime in ("clean", "drops"):
            for variant, sense in (("v5", "Live"), ("v5-off", "Masked")):
                path = study / f"study-{variant}-{regime}-s0/160/summary.json"
                if path.exists():
                    row = json.loads(path.read_text())
                    pilot_rows.append([regime, sense, f"{row['error_m']:.3f}", row["fixed_upright"], row["heldout_upright"]])
        if len(pilot_rows) == 4:
            study_section += "<h3>First paired v5 observation</h3><p>At 160 iterations, the same training seed produced different outcomes under fixed and novel sphere placement. The high-budget, three-seed comparisons are pending.</p>"
            study_section += table(["Training", "Reflex loads", "Clean error (m)", "Fixed upright / 64", "Held-out upright / 64"], pilot_rows)
    elif "data/long-study.json" not in study_section:
        from study.train import CONDITIONS, name_for
        from study.publish import label

        rows = []
        for condition in CONDITIONS:
            trials = [json.loads((study / name_for(condition, seed) / "640/summary.json").read_text()) for seed in range(3)]
            error = np.mean([r["error_m"] for r in trials])
            passes = np.mean([r["clean_pass"] for r in trials])
            fixed = np.mean([r["fixed_upright"] for r in trials])
            heldout = [r["heldout_upright"] for r in trials]
            jump = np.mean([r["jump_m"] for r in trials])
            rows.append([label(condition), f"{error:.3f}", f"{passes:.1f}", f"{fixed:.1f}", f"{np.mean(heldout):.1f} ({min(heldout)}–{max(heldout)})", f"{jump:.2f}"])
        study_section = "<h3>Three-seed results at 640 updates</h3><p>Each training seed contributes equally. The range shows the lowest and highest held-out upright count across the three seeds.</p>" + table(
            ["Training recipe", "Clean error (m)", "Clean tracking / 64", "Fixed upright / 64", "Held-out upright / 64 (range)", "Jump (m)"], rows
        ) + study_section
        if (REPORT / "data/long-study-640.json").is_file():
            study_section += '<p><a href="data/long-study-640.json">Download the 160-, 320- and 640-update scores, training times and 72 verified checkpoint hashes.</a></p>'
    template = jinja2.Environment(loader=jinja2.FileSystemLoader("comparison")).get_template("session.html")
    archive_links = links(downloads)
    (SPINE / "comparison/full-mimic-report.html").write_text(render_markdown(
        ROOT / "docs/full-mimic-report.md", ROOT, ASSETS, asset, archive_links))
    full_report = template.render(
        full=True,
        **report_text,
        long_study=study_section,
        characters="".join(cards),
        links=archive_links,
        panel_table=table(
            ["Training recipe", "Walk", "Run", "Stalk", "Jump", "Verified hits"],
            panel_rows,
        ),
        impact_table=table(
            ["Training recipe", "Upright / 4", "Hits", "Walk", "Run", "Stalk", "Jump"],
            impact_rows,
        ),
        nominal_table=table(
            [
                "Training recipe",
                "Action",
                "Upright",
                "Tracking pass",
                "Error (m)",
                "Speed (m/s)",
                "Clearance (m)",
            ],
            clean_rows,
        ),
        training_table=table(
            [
                "Training recipe",
                "PPO minutes",
                "Episode steps¹",
                "Step reward¹",
                "Balls released",
                "Airborne impulses",
            ],
            train_rows,
        )
        + '<p class="note">¹ Means over the first ten and last ten logged updates. Reward definitions differ between the two recipes.</p>',
    )
    (REPORT / "full-mimic-report.html").write_text(full_report)
    (REPORT / "index.html").write_text(template.render(full=False))
    print(REPORT / "index.html")


if __name__ == "__main__":
    main()

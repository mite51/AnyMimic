"""Check every local reference, encoded video, bundle, and checkpoint in the session report."""

import hashlib
import json
import subprocess
import tarfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path.cwd().parents[1] / "runs/physics-session"


class References(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key == "id":
                self.ids.add(value)
            if key in {"href", "src", "poster"}:
                self.links.append(value)


def main():
    pages = {}
    for page in ("index.html", "full-mimic-report.html"):
        doc = (ROOT / page).read_text()
        assert "{{" not in doc and "{%" not in doc
        parser = References()
        parser.feed(doc)
        pages[page] = parser
    files = set(pages)
    for page, parser in pages.items():
        for ref in parser.links:
            url = urlsplit(ref)
            if url.scheme in ("https", "http"):
                continue
            target = unquote(url.path) or page
            files.add(target)
            if url.fragment:
                assert target in pages and unquote(url.fragment) in pages[target].ids, (page, ref)
    manifest = {}
    for ref in sorted(files):
        p = ROOT / ref
        assert p.is_file() and p.stat().st_size > 0, ref
        with p.open("rb") as stream:
            item = {
                "bytes": p.stat().st_size,
                "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
            }
        if p.suffix == ".mp4":
            raw = subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=codec_name,width,height,nb_frames,duration",
                    "-of",
                    "json",
                    str(p),
                ]
            )
            item["video"] = json.loads(raw)["streams"][0]
            assert int(item["video"]["nb_frames"]) > 0
        manifest[ref] = item
    comp = json.loads((ROOT / "data/comparison.json").read_text())
    bundle = ROOT / "bundles/spineback-comparison.tar.gz"
    with tarfile.open(bundle, "r|gz") as tar:
        hashes = {}
        for member in tar:
            if member.name.startswith("spineback/results/") and member.name.endswith(
                "/last.ckpt"
            ):
                name = member.name.split("/")[2]
                hashes[name] = hashlib.file_digest(
                    tar.extractfile(member), "sha256"
                ).hexdigest()
    assert set(hashes) == set(comp)
    for name, digest in hashes.items():
        train = comp[name]["train"]
        assert digest == train.get("sha256", train.get("checkpoint_sha256")), name
    supermimic = ROOT / "data/supermimic-time-budget.json"
    if supermimic.exists():
        evidence = json.loads(supermimic.read_text())
        final = evidence["checkpoints"][str(max(map(float, evidence["checkpoints"])))]
        for name in ("actor.pt", "world_model.pt"):
            assert manifest["models/supermimic-clean/" + name]["sha256"] == final["training"]["checkpoint_sha256"][name]
        for record in evidence["checkpoints"].values():
            assert record["training"]["all_parameters_finite"]
            assert manifest["media/" + record["video"]]["sha256"] == record["video_manifest"]["video_sha256"]
            assert record["training"]["training_seconds"] >= record["training"]["target_minutes"] * 60
        if evidence.get("comparison_video"):
            movie = evidence["comparison_video"].get("file", "supermimic-comparison.mp4")
            assert manifest["media/" + movie]["sha256"] == evidence["comparison_video"]["video_sha256"]
    v2 = ROOT / "data/supermimic-v2-three-hour.json"
    if v2.exists():
        evidence = json.loads(v2.read_text())
        final = evidence["checkpoints"][str(max(map(float, evidence["checkpoints"])))]
        for name in ("actor.pt", "world_model.pt"):
            assert manifest["models/supermimic-v2/" + name]["sha256"] == final["training"]["checkpoint_sha256"][name]
        for record in evidence["checkpoints"].values():
            assert record["training"]["all_parameters_finite"]
            assert record["training"]["training_seconds"] >= record["training"]["target_minutes"] * 60
            assert record["scores"]["bounded_actions"] and record["scores"]["reset_observations_refreshed"]
            assert record["scores"]["physics_hz"] == 240
            assert manifest["media/" + record["video"]]["sha256"] == record["video_manifest"]["video_sha256"]
        movie = evidence["comparison_video"]
        assert manifest["media/" + movie["file"]]["sha256"] == movie["video_sha256"]
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(
        f"Verified {len(manifest)} report assets, {sum('video' in v for v in manifest.values())} videos and {len(hashes)} checkpoint hashes."
    )


if __name__ == "__main__":
    main()

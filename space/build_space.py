"""Assemble the Hugging Face Space for the recommendation demo (src/tiny_timbre/demo.py).

GitHub Pages only serves static files, so the Gradio demo runs on a free Hugging Face Space and
docs/index.html (the GitHub Pages site) shows it full-screen. This script fills space/ with
everything the Space needs, without changing the demo:

    space/src/tiny_timbre/      an exact copy of the package (the demo's code, unchanged)
    space/data/results/         the two embedding files the demo reads
    space/data/fma_metadata/    tracks.csv / features.csv cut down to FMA-medium tracks
                                (the only rows the demo uses), plus genres.csv
    space/data/mels_medium/     the cached spectrograms, as they are locally
    space/data/demo_audio/      the clips for the ★ songs and their recommendations

Run from the repo root, after the local demo works:
    uv run --group demo python space/build_space.py
    uv run --group demo python space/build_space.py --check   # also compare with the full data

space/src/ and space/data/ are build outputs (gitignored); upload space/ to the Space.
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SPACE = REPO / "space"
sys.path.insert(0, str(REPO / "src"))

from tiny_timbre.demo import fma_name, load_demo  # noqa: E402
from tiny_timbre.labels import load_tracks, medium_tracks  # noqa: E402

# the only tracks.csv columns the demo reads (labels.py, baseline.load_label_splits, demo.py)
TRACK_COLUMNS = [("set", "subset"), ("set", "split"), ("track", "genres_all"),
                 ("track", "title"), ("track", "genre_top"), ("artist", "name")]


def _copy(src, dst) -> None:
    """Copy contents only, replacing dst: FMA's files are read-only, and copying their
    permissions would make the next build fail to overwrite them."""
    Path(dst).unlink(missing_ok=True)
    shutil.copyfile(src, dst)


def copy_code() -> None:
    dst = SPACE / "src" / "tiny_timbre"
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(REPO / "src" / "tiny_timbre", dst,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"), copy_function=_copy)


def slim_metadata(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    _copy(src / "genres.csv", dst / "genres.csv")

    tracks = medium_tracks(load_tracks(src / "tracks.csv"))
    tracks[TRACK_COLUMNS].to_csv(dst / "tracks.csv")
    keep = {str(t) for t in tracks.index}

    # features.csv: copy the header and the medium tracks' lines byte for byte (no re-rounding)
    with open(src / "features.csv") as fin, open(dst / "features.csv", "w") as fout:
        for i, line in enumerate(fin):
            if i < 4 or line.split(",", 1)[0] in keep:  # 3 header rows + the "track_id" row
                fout.write(line)


def copy_data(data_dir: Path, gcn_run: str, flat_run: str) -> None:
    out = SPACE / "data"
    (out / "results").mkdir(parents=True, exist_ok=True)
    for run in (gcn_run, flat_run):
        src = data_dir / "results" / f"{run}_embeddings.npz"
        if src.exists():
            _copy(src, out / "results" / src.name)
    slim_metadata(data_dir / "fma_metadata", out / "fma_metadata")
    if (data_dir / "mels_medium").exists():
        shutil.copytree(data_dir / "mels_medium", out / "mels_medium", dirs_exist_ok=True,
                        copy_function=_copy)


def copy_clips(data_dir: Path, k: int) -> None:
    """Clips for the ★ songs and their recommendations (what --prefetch caches), when local.
    Any other song is fetched by the demo itself from the public fma_medium.zip."""
    data = load_demo(SPACE / "data" / "results", SPACE / "data" / "fma_metadata")
    wanted = []
    for t in data.demo_picks():
        wanted.append(t)
        for m in data.rec.methods:
            result = data.rec.recommend(m, t, k)
            if result is not None:
                wanted += [int(data.rec.cand_ids[c]) for c in result[0]]
    out = SPACE / "data" / "demo_audio"
    out.mkdir(parents=True, exist_ok=True)
    found = 0
    for t in dict.fromkeys(wanted):
        for src in (data_dir / "fma_medium" / fma_name(t), data_dir / "demo_audio" / Path(fma_name(t)).name):
            if src.exists():
                _copy(src, out / src.name)
                found += 1
                break
    print(f"clips: {found} of {len(set(wanted))} ★-tour clips copied; the rest load on demand")


def check(data_dir: Path, k: int) -> None:
    """The slimmed data must give the demo exactly what the full data gives it."""
    full = load_demo(data_dir / "results", data_dir / "fma_metadata")
    slim = load_demo(SPACE / "data" / "results", SPACE / "data" / "fma_metadata")
    assert np.array_equal(full.rec.query_ids, slim.rec.query_ids)
    assert np.array_equal(full.rec.cand_ids, slim.rec.cand_ids)
    assert np.array_equal(full.rec.Y_query, slim.rec.Y_query)
    assert np.array_equal(full.rec.Y_cand, slim.rec.Y_cand)
    for m in full.rec.methods:
        for a, b in zip(full.rec.vectors[m], slim.rec.vectors[m]):
            assert np.array_equal(a, b, equal_nan=True), m
    assert full.song_choices() == slim.song_choices()
    assert full.genre_choices() == slim.genre_choices()
    assert full.rec.overall(k).equals(slim.rec.overall(k))
    print("check passed: the Space's data gives identical songs, labels, vectors and scores")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--gcn-run", default="e1_gcn_s0")
    ap.add_argument("--flat-run", default="e0_cnn_flat")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--check", action="store_true", help="compare against the full data")
    args = ap.parse_args()
    data_dir = Path(args.data_dir)

    copy_code()
    copy_data(data_dir, args.gcn_run, args.flat_run)
    copy_clips(data_dir, args.k)
    if args.check:
        check(data_dir, args.k)
    print(f"done: upload {SPACE} to the Hugging Face Space (see space/README.md)")


if __name__ == "__main__":
    main()

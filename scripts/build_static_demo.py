"""Build the public, static version of the recommendation demo for GitHub Pages (docs/).

The in-class demo (src/tiny_timbre/demo.py) is a Gradio app: it needs a Python server, which
GitHub Pages can't run. This script runs the same search ahead of time instead -- the demo's
own load_demo + Recommender (Miranda's recommend.py underneath) -- and writes the results as
static files that docs/index.html reads in the browser:

    docs/data/demo.json         every test song's 10 nearest songs per method, genres,
                                overlaps, the overall table, the genre and song pickers
    docs/audio/<id>.mp3         clips for the ★ tour (the ★ songs and their recommendations),
                                re-encoded to mono VBR MP3 (~260 KB each) to keep the site small
    docs/spectrograms/<id>.jpg  their log-mel spectrograms (same image the Gradio demo shows)

The in-class demo is not changed. Clips not on disk are fetched once from the public
fma_medium.zip into data/demo_audio/ (the same cache `demo --prefetch` uses).

Run from the repo root (needs data/results/*_embeddings.npz and data/fma_metadata/):
    uv run --group demo python scripts/build_static_demo.py
    uv run --group demo python scripts/build_static_demo.py --check   # re-verify docs/data

Owner: Claude Code (AI-generated, at Maddi's request; see README, AI usage)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from tiny_timbre.demo import (FMA_MEDIUM_ZIP, METHOD_NAMES, AudioSource, DemoData,  # noqa: E402
                              load_demo, prefetch)
from tiny_timbre.labels import load_tracks  # noqa: E402

MP3_QUALITY = 0.5  # libsndfile compression level: 0 = best quality, 1 = smallest


def tour_ids(data: DemoData, k: int) -> list[int]:
    """The ★ songs and all their recommendations: exactly the clips `demo --prefetch` caches."""
    wanted = []
    for t in data.demo_picks():
        wanted.append(t)
        for m in data.rec.methods:
            result = data.rec.recommend(m, t, k)
            if result is not None:
                wanted += [int(data.rec.cand_ids[c]) for c in result[0]]
    return list(dict.fromkeys(wanted))


def export_media(data: DemoData, audio: AudioSource, clip_ids, out: Path) -> tuple[set, set]:
    """Write the tour's clips (re-encoded) and spectrograms; returns (with audio, with image)."""
    import librosa
    import soundfile as sf
    from PIL import Image

    (out / "audio").mkdir(parents=True, exist_ok=True)
    (out / "spectrograms").mkdir(parents=True, exist_ok=True)
    has_audio, has_spec = set(), set()

    def save_spec(tid, src):
        img = data.spectrogram(tid, src)
        if img is not None:
            Image.fromarray(img).save(out / "spectrograms" / f"{tid}.jpg", quality=88)
            has_spec.add(tid)

    for i, tid in enumerate(clip_ids, start=1):
        src = audio.path(tid)
        if src is None:
            print(f"[{i}/{len(clip_ids)}] track {tid}: unavailable")
            continue
        dst = out / "audio" / f"{tid}.mp3"
        if not dst.exists():
            y, sr = librosa.load(src, sr=None, mono=True)
            sf.write(dst, y, sr, format="MP3", subtype="MPEG_LAYER_III",
                     compression_level=MP3_QUALITY, bitrate_mode="VARIABLE")
        has_audio.add(tid)
        save_spec(tid, src)
        print(f"[{i}/{len(clip_ids)}] track {tid}: ok", flush=True)

    # test songs outside the tour still get a spectrogram when the log-mel cache has them
    for tid in map(int, data.rec.query_ids):
        if tid not in has_spec and tid in data.mel_row:
            save_spec(tid, None)
    return has_audio, has_spec


def export_json(data: DemoData, k: int, has_audio: set, has_spec: set, licenses) -> dict:
    rec = data.rec
    query_ids = [int(t) for t in rec.query_ids]
    results = {m: [] for m in rec.methods}
    shown = set(query_ids)
    for t in query_ids:
        for m in rec.methods:
            r = rec.recommend(m, t, k)
            if r is None:
                results[m].append(None)
                continue
            nearest, overlaps = r
            ids = [int(rec.cand_ids[c]) for c in nearest]
            shown.update(ids)
            results[m].append({"ids": ids,
                               "overlap": [round(float(o), 2) for o in overlaps],
                               "mean": f"{np.mean(overlaps):.2f}"})

    # genres per track, exactly as the demo lists them (its kept genres, in column order)
    genre_of = {int(t): data.genres(y) for t, y in zip(rec.query_ids, rec.Y_query)}
    genre_of.update({int(t): data.genres(y) for t, y in zip(rec.cand_ids, rec.Y_cand)
                     if int(t) in shown})

    tracks = {}
    for t in sorted(shown):
        r = data.info.loc[t]
        lic = licenses.get(t)
        tracks[t] = {"title": r["title"], "artist": r["artist"], "label": data.label(t),
                     "genres": genre_of[t],
                     "license": lic if isinstance(lic, str) else None,
                     "audio": t in has_audio, "spec": t in has_spec}

    overall = rec.overall(k).round(3)
    return {
        "k": k,
        "methods": [{"key": m, "name": METHOD_NAMES.get(m, m)} for m in rec.methods],
        "overall": {"columns": list(overall.columns),
                    "rows": [[name, *map(float, row)] for name, row in overall.iterrows()]},
        "genre_choices": [[label, int(g)] for label, g in data.genre_choices()],
        "song_choices": [[label, int(t)] for label, t in data.song_choices()],
        # genre id -> its test songs (parents count), for the genre filter
        "genre_songs": {int(g): [int(t) for _, t in data.song_choices(g)]
                        for _, g in data.genre_choices() if g},
        "picks": data.demo_picks(),
        "queries": query_ids,
        "results": results,
        "tracks": tracks,
        "tour_clips": len(has_audio),
    }


def check(payload: dict, data: DemoData, k: int) -> None:
    """The exported file must match what the Gradio demo computes, song by song."""
    rec = data.rec
    assert payload["queries"] == [int(t) for t in rec.query_ids]
    assert [tuple(c) for c in payload["song_choices"]] == data.song_choices()
    assert [tuple(c) for c in payload["genre_choices"]] == data.genre_choices()
    for g, ids in payload["genre_songs"].items():
        assert ids == [t for _, t in data.song_choices(int(g))]
    for m in rec.methods:
        for t, got in zip(payload["queries"], payload["results"][m]):
            want = rec.recommend(m, t, k)
            if want is None:
                assert got is None
                continue
            assert got["ids"] == [int(rec.cand_ids[c]) for c in want[0]]
            assert got["overlap"] == [round(float(o), 2) for o in want[1]]
    print(f"check passed: {len(payload['queries'])} songs x {len(rec.methods)} methods match "
          "the Gradio demo's recommendations, overlaps and pickers")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results-dir", default=str(REPO / "data/results"))
    ap.add_argument("--metadata-dir", default=str(REPO / "data/fma_metadata"))
    ap.add_argument("--mels-dir", default=str(REPO / "data/mels_medium"))
    ap.add_argument("--audio-dir", default=str(REPO / "data/fma_medium"))
    ap.add_argument("--cache-dir", default=str(REPO / "data/demo_audio"))
    ap.add_argument("--out", default=str(REPO / "docs"))
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--check", action="store_true", help="only re-verify docs/data/demo.json")
    args = ap.parse_args()
    out = Path(args.out)

    data = load_demo(args.results_dir, args.metadata_dir, args.mels_dir)
    if args.check:
        check(json.loads((out / "data" / "demo.json").read_text()), data, args.k)
        return

    audio = AudioSource(args.audio_dir, args.cache_dir, zip_url=FMA_MEDIUM_ZIP)
    prefetch(data, audio, args.k)  # download any missing tour clip into the cache, once
    has_audio, has_spec = export_media(data, audio, tour_ids(data, args.k), out)

    tracks = load_tracks(Path(args.metadata_dir) / "tracks.csv")
    licenses = tracks[("track", "license")].to_dict()
    payload = export_json(data, args.k, has_audio, has_spec, licenses)
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "data" / "demo.json").write_text(json.dumps(payload, ensure_ascii=False,
                                                       separators=(",", ":")))
    (out / ".nojekyll").touch()  # serve docs/ as-is (no Jekyll processing)
    check(payload, data, args.k)
    print(f"done: {len(has_audio)} clips, {len(has_spec)} spectrograms -> {out}")


if __name__ == "__main__":
    main()

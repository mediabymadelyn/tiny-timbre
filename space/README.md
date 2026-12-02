---
title: tiny-timbre recommendations
emoji: 🎵
colorFrom: pink
colorTo: gray
sdk: gradio
sdk_version: 6.32.0
python_version: "3.13"
app_file: app.py
pinned: false
---

# tiny-timbre: song recommendations

The recommendation demo from [tiny-timbre](https://github.com/mediabymadelyn/tiny-timbre)
(`src/tiny_timbre/demo.py`, unchanged). Pick a test song and compare its 10 nearest songs under
the GCN model's encoder, the flat model's encoder and FMA's `features.csv`.

Audio and metadata: [FMA](https://github.com/mdeff/fma) (Defferrard et al., 2017), Creative
Commons licensed per track.

## Updating this Space

From the tiny-timbre repo root:

```bash
uv run --group demo python space/build_space.py --check
hf upload wasabiii444/tiny-timbre space . --repo-type space \
    --exclude "build_space.py" --exclude "**/__pycache__/**"
```

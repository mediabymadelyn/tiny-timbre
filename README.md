# tiny-timbre

Multi-label genre tagging on FMA-medium: a CNN trained from scratch listens to a 30 s clip and
predicts its full set of genre tags. We test whether a graph convolution (GCN) over FMA's genre
hierarchy beats an identical flat multi-label head, especially for rare and fine-grained genres,
and use the learned embeddings for a nearest-neighbour recommendation prototype.

## Setup

```bash
uv sync                 # installs pinned deps from uv.lock
uv run pytest -q        # all tests use small fake data; no dataset needed
```

## Data

1. Download `fma_metadata.zip` and `fma_medium.zip` from <https://github.com/mdeff/fma> and unzip
   both into one folder (e.g. `data/`), giving `data/fma_metadata/` and `data/fma_medium/`.
   SHA-1 of `fma_medium.zip`: `c67b69ea232021025fca9231fc1c7c1a063ab50b`.
2. Cache log-mel spectrograms (CPU, once; about 2 h on free Colab, resumable):

   ```bash
   uv run python -m tiny_timbre.data --data-dir data --out-dir data/mels_medium
   ```

   Output: `logmel_f16.npy` of shape (25000, 128, 1292) float16 (8.27 GB), plus `index.csv`
   mapping each row to `track_id` and a `status` (24,985 ok, 15 failed to decode).
   The team copy lives on Drive at `dl-final/data/mels_medium`. Colab runner:
   `notebooks/spectrograms.ipynb`.

## Architecture

```mermaid
flowchart LR
    A["MP3, 30 s"] -->|"librosa: 22,050 Hz mono"| B["log-mel spectrogram<br/>128 × 1292, dB"]
    B -->|"random 10 s crop (train)<br/>full 30 s (val/test)"| C["1 × 128 × T"]
    subgraph Encoder["CNN encoder (388,800 params)"]
        direction LR
        E1["Conv 3×3 → BN → ReLU → MaxPool<br/>×4: 32, 64, 128, 256 channels"] --> E2["global average pool"]
    end
    C --> E1
    E2 --> X["audio vector x<br/>256"]
    X --> F["Flat head<br/>Linear 256 → 97"]
    X --> G["GCN head<br/>H = ReLU(Â H W), z = H x"]
    T["genre tree<br/>(genres.csv) → Â"] --> G
    F --> Z["97 logits → sigmoid → BCE"]
    G --> Z
    X -.-> R["nearest neighbours<br/>(recommendations, E4)"]
    X -.-> P["linear probe → features.csv<br/>(what the vector holds)"]
    B -.->|"blank one stripe"| O["occlusion: drop in<br/>true-genre confidence"]
```

Dotted arrows are uses of a trained model (no training): recommendations, and the two
interpretability checks below.

## Reproducing results

Three commands, once the data is in `data/` (see Data above):

```bash
uv sync
uv run python -m tiny_timbre.baseline --config configs/e0_baseline.yaml     # E0 logistic regression (CPU)
uv run python -m tiny_timbre.train --config configs/e1_gcn_s0.yaml          # any CNN run (GPU)
```

Each training run logs loss, validation macro mAP and per-layer gradient norms to Weights & Biases
every epoch, keeps the epoch with the best validation score, then scores the test split and saves
`data/results/<name>_test_scores.npz` and `<name>_embeddings.npz` (song vectors for E4). Interrupted
runs resume from `checkpoints/<name>.pt`. On Colab, use `notebooks/train_colab.ipynb`.

| Config | Experiment |
|---|---|
| `configs/sanity.yaml` | 1,000 clips, 3 epochs: check the loss goes down |
| `configs/e0_baseline.yaml` | E0: logistic regression on `features.csv` |
| `configs/e0_cnn_flat.yaml` | E0: CNN + flat head; also E1's flat run for seed 0 |
| `configs/e1_flat_s1.yaml`, `e1_flat_s2.yaml` | E1: flat head, seeds 1 and 2 |
| `configs/e1_gcn_s0.yaml`, `e1_gcn_s1.yaml`, `e1_gcn_s2.yaml` | E1: GCN head over the genre tree, seeds 0–2 |
| `configs/e2_gcn_cooc_s0.yaml` | E2: tree + co-occurrence edges (compare with `e1_gcn_s0`) |
| `configs/e3_gcn_1layer_s0.yaml`, `e3_gcn_3layer_s0.yaml` | E3: GCN depth 1 and 3 (2 layers is `e1_gcn_s0`) |

## Results

Test split (2,572 songs), best-on-validation epoch of each run, macro mAP (higher is better).
Rare = genres with fewer than 200 training songs. Full numbers: `report/tables/results_all_runs.csv`;
predictions and verdicts: `HYPOTHESES.md`.

| Run | Exp. | Model | mAP | top-level | fine-grained | rare | common | micro-F1 | W&B |
|---|---|---|---|---|---|---|---|---|---|
| `e0_baseline` | E0 | logistic regression | 0.164 | 0.436 | 0.113 | 0.074 | 0.260 | 0.396 | [run](https://forge.coreweave.com/wandb/tiny-timbre-team/tiny-timbre/runs/6crzp743) |
| `e0_cnn_flat` | E0, E1 | CNN + flat, seed 0 | 0.207 | 0.475 | 0.157 | 0.112 | 0.309 | 0.434 | [run](https://forge.coreweave.com/wandb/tiny-timbre-team/tiny-timbre/runs/925958f0) |
| `e1_flat_s1` | E1 | CNN + flat, seed 1 | 0.204 | 0.478 | 0.153 | 0.108 | 0.307 | 0.446 | [run](https://forge.coreweave.com/wandb/tiny-timbre-team/tiny-timbre/runs/fb5efe0d) |
| `e1_flat_s2` | E1 | CNN + flat, seed 2 | 0.209 | 0.477 | 0.159 | 0.117 | 0.307 | 0.436 | [run](https://forge.coreweave.com/wandb/tiny-timbre-team/tiny-timbre/runs/2d4e5129) |
| `e1_gcn_s0` | E1–E3 | CNN + GCN (tree, 2 layers), seed 0 | 0.185 | 0.466 | 0.133 | 0.085 | 0.293 | 0.477 | [run](https://forge.coreweave.com/wandb/tiny-timbre-team/tiny-timbre/runs/38afef60) |
| `e1_gcn_s1` | E1 | CNN + GCN, seed 1 | 0.192 | 0.492 | 0.136 | 0.090 | 0.300 | 0.418 | [run](https://forge.coreweave.com/wandb/tiny-timbre-team/tiny-timbre/runs/3ef877ea) |
| `e1_gcn_s2` | E1 | CNN + GCN, seed 2 | 0.185 | 0.487 | 0.128 | 0.087 | 0.290 | 0.434 | [run](https://forge.coreweave.com/wandb/tiny-timbre-team/tiny-timbre/runs/fe0b74b7) |
| `e2_gcn_cooc_s0` | E2 | GCN, tree + co-occurrence edges | 0.185 | 0.469 | 0.132 | 0.081 | 0.296 | 0.474 | [run](https://forge.coreweave.com/wandb/tiny-timbre-team/tiny-timbre/runs/8022093b) |
| `e3_gcn_1layer_s0` | E3 | GCN, 1 layer | 0.196 | 0.474 | 0.144 | 0.098 | 0.300 | 0.450 | [run](https://forge.coreweave.com/wandb/tiny-timbre-team/tiny-timbre/runs/98bff089) |
| `e3_gcn_3layer_s0` | E3 | GCN, 3 layers | 0.188 | 0.479 | 0.134 | 0.082 | 0.302 | 0.423 | [run](https://forge.coreweave.com/wandb/tiny-timbre-team/tiny-timbre/runs/edd75a89) |

**Mean ± std over 3 seeds (E1):** flat 0.207 ± 0.002 vs. GCN 0.187 ± 0.004 overall; rare genres
0.112 vs. 0.087; fine-grained 0.156 vs. 0.132; top-level 0.477 vs. 0.481. The GCN loses, mostly
on rare and fine-grained genres (`report/figures/oversmoothing.png` shows why).

**Machine:** every CNN run trained on Google Colab with one NVIDIA Tesla T4 GPU (16 GB), 20 epochs;
peak GPU memory about 3.6 GB (22% of the T4), from W&B's system metrics. The logistic regression
ran on a laptop CPU and was uploaded to W&B afterwards (no training curves). W&B also holds a
`sanity` run (1,000 clips) and a failed first attempt at `e1_gcn_s2` (`81d611f8`, epochs 1–4; training
continued from its epoch-4 checkpoint in the run linked above).

## Interpretability (exploratory)

Two checks on the trained seed-0 models (`e0_cnn_flat`, `e1_gcn_s0`), suggested in class after
E0–E4 were finished. No new training, and no predictions were committed for them, so they are
exploratory.

```bash
# linear probe (laptop, ~1 min): the "linear probe" cell of notebooks/figures.ipynb
# occlusion (needs the full spectrograms, so Colab: notebooks/occlusion_colab.ipynb runs these)
uv run python -m tiny_timbre.occlusion --config configs/e0_cnn_flat.yaml configs/e1_gcn_s0.yaml --axis frequency
uv run python -m tiny_timbre.occlusion --config configs/e0_cnn_flat.yaml configs/e1_gcn_s0.yaml --axis time
```

**Linear probe** (`probe.py`): a ridge regression from the 256-number song vector to each
`features.csv` measurement family (per-clip mean), fit on training songs, R² on test songs.
Random vectors score about 0.

| Family | Flat | GCN |
|---|---|---|
| timbre (MFCC, spectral centroid / bandwidth / contrast / rolloff) | 0.56–0.70 | 0.57–0.70 |
| noisiness (zero-crossing rate) | 0.55 | 0.55 |
| loudness (RMS) | 0.33 | 0.34 |
| harmony (chroma ×3, tonnetz) | 0.15–0.48 | 0.11–0.46 |

The song vector keeps timbre much better than harmony. Loudness is low partly by design: each
spectrogram is scaled to its own loudest point. Figure: `report/figures/probe_r2.png`.

**Occlusion** (`occlusion.py`): for 30 test songs per top-level genre, one stripe of the
spectrogram is set to silence and we record the drop in the model's confidence in the song's true
top-level genre, in percentage points.

- Frequency (8 bands): Rock relies on every band up to ~7 kHz (~70 points each, flat model);
  Hip-Hop most on 419–812 Hz (65, vs. 22 for 0–393 Hz); Classical on the lowest bands;
  Old-Time / Historic on the middle bands but not the top two. No single band matters for
  Electronic, and blanking makes Experimental *more* likely. The top band (7.4–11 kHz) matters
  least. Figure: `report/figures/occlusion_frequency.png`.
- Time (six 5 s pieces): blanking any 5 s costs only a few points, about equally anywhere in the
  clip, so the model uses the whole clip. Figure: `report/figures/occlusion_time.png`.
- Limits: one seed; few test songs for Blues (8), Spoken (12) and Country (18); genres the model
  barely recognises (Blues, Country, Soul-RnB: 1–2% confidence) can't show a drop; a silent stripe
  is an unnatural input; the middle bands hold both vocals and instruments, so this can't tell
  whether the model uses the voice.

## Recommendation demo

A local web page for trying the recommendation prototype (E4) by ear: pick a test song, listen
to it, and compare its 10 nearest songs under the GCN model's embeddings, the flat model's
embeddings and `features.csv`, side by side. It uses the same search and score as E4
(`recommend.py`), and also shows genre overlap@10 over the whole test split.

```bash
# needs data/results/e1_gcn_s0_embeddings.npz and/or e0_cnn_flat_embeddings.npz (from Drive's results/)
uv run --group demo python -m tiny_timbre.demo              # opens in the browser
uv run --group demo python -m tiny_timbre.demo --prefetch   # first cache the clips for the ★ demo songs
```

Clips play from `data/fma_medium/` if present; otherwise each one (~1 MB) is fetched on demand
from the public `fma_medium.zip` and cached in `data/demo_audio/`. After `--prefetch`, the ★ songs
(one per top-level genre) work offline. `--share` gives a temporary public link.

**Built by Claude Code (AI)** at the team's request, as a presentation aid. It is not part of
the graded method; see AI usage below.

## AI usage

| What | Tool | How it was used |
|---|---|---|
| `src/tiny_timbre/demo.py`, `tests/test_demo.py` (recommendation demo) | Claude Code | written entirely by the AI at Maddi's request; uses Miranda's `recommend.py` for the search and score |
| `src/tiny_timbre/probe.py`, `occlusion.py`, their tests, `notebooks/occlusion_colab.ipynb` (interpretability checks suggested in class) | Claude Code | suggested in class; the AI proposed the method details, wrote the code and drafted the README summary at Maddi's request |
| `src/tiny_timbre/gcn.py`, `tests/test_gcn.py` (FlatHead, from-scratch GCN layer and GCNHead) | Cursor (Grok) | helped write the bodies of Maddi's stubs at Ayesha's request; tests check PyG `GCNConv` and `gradcheck` |
| `src/tiny_timbre/baseline.py`, `tests/test_baseline.py`, `configs/e0_baseline.yaml` (E0 logistic regression on `features.csv`) | Cursor (Grok) | helped write at Ayesha's request; train-only scaler, `C` picked on validation |

_TODO: Miranda. Full notes are in `AI_LOG.md`._

## Repository layout

```
tiny-timbre/
├── pyproject.toml        # uv project; deps: torch, librosa, soundfile, pandas, scikit-learn, wandb, pyyaml, tqdm, matplotlib
│                         # dev deps: pytest, ipykernel, torch_geometric (only for checking our GCN); demo group: gradio
├── uv.lock
├── README.md             # how to get the data + reproduce every result
├── HYPOTHESES.md         # predictions, committed before each experiment runs
├── configs/              # default.yaml (data_dir) + one YAML per experiment
├── src/tiny_timbre/
│   ├── data.py           # tracks.csv loading, log-mel caching [Maddi]; Dataset + crops  [Miranda]
│   ├── baseline.py       # one-vs-rest logistic regression on features.csv         [Ayesha, with AI]
│   ├── encoder.py        # CNN: spectrogram -> 256-d audio vector                        [Maddi]
│   ├── labels.py         # label matrix Y from genres_all, ancestor check, genre filter  [Miranda]
│   ├── graph.py          # adjacency A from genres.csv, co-occurrence, normalized Â      [Miranda]
│   ├── gcn.py            # from-scratch GCN layer + GCN head; flat head            [Ayesha, with AI]
│   ├── model.py          # encoder + head wired together                                 [Maddi]
│   ├── train.py          # training loop, W&B logging, best epoch, test scoring          [Maddi]
│   ├── evaluate.py       # macro mAP, per-level mAP, hierarchy violations, audit list    [Miranda]
│   ├── recommend.py      # nearest-neighbour recommendations + genre overlap@k           [Miranda]
│   ├── analyze.py        # result tables, seed averages, over-smoothing, audit, figures  [Maddi]
│   ├── probe.py          # linear probe: features.csv read back from song vectors  [Maddi, with AI]
│   ├── occlusion.py      # blank spectrogram stripes, measure confidence lost      [Maddi, with AI]
│   └── demo.py           # web page for trying the recommendations by ear      [Claude Code, AI]
├── tests/
│   ├── test_data.py      # log-mel shapes, padding, resume, failed clips                 [Maddi]
│   ├── test_gcn.py       # matches PyG GCNConv, gradcheck                          [Ayesha, with AI]
│   ├── test_graph.py     # Â symmetric, eigenvalues in [-1, 1], every genre has a parent  [Miranda]
│   ├── test_labels.py    # parents included, no tags in the inputs                       [Miranda]
│   ├── test_encoder.py   # output shape, parameter count ≈ 0.39M                         [Maddi]
│   ├── test_recommend.py # neighbours and overlap@k on fake embeddings                   [Miranda]
│   ├── test_probe.py     # probe reads linear features, not noise                  [Maddi, with AI]
│   └── test_occlusion.py # only the blanked stripe changes; summary maths          [Maddi, with AI]
├── notebooks/            # Colab runners (train_colab, spectrograms, occlusion_colab) + figures; no logic here
├── data/                 # gitignored: raw MP3s, cached mels, checkpoints
└── report/               # report; figures/ and tables/ are made by notebooks/figures.ipynb
```

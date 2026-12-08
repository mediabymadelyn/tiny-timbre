# AI usage log

Short version of how AI was used on tiny-timbre. Prompts are quoted briefly, as typed (trimmed, typos
kept); full transcripts are kept locally by each member and are available on request.
The README's "AI usage" table summarizes the code files written by AI.

**Tools:** named in each section. Maddi used Claude Code (Anthropic), in VS Code, Nov 4 – Dec 3, 2026.
Ayesha used Cursor (Grok), Nov 12 – Nov 17, 2026.

---

## Maddi

### 1. Built entirely by Claude (not part of the graded method)

| Date | What | Prompt (short) |
|---|---|---|
| Nov 22 | **Recommendation demo** (`src/tiny_timbre/demo.py`, `tests/test_demo.py`): Gradio page comparing GCN, flat and features.csv recommendations; later added spectrograms, a genre filter, pink theme | "i want you to build that frontend … i will be very transparent about the fact that YOU built this because i dont think this is the backbone of the assignment" · "can we filter by genre as well … make the audio and the accents pink" |
| Dec 2 | **Public demo site** (`docs/`, `scripts/build_static_demo.py`): static GitHub Pages version of the demo; precomputes every recommendation with the same code, hosts the 415 ★-tour clips, states that as a limitation on the page. (A Hugging Face Space attempt, `space/`, was abandoned: it needed a paid plan.) | "can we make the demo public (so that it can be deployed on gh pages)? dont change anything about the page" · "can you build it with the 415 clips, and make it seperate from the one we made for in class … note that as a limitation" |
| Nov 23 | **Interpretability checks** (`probe.py`, `occlusion.py`, tests, `notebooks/occlusion_colab.ipynb`), suggested in class; Claude proposed the method details, wrote the code and the README summary | "in class it was reccomended that we add interpretability linear probe … what is the best course of action?" · "how do i add the linear probe and the frequency band occlusion?" |

### 2. Skeletons and templates Claude set up for us to fill in

| Date | What | Prompt (short) |
|---|---|---|
| Nov 4 | **Repo structure**: folders, empty module files and their one-line purposes, from the course's layout | "do not input any code/ write things that should not already be given, look at the structure, and set up the repository like this and make note of what each is for" |
| Nov 11 | **Switch from the knowledge-distillation plan to the GCN plan**: removed KD files, added empty `encoder.py` / `gcn.py` / `model.py` / `recommend.py` stubs and tests, the `HYPOTHESES.md` template, updated README and dependencies (PR #3) | "clean up the repo, and set up the things for hypothesis but leave it for me and teammates to write and fill in" |
| Nov 12 | **`train.py` skeleton**: function signatures and syntax fixed so I could write the bodies | "can u fix the syntax so i can fill the rest of this in on my own" |
| Nov 20 | **`analyze.py` / `tests/test_analyze.py` skeleton**: layout and formatting for us to fill in | "i start analyze.py and test, can you make sure the formatting is correct for both so we can fill it in accordingly" |
| Nov 23 | **Results skeleton in `HYPOTHESES.md`**: reorganized each experiment into Predictions → Result → Verdicts (prediction texts unchanged) | "can u fill in the results with the info (skeleton) and organize it so I can easily fill it in?" |

### 3. Code I started that Claude fixed or finished

| Date | What | Prompt (short) |
|---|---|---|
| Nov 9 | **Log-mel spectrogram cache** in `data.py` (+ test) and the Colab notebook to run it, from the spec I gave | "implement this: Spectrograms (CPU, once): MP3 → mono waveform at 22,050 Hz …" |
| Nov 11 | **Encoder**: I wrote `encoder.py` myself; Claude explained what goes in it and helped debug a failing test (indentation) | "what goes in the encoder idk what to do explain simply" · "says im missing required forward function but i have it" |
| Nov 13 | **Training loop**: Claude fixed my loop, added gradient-norm logging and the first config | "can you fix the loop for me and can you add an additional argument for calling grad_norms and make the config file" |
| Nov 13 | **Dataset** (`FMADataset.__getitem__`): Claude fixed syntax and plugged in Ayesha's `FlatHead` | "can you just plug the flathead() in for me and add the skeleton" · "can you just fix __getitem in the file, like do the syntax" |
| Nov 13 | **MLflow → Weights & Biases** across the code | "we all have wandb actually can we just change it across everything" |
| Nov 17 | **Wiring the rest of training**: GCN head, best-epoch checkpoint, test scoring, run configs, Colab training notebook (PR #13) | "i merged their prs can u help me with the rest of this" |


### 4. Writing, planning and studying (no code)

- **Verdicts (Nov 23, Nov 28):** Claude suggested roughly what each verdict should cover and filled in
  the objective Result sections; I wrote my own verdicts
- **Explanations and study help (throughout):** plain-language explanations of the math, the code
  and our results; a study pack and practice questions for the oral exam (`notes/`).
- **Git and Colab help (throughout):** commit/PR steps, Colab and Google Drive errors, W&B setup.

---

## Miranda

_TODO_

## Ayesha

**Tool:** Cursor (Grok). **Dates:** Nov 12 – Nov 17, 2026.

Maddi had left short stubs for `gcn.py`, `baseline.py`, and `tests/test_gcn.py`. Cursor helped me write the
bodies. The prompt column is a paraphrase of the task, not the raw chat text.

| Date | What | Prompt (short) |
|---|---|---|
| Nov 12 | **FlatHead** in `gcn.py`: `Linear(256 → 97)` logits, no sigmoid, plus the first tests. Pushed before the GCN so training could start | Add a flat multi-label head that maps the encoder's 256-d vector to 97 logits, and land that before the GCN |
| Nov 12–13 | **GCN layer and GCNHead** (`gcn.py`, `tests/test_gcn.py`): from-scratch graph conv, two layers `97 → 512 → 256`, scores `z = H x`. Tests match PyG `GCNConv` and pass `gradcheck` | Add a from-scratch GCN over the genre graph, same input and 97-logit output as the flat head, and test it against PyG |
| Nov 13–17 | **E0 logistic regression** (`baseline.py`, `tests/test_baseline.py`, `configs/e0_baseline.yaml`): 518 `features.csv` stats, scaler and `C` fit on train/val only; the E0 score recorded after the run | Add the E0 control: one-vs-rest logistic regression on `features.csv`, fit only on the training split, choose `C` on validation, and record the score |
| Nov 13 | **E0, E1, and E4 predictions** in `HYPOTHESES.md`, committed before those runs | Write my E0, E1, and E4 predictions into `HYPOTHESES.md` from the design doc, and commit them before the experiments run |

Separately, Cursor helped me with explanations of the math, the code, and the results.

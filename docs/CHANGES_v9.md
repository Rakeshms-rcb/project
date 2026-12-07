# v8 → v9

## Bugs found in v8 (and fixed)

| # | v8 behaviour | consequence | v9 |
|---|---|---|---|
| 1 | `downstream.py` attached a **randomly initialised** linear head to ResNet-18 and never trained it | accuracy ≈ chance; ΔA could not respond to leakage — the paper's headline experiment was meaningless | classifiers (logreg / MLP / 1-NN) are **trained** on train-split embeddings; sweeps over seeds with CIs (`downstream.py`) |
| 2 | `contamination.py` **overwrote test images on disk** in place | dataset corrupted; repeated sweeps stacked | injection **appends** rows under `images/injected/`; natural files untouched (test: hashes before == after) |
| 3 | injected image kept the *overwritten test row's* label | a leaked picture carried the wrong class | injected rows inherit the **source's label** |
| 4 | `audit.py` removed the **training-side** image as well | training data silently shrunk | strategies `drop_eval` (default) / `drop_train` / `regroup` / `drop_both` on **leak groups** |
| 5 | perceptual-hash search was a pure-Python O(n²) loop (~2.5·10⁹ iterations on CIFAR-10) | impractical | bit-packed popcount over blocks; verified identical to the loop (`tests/test_hashing.py`) |
| 6 | "FAISS vs exhaustive" used `IndexFlatIP` for both | no ANN was ever benchmarked | flat/HNSW/IVF/IVF-PQ with recall@k vs exact, build time, bytes (`scalability.py`) |
| 7 | a pair retrieved by only one model got **NaN** in the others; scores averaged over whoever retrieved it | same pair scored differently depending on retrieval luck | every pair is **cross-scored in every space**; "who retrieved it" kept separately (`retrieved_<m>`, Eq 11) |
| 8 | default τ = 0.97, unreachable for a two-of-three-model pair | audit flagged nothing by default | τ **calibrated on the validation split** (F1 or precision-constrained) |
| 9 | single-model agreement term was the constant 1 | shifted thresholds | single model scored on similarity alone |
| 10 | paper's five verification verdicts were never produced | "verification" was a score band | pixel-level verifier + 5 verdicts (below) |

Also noted: v8's percentile normalisation clips the top 5 % of similarities to 1.0, so the
heuristic evidence score **saturates** and cannot rank the strongest pairs against each other
(on the demo data its best F1 plateaus ≈ 0.7 where learned fusion reaches ≈ 0.9). The heuristic is
kept for paper fidelity and ablation.

## New methods

* **Learned, calibrated fusion** (`fusion.py`) — paper Eq 6 "weights from validation", done properly:
  `linear` (learns w_R, w_V, w_C), `logreg` (+CSLS, rank, support, hash distances), `gbm`. Output is a probability
  (ECE/Brier reported), fitted on val only.
* **Cross-scoring, flip test-time augmentation, CSLS hubness correction** (`retrieval.py`).
* **Real ANN indexes** — HNSW, IVF, IVF-PQ (`retrieval.build_index`).
* **Pixel-level verification** (`verification.py`) — flip × zoom × translation NCC, SSIM, ORB+RANSAC (large images),
  byte/pixel equality, label-conflict flag; thresholds calibrated from planted positives/observed negatives;
  uncertain band → `unresolved` for human review.
* **Leak groups + mitigation** (`mitigation.py`) — union-find components, transitive closure, 4 strategies.
* **Pixel-exact hashing** — catches re-encoded copies that file hashes miss.
* **Models** — DINOv2, ConvNeXt, SigLIP, and a weight-free handcrafted descriptor (`representations.py`).
* **Statistics** — bootstrap CIs (resampling by query), precision vs leak prevalence, recall by transform difficulty.
* **Datasets** — CIFAR-100, arbitrary ImageFolder datasets; val↔test leakage check.
* **Reporting** — self-contained HTML report; `paper_tables.py` writes Tables I–V (CSV + LaTeX) from measurements,
  replacing the paper's illustrative numbers.
* **One orchestrator** (`pipeline.py`) shared by CLI, server and tests; 21 tests.

## Server / console
`web/server.py` is rebuilt on `pipeline.run` with all v8 routes and response shapes kept; adds `/report`,
`/api/summary`, `/api/verified`, `/api/groups`. `web/index.html` is unchanged. It was **not exercised in a browser**
here; the API shapes it consumes are covered by `tests/test_pipeline_server.py`.

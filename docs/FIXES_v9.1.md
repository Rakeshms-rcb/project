# v9.1 bug-fix log

| # | Where | Problem | Fix |
|---|-------|---------|-----|
| 1 | `web/index.html` | `refreshLocalDatasets()` overwrote CIFAR-10/100 sizes with 0 when the dataset was not yet on disk, so the Scalability and Representations charts rendered `NaN` SVG attributes (console errors, blank charts) | keep built-in sizes unless the server reports the dataset as ready |
| 2 | `web/index.html` | Charts divided by 0 / took log10(0) for empty (COCO/ImageNet/Medical) profiles | guard `maxc`, drop zero-size and unsorted scalability points |
| 3 | `src/pipeline.py` | Cached demo dataset was reused regardless of `--demo-scale` / `--seed` (every run audited the first dataset ever generated) | store a config signature; regenerate on mismatch |
| 4 | `src/representations.py` | Feature cache keyed by `image_id` only; ids (`train_0000001`, `cal_val_000000`) repeat across datasets/seeds, so stale features of a *different image* were served | per-image file signature (path+size+mtime); `extend()` now replaces rows; result restricted to the manifest |
| 5 | `src/representations.py` | `DataLoader(num_workers=4)` used a class defined inside a function: not picklable, crashes on macOS/Windows | module-level `_ImageDataset` |
| 6 | `src/contamination.py`, `pipeline.py` | In folder mode, synthetic injected images were written *into the user's dataset folder* (fails on read-only data, pollutes it) | written under `<out>/injected_images` with absolute paths |
| 7 | `src/pipeline.py` | Evaluation pool used `int()` truncation, so the 20 % contamination level could silently vanish from the sweep | `ceil` |
| 8 | `src/pipeline.py` | `manifest.csv` offered by the server download route was never written to the output dir | written by `_save` |
| 9 | `src/retrieval.py` | IVF-PQ aborted when the index had fewer than 2^8 vectors | shrink code-book bits for tiny indexes |
| 10 | `web/server.py` | Uploaded `manual_*` datasets were passed to the pipeline as a dataset *name* (would try to download CIFAR) | resolved to the uploaded folder |
| 11 | `web/server.py` | `_clean()` string-replaced `NaN` inside serialised JSON (corrupted values containing "NaN", ignored Infinity) | recursive sanitiser |
| 12 | `src/paper_tables.py` | Table III silently dropped dinov2/convnext/siglip/handcrafted rows | include all models |
| 13 | `src/config.py` | Comment referenced non-existent `docs/DESIGN.md` | points to `docs/METHODS.md` |

Regression tests: `tests/test_regressions.py`.

## New in v9.1: real images in the console

The console used to draw synthetic placeholders and never read your files. It now serves the real
images on the server and shows what looks alike.

| Where | What |
|-------|------|
| `src/explorer.py` (new) | Real-file browser: manifest paging/filters/search, cached thumbnails, weight-free (handcrafted, flip-aware) similarity index, per-image neighbours and all-pairs listing |
| `web/server.py` | `GET /api/dataset/<key>/{images,thumb/<id>,original/<id>,similar/<id>,pairs,status}`, `POST /api/dataset/<key>/index`; verdicts from the last full audit are merged into pairs and neighbours |
| `web/index.html` | Dataset → **Image browser** shows the real uploaded images (search, split, class, "has a similar image", load more); click an image → **its similar images** from all splits (follow / back / show more); new **Similar images found** panel (all pairs side by side, threshold + scope); the Run button runs the real server pipeline for datasets that have real files |
| `src/dataset.py` | `prepare_folder` skips hidden / macOS metadata files (`._x.jpg`, `__MACOSX/`) that crashed feature extraction |
| `web/server.py` | upload moves the extracted folder instead of copying it (halves disk use for large ZIPs) |

Similarity in the explorer is a *visual* signal (copies, re-encodes, rescales, brightness; not heavy
rotation/crop, and it cannot tell a copy from two similar photos). The calibrated, pixel-verified
verdicts come from the full pipeline and appear on the pairs once it has run.
Tests: `tests/test_explorer.py`.

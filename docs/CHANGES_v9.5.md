# v9.5 - candidate pairs show raw originals next to the processed images

## Problem
* The **Candidate pairs** page did not show the audit's pairs. It was drawn from the console's built-in
  *simulation*: the "processed" pictures were procedural canvases generated in JavaScript, and the "raw" pictures were
  just the processed files again (`/api/dataset/<key>/thumb`). After a real run the page still showed made-up pairs.
* Nothing recorded which raw file each processed image came from (COCO / ImageNet were downscaled and the link was lost).

## Now
* **Real pairs.** `GET /api/audit/candidates` serves the natural candidate pairs of the last audit (paged, filters:
  flagged / confirmed / needs review / all, split, search) with the model similarities, agreement, score and the pixel
  verdict. They reload from `outputs/` after a server restart.
* **Raw + processed side by side.** Table: raw pair and processed pair per row. Inspector: large raw originals, the
  processed images the audit used, sizes, a plain-language relation ("Resized from 640x480 to 256x192", "Identical
  pixels"), per-model similarity, NCC/SSIM, verdict.
* **Raw is display-only.** The pipeline still reads only `file_path` (the processed files). `tests/test_raw_display.py`
  destroys every raw file and makes the raw resolver raise during a full run: the audit result is identical.
* **`raw_ref` manifest column** (`src/rawimages.py`): `file:<path>` (COCO/ImageNet/your `raw/` mirror),
  `cifar10:<split>:<i>`, `medmnist:<flag>:<size>:<split>:<i>`, `self` (file is the original), empty (none).
  Path references cannot leave the recorded raw root.
* Old prepared datasets: CIFAR is upgraded from the ids; COCO / ImageNet / MedMNIST are re-prepared once (same seed, same
  images; `raw/` untouched).
* The HTML report's verified-pair gallery also shows the raw original above the processed image.

## New / changed files
`src/rawimages.py`, `src/pairview.py` (new); `src/dataset.py`, `src/pipeline.py`, `src/contaminated.py`,
`src/report.py`, `web/server.py` (`/api/audit/candidates`, `/api/audit/pair`, `/api/audit/raw/<id>`,
`/api/dataset/<key>/raw/<id>`), `web/index.html` (Candidate pairs page), `tests/test_raw_display.py` (11 tests).
Suite: 70 passed.

## Not changed (known limits)
* The other console tabs (Overview, Threshold, Representations, ...) are still the illustrative simulation; the real numbers
  are in `/report` and `outputs/`.
* The real backbones and the CIFAR / COCO / MedMNIST downloads were not run in the build sandbox (no torch / network);
  raw resolution for them is covered by offline tests using fabricated ImageNet-style folders and CIFAR batch files.

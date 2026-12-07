# v9.2 - COCO, ImageNet and medical datasets

Three more built-in datasets next to CIFAR-10 / CIFAR-100, with the same procedure: pick one in
**Dataset -> Source** (or `--dataset <key>`), it is prepared once into `data/<key>/images` +
`manifest.csv`, then audited, browsed in the image explorer and reported like any other.

| Where | What |
|---|---|
| `src/dataset.py` | `prepare_coco`, `prepare_imagenet`, `prepare_medical`, `prepare_builtin` dispatcher, `SUBSET_DEFAULTS` |
| `src/pipeline.py` | dispatches through `prepare_builtin`; coco/imagenet/medical manifests are re-built when seed / val size / subset options change (only `images/` and `manifest.csv` are deleted, never `raw/`) |
| `src/explorer.py`, `web/server.py` | new keys in the explorer registry and `/api/datasets`; `/api/run/pipeline` accepts `max_classes`, `train_per_class`, `test_per_class`, `max_side`, `flag`, `size` |
| `web/index.html` | three new options, preview profiles, per-dataset "how it gets onto the server" hints |
| `scripts/*.py` | `--dataset coco|imagenet|medical` plus `--source --max-classes --train-per-class --test-per-class --max-side --medical-flag --medical-size` |
| `tests/test_new_datasets.py` | fake-data tests for all three preparers, subset caps, error messages, explorer/server keys |

Choices worth knowing

* **COCO is a detection dataset.** For classification each image gets the category with the largest annotated
  (non-crowd) area; unannotated images are skipped. Without `train2017` (18 GB, never downloaded
  automatically) the 5,000 val2017 images are split 70/30, which is not the official protocol.
* **ImageNet cannot be fetched automatically** (licence login), so the pipeline stops with instructions if
  `data/imagenet/raw` is missing. Class names are wnids (English names when all 1,000 classes are present).
* **Medical = MedMNIST PathMNIST** by default: it downloads like CIFAR, ships official splits, and the
  test tiles come from a different clinical centre. Any single-label MedMNIST set works via `--medical-flag`.
  MedMNIST images are small (64 px default) and image-level similarity cannot detect *patient-level* leakage.
* COCO/ImageNet are audited as downscaled, class-balanced subsets so a run stays tractable; raise the caps to
  audit more.
* The preview numbers in the console before a real run (nominal sizes, exact/near counts, accuracy) are
  placeholders like the CIFAR ones; a pipeline run replaces them.

Not verified here: downloads (COCO, MedMNIST), the official ImageNet archive path and real-backbone feature
extraction - the sandbox has no network/torch. The preparers, caching, explorer and server routes were
exercised with fake data.

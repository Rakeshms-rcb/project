# Dataset directory

Built-in benchmark data is created/downloaded here on first use.

Contents:
- `cifar10/`, `cifar100/`, `demo/`: created automatically on first use
- `coco/`: `raw/` (COCO 2017, `val2017` + annotations are downloaded for you; add `train2017/` and
  `annotations/instances_train2017.json` for the official split) and the prepared subset
- `imagenet/`: put ILSVRC-2012 in `raw/train/<wnid>/*.JPEG` and `raw/val/<wnid>/*.JPEG` (it cannot be
  downloaded automatically); the prepared subset is written next to it
- `medical/`: MedMNIST files in `raw/` (auto-downloaded) and the prepared PathMNIST images
- `uploads/` for datasets uploaded from the web console

Prepared subsets live in `<name>/images/` + `<name>/manifest.csv`; `raw/` is never modified.
Local folder datasets should use `train/<class>/`, optional `val/<class>/`, and `test/<class>/`.

Raw originals (display only, never audited): COCO/ImageNet keep them in `<n>/raw/`; for your own ImageFolder dataset add
`raw/train|val|test/<class>/<same name>.<any image ext>` next to `train/ val/ test/`. They are shown beside the processed
images on the Candidate pairs page.

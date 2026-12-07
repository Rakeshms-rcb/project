# v9.3 - see the original dataset before the audit, and every contaminated image after it

Two additions to the web console. Neither samples: every image is reachable.

## 1. Original raw dataset (before running)

**Dataset -> Original raw dataset** shows the real files, not placeholders.

* The browser now **keeps loading pages until every image is on screen** (1,000 per request, no
  "first 120" cap). The footer says "Showing all N matching images" when it is done.
  Filters (split / class / search / "has a similar image") work on the full set.
* The **Manifest** table no longer stops at 400 rows: "Show every row".
* Built-in datasets that are not on the server yet (CIFAR-10/100, COCO, ImageNet, medical, demo) used to show
  illustrative placeholder tiles. A banner now says so and offers **Download / prepare the real images**
  (`POST /api/dataset/<key>/prepare`, a background job). Nothing is injected or audited; afterwards every
  image is browsable and **Run pipeline** audits those same files. ImageNet still needs `data/imagenet/raw/`
  (licence) and says so if it is missing.
* Code: `pipeline.prepare_dataset(cfg)` is stage 1 of `run()` split out, so both paths prepare data identically.

## 2. Contaminated images (after running)

New page **Audit -> Contaminated images** (nav badge = number of confirmed contaminated images).

* **Images** view: one tile per contaminated image, both sides - the *evaluation* image (val/test, the one that
  leaks) and its *train source* - with verdict, class, number of copies, leak group, and what mitigation did
  (kept / removed / moved). **Pairs side by side** view: every pair, evaluation image next to its source,
  with NCC / SSIM / detector score.
* Click any image: all copies it leaks to, each with verdict and pixel evidence; follow them with Back.
* Scope: *Confirmed leaks* (detector + pixels agree, what mitigation acts on), *Needs review* (flagged,
  pixels inconclusive), *Every flagged pair*. Filters: split, role, class, id search.
* **All of them load** (pages of 1,000 are fetched until the total is reached). Nothing is capped.
* CSV downloads: `contaminated_images.csv`, `contaminated_pairs.csv` (also written to `outputs/` by the CLI).
* Survives a server restart: the page rebuilds from `outputs/` (`last_audit.json`, `verified.csv`, ...).
* Only *natural* images are listed. Planted (synthetic) leaks used to calibrate the detector are excluded.

| File | Change |
|---|---|
| `src/contaminated.py` | new: pair / image tables, scopes, save / reload |
| `src/pipeline.py` | `prepare_dataset()`; writes the two CSVs + `last_audit.json`; records `image_root` |
| `web/server.py` | `/api/dataset/<key>/prepare`, `/api/audit/contaminated`, `/api/audit/thumb|original/<id>`; images page cap 500 -> 2000 |
| `web/index.html` | raw-dataset banner + auto-load-all, new Contaminated images page and image inspector |
| `tests/test_contaminated.py` | new: completeness (no sampling), scopes, restart reload, endpoints, prepare-before-run |

Not changed: the HTML audit report (`/report`) still shows a ranked sample per verdict by design; the full list is on
the new page and in the CSVs.

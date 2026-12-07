# Paper ↔ code map

| Paper | Module | Notes |
|---|---|---|
| III-A Dataset & partitioning | `dataset.py` | CIFAR-10/100, folder, demo; labels never used for retrieval |
| III-B/C Preprocess, feature extraction (Eq 1) | `representations.py` | registry: resnet, vit, clip (+dinov2, convnext, siglip, handcrafted) |
| III-D Normalisation (Eq 2) | `representations.l2_normalize` | cosine == inner product |
| III-E/F Cross-split similarity, top-k (Eq 3-4) | `retrieval.build_candidates` | train index ← val/test queries; optional val←test |
| III-G ANN (FAISS) | `retrieval.build_index`, `scalability.py` | flat / HNSW / IVF / IVF-PQ, recall@k vs exact |
| III-H Exact / near-dup / semantic | `exact_duplicate.py`, `perceptual_hash.py`, `verification.py` | file + pixel + perceptual hashes; verdicts |
| III-I Metadata & labels | `verification.classify_pairs` | `annotation_conflict` = near-dup with different labels |
| III-J Threshold calibration (Eq 5) | `calibration.py` | exhaustive sweep, F1 / precision-constrained, bootstrap CIs |
| III-K Evidence fusion (Eq 6) | `evidence.py` (heuristic), `fusion.py` (learned) | |
| III-L Baselines / III-P Ablation | `pipeline.py` → `ablation.csv` | hashes, 3 singles, 3 pairs, triple × {heuristic, learned} |
| III-M Verification & cleaning | `verification.py`, `mitigation.py` | original vs audited manifest |
| III-N Controlled contamination (Eq 7) | `contamination.py`, `downstream.py` | non-destructive, label-consistent, graded difficulty |
| III-O Metrics (Eq 8-10) | `metrics.py`, `calibration.py` | + AUROC, AP, ECE, Brier |
| III-Q Scalability | `scalability.py` | |
| III-R Reporting | `report.py`, `paper_tables.py`, `summary.json` | |

## Protocol (what prevents the evaluation from fooling itself)

1. Inject a **calibration pool** into *val* and a **disjoint evaluation pool** into *test* (different source images).
2. Fit fusion weights and choose τ on val pairs **only**.
3. Report precision/recall/F1/AUROC/ECE on the test pool with query-level bootstrap CIs.
4. Run the real audit on **natural** pairs only; injected rows are excluded from verification, mitigation and the audited manifest.
5. Report precision at several leak prevalences — precision collapses at 1 % prevalence even when ROC looks perfect.

## Choosing options

* **Mitigation.** `drop_eval` makes reported numbers trustworthy without touching training; `regroup` keeps all data;
  `drop_train` keeps the benchmark's test set intact for comparability with published numbers.
* **Index.** flat is exact and fine to ~200k vectors; HNSW beyond that; IVF-PQ only when memory-bound (≈9× smaller index,
  recall@10 well below 1 — the pipeline compensates by cross-scoring candidates with exact vectors and using larger k).
* **Backbones.** CLIP/SigLIP catch semantic and colour-shifted copies; DINOv2 is strong on crops/geometry; the handcrafted
  descriptor is a cheap independent view and is robust to JPEG/brightness.

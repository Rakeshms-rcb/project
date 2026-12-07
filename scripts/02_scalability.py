#!/usr/bin/env python
"""FAISS index benchmark: exhaustive vs HNSW / IVF / IVF-PQ (paper Table IV).

Reports build time, query time, recall@k against the exact result, index size.
Use --embeddings to benchmark real vectors saved by a pipeline run."""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from src import scalability
from src.config import OUTPUT_DIR, SCALABILITY_SIZES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", type=int, default=list(SCALABILITY_SIZES))
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--queries", type=int, default=1000)
    ap.add_argument("--embeddings", help=".npz written by a pipeline run (features/<model>.npz)")
    a = ap.parse_args()
    mat = np.load(a.embeddings)["features"] if a.embeddings else None
    sizes = [s for s in a.sizes if mat is None or s + a.queries <= len(mat)]
    df = scalability.benchmark(sizes, a.dim if mat is None else mat.shape[1], n_queries=a.queries, mat=mat)
    df.to_csv(OUTPUT_DIR / "scalability.csv", index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

"""Self-contained HTML audit report (paper Sec III-R "Reporting and Reproducibility").

One file, no external assets: KPIs, detection tables, figures (matplotlib, inlined
as PNG) and a gallery of verified pairs with both images side by side.
"""
from __future__ import annotations

import base64
import html
import io
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from . import rawimages as RI


def _fig_b64(fig) -> str:
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=110, bbox_inches="tight"); plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _img_b64(path: Path, size: int = 112) -> str:
    im = Image.open(path).convert("RGB"); im = im.resize((size, size), Image.NEAREST)
    buf = io.BytesIO(); im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _table(df: pd.DataFrame, fmt=3, cls="") -> str:
    if df is None or df.empty:
        return "<p class=muted>not available</p>"
    d = df.copy()
    for c in d.select_dtypes("float").columns:
        d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.{fmt}f}")
    return d.to_html(index=False, classes=f"t {cls}", border=0, escape=True)


def _figures(res: Dict) -> Dict[str, str]:
    figs = {}
    c = res.get("threshold_curve")
    if isinstance(c, pd.DataFrame) and len(c):
        f, ax = plt.subplots(1, 2, figsize=(8.4, 3.2))
        ax[0].plot(c.recall, c.precision, lw=2); ax[0].set(xlabel="recall", ylabel="precision", title="Precision-recall (val)")
        ax[1].plot(c.threshold, c.f1, label="F1"); ax[1].plot(c.threshold, c.precision, ls="--", label="precision")
        ax[1].plot(c.threshold, c.recall, ls=":", label="recall"); ax[1].legend(); ax[1].set(xlabel="threshold", title="Threshold sweep")
        figs["pr"] = _fig_b64(f)
    r = res.get("reliability")
    if isinstance(r, pd.DataFrame) and len(r):
        f, ax = plt.subplots(figsize=(3.6, 3.2)); ax.plot([0, 1], [0, 1], "k:")
        ax.plot(r.mean_pred, r.frac_pos, "o-"); ax.set(xlabel="predicted probability", ylabel="observed leak rate", title="Reliability (test)")
        figs["rel"] = _fig_b64(f)
    p = res.get("precision_vs_prevalence")
    if isinstance(p, pd.DataFrame) and len(p):
        f, ax = plt.subplots(figsize=(4.2, 3.2)); ax.plot(100 * p.contamination, p.precision, "o-", label="precision")
        ax.plot(100 * p.contamination, p.recall, "s--", label="recall"); ax.set(xlabel="leak prevalence (% of test)", ylim=(0, 1.05), title="Precision depends on prevalence")
        ax.legend(); figs["prev"] = _fig_b64(f)
    s = res.get("sweep")
    if isinstance(s, pd.DataFrame) and len(s):
        f, ax = plt.subplots(figsize=(4.4, 3.2))
        for k, g in s.groupby("classifier"):
            ax.errorbar(100 * g.level, 100 * g.delta_mean, yerr=100 * g.delta_std.fillna(0), marker="o", label=k, capsize=3)
        ax.axhline(0, c="k", lw=.6); ax.set(xlabel="contamination (%)", ylabel="ΔA (accuracy points)", title="Accuracy inflation"); ax.legend()
        figs["sweep"] = _fig_b64(f)
    d = res.get("recall_by_difficulty")
    if isinstance(d, pd.DataFrame) and len(d):
        f, ax = plt.subplots(figsize=(3.8, 3.2)); ax.bar(d.difficulty, d.recall); ax.set(ylim=(0, 1.05), title="Recall by leak difficulty")
        figs["diff"] = _fig_b64(f)
    return figs


def _raw_b64(rs, ref: str, processed: Path, size: int = 112):
    """Raw original as a thumbnail for display next to the processed image, or None if unavailable."""
    if rs is None or RI.kind_of(ref) in ("none", "self"):
        return None
    im = rs.open(ref, processed)
    if im is None:
        return None
    im = im.convert("RGB"); im.thumbnail((size, size), Image.NEAREST if max(im.size) <= 64 else Image.LANCZOS)
    buf = io.BytesIO(); im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _gallery(v: pd.DataFrame, manifest: pd.DataFrame, root: Path, verdict: str, n: int, rs=None) -> str:
    paths = dict(zip(manifest.image_id, manifest.file_path)); cls = dict(zip(manifest.image_id, manifest.class_name))
    sp = dict(zip(manifest.image_id, manifest.split))
    refs = dict(zip(manifest.image_id, manifest["raw_ref"])) if "raw_ref" in manifest else {}
    sel = v[v.verdict == verdict].sort_values("score", ascending=False).head(n)
    if sel.empty:
        return "<p class=muted>none</p>"
    cards = []
    for r in sel.itertuples():
        try:
            a, b = _img_b64(root / paths[r.query_id]), _img_b64(root / paths[r.neighbor_id])
        except Exception:
            continue
        flag = " ⚠ label conflict" if getattr(r, "annotation_conflict", False) else ""
        ra = _raw_b64(rs, refs.get(r.query_id, ""), root / paths[r.query_id])
        rb = _raw_b64(rs, refs.get(r.neighbor_id, ""), root / paths[r.neighbor_id])
        raw = (f"<div class=lab>raw original</div><div class=pair><img src='data:image/png;base64,{ra}'>"
               f"<img src='data:image/png;base64,{rb}'></div><div class=lab>processed (audited)</div>") if ra and rb else ""
        cards.append(f"<div class=card>{raw}<div class=pair><img src='data:image/png;base64,{a}'><img src='data:image/png;base64,{b}'></div>"
                     f"<div class=cap>{html.escape(sp[r.query_id])} ↔ {html.escape(sp[r.neighbor_id])}{flag}<br>"
                     f"score {r.score:.3f} · NCC {r.ncc:.2f} · SSIM {r.ssim:.2f}<br>"
                     f"{html.escape(str(cls[r.query_id]))} / {html.escape(str(cls[r.neighbor_id]))}</div></div>")
    return "<div class=gal>" + "".join(cards) + "</div>"


CSS = """body{font:15px/1.5 system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#1b1f24}
h1{margin-bottom:.2rem}h2{margin-top:2.2rem;border-bottom:1px solid #d0d7de;padding-bottom:.3rem}
.kpis{display:flex;flex-wrap:wrap;gap:.8rem}.k{background:#f6f8fa;border:1px solid #d0d7de;border-radius:8px;padding:.7rem 1rem;min-width:140px}
.k b{display:block;font-size:1.5rem}.muted{color:#6a737d}table.t{border-collapse:collapse;font-size:13px;margin:.5rem 0}
.t th,.t td{padding:.3rem .7rem;border-bottom:1px solid #e1e4e8;text-align:right}.t th:first-child,.t td:first-child{text-align:left}
.figs{display:flex;flex-wrap:wrap;gap:1rem;align-items:flex-start}.figs img{max-width:100%}
.gal{display:flex;flex-wrap:wrap;gap:.8rem}.card{border:1px solid #d0d7de;border-radius:8px;padding:.5rem;font-size:12px;width:250px}
.lab{font-size:10px;text-transform:uppercase;letter-spacing:.05em;color:#6a737d;margin:.2rem 0}.pair img{width:112px;height:112px;image-rendering:pixelated;margin-right:4px}.cap{margin-top:.3rem;color:#444}
.note{background:#fff8c5;border:1px solid #d4a72c;padding:.6rem .9rem;border-radius:6px}"""


def build_report(res: Dict, image_root: Path, out_path: Path) -> Path:
    cfg, det = res["config"], res.get("detection", {})
    best = det.get("learned") or det.get("heuristic") or {}
    vc, mit = res.get("verdict_counts", {}), res.get("mitigation", {})
    figs = _figures(res)
    rs = RI.RawResolver(Path(res["data_dir"]), image_root) if res.get("data_dir") else None   # display only
    kp = [("Natural pairs flagged", len(res.get("flagged", []))),
          ("Confirmed duplicates", vc.get("confirmed_duplicate", 0)),
          ("Confirmed near-duplicates", vc.get("confirmed_near_duplicate", 0)),
          ("Semantic only", vc.get("semantic_similarity", 0)), ("Unresolved (review)", vc.get("unresolved", 0)),
          ("Leak groups", mit.get("leak_groups", 0)), ("Images removed/moved", f"{mit.get('removed', 0)}/{mit.get('moved', 0)}")]
    if best:
        kp += [("Held-out F1", f"{best['f1']:.3f}"), ("Threshold τ", f"{best['threshold']:.3f}")]
    ci = res.get("ci")
    ci_txt = "" if not ci else " 95% CI — " + ", ".join(f"{k} [{v[0]:.3f}, {v[1]:.3f}]" for k, v in ci.items())
    parts = [f"<!doctype html><meta charset=utf-8><title>LeakGuard audit</title><style>{CSS}</style>",
             f"<h1>LeakGuard AI — audit report</h1><p class=muted>dataset <b>{html.escape(str(cfg.get('dataset')))}</b>"
             f"{' (demo, surrogate backbones)' if cfg.get('demo') else ''} · models {', '.join(cfg.get('models', []))} · "
             f"fusion {cfg.get('fusion')} · mitigation {cfg.get('mitigation')}</p>",
             "<div class=kpis>" + "".join(f"<div class=k><b>{v}</b>{html.escape(k)}</div>" for k, v in kp) + "</div>"]
    if cfg.get("demo"):
        parts.append("<p class=note>Demo mode uses pixel-based <i>surrogate</i> embeddings, not pretrained ResNet/ViT/CLIP. "
                     "Numbers demonstrate the pipeline, not the models.</p>")
    parts.append("<h2>Detection performance (held-out test pool)</h2>"
                 f"<p class=muted>Operating point calibrated on the validation split only.{ci_txt}</p>")
    parts.append(_table(res.get("ablation")))
    parts.append("<div class=figs>" + "".join(f"<img src='data:image/png;base64,{figs[k]}'>" for k in ("pr", "rel", "prev", "diff") if k in figs) + "</div>")
    if "natural_leak_recall" in res:
        n = res["natural_leak_recall"]; parts.append(f"<p>Natural leaks planted in the demo data: <b>{n['confirmed']}/{n['planted']}</b> recovered by the audit.</p>")
    if isinstance(res.get("learned_weights"), pd.DataFrame):
        parts += ["<h2>Learned fusion weights (paper Eq. 6)</h2>", _table(res["learned_weights"])]
    parts += ["<h2>Mitigation</h2>", f"<pre>{html.escape(str(mit))}</pre>"]
    if "sweep" in res:
        parts += ["<h2>Impact on downstream accuracy</h2>", f"<p class=muted>Backbone: {res.get('classifier_backbone')}. ΔA = A<sub>leaked</sub> − A<sub>clean</sub>; classifiers trained on the training split.</p>",
                  "<div class=figs>" + (f"<img src='data:image/png;base64,{figs['sweep']}'>" if "sweep" in figs else "") + "</div>",
                  _table(res["sweep"]), "<h3>Original vs audited test set (real data)</h3>", _table(res.get("original_vs_audited"))]
    parts.append("<h2>Verified pairs</h2>")
    v, man = res.get("verified", pd.DataFrame()), res["manifest"]
    if len(v):
        for verdict, n in (("confirmed_duplicate", 12), ("confirmed_near_duplicate", 24), ("unresolved", 12), ("semantic_similarity", 12)):
            parts += [f"<h3>{verdict.replace('_', ' ')}</h3>", _gallery(v[v.stage == "flagged"] if verdict != "semantic_similarity" else v, man, image_root, verdict, n, rs)]
    t = res.get("timings_s", {})
    parts += ["<h2>Reproducibility</h2>", f"<pre>{html.escape(str({k: v for k, v in cfg.items() if k != 'extra'}))}\n\ntimings (s): {t}\nverification thresholds: {res.get('verification_thresholds')}</pre>",
              "<p class=muted>Natural pairs that are not planted are scored as negatives during detection evaluation, so reported precision is conservative.</p>"]
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path

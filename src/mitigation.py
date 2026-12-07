"""Leak groups and dataset mitigation (paper Sec III-M, "removed or regrouped").

Confirmed pairs form a graph; each connected component is a *leak group* (one
picture and all its copies). Components matter: removing pairwise loses
transitivity (A~B, B~C ⇒ A~C) and double-counts a picture copied many times.

A group's *home* split is the highest-priority split it touches
(train > val > test). Strategies:

  drop_eval   delete group members that sit in a lower-priority split (default;
              the held-out numbers become trustworthy, train untouched)
  drop_train  delete the home-split members instead (keeps eval set intact,
              shrinks training data)
  regroup     move lower-priority members into the home split (no data lost,
              eval set shrinks, train grows)
  drop_both   delete every member of every cross-split group (v8 behaviour;
              most conservative, loses the most data)
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import pandas as pd

PRIORITY = {"train": 0, "val": 1, "test": 2}


class _UF:
    def __init__(self): self.p = {}
    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x
    def union(self, a, b): self.p[self.find(a)] = self.find(b)


def leak_groups(confirmed: pd.DataFrame, manifest: pd.DataFrame,
                a_col="query_id", b_col="neighbor_id") -> pd.DataFrame:
    uf = _UF()
    for a, b in zip(confirmed[a_col], confirmed[b_col]):
        uf.union(a, b)
    split = dict(zip(manifest["image_id"], manifest["split"]))
    groups: Dict[str, List[str]] = {}
    for x in list(uf.p):
        groups.setdefault(uf.find(x), []).append(x)
    rows = []
    for gid, mem in enumerate(groups.values()):
        sp = sorted({split[m] for m in mem}, key=PRIORITY.get)
        rows.append(dict(group_id=gid, size=len(mem), splits="+".join(sp),
                         cross_split=len(sp) > 1, home_split=sp[0], members=mem))
    return pd.DataFrame(rows, columns=["group_id", "size", "splits", "cross_split", "home_split", "members"])


def apply_mitigation(manifest: pd.DataFrame, groups: pd.DataFrame,
                     strategy: str = "drop_eval") -> Tuple[pd.DataFrame, dict]:
    if strategy not in ("drop_eval", "drop_train", "regroup", "drop_both"):
        raise ValueError(strategy)
    m = manifest.copy()
    m["audit_action"] = "kept"
    idx = {i: n for n, i in enumerate(m["image_id"])}
    cross = groups[groups["cross_split"]] if len(groups) else groups
    for _, g in cross.iterrows():
        for mem in g["members"]:
            n = idx[mem]; sp = m.at[m.index[n], "split"]
            if strategy == "drop_both":
                m.at[m.index[n], "audit_action"] = "removed"
            elif strategy == "drop_eval" and sp != g["home_split"]:
                m.at[m.index[n], "audit_action"] = "removed"
            elif strategy == "drop_train" and sp == g["home_split"]:
                m.at[m.index[n], "audit_action"] = "removed"
            elif strategy == "regroup" and sp != g["home_split"]:
                m.at[m.index[n], "audit_action"] = "moved"
                m.at[m.index[n], "split"] = g["home_split"]
    audited = m[m["audit_action"] != "removed"].reset_index(drop=True)
    summ = dict(strategy=strategy, leak_groups=int(len(cross)),
                images_in_leak_groups=int(cross["size"].sum()) if len(cross) else 0,
                removed=int((m["audit_action"] == "removed").sum()),
                moved=int((m["audit_action"] == "moved").sum()),
                before={k: int((manifest.split == k).sum()) for k in PRIORITY},
                after={k: int((audited.split == k).sum()) for k in PRIORITY})
    return audited, summ

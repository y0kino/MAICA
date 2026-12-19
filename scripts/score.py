#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate MAICA-Free and MAICA-MLP on a JSONL file of seven-arm records.

Usage:
    python scripts/score.py --data data/arms.jsonl --out results.json [--folds 5]

Input record format (one per line):
    {"qid": ..., "lang": ..., "gold": "B",
     "arms": {"A0": {"answer": "A", "p_vec": {...}}, ..., "A6": {...}}}
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from maica.scorer import feats, free_score, cv_scores, folds_by, curve, auroc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    rows = [r for r in rows if not r.get("err") and "A0" in r.get("arms", {})]
    X, y, info = feats(rows)
    strata = np.array(["%s|%d" % (r.get("lang", ""), int(y[i])) for i, r in enumerate(rows)])
    folds = folds_by(strata, k=a.folds)
    sc_free = free_score(info["ag5"], info["pos"], info["wrd"], info["msp"])
    sc_mlp = cv_scores(X, y, folds)
    out = {"n": len(rows), "a0_acc": float(y.mean()), "results": {}}
    for name, sc in [("MAICA-Free", sc_free), ("MAICA-MLP", sc_mlp)]:
        cv = curve(y, sc)
        out["results"][name] = {"mean_sel": float(cv.mean()), "auroc": auroc(y, sc),
                                "curve": cv.tolist()}
        print("%-12s sel@=%.4f auroc=%.4f  curve=%s" % (
            name, cv.mean(), auroc(y, sc), " ".join("%.3f" % v for v in cv)))
    if a.out:
        json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()

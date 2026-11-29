"""Discrimination (AUROC), calibration (ECE, Brier) and early warning for calibration.py logs."""
import glob
import json
import sys

import numpy as np


def auroc(score, label):
    score, label = np.asarray(score, float), np.asarray(label, int)
    pos, neg = score[label == 1], score[label == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    allv = np.concatenate([pos, neg])[order]
    # average ranks for ties
    i = 0
    r = np.empty(len(allv))
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        r[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    ranks[order] = r
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def ece(p, y, bins=10):
    p, y = np.asarray(p, float), np.asarray(y, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    tot = 0.0
    rows = []
    for b in range(bins):
        m = idx == b
        if m.any():
            tot += m.mean() * abs(p[m].mean() - y[m].mean())
            rows.append((round(edges[b], 1), int(m.sum()), round(p[m].mean(), 3), round(y[m].mean(), 3)))
    return tot, rows


def summarise(pattern):
    log = []
    for f in sorted(glob.glob(pattern)):
        log += json.load(open(f))["log"]
    L = np.array(log, float)
    ps, ph, ys, yh = L[:, 0], L[:, 1], L[:, 2], L[:, 3]
    e_s, rows_s = ece(ps, ys)
    e_h, rows_h = ece(ph, yh)
    hz = yh == 1
    out = dict(
        steps=len(L), surprise_rate=round(ys.mean(), 4), hazard_rate=round(yh.mean(), 4),
        auroc_surprise=round(auroc(ps, ys), 3), auroc_hazard=round(auroc(ph, yh), 3),
        ece_surprise=round(e_s, 4), ece_hazard=round(e_h, 4),
        brier_surprise=round(float(((ps - ys) ** 2).mean()), 4), brier_hazard=round(float(((ph - yh) ** 2).mean()), 4),
        hazards=int(hz.sum()), hazards_flagged=round(float((ph[hz] > 0).mean()), 3) if hz.any() else None,
        surprises_flagged=round(float((ps[ys == 1] > 0).mean()), 3),
        false_alarm_rate_hazard=round(float((ph[~hz] > 0).mean()), 3),
    )
    return out, rows_s, rows_h


if __name__ == "__main__":
    for pat in sys.argv[1:]:
        out, rs, rh = summarise(pat)
        print(pat, json.dumps(out))
        print("  surprise reliability (bin, n, mean predicted, actual):", rs)
        print("  hazard   reliability (bin, n, mean predicted, actual):", rh)

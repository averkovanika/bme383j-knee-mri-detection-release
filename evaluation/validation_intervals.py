#!/usr/bin/env python3
"""Table 4: paired fold-2 differences in macro ROC-AUC with 95% report-group bootstrap intervals."""
import os, sys
import numpy as np, pandas as pd
LAB = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA", "PF OA", "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]
ENC = ["resnet18", "dinov2s", "dinov3s"]; NAME = {"resnet18": "ResNet-18", "dinov2s": "DINOv2-S", "dinov3s": "DINOv3-S"}
LABELS = {"target": "Averaged labels", "jev_hybrid": "JEV labels"}

# ---- weighted AUC and report-group bootstrap ----
def auc_w(y, s, W):
    o = np.argsort(s, kind="mergesort"); s, y, W = s[o], y[o], W[:, o]
    start = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
    gp = np.add.reduceat(W * y, start, axis=1); gn = np.add.reduceat(W * (1 - y), start, axis=1)
    below = np.cumsum(gn, axis=1) - gn; P, N = gp.sum(1), gn.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"): return (gp * (below + 0.5 * gn)).sum(1) / (P * N)
def macro_w(Y, P_, W): return np.nanmean(np.stack([auc_w(Y[:, j], P_[:, j], W) for j in range(Y.shape[1])], 1), axis=1)
def boot_weights(groups, B=1000, seed=0):
    u, inv = np.unique(groups, return_inverse=True); rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.choice(len(u), len(u)), minlength=len(u))[inv] for _ in range(B)]).astype(float)

def table4(labels, preds):
    """labels: fold-2 studies with 'group' and label columns; preds: {(arm, enc): predictions}, arm X (partial), F (frozen), HO."""
    ids = np.array(sorted(labels.index)); groups = labels.loc[ids, "group"].to_numpy()
    W = boot_weights(groups); one = np.ones((1, len(ids)))
    P = {k: v.loc[ids, LAB].to_numpy(float) for k, v in preds.items()}
    comps = [(f"Partial fine-tuning − frozen", NAME[e], ("X", e), ("F", e)) for e in ENC]
    comps += [(f"DINO − ResNet-18, {'frozen' if arm == 'F' else 'partial'}", NAME[d], (arm, d), (arm, "resnet18")) for arm in ("F", "X") for d in ("dinov2s", "dinov3s")]
    comps += [("Learned detector − Hotelling", NAME[e], ("F", e), ("HO", e)) for e in ENC]
    rows = []
    for comp, det, a, b in comps:
        r = {"comparison": comp, "detector": det}
        for w, nm in LABELS.items():
            v = labels.loc[ids, [f"{w}__{q}" for q in LAB]].to_numpy(float); assert not np.isnan(v).any(); Y = (v >= 0.5).astype(int)
            d = macro_w(Y, P[a], W) - macro_w(Y, P[b], W); pt = float(macro_w(Y, P[a], one)[0] - macro_w(Y, P[b], one)[0])
            r[nm] = pt; r[nm + " 2.5%"] = float(np.percentile(d, 2.5)); r[nm + " 97.5%"] = float(np.percentile(d, 97.5))
        rows.append(r)
    return pd.DataFrame(rows)

if __name__ == "__main__":
    K = os.environ["KNEE_ROOT"]; HO = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else "table4_validation_intervals.csv"
    L = pd.read_csv(f"{K}/data_cache/labels_12_v2.csv", dtype={"StudyInstanceUID": str}).set_index("StudyInstanceUID")
    L = L[L.fold == 2].rename(columns={"report_group": "group"}); assert len(L) == 904
    rd = lambda f: pd.read_csv(f, dtype={"StudyInstanceUID": str}).set_index("StudyInstanceUID")
    preds = {}
    for e in ENC:
        preds[("X", e)] = rd(f"{K}/runs/partial_{e}_fold2/val_predictions_fold2.csv")
        preds[("F", e)] = rd(f"{K}/runs/frozen/heads_{e}_224/val_predictions_fold2.csv")
        preds[("HO", e)] = rd(f"{HO}/ho_fold2_scores_{e}.csv")
    for k, v in preds.items(): assert v.index.is_unique and set(L.index) <= set(v.index), k
    df = table4(L, preds); df.to_csv(out, index=False)
    fmt = lambda r, nm: f"{r[nm]:+.3f} [{r[nm + ' 2.5%']:.3f}, {r[nm + ' 97.5%']:.3f}]"
    for _, r in df.iterrows(): print(f"{r['comparison']:32s} {r['detector']:9s} {fmt(r, 'Averaged labels'):28s} {fmt(r, 'JEV labels')}")

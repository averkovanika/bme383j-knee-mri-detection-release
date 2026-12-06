#!/usr/bin/env python3
"""Fit the fold-2 Hotelling observers on the frozen-encoder features."""
import glob, json, os, sys
import numpy as np, pandas as pd
from sklearn.covariance import LedoitWolf

K = os.environ["KNEE_ROOT"]; D = f"{K}/data_cache"; R = f"{K}/runs/frozen"; KAG, ANA = sys.argv[1], sys.argv[2]
for d_ in (KAG, ANA): os.makedirs(d_, exist_ok=True)
LAB = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA", "PF OA",
       "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]
ENC = ["resnet18", "dinov2s", "dinov3s"]; ARCH = {"resnet18": "resnet18.tv_in1k", "dinov2s": "vit_small_patch14_dinov2.lvd142m", "dinov3s": "vit_small_patch16_dinov3.lvd1689m"}
COND_MAX = 1e8; HELDOUT = 2

# ---------------- studies, folds and training labels (same order as the feature arrays) ----------------
M = np.load(f"{R}/windows_meta.npz", allow_pickle=True)
studies = [str(s) for s in M["studies"]]; N = len(studies); valid = M["valid"].astype(bool); n_cand = M["n"].astype(int)
L = pd.read_csv(f"{D}/labels_12_v2.csv", dtype={"StudyInstanceUID": str}).set_index("StudyInstanceUID")
assert set(L.index) == set(studies) and N == 4407, "study set differs from the feature cache"
idx = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{D}/index_p*.csv"))], ignore_index=True); idx["StudyInstanceUID"] = idx.StudyInstanceUID.astype(str)
loc = {r.StudyInstanceUID: (r.shard, int(r.row)) for r in idx.itertuples()}
assert sorted(L.index, key=lambda s: loc[s]) == studies, "row order differs from training/train_frozen.py"
L = L.loc[studies]
def label_matrix(prefix):
    m = L[[f"{prefix}__{c}" for c in LAB]].to_numpy(np.float64)
    for fb in ("target", "st_prob"): m = np.where(np.isnan(m), L[[f"{fb}__{c}" for c in LAB]].to_numpy(np.float64), m)
    return m
Yj = label_matrix("jev_hybrid"); assert not np.isnan(Yj).any()
Ybin = (Yj >= 0.5).astype(int)
fold = L.fold.to_numpy().astype(int); assert set(np.unique(fold)) == {-2, -1, 0, 1, 2, 3, 4}
mask = valid.copy(); fb = ~mask.any(1)
for i in np.flatnonzero(fb): mask[i, :n_cand[i]] = True

log = {"heldout_fold": HELDOUT, "fits": []}
tr = np.flatnonzero((fold >= 0) & (fold != HELDOUT)); te = np.flatnonzero(fold == HELDOUT)
assert len(np.intersect1d(tr, te)) == 0 and not np.isin(fold[tr], [-1, -2]).any()
for e in ENC:
    Fm = np.load(f"{R}/feat_{e}_224_ref.npy", mmap_mode="r"); assert Fm.shape[:3] == (N, mask.shape[1], 2), Fm.shape
    d = Fm.shape[3]; X = np.zeros((N, d))
    for a in range(0, N, 256):                                   # mean over valid groups and both views, in float64
        f = np.asarray(Fm[a:a + 256], dtype=np.float64); m = mask[a:a + 256].astype(np.float64)
        X[a:a + 256] = (f * m[:, :, None, None]).sum((1, 2)) / (2 * m.sum(1))[:, None]
    assert np.isfinite(X).all()
    W = np.zeros((12, d))   # per finding: w = S^-1 (mean_pos - mean_neg), S = mean class covariance (Ledoit-Wolf if cond(S) > 1e8)
    for j, q in enumerate(LAB):
        y = Ybin[tr, j]; X1, X0 = X[tr][y == 1], X[tr][y == 0]
        K1, K0 = np.cov(X1, rowvar=False), np.cov(X0, rowvar=False); S = 0.5 * (K0 + K1)
        c = float(np.linalg.cond(S)); shrunk = c > COND_MAX
        if shrunk:
            l1, l0 = LedoitWolf().fit(X1), LedoitWolf().fit(X0)
            S = 0.5 * (l0.covariance_ + l1.covariance_)
        W[j] = np.linalg.solve(S, X1.mean(0) - X0.mean(0))
        log["fits"].append({"encoder": e, "finding": q, "n_fit": int(len(tr)), "n_pos": int(y.sum()), "dim": int(d), "cond_S": c, "ledoit_wolf": bool(shrunk)})
    t_tr = np.stack([X[tr] @ W[j] for j in range(12)], 1); c0, s0 = t_tr.mean(0), t_tr.std(0)   # Kaggle: p = 0.5 + arctan((t - c) / s) / pi
    np.savez(f"{KAG}/ho_template_{e}_fold2.npz", W=W, c=c0, s=s0, lab=np.array(LAB), encoder=np.array(e), arch=np.array(ARCH[e]), fold=np.array(2),
             rule=np.array("t = W @ mean(features over valid windows x 2 views); p = 0.5 + arctan((t - c) / s) / pi; fitted on folds 0,1,3,4"))
    T_te = np.stack([X[te] @ W[j] for j in range(12)], 1); assert np.isfinite(T_te).all()
    pd.DataFrame({"StudyInstanceUID": [studies[i] for i in te], **{q: T_te[:, j] for j, q in enumerate(LAB)}}).to_csv(f"{ANA}/ho_fold2_scores_{e}.csv", index=False)
    del Fm
log["n_fits_shrunk"] = int(sum(f["ledoit_wolf"] for f in log["fits"]))
json.dump(log, open(f"{ANA}/fit_hotelling_log.json", "w"), indent=1); print("fits shrunk:", log["n_fits_shrunk"], "of", len(log["fits"]))

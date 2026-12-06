#!/usr/bin/env python3
"""Extract frozen-encoder features and train the fold-2 prediction heads."""
import os, json, time, glob, math, hashlib, random
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, timm
from sklearn.metrics import roc_auc_score
T0 = time.time()
P = os.environ["KNEE_ROOT"]; D = f"{P}/data_cache"; OUT = f"{P}/runs/frozen"; os.makedirs(OUT, exist_ok=True); dev = "cuda"
LAB = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA", "PF OA", "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
ENC = {"resnet18": "resnet18.tv_in1k", "dinov2s": "vit_small_patch14_dinov2.lvd142m", "dinov3s": "vit_small_patch16_dinov3.lvd1689m"}
W, SAG_END = 63, 32
def log(*a): print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)
# ---------------- data ----------------
idx = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{D}/index_p*.csv"))], ignore_index=True); idx["StudyInstanceUID"] = idx.StudyInstanceUID.astype(str)
L = pd.read_csv(f"{D}/labels_12_v2.csv", dtype={"StudyInstanceUID": str}).set_index("StudyInstanceUID")
loc = {r.StudyInstanceUID: (r.shard, int(r.row)) for r in idx.itertuples()}
assert set(L.index) <= set(loc), "labelled study missing from cache"
studies = sorted(L.index, key=lambda s: loc[s]); N = len(studies)
L = L.loc[studies]                                                        # row order = feature order
def label_matrix(prefix):
    m = L[[f"{prefix}__{c}" for c in LAB]].to_numpy(np.float32)
    for fb in ("target", "st_prob"): m = np.where(np.isnan(m), L[[f"{fb}__{c}" for c in LAB]].to_numpy(np.float32), m)
    return m
Y = label_matrix("jev_hybrid"); assert not np.isnan(Y).any()
fold = L.fold.to_numpy(); assert set(np.unique(fold)) == {-2, -1, 0, 1, 2, 3, 4}
assert not L.loc[L.fold >= 0, "shares_report_with_dev"].astype(bool).any()     # dev-linked duplicates are fold -2, never trained on
# per study: candidate group centres, whether all three slices are valid, and the 42 evenly spaced positions (as in training)
META = {"n": np.zeros(N, np.int16), "valid": np.zeros((N, W), bool), "k42": np.zeros((N, 42), np.int16)}
def study_windows(vol, m):
    v = np.where(m)[0]
    if len(v) < 3: v = np.arange(3)
    lo, hi = int(v.min()), int(v.max()); cs = list(range(lo + 1, hi)) or [max(1, min((lo + hi) // 2, 62))]
    return cs[:W], [bool(m[c - 1] and m[c] and m[c + 1]) for c in cs[:W]]
# ---------------- encoders ----------------
PRETRAINED_SHA256 = {"resnet18": "694f673df6520a3158624e8a89af086f59923ee4cd7436fe5bc3bc71d295ad81",      # pretrained weights used
                     "dinov2s": "04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081",       # for the report
                     "dinov3s": "2a1ec16ae28ffa07bc0ead0241ee7df9fc26451fe6f9f839b7b3afa0a906b040"}
def check_pretrained(name):
    files = glob.glob(f"{os.environ['HF_HOME']}/hub/models--timm--{ENC[name]}/snapshots/*/model.safetensors")
    shas = {hashlib.sha256(open(f, "rb").read()).hexdigest() for f in files}
    assert PRETRAINED_SHA256[name] in shas, f"pretrained weights for {ENC[name]} differ from the reported runs: {shas}"
def make_encoder(name, res):
    check_pretrained(name)
    kw = dict(pretrained=True, num_classes=0)
    if name != "resnet18": kw.update(img_size=res, global_pool="token")           # DINO: class-token features
    return timm.create_model(ENC[name], **kw).eval().to(dev)
@torch.no_grad()
def encode(model, x, res, chunk=256):
    out = []
    for i in range(0, len(x), chunk):
        xb = x[i:i + chunk]
        if xb.shape[-1] != res: xb = F.interpolate(xb, size=(res, res), mode="bilinear", align_corners=False, antialias=True)
        with torch.autocast("cuda", dtype=torch.bfloat16): out.append(model((xb - MEAN) / STD).float())
    return torch.cat(out)
def extraction_pass(names, res=224):
    """Encode the whole cache once; writes one float16 array (N, W, 2 views, d) per encoder."""
    done_flag = f"{OUT}/features.done"
    if os.path.exists(done_flag): log("features already done"); return
    models = {name: make_encoder(name, res) for name in names}; mm = {}
    for name in names:
        mm[name] = np.lib.format.open_memmap(f"{OUT}/feat_{name}_{res}_ref.npy", mode="w+", dtype=np.float16, shape=(N, W, 2, models[name].num_features))
    sh_cache = {}
    for i, sid in enumerate(studies):
        if i % 500 == 0: log(f"features: {i}/{N}")
        s, r = loc[sid]
        if s not in sh_cache: sh_cache.clear(); sh_cache[s] = (np.load(f"{D}/stacks_{s}.npy", mmap_mode="r"), np.load(f"{D}/masks_{s}.npy"))
        X, MK = sh_cache[s]; vol = np.asarray(X[r]); m = MK[r].astype(bool) & (vol.reshape(64, -1).max(1) > 0)
        cs, val = study_windows(vol, m)
        META["n"][i] = len(cs); META["valid"][i, :len(cs)] = val
        META["k42"][i] = np.array([j for j in np.linspace(0, len(cs) - 1, 42).round().astype(int)])
        tri = torch.from_numpy(np.stack([vol[c - 1:c + 2] for c in cs]).astype(np.float32) / 255.0).to(dev)      # (n,3,336,336)
        mir = torch.stack([tri[j].flip(0) if c < SAG_END else tri[j].flip(-1) for j, c in enumerate(cs)])     # anatomical mirror
        for name in names:
            f = encode(models[name], torch.cat([tri, mir]), res)
            n = len(cs); mm[name][i, :n, 0] = f[:n].cpu().numpy().astype(np.float16); mm[name][i, :n, 1] = f[n:].cpu().numpy().astype(np.float16)
    for k in mm: mm[k].flush()
    np.savez(f"{OUT}/windows_meta.npz", studies=np.array(studies), **META)
    open(done_flag, "w").write("ok"); log("features done")
# ---------------- heads ----------------
class Head(nn.Module):     # per-abnormality attention pooling + linear classifiers (same head as at inference)
    def __init__(self, d, n=12):
        super().__init__(); self.norm = nn.LayerNorm(d)
        self.att = nn.Sequential(nn.Linear(d, 256), nn.Tanh(), nn.Dropout(0.2), nn.Linear(256, n))
        self.clsW = nn.Parameter(torch.zeros(n, d)); self.clsb = nn.Parameter(torch.zeros(n)); nn.init.trunc_normal_(self.clsW, std=0.02)
    def forward(self, h, mask):          # h (B,K,d), mask (B,K) bool
        h = self.norm(h); a = self.att(h).masked_fill(~mask[..., None], -1e4); a = torch.softmax(a, 1)
        return (torch.einsum("bkn,bkf->bnf", a, h) * self.clsW).sum(-1) + self.clsb
def macro_auc(y, p):
    return float(np.mean([roc_auc_score(y[:, j], p[:, j]) for j in range(12) if 0 < y[:, j].sum() < len(y)]))
def gather(feat, ids, rule, view=None):
    """Features and mask for a batch: 'k42' = 42 evenly spaced groups, original view; 'all' = all valid groups, given view."""
    n = META["n"][ids]; B = len(ids)
    if rule == "k42":
        sel = META["k42"][ids]; h = np.stack([feat[i][sel[b], 0] for b, i in enumerate(ids)]); mask = np.ones((B, 42), bool)
    else:
        h = np.asarray(feat[ids][:, :, view]); mask = META["valid"][ids].copy()
        for b in range(B):
            if not mask[b].any(): mask[b, :n[b]] = True                     # no fully valid group: use all candidates (as at inference)
    return torch.from_numpy(h.astype(np.float32)).to(dev), torch.from_numpy(mask).to(dev)
@torch.no_grad()
def predict(head, feat, ids, rule):
    head.eval(); out = []
    for i in range(0, len(ids), 128):
        b = ids[i:i + 128]
        if rule == "k42": h, m = gather(feat, b, "k42"); out.append(torch.sigmoid(head(h, m)).cpu().numpy())
        else:
            ps = [torch.sigmoid(head(*gather(feat, b, "all", v))).cpu().numpy() for v in (0, 1)]; out.append((ps[0] + ps[1]) / 2)
    return np.concatenate(out)
def fit_head(feat, k, lr, seed=42, epochs=40, bs=32, kbag=12):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    tr = np.where((fold >= 0) & (fold != k))[0]; va = np.where(fold == k)[0]
    prev = np.clip(Y[tr].mean(0), 0.03, 0.7); pw = torch.tensor(np.clip((1 - prev) / prev, 1, 10), dtype=torch.float32, device=dev)   # training fold only
    head = Head(feat.shape[-1]).to(dev); opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * math.ceil(len(tr) / bs); sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    yv = Y[va] >= 0.5; best = (-1, None, -1); lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    for ep in range(epochs):
        head.train(); perm = np.random.permutation(tr)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]; hs, ms = [], []
            for s in b:
                n = META["n"][s]; j = np.random.choice(n, min(kbag, n), replace=False); v = np.random.randint(2)
                hb = np.zeros((kbag, feat.shape[-1]), np.float32); hb[:len(j)] = feat[s][j, v]; mb = np.zeros(kbag, bool); mb[:len(j)] = True
                hs.append(hb); ms.append(mb)
            h = torch.from_numpy(np.stack(hs)).to(dev); m = torch.from_numpy(np.stack(ms)).to(dev)
            loss = lossf(head(h, m), torch.from_numpy(Y[b]).to(dev)); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        auc = macro_auc(yv, predict(head, feat, va, "k42"))
        if auc > best[0]: best = (auc, {kk: vv.detach().clone() for kk, vv in head.state_dict().items()}, ep)
    head.load_state_dict(best[1]); return head, best[0], best[2]
LR_SELECTED, HELDOUT = 3e-3, 2              # head learning rate selected on fold 0; fold 2 = validation fold
def run_heads(cfg, feat):
    os.makedirs(f"{OUT}/heads_{cfg}", exist_ok=True); res = {"cfg": cfg, "lr_selected": LR_SELECTED, "heldout_fold": HELDOUT}
    k = HELDOUT; head, a, ep = fit_head(feat, k, LR_SELECTED); log(cfg, "fold", k, "val k42", round(a, 4)); res.update(val_k42_macro=a, best_epoch=ep)
    torch.save(head.state_dict(), f"{OUT}/heads_{cfg}/head_fold{k}.pt")
    va = np.where(fold == k)[0]; ids = [studies[i] for i in va]
    p = predict(head, feat, va, "all"); pd.DataFrame(p, columns=LAB).assign(StudyInstanceUID=ids).to_csv(f"{OUT}/heads_{cfg}/val_predictions_fold{k}.csv", index=False)
    json.dump(res, open(f"{OUT}/heads_{cfg}/summary_fold{k}.json", "w"), indent=1, default=float); return True
# ---------------- run ----------------
log("studies", N, "| timm", timm.__version__)
extraction_pass(list(ENC))
M_ = np.load(f"{OUT}/windows_meta.npz"); META = {k: M_[k] for k in ("n", "valid", "k42")}
for n in ENC:
    f_ref = np.asarray(np.load(f"{OUT}/feat_{n}_224_ref.npy", mmap_mode="r"))                    # into RAM (<= 0.6 GB)
    run_heads(f"{n}_224", f_ref); del f_ref
log("done")

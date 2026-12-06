#!/usr/bin/env python3
"""Train and export a partially fine-tuned knee MRI detector."""
import os, time, json, glob, random, hashlib, argparse, platform
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score
import timm


def parse_args(argv=None):
    # settings from configs/partial_<encoder>.json; command-line flags override them
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", help="JSON file with the run settings (keys = the options below)")
    ap.add_argument("--run", help="run name: output folders runs/<run> and checkpoints/<run>")
    ap.add_argument("--arch", help="timm encoder name")
    ap.add_argument("--partial", choices=["resnet_layer4", "vit_last4"], help="which encoder layers are trained")
    ap.add_argument("--fold", type=int, default=2, help="validation fold")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--res", type=int, default=224, help="model input size")
    ap.add_argument("--k", type=int, default=12, help="slice groups per exam in training")
    ap.add_argument("--k_eval", type=int, default=42, help="slice groups per exam for checkpoint selection")
    ap.add_argument("--bs", type=int, default=8, help="exams per batch")
    ap.add_argument("--workers", type=int, default=32, help="data-loading processes")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--labels", default="labels_12_v2.csv", help="label file in KNEE_ROOT/data_cache")
    ap.add_argument("--target", default="jev_hybrid", help="label column prefix used for training and selection")
    ap.add_argument("--mirror_p", type=float, default=0.5, help="probability of mirroring a training exam")
    ap.add_argument("--head_lr", type=float, default=3e-3)
    ap.add_argument("--head_wd", type=float, default=1e-4)
    ap.add_argument("--bb_lr", type=float, help="peak learning rate of the trainable encoder layers")
    ap.add_argument("--bb_wd", type=float, help="weight decay of the trainable encoder layers")
    ap.add_argument("--llrd", type=float, default=1.0, help="layer-wise learning-rate decay (ViT)")
    ap.add_argument("--drop_path", type=float, default=0.0, help="drop-path rate (ViT)")
    ap.add_argument("--resume", action="store_true", help="continue from checkpoints/<run>/last.pt")
    a = ap.parse_args(argv)
    if a.config:
        cfg = json.load(open(a.config)); unknown = set(cfg) - set(vars(a))
        assert not unknown, f"unknown settings in {a.config}: {sorted(unknown)}"
        ap.set_defaults(**cfg); a = ap.parse_args(argv)
    missing = [k for k in ("run", "arch", "partial", "bb_lr", "bb_wd") if getattr(a, k) is None]
    assert not missing, f"missing settings: {missing}"
    return a


a = parse_args()
P = os.environ["KNEE_ROOT"]; RUN = a.run
OUT, CK = f"{P}/runs/{RUN}", f"{P}/checkpoints/{RUN}"
os.makedirs(OUT, exist_ok=True); os.makedirs(CK, exist_ok=True)
LAB = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA",
       "PF OA", "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
T0 = time.time(); dev = "cuda"
def log(*m): print(f"[{(time.time()-T0)/60:6.1f} min]", *m, flush=True)
def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""): h.update(c)
    return h.hexdigest()
def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
seed_all(a.seed)

# ---------------- data ----------------
D = f"{P}/data_cache"
idx = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{D}/index_p*.csv"))], ignore_index=True)
idx["StudyInstanceUID"] = idx.StudyInstanceUID.astype(str)
labs = pd.read_csv(f"{D}/{a.labels}", dtype={"StudyInstanceUID": str})
SHARDS = {s: np.load(f"{D}/stacks_{s}.npy", mmap_mode="r") for s in idx.shard.unique()}
MASKS = {s: np.load(f"{D}/masks_{s}.npy") for s in idx.shard.unique()}
assert set(labs.StudyInstanceUID) <= set(idx.StudyInstanceUID), "cache lacks labelled studies"
loc = {r.StudyInstanceUID: (r.shard, int(r.row)) for r in idx.itertuples()}
def label_matrix(prefix):   # missing values filled from the averaged labels, then from the stevenleehans probability
    m = labs[[f"{prefix}__{c}" for c in LAB]].to_numpy(np.float32)
    for fb in ("target", "st_prob"):
        f = labs[[f"{fb}__{c}" for c in LAB]].to_numpy(np.float32); m = np.where(np.isnan(m), f, m)
    return m
Y = dict(zip(labs.StudyInstanceUID, label_matrix(a.target)))
assert not np.isnan(np.stack(list(Y.values()))).any()
tr = labs[(labs.fold >= 0) & (labs.fold != a.fold)].StudyInstanceUID.tolist()
va = labs[labs.fold == a.fold].StudyInstanceUID.tolist()
dv = labs[labs.fold == -1].StudyInstanceUID.tolist()          # development exams: never trained on or used for selection
assert not set(tr) & set(va) and not set(tr) & set(dv) and len(dv) == 58
g = labs.set_index("StudyInstanceUID").report_group         # no duplicate-report group may straddle these sets
assert not set(g.loc[tr]) & set(g.loc[va]) and not set(g.loc[tr]) & set(g.loc[dv])
YV = np.stack([Y[s] for s in va]) >= 0.5                     # selection labels

def effective_mask(vol, m):
    """A slice is valid if the cache recorded it and it is not all zero."""
    return (m.astype(bool) & (vol.reshape(vol.shape[0], -1).max(1) > 0)).astype(np.uint8)

SAG_END = 32   # slots: sagittal slices 0-31, coronal 32-51, axial 52-63
def mirror_window(tri, c):     # anatomical mirror, same transform as at inference
    return tri[::-1] if c < SAG_END else tri[:, :, ::-1]
def build_x(vol, cs, mir):     # uint8 groups -> [0,1] float at a.res; mirror applied on uint8 before scaling
    tri = np.stack([np.ascontiguousarray(mirror_window(np.stack([vol[c - 1], vol[c], vol[c + 1]]), c) if mir
                                         else np.stack([vol[c - 1], vol[c], vol[c + 1]])) for c in cs]).astype(np.float32) / 255.0
    t = torch.from_numpy(tri)
    return t if t.shape[-1] == a.res else F.interpolate(t, size=(a.res, a.res), mode="bilinear", align_corners=False, antialias=t.shape[-1] > a.res)

class Windows(Dataset):
    def __init__(self, ids, k, train): self.ids, self.k, self.train = list(ids), k, train
    def __len__(self): return len(self.ids)
    def __getitem__(self, i):
        sid = self.ids[i]; s, r = loc[sid]
        vol = np.asarray(SHARDS[s][r]); m = effective_mask(vol, MASKS[s][r])
        valid = np.where(m > 0)[0]
        if len(valid) < 3: valid = np.arange(3)
        lo, hi = int(valid.min()), int(valid.max())
        cs = list(range(lo + 1, hi)) or [max(1, min((lo + hi) // 2, vol.shape[0] - 2))]
        if self.train:
            pool = cs * (self.k // len(cs) + 1); random.shuffle(pool); cs = pool[:self.k]
        else:
            cs = [cs[j] for j in np.linspace(0, len(cs) - 1, self.k).round().astype(int)]
        mir = self.train and a.mirror_p > 0 and random.random() < a.mirror_p   # whole exam mirrored, like a contralateral knee
        x = build_x(vol, cs, mir)
        if self.train:
            x = (x * (1.0 + (random.random() - 0.5) * 0.2)).clamp(0, 1)
        return (x - MEAN) / STD, torch.from_numpy(Y[sid])

def collate(b): return torch.stack([x for x, _ in b]), torch.stack([y for _, y in b])
def worker_init(wid):
    s = torch.initial_seed() % 2 ** 32; np.random.seed(s); random.seed(s)

# ---------------- model ----------------
class Head(nn.Module):   # per-finding attention pooling over the slice groups + linear classifiers
    def __init__(self, backbone, F_dim, n=12, drop=0.2):
        super().__init__()
        self.backbone = backbone; self.norm = nn.LayerNorm(F_dim)
        self.att = nn.Sequential(nn.Linear(F_dim, 256), nn.Tanh(), nn.Dropout(drop), nn.Linear(256, n))
        self.clsW = nn.Parameter(torch.zeros(n, F_dim)); self.clsb = nn.Parameter(torch.zeros(n))
        nn.init.trunc_normal_(self.clsW, std=0.02)
    def forward(self, x):
        B, K = x.shape[:2]
        h = self.norm(self.backbone(x.flatten(0, 1)).view(B, K, -1))
        att = torch.softmax(self.att(h), dim=1)
        return (torch.einsum("bkn,bkf->bnf", att, h) * self.clsW).sum(-1) + self.clsb

IS_VIT = "vit_" in a.arch
def backbone_kwargs(pretrained):
    kw = dict(pretrained=pretrained, num_classes=0, in_chans=3, global_pool="token" if IS_VIT else "avg")
    if IS_VIT: kw.update(img_size=a.res, drop_path_rate=a.drop_path)
    return kw
def trainable_names(bb):
    if a.partial == "resnet_layer4": return [n for n, _ in bb.named_parameters() if n.startswith("layer4.")]
    nb = len(bb.blocks); keep = {f"blocks.{i}." for i in range(nb - 4, nb)}
    return [n for n, _ in bb.named_parameters() if any(n.startswith(k) for k in keep) or n.startswith("norm.")]
def train_mode(m):
    """Train mode for the trainable parts only; frozen parts and all ResNet BatchNorm layers stay in eval mode."""
    m.train(); bb = m.backbone
    if a.partial == "resnet_layer4":
        for mod in bb.modules():
            if isinstance(mod, nn.BatchNorm2d): mod.eval()                     # BatchNorm statistics frozen everywhere
        for name, mod in bb.named_children():
            if name != "layer4": mod.eval()
    else:
        nb = len(bb.blocks)
        for name, mod in bb.named_children():
            if name not in ("blocks", "norm"): mod.eval()
        for i, blk in enumerate(bb.blocks):
            if i < nb - 4: blk.eval()                                          # frozen blocks: no drop path or dropout
    return m
def make():
    bb = timm.create_model(a.arch, **backbone_kwargs(True))
    m = Head(bb, bb.num_features).to(dev)
    keep = trainable_names(bb)
    groups = [{"params": [p for n, p in m.named_parameters() if not n.startswith("backbone.")], "lr": a.head_lr, "weight_decay": a.head_wd}]
    for n, p in bb.named_parameters():
        if n not in keep: p.requires_grad_(False)
    if a.partial == "vit_last4":
        nb = len(bb.blocks)
        for i in range(nb - 4, nb):
            scale = a.llrd ** (nb - 1 - i)
            dec = [p for n, p in bb.blocks[i].named_parameters() if p.ndim > 1]; nodec = [p for n, p in bb.blocks[i].named_parameters() if p.ndim <= 1]
            groups += [{"params": dec, "lr": a.bb_lr * scale, "weight_decay": a.bb_wd}, {"params": nodec, "lr": a.bb_lr * scale, "weight_decay": 0.0}]
        groups.append({"params": list(bb.norm.parameters()), "lr": a.bb_lr, "weight_decay": 0.0})
    else:
        tp = [p for p in bb.parameters() if p.requires_grad]
        groups += [{"params": [p for p in tp if p.ndim > 1], "lr": a.bb_lr, "weight_decay": a.bb_wd}, {"params": [p for p in tp if p.ndim <= 1], "lr": a.bb_lr, "weight_decay": 0.0}]
    opt = torch.optim.AdamW([g for g in groups if g["params"]])
    return m, opt

prev = np.clip(np.stack([Y[s] for s in tr]).mean(0), 0.03, 0.7)
POS_W = np.clip((1 - prev) / prev, 1, 10)
lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(POS_W, dtype=torch.float32, device=dev))

def step(m, opt, x, y, sched=None):
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = m(x).float()
        loss = lossf(out, y)
    loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 3.0); opt.step()
    if sched is not None: sched.step()
    return loss.item()

@torch.no_grad()
def predict(m, ids):
    was = m.training; m.eval(); out = []
    dl = DataLoader(Windows(ids, a.k_eval, False), batch_size=4, num_workers=a.workers, collate_fn=collate)
    for x, _ in dl:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(torch.sigmoid(m(x.to(dev)).float()).cpu().numpy())
    if was: train_mode(m)
    return np.concatenate(out)

def auc_table(y, p):
    rows = []
    for j, c in enumerate(LAB):
        yy = y[:, j]; ok = ~np.isnan(yy.astype(float)); yy = yy[ok].astype(int)
        pos, neg = int(yy.sum()), int((yy == 0).sum())
        rows.append({"finding": c, "pos": pos, "neg": neg,
                     "auc": float(roc_auc_score(yy, p[ok, j])) if pos and neg else None})
    defined = [r["auc"] for r in rows if r["auc"] is not None]
    return rows, float(np.mean(defined)), len(rows) - len(defined)

def state_of(m, opt, sched, step_i):
    return {"model": m.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step_i,
            "rng": {"py": random.getstate(), "np": np.random.get_state(), "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all()}}

# ---------------- training ----------------
seed_all(a.seed)
m, opt = make(); train_mode(m)
_keep = set(trainable_names(m.backbone)); _req = {n for n, p in m.backbone.named_parameters() if p.requires_grad}
assert _req == _keep, f"trainable set mismatch: {sorted(_req ^ _keep)[:5]}"
FROZEN_REF = {n: p.detach().clone() for n, p in m.backbone.named_parameters() if not p.requires_grad}
wfile = [f for f in glob.glob(f"{os.environ.get('HF_HOME', '')}/hub/**/model.safetensors", recursive=True) if a.arch in f]
assert wfile, f"pretrained weights for {a.arch} not in HF cache"
cfg = {"run": RUN, "args": vars(a), "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
       "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "timm": timm.__version__, "python": platform.python_version(),
       "pretrained_weights_sha256": {os.path.relpath(f, os.environ["HF_HOME"]): sha(f) for f in wfile},
       "labels_sha256": sha(f"{D}/{a.labels}"), "n_train": len(tr), "n_val": len(va), "pos_weight": POS_W.round(3).tolist(),
       "trainable_backbone_params": int(sum(p.numel() for p in m.backbone.parameters() if p.requires_grad)),
       "total_backbone_params": int(sum(p.numel() for p in m.backbone.parameters()))}
json.dump(cfg, open(f"{OUT}/config.json", "w"), indent=1)
log("config written", {k: cfg[k] for k in ("n_train", "n_val", "trainable_backbone_params")})
tl = DataLoader(Windows(tr, a.k, True), batch_size=a.bs, shuffle=True, num_workers=a.workers, collate_fn=collate,
                drop_last=True, pin_memory=True, prefetch_factor=4, persistent_workers=True, worker_init_fn=worker_init,
                generator=torch.Generator().manual_seed(a.seed))
steps = len(tl) * a.epochs
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in opt.param_groups], total_steps=steps, pct_start=0.15)
hist, top, ep0 = [], [], 0
if a.resume and os.path.exists(f"{CK}/last.pt"):
    st = torch.load(f"{CK}/last.pt", map_location="cpu", weights_only=False)
    m.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
    random.setstate(st["rng"]["py"]); np.random.set_state(st["rng"]["np"]); torch.set_rng_state(st["rng"]["torch"])
    torch.cuda.set_rng_state_all(st["rng"]["cuda"]); hist, top, ep0 = st["hist"], st["top"], st["epoch"] + 1
    log("resumed at epoch", ep0)
torch.cuda.reset_peak_memory_stats()
for ep in range(ep0, a.epochs):
    t = time.time(); tot = []
    for x, y in tl:
        tot.append(step(m, opt, x.to(dev, non_blocking=True), y.to(dev, non_blocking=True), sched))
    t_train = time.time() - t; t = time.time()
    pv = predict(m, va)
    rv, mv, uv = auc_table(YV, pv)
    h = {"epoch": ep, "train_loss": float(np.mean(tot)), "lr_head": sched.get_last_lr()[0],
         "val_macro_auc": mv, "val_undefined": uv, "val_by_finding": rv, "train_min": round(t_train / 60, 2),
         "eval_min": round((time.time() - t) / 60, 2), "peak_alloc_GB": round(torch.cuda.max_memory_allocated() / 1e9, 1)}
    yv_soft = np.stack([Y[s] for s in va]); pcl = np.clip(pv.astype(np.float64), 1e-7, 1 - 1e-7)
    h["val_loss"] = float(np.mean(-(POS_W * yv_soft * np.log(pcl) + (1 - yv_soft) * np.log(1 - pcl))))
    hist.append(h)
    sd = {k: v.detach().float().cpu().clone() for k, v in m.state_dict().items()}
    top = sorted(top + [(mv, ep, sd)], key=lambda z: -z[0])[:3]
    torch.save({**state_of(m, opt, sched, (ep + 1) * len(tl)), "epoch": ep, "hist": hist, "top": top}, f"{CK}/last.pt")
    json.dump(hist, open(f"{OUT}/history.json", "w"), indent=1)
    log(f"ep {ep}: loss {h['train_loss']:.4f} | fold-{a.fold} macro AUC {mv:.4f} | {h['train_min']}+{h['eval_min']} min (train+eval)")

# ---------------- checkpoint: mean of the 3 best epochs if at least as good as the best epoch ----------------
_chg = [n for n, p in m.backbone.named_parameters() if n in FROZEN_REF and not torch.equal(p.detach(), FROZEN_REF[n])]
assert not _chg, f"frozen parameters changed during training: {_chg[:5]}"
best_auc, best_ep, best_sd = top[0]
swa_sd = {k: (sum(z[2][k] for z in top) / len(top)) if top[0][2][k].is_floating_point() else top[0][2][k]
          for k in best_sd}
m.load_state_dict(swa_sd); pv_swa = predict(m, va); _, swa_auc, _ = auc_table(YV, pv_swa)
use_swa = swa_auc >= best_auc
final_sd = swa_sd if use_swa else best_sd
m.load_state_dict(final_sd)
pv_f = predict(m, va)
rv, mv, uv = auc_table(YV, pv_f)
export = {"model": {k: v.float().cpu() for k, v in final_sd.items()}, "arch": a.arch, "res": a.res, "lab": LAB, "global_pool": "token" if IS_VIT else "avg", "img_size": a.res, "partial": a.partial,
          "epoch": f"swa{[z[1] for z in top]}" if use_swa else int(best_ep), "fold": a.fold, "run": RUN}
torch.save(export, f"{CK}/fold{a.fold}_final.pt")
summary = {"run": RUN, "selected": "swa3" if use_swa else f"epoch {best_ep}", "top3_epochs": [z[1] for z in top],
           "top3_val_auc": [z[0] for z in top], "swa3_val_auc": swa_auc, "best_single_val_auc": best_auc,
           "final_val_macro_auc": mv, "final_val_by_finding": rv, "final_val_undefined": uv,
           "export": f"{CK}/fold{a.fold}_final.pt", "export_sha256": sha(f"{CK}/fold{a.fold}_final.pt"),
           "elapsed_min": round((time.time() - T0) / 60, 1), "peak_alloc_GB": max(h["peak_alloc_GB"] for h in hist)}
json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1)
log("final checkpoint saved:", summary["selected"])

# ---------------- fold-2 predictions: all valid groups, original and mirrored views ----------------
del tl; torch.cuda.empty_cache()
em = Head(timm.create_model(a.arch, **backbone_kwargs(False)), m.backbone.num_features)
em.load_state_dict(torch.load(f"{CK}/fold{a.fold}_final.pt", map_location="cpu", weights_only=False)["model"], strict=True); em = em.eval().to(dev)
def window_tensor(vol, cs, mirror):
    out = []
    for c in cs:
        tri = np.stack([vol[c - 1], vol[c], vol[c + 1]])
        out.append(np.ascontiguousarray((tri[::-1] if c < 32 else tri[:, :, ::-1]) if mirror else tri))
    x = torch.from_numpy(np.stack(out).astype(np.float32) / 255.0)
    if x.shape[-1] != a.res: x = F.interpolate(x, size=(a.res, a.res), mode="bilinear", align_corners=False, antialias=x.shape[-1] > a.res)
    return (x - MEAN) / STD
def centres_all_valid(mm):
    v_ = np.where(mm)[0]
    if len(v_) < 3: v_ = np.arange(3)
    lo_, hi_ = int(v_.min()), int(v_.max()); cs_ = list(range(lo_ + 1, hi_)) or [max(1, min((lo_ + hi_) // 2, 62))]
    return [c for c in cs_ if mm[c - 1] and mm[c] and mm[c + 1]] or cs_
@torch.no_grad()
def predict_all_valid(sid):
    s_, r_ = loc[sid]; vol = np.asarray(SHARDS[s_][r_]); cs_ = centres_all_valid(effective_mask(vol, MASKS[s_][r_]).astype(bool)); ps_ = []
    for mir in (False, True):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ps_.append(torch.sigmoid(em(window_tensor(vol, cs_, mir)[None].to(dev)).float())[0].cpu().numpy())
    return (ps_[0] + ps_[1]) / 2
t = time.time(); P_ = {sid: predict_all_valid(sid) for sid in sorted(va, key=lambda q: loc[q])}
pd.DataFrame({"StudyInstanceUID": va, **{c: [P_[q][j] for q in va] for j, c in enumerate(LAB)}}).to_csv(f"{OUT}/val_predictions_fold{a.fold}.csv", index=False)
log(f"fold-{a.fold} predictions saved | {(time.time()-t)/60:.1f} min"); log("DONE")

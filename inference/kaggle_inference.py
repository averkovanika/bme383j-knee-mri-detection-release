"""Score the Kaggle test set with one of the 15 reported configurations."""
# KNEE_MODEL = frozen | partial | hotelling, KNEE_ENCODER = resnet18 | dinov2s | dinov3s, KNEE_SMOOTH4 = 0 | 1 (4 x 4 block average)
import os
MODEL, ENCODER, SMOOTH4 = os.environ["KNEE_MODEL"], os.environ["KNEE_ENCODER"], os.environ["KNEE_SMOOTH4"] == "1"
INPUT_ROOT = os.environ.get("KNEE_INPUT_ROOT", "/kaggle/input")
SKIP_WHEELS = os.environ.get("KNEE_SKIP_WHEELS", "0") == "1"
assert MODEL in ("frozen", "partial", "hotelling") and ENCODER in ("resnet18", "dinov2s", "dinov3s") and os.environ["KNEE_SMOOTH4"] in ("0", "1")
assert not (SMOOTH4 and MODEL == "hotelling"), "the 4 x 4 evaluation was run for the neural detectors only"
print(f"configuration: model={MODEL} encoder={ENCODER} smooth4={SMOOTH4}", flush=True)

# %% [Setup and decoders]
import os, sys, glob, time, json, platform, subprocess

# Install the JPEG Lossless / JPEG 2000 decoders offline (internet is off at submission).
# Search attached notebook outputs only, not the competition data.
WHEELS = [] if SKIP_WHEELS else [d for r in sorted(glob.glob(f"{INPUT_ROOT}/*")) if "rsna-knee-abnormality-detection" not in r
          for d in glob.glob(r + "/wheels") + glob.glob(r + "/*/wheels") + glob.glob(r + "/*/*/wheels")]
print("wheel dirs:", WHEELS)
assert WHEELS or SKIP_WHEELS, "decoder wheels not attached (preprocessing/00_decoder_wheels.py)"
if WHEELS: subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--find-links", WHEELS[0],
                "pylibjpeg", "pylibjpeg-libjpeg", "pylibjpeg-openjpeg", "python-gdcm"], check=True)

import numpy as np
import pandas as pd
import cv2
import pydicom

T0 = time.time()
DATA = next(p for p in [f"{INPUT_ROOT}/competitions/rsna-knee-abnormality-detection",
                        f"{INPUT_ROOT}/rsna-knee-abnormality-detection",
                        os.environ.get("RSNA_DATA", "")] if p and os.path.isdir(p))
LAB = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA",
       "PF OA", "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]
TS = {"1.2.840.10008.1.2": "Implicit VR Little Endian",
      "1.2.840.10008.1.2.1": "Explicit VR Little Endian",
      "1.2.840.10008.1.2.4.57": "JPEG Lossless (Process 14)",
      "1.2.840.10008.1.2.4.70": "JPEG Lossless SV1",
      "1.2.840.10008.1.2.4.90": "JPEG 2000 Lossless",
      "1.2.840.10008.1.2.4.91": "JPEG 2000"}
from pydicom.pixels import get_decoder
from pydicom.uid import UID
decoders = pd.DataFrame([{"transfer_syntax": n, "decodable": bool(get_decoder(UID(u)).is_available),
                          "plugins": ", ".join(get_decoder(UID(u)).available_plugins)} for u, n in TS.items()])
print("data root:", DATA, "| python", platform.python_version(), "| pydicom", pydicom.__version__,
      "| cpus", os.cpu_count())
print(decoders.to_string(index=False))
assert decoders.decodable.all(), "a transfer syntax cannot be decoded"

import gc, hashlib
import torch, torch.nn as nn, torch.nn.functional as F
import timm
torch.backends.cudnn.benchmark = True
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("torch", torch.__version__, "| timm", timm.__version__, "|", torch.cuda.get_device_name(0) if dev == "cuda" else "cpu")

# %% [Preprocessing: same pipeline as the training cache (preprocessing/08_cache.ipynb)]
from pydicom.pixels import apply_modality_lut

SLOTS = [("Sagittal", 1, 18), ("Sagittal", 0, 14), ("Coronal", 1, 12), ("Coronal", 0, 8), ("Axial", -1, 12)]
# (plane, preferred Fluid_Sensitive value or -1 for no preference, slices taken)
MAXS = sum(k for _, _, k in SLOTS)   # 64
IMG, CROP_MM, SPAN = 336, 140.0, (0.06, 0.94)

def pick_series(rows, plane, fluid, used):
    cands = [r for r in rows if r["Anatomical_Plane"] == plane and r["SeriesInstanceUID"] not in used]
    if fluid in (0, 1):
        pref = [r for r in cands if pd.notna(r.get("Fluid_Sensitive")) and int(r["Fluid_Sensitive"]) == fluid]
        if pref:
            return pref[0]
    return cands[0] if cands else None

def order_series(sdir, log):
    files = sorted(glob.glob(sdir + "/*.dcm"))
    recs = []
    for f in files:
        try:
            h = pydicom.dcmread(f, stop_before_pixels=True)
            iop, ipp = getattr(h, "ImageOrientationPatient", None), getattr(h, "ImagePositionPatient", None)
            if iop is not None and ipp is not None and len(iop) == 6:
                n = np.cross(np.array(iop[:3], float), np.array(iop[3:], float))
                pos, how = float(np.dot(np.array(ipp, float), n)), "ipp"
            else:
                pos, how = float(getattr(h, "InstanceNumber", 0) or 0), "instance"
            ps = getattr(h, "PixelSpacing", None)
            recs.append((pos, f, float(ps[0]) if ps is not None else np.nan, how,
                         str(getattr(h.file_meta, "TransferSyntaxUID", "?"))))
        except Exception as e:
            log["header_fail"] += 1
            log["errors"].append(f"header {type(e).__name__}: {str(e)[:80]}")
    recs.sort(key=lambda r: r[0])
    log["tied_positions"] += len(recs) - len({r[0] for r in recs})
    return recs

def read_px(f):
    d = pydicom.dcmread(f)
    a = apply_modality_lut(d.pixel_array, d).astype(np.float32)
    if a.ndim != 2:
        raise ValueError(f"pixel array ndim {a.ndim}")
    if str(getattr(d, "PhotometricInterpretation", "")) == "MONOCHROME1":
        a = a.max() - a
    return a

def crop_resize(a, ps):
    h, w = a.shape
    cpx = min(int(round(CROP_MM / max(ps, 1e-3))), h, w)
    y0, x0 = (h - cpx) // 2, (w - cpx) // 2
    return cv2.resize(a[y0:y0 + cpx, x0:x0 + cpx], (IMG, IMG), interpolation=cv2.INTER_AREA)

def effective_mask(vol, m):
    """Valid slices: decoded and not all-zero (same rule as training)."""
    return (m.astype(bool) & (vol.reshape(vol.shape[0], -1).max(1) > 0)).astype(np.uint8)

def build_study(sid, ser_rows, series_root):
    log = {"StudyInstanceUID": sid, "slots_missing": 0, "series_empty": 0, "header_fail": 0,
           "decode_try": 0, "decode_fail": 0, "nonfinite": 0, "constant_slices": 0, "instance_order": 0,
           "spacing_missing": 0, "tied_positions": 0, "syntaxes": set(), "errors": []}
    vol = np.zeros((MAXS, IMG, IMG), np.uint8)
    mask = np.zeros(MAXS, np.uint8)
    idx, used = 0, set()
    t_hdr = t_px = 0.0
    for plane, fluid, k in SLOTS:
        r = pick_series(ser_rows, plane, fluid, used)
        if r is None:
            log["slots_missing"] += 1; idx += k; continue
        used.add(r["SeriesInstanceUID"])
        t = time.time(); recs = order_series(f"{series_root}/{sid}/{r['SeriesInstanceUID']}", log); t_hdr += time.time() - t
        if not recs:
            log["series_empty"] += 1; idx += k; continue
        log["instance_order"] += sum(rr[3] == "instance" for rr in recs)
        n = len(recs); lo, hi = int(n * SPAN[0]), max(int(n * SPAN[1]) - 1, int(n * SPAN[0]))
        picks = np.linspace(lo, hi, k).round().astype(int) if n > 1 else [0] * k
        sp = np.array([rr[2] for rr in recs], float)
        med_ps = float(np.nanmedian(sp)) if np.isfinite(sp).any() else 0.5
        log["spacing_missing"] += int((~np.isfinite(sp)).sum())
        arrs = []
        t = time.time()
        for p in picks:
            _, f, ps, _, ts = recs[min(p, n - 1)]
            log["syntaxes"].add(ts); log["decode_try"] += 1
            try:
                arrs.append((read_px(f), ps if np.isfinite(ps) and ps > 0 else med_ps))
            except Exception as e:
                arrs.append(None); log["decode_fail"] += 1
                log["errors"].append(f"decode {TS.get(ts, ts)} {type(e).__name__}: {str(e)[:80]}")
        valid = [a for a in arrs if a is not None]
        if valid:
            allpx = np.concatenate([a.ravel() for a, _ in valid])
            loq, hiq = np.percentile(allpx, [2.0, 98.0])
        for item in arrs:
            if item is not None:
                a, ps = item
                if not np.isfinite(a).all():
                    log["nonfinite"] += 1
                else:
                    a = crop_resize(np.clip((a - loq) / (hiq - loq + 1e-6), 0, 1), ps)
                    if a.std() == 0:
                        log["constant_slices"] += 1
                    vol[idx] = (a * 255).astype(np.uint8); mask[idx] = 1
            idx += 1
        t_px += time.time() - t
    assert vol.shape == (MAXS, IMG, IMG) and vol.dtype == np.uint8 and idx == MAXS
    decoded = mask.copy()
    mask = effective_mask(vol, mask)
    log["empty_slices_masked_out"] = int((decoded != mask).sum())
    log.update(valid_slices=int(mask.sum()), t_headers=round(t_hdr, 3), t_pixels=round(t_px, 3),
               syntaxes="; ".join(sorted(TS.get(s, s) for s in log["syntaxes"])),
               errors=" | ".join(log["errors"][:3]))
    return vol, mask, log

def safe_build(args):
    """Build one study; on failure return (None, None, log) instead of raising."""
    sid, ser_rows, series_root = args
    t = time.time()
    try:
        vol, mask, log = build_study(sid, ser_rows, series_root)
    except Exception as e:
        vol, mask, log = None, None, {"StudyInstanceUID": sid, "valid_slices": 0,
                                      "study_error": f"{type(e).__name__}: {str(e)[:120]}"}
    log["seconds"] = round(time.time() - t, 3)
    return vol, mask, log

def series_records(ser_df):
    return {k: v.to_dict("records") for k, v in ser_df.groupby("StudyInstanceUID")}

def summarize(rep):
    if rep is None or len(rep) == 0:
        return {}
    num = lambda c: pd.to_numeric(rep[c], errors="coerce").fillna(0) if c in rep else pd.Series(0, index=rep.index)
    return {
        "studies": int(len(rep)),
        "study_errors": int(rep["study_error"].notna().sum()) if "study_error" in rep else 0,
        "studies_no_valid_slice": int((num("valid_slices") == 0).sum()),
        "slots_missing": int(num("slots_missing").sum()),
        "studies_with_missing_slot": int((num("slots_missing") > 0).sum()),
        "series_empty": int(num("series_empty").sum()), "header_fail": int(num("header_fail").sum()),
        "decode_try": int(num("decode_try").sum()), "decode_fail": int(num("decode_fail").sum()),
        "nonfinite_slices": int(num("nonfinite").sum()), "constant_slices": int(num("constant_slices").sum()),
        "slices_ordered_by_instance_number": int(num("instance_order").sum()),
        "slices_missing_spacing": int(num("spacing_missing").sum()),
        "tied_slice_positions": int(num("tied_positions").sum()),
        "valid_slices_median": float(num("valid_slices").median()),
        "sec_per_study_median": float(num("seconds").median()),
        "sec_per_study_p95": float(num("seconds").quantile(0.95)),
        "transfer_syntaxes_seen": sorted(set("; ".join(rep["syntaxes"].dropna()).split("; ")) - {""})
                                  if "syntaxes" in rep else [],
    }

THRESH = {"slice_decode_fail_rate": 0.01, "study_no_valid_slice_rate": 0.01}

def pipeline_problems(tag, s):
    out = []
    if not s.get("studies"):
        return out
    if s["decode_try"] and s["decode_fail"] / s["decode_try"] > THRESH["slice_decode_fail_rate"]:
        out.append(f"{tag}: slice decode failure rate {s['decode_fail']}/{s['decode_try']}")
    if s["studies_no_valid_slice"] / s["studies"] > THRESH["study_no_valid_slice_rate"]:
        out.append(f"{tag}: {s['studies_no_valid_slice']} of {s['studies']} studies have no usable slice")
    if s["study_errors"]:
        out.append(f"{tag}: {s['study_errors']} studies raised an error")
    if s["nonfinite_slices"]:
        out.append(f"{tag}: {s['nonfinite_slices']} slices with non-finite values")
    return out

# %% [Model code]
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

# Encoder + per-abnormality attention pooling + linear classifiers (same model as in training).


class KneeDetector(nn.Module):
    def __init__(self, backbone, F_dim=768, n=12, drop=0.2):
        super().__init__()
        self.backbone = backbone
        self.norm = nn.LayerNorm(F_dim)
        self.att = nn.Sequential(nn.Linear(F_dim, 256), nn.Tanh(), nn.Dropout(drop),
                                 nn.Linear(256, n))
        self.clsW = nn.Parameter(torch.zeros(n, F_dim))
        self.clsb = nn.Parameter(torch.zeros(n))
        nn.init.trunc_normal_(self.clsW, std=0.02)
        self.n = n

    def encode(self, x):
        B, K = x.shape[:2]
        f = self.backbone(x.flatten(0, 1))
        return f.view(B, K, -1)

    def head(self, feats):
        h = self.norm(feats)
        a = self.att(h)
        a = torch.softmax(a, dim=1)
        pooled = torch.einsum("bkn,bkf->bnf", a, h)
        logits = (pooled * self.clsW).sum(-1) + self.clsb
        return logits

    def forward(self, x):
        return self.head(self.encode(x))


def load_model(pt_path, arch_default, res_default, device):
    ck = torch.load(pt_path, map_location="cpu", weights_only=False)
    arch = ck.get("arch", arch_default)
    ck_res = int(ck.get("res", res_default))
    assert "global_pool" in ck, "checkpoint lacks the export metadata written by train_partial_finetuning.py / export_checkpoints.py"
    kw = dict(pretrained=False, num_classes=0, in_chans=3, global_pool=ck["global_pool"])   # built exactly as in training
    if "vit_" in arch: kw.update(img_size=int(ck["img_size"]))     # DINOv2 position embeddings are 16x16 at 224 px
    bb = timm.create_model(arch, **kw)
    model = KneeDetector(bb, F_dim=bb.num_features)
    model.load_state_dict(ck["model"], strict=True)
    model.eval().to(device)
    del ck
    gc.collect()
    return model, ck_res




# %% [Checkpoints, windows, inference loop]
roots = [r for r in sorted(glob.glob(f"{INPUT_ROOT}/*")) if "rsna-knee-abnormality-detection" not in r]
NDEV = torch.cuda.device_count() if dev == "cuda" else 0
DEVS = ["cuda:0"] if NDEV else ["cpu"]   # one GPU
print("GPUs:", NDEV, [torch.cuda.get_device_name(i) for i in range(NDEV)])
def find_ckpts(pattern):
    return sorted(p for r in roots for d in range(4) for p in glob.glob(os.path.join(r, *["*"] * d, pattern)))
MEMBERS = []
for p in find_ckpts(f"{'partial' if MODEL == 'partial' else 'frozen'}_{ENCODER}_fold2_final.pt"):
    ck = torch.load(p, map_location="cpu", weights_only=False); assert list(ck["lab"]) == LAB
    MEMBERS.append({"path": p, "file": os.path.basename(p), "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest(),
                    "fold": ck.get("fold"), "epoch": str(ck.get("epoch")), "run": ck.get("run"), "arch": ck["arch"], "res": int(ck["res"]),
                    "rule": "all valid windows + mirror"})
    del ck; gc.collect()
assert len(MEMBERS) == 1 and MEMBERS[0]["fold"] == 2, MEMBERS        # exactly one checkpoint must match
assert len({m["res"] for m in MEMBERS}) == 1; RES = MEMBERS[0]["res"]
for m in MEMBERS: m["device"] = DEVS[0]
for m in MEMBERS:
    m["model"], _ = load_model(m["path"], m["arch"], m["res"], m["device"])
for m in MEMBERS:   # check that the backbone matches the checkpoint metadata
    bb_ = m["model"].backbone; ck_ = torch.load(m["path"], map_location="cpu", weights_only=False)
    m["global_pool"] = bb_.global_pool if isinstance(bb_.global_pool, str) else type(bb_.global_pool).__name__
    m["ck_global_pool"], m["ck_img_size"], m["partial"] = ck_.get("global_pool"), ck_.get("img_size"), ck_.get("partial")
    m["pos_embed"] = list(bb_.pos_embed.shape) if getattr(bb_, "pos_embed", None) is not None else None
    m["rope"] = hasattr(bb_, "rope") and bb_.rope is not None
    m["n_params"] = int(sum(p.numel() for p in m["model"].parameters())); del ck_
    if "vit_" in m["arch"]: assert bb_.global_pool == "token" == m["ck_global_pool"] and m["ck_img_size"] == RES == 224
    if "dinov2" in m["arch"]: assert m["pos_embed"] == [1, 257, 384], m["pos_embed"]
    if "resnet" in m["arch"]: assert m["ck_global_pool"] == "avg"
meta = [{k: v for k, v in m.items() if k not in ("model", "path")} for m in MEMBERS]
print(json.dumps(meta, indent=1))
T_SETUP = time.time() - T0

SAG_END = 32          # slots: sagittal slices 0-31, coronal 32-51, axial 52-63
LEVEL = 0             # 0 = both views | 1, 2 = mirrored view dropped (runtime fallback only)
def centres_all_valid(mask):
    m = mask.astype(bool); v = np.where(m)[0]
    if len(v) < 3: v = np.arange(3)
    lo, hi = int(v.min()), int(v.max()); cs = list(range(lo + 1, hi)) or [max(1, min((lo + hi) // 2, 62))]
    return [c for c in cs if m[c - 1] and m[c] and m[c + 1]] or cs
def reduce_detail(x): return F.interpolate(F.avg_pool2d(x, 4), scale_factor=4, mode="bicubic", align_corners=False).clamp(0, 1)   # 4 x 4 block average 336 -> 84, bicubic back to 336, clip to [0, 1]
def window_tensor(vol, cs, mirror, res):
    out = []
    for c in cs:
        tri = np.stack([vol[c - 1], vol[c], vol[c + 1]])
        if mirror:
            tri = tri[::-1] if c < SAG_END else tri[:, :, ::-1]
        out.append(np.ascontiguousarray(tri))
    x = torch.from_numpy(np.stack(out).astype(np.float32) / 255.0)
    if SMOOTH4: assert x.shape[-1] == 336; x = reduce_detail(x)   # after mirroring, before the 336 -> 224 resize
    if x.shape[-1] != res:
        x = F.interpolate(x, size=(res, res), mode="bilinear", align_corners=False, antialias=x.shape[-1] > res)   # same resize as in training
    return (x - _MEAN) / _STD
@torch.no_grad()
def model_prob(m, x, chunk=32):
    d = next(m.parameters()).device; x = x.to(d)
    with torch.autocast("cuda", dtype=torch.float16, enabled=d.type == "cuda"):
        f = torch.cat([m.backbone(x[i:i + chunk]) for i in range(0, len(x), chunk)])[None].float()
    return torch.sigmoid(m.head(f).float())[0].cpu().numpy()
def member_probs(vol, mask, level):
    """Mean probability over the views used at this level (level 0: as acquired and mirrored)."""
    cs = centres_all_valid(mask)
    views = [window_tensor(vol, cs, False, RES)] + ([window_tensor(vol, cs, True, RES)] if level == 0 else [])
    return {0: np.mean([model_prob(MEMBERS[0]["model"], x) for x in views], 0)}
def predict(vol, mask, level=None):
    level = LEVEL if level is None else level
    ps = member_probs(vol, mask, level)
    return np.mean([ps[i] for i in sorted(ps)], 0)
BUDGET_S = 7.5 * 3600
def next_level(level, proj_s, budget_s):
    return min(level + 1, 2) if proj_s > budget_s else level
from torch.utils.data import Dataset, DataLoader
class Studies(Dataset):
    def __init__(self, ids, ser, root): self.ids, self.ser, self.root = ids, ser, root
    def __len__(self): return len(self.ids)
    def __getitem__(self, i): return safe_build((self.ids[i], self.ser.get(self.ids[i], []), self.root))
def run_loop(ids, ser, root, budget_s=BUDGET_S, checks=(50, 300), n_expected=None, t_origin=None):
    """Preprocess studies in worker processes and score them on the GPU; returns probabilities, logs and wall time."""
    n_expected = n_expected or len(ids); t_origin = t_origin or T0; level = 0
    loader = DataLoader(Studies(ids, ser, root), batch_size=None, num_workers=min(4, os.cpu_count() or 1), collate_fn=lambda x: x, prefetch_factor=4)
    probs = np.full((len(ids), len(LAB)), 0.5, np.float64 if MODEL == "hotelling" else np.float32); logs, t_start, t_lvl, i_lvl = [], time.time(), time.time(), 0
    for i, (vol, mask, log) in enumerate(loader):
        if i in checks and level < 2:
            proj = (time.time() - t_origin) + (time.time() - t_lvl) / max(1, i - i_lvl) * (n_expected - i)
            new = next_level(level, proj, budget_s)
            if new != level:
                print(f"RUNTIME GUARD at study {i}: projected {proj/3600:.2f} h > {budget_s/3600:.2f} h -> level {new}", flush=True)
                level, t_lvl, i_lvl = new, time.time(), i
        log["level"] = level
        if vol is not None and mask.sum() > 0:
            t = time.time()
            try:
                probs[i] = predict(vol, mask, level); log["predicted"] = True
            except Exception as e:
                log["predicted"] = False; log["study_error"] = f"inference {type(e).__name__}: {str(e)[:100]}"
            log["gpu_seconds"] = round(time.time() - t, 3)
        else:
            log["predicted"] = False
        logs.append(log)
        if (i + 1) % 100 == 0: print(f"{i+1}/{len(ids)} | {time.time()-t_start:.0f}s | level {level}", flush=True)
    return probs, logs, time.time() - t_start
if MODEL == "hotelling":
    # Hotelling observer: the frozen encoder of the frozen-setup checkpoint, with the learned head replaced by a linear template.
    _tp = find_ckpts(f"ho_template_{ENCODER}_fold2.npz"); assert len(_tp) == 1, _tp
    _z = np.load(_tp[0], allow_pickle=False); assert list(_z["lab"]) == LAB and str(_z["encoder"]) == ENCODER and int(_z["fold"]) == 2
    HO_W, HO_C, HO_S = _z["W"].astype(np.float64), _z["c"].astype(np.float64), _z["s"].astype(np.float64)
    assert HO_W.shape == (len(LAB), MEMBERS[0]["model"].backbone.num_features) and (HO_S > 0).all()
    MEMBERS[0]["template_sha256"] = hashlib.sha256(open(_tp[0], "rb").read()).hexdigest(); MEMBERS[0]["template_file"] = os.path.basename(_tp[0])
    meta = [{k: v for k, v in m.items() if k not in ("model", "path")} for m in MEMBERS]; print("template", MEMBERS[0]["template_file"], MEMBERS[0]["template_sha256"])
    @torch.no_grad()
    def ho_t(m, xs, chunk=32):
        """t = W @ mean of the encoder features over all groups and views (float16 features, float64 mean)."""
        d = next(m.parameters()).device; fs = []
        for x in xs:
            x = x.to(d)
            with torch.autocast("cuda", dtype=torch.float16, enabled=d.type == "cuda"):
                fs.append(torch.cat([m.backbone(x[i:i + chunk]) for i in range(0, len(x), chunk)]).float())
        return HO_W @ torch.cat(fs).double().mean(0).cpu().numpy()
    def ho_p(t): return 0.5 + np.arctan((t - HO_C) / HO_S) / np.pi          # monotone map to (0, 1); ROC-AUC unchanged
    def member_probs(vol, mask, level):
        cs = centres_all_valid(mask)
        xs = [window_tensor(vol, cs, False, RES)] + ([window_tensor(vol, cs, True, RES)] if level == 0 else [])
        t = ho_t(MEMBERS[0]["model"], xs)
        return {0: ho_p(t)}

# %% [Test files]
test = pd.read_csv(f"{DATA}/test.csv", dtype={"StudyInstanceUID": str})
tser = pd.read_csv(f"{DATA}/test_series.csv", dtype={"StudyInstanceUID": str, "SeriesInstanceUID": str})
sample_sub = pd.read_csv(f"{DATA}/sample_submission.csv", nrows=1)
HIDDEN = len(test) > 3
assert list(sample_sub.columns) == ["StudyInstanceUID"] + LAB and test.StudyInstanceUID.is_unique
print("test studies:", len(test), "| hidden rerun:", HIDDEN)

# %% [Run summary]
summary = {"checkpoints": meta, "blend": ("Hotelling observer, mean feature over valid windows x both views" if MODEL == "hotelling" else "single model, all valid windows x both views, 4 x 4 smoothed input" if SMOOTH4 else "single model, all valid windows x both views"),
           "gpus": NDEV, "setup_seconds": round(T_SETUP, 1)}

# %% [Test inference]
ids = test.StudyInstanceUID.tolist()
probs, logs, wall = run_loop(ids, series_records(tser), f"{DATA}/test_series", budget_s=BUDGET_S, checks=(50, 300), n_expected=max(len(ids), 1300))
rep = pd.DataFrame(logs); rep.to_csv("inference_report_test.csv", index=False)
summary["test"] = summarize(rep)
summary["test"].update(predicted=int(rep.predicted.sum()), wall_seconds=round(wall, 1), levels=rep["level"].value_counts().to_dict(),
                       est_hidden_hours_1300=round((T_SETUP + wall / max(1, len(ids)) * 1300) / 3600, 2))
print(json.dumps(summary["test"], indent=1, default=str))

# %% [Submission and checks]
sub = pd.DataFrame(probs, columns=LAB); sub.insert(0, "StudyInstanceUID", ids); sub = sub[list(sample_sub.columns)]
P = sub[LAB].to_numpy()
assert sub.StudyInstanceUID.tolist() == test.StudyInstanceUID.tolist() and np.isfinite(P).all() and 0 <= P.min() and P.max() <= 1
sub.to_csv("submission.csv", index=False)
problems = pipeline_problems("test", summary["test"])
if summary["test"]["predicted"] < summary["test"]["studies"] - summary["test"]["studies_no_valid_slice"]:
    problems.append("some studies with valid input were not predicted")
if HIDDEN and (P.std(0) == 0).any():
    problems.append("a finding column is constant")
summary.update(hidden_rerun=HIDDEN, problems=problems, total_seconds=round(time.time() - T0, 1),
               versions={"torch": torch.__version__, "timm": timm.__version__, "pydicom": pydicom.__version__})
json.dump(summary, open("inference_summary.json", "w"), indent=1, default=str)
print("PROBLEMS:" if problems else "All checks passed.", *problems, sep="\n  ")
if problems:
    raise RuntimeError("; ".join(problems))

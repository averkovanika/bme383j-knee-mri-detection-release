#!/usr/bin/env python3
"""Export the six fold-2 detectors as checkpoints for inference/kaggle_inference.py."""
import os, sys, json, ast, gc, glob, hashlib, shutil
P = os.environ["KNEE_ROOT"]; OUT = sys.argv[1]; REPORT = sys.argv[2] if len(sys.argv) > 2 else None; os.makedirs(OUT, exist_ok=True)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, timm
torch.set_num_threads(4)
ENC = {"resnet18": "resnet18.tv_in1k", "dinov2s": "vit_small_patch14_dinov2.lvd142m", "dinov3s": "vit_small_patch16_dinov3.lvd1689m"}
LAB = ["ACL","MCL","Medial Meniscus","Lateral Meniscus","Medial OA","Lateral OA","PF OA","Effusion","Synovitis","Baker's","Contusion","Fracture"]
PRETRAINED_SHA256 = {"resnet18": "694f673df6520a3158624e8a89af086f59923ee4cd7436fe5bc3bc71d295ad81",
                     "dinov2s": "04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081",
                     "dinov3s": "2a1ec16ae28ffa07bc0ead0241ee7df9fc26451fe6f9f839b7b3afa0a906b040"}
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def check_pretrained(e):
    shas = {sha(f) for f in glob.glob(f"{os.environ['HF_HOME']}/hub/models--timm--{ENC[e]}/snapshots/*/model.safetensors")}
    assert PRETRAINED_SHA256[e] in shas, f"pretrained weights for {ENC[e]} differ from the reported runs: {shas}"
def loader_ns():   # model class and loader from kaggle_inference.py
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "kaggle_inference.py")).read(); keep = []
    for node in ast.parse(src).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in ("KneeDetector", "load_model"): keep.append(ast.get_source_segment(src, node))
    ns = {"torch": torch, "nn": nn, "F": F, "timm": timm, "gc": gc, "np": np}; exec("\n".join(keep), ns); return ns
ns = loader_ns(); rep = {"timm": timm.__version__, "torch": torch.__version__, "models": {}}
for e, arch in ENC.items():
    # ---- partial fine-tuning: byte copy of the fold-2 checkpoint
    xs = f"{P}/checkpoints/partial_{e}_fold2/fold2_final.pt"; xd = f"{OUT}/partial_{e}_fold2_final.pt"; shutil.copyfile(xs, xd)
    hx = sha(xd); assert hx == sha(xs)
    mx, _ = ns["load_model"](xd, arch, 224, "cpu"); ckx = torch.load(xd, map_location="cpu", weights_only=False)
    assert ckx["fold"] == 2 and ckx["res"] == 224 and list(ckx["lab"]) == LAB
    del mx; gc.collect()
    # ---- frozen encoder: pretrained encoder + fold-2 head (keep Meta's DINOv3 licence file with the dinov3s files)
    check_pretrained(e); kw = dict(pretrained=True, num_classes=0)
    if e != "resnet18": kw.update(img_size=224, global_pool="token")
    bb = timm.create_model(arch, **kw).eval()
    hp = f"{P}/runs/frozen/heads_{e}_224/head_fold2.pt"; hh = sha(hp)
    head = torch.load(hp, map_location="cpu")
    sd = {**{f"backbone.{k}": v.clone() for k, v in bb.state_dict().items()}, **{k: v.clone() for k, v in head.items()}}
    gp = "avg" if e == "resnet18" else "token"
    fd = f"{OUT}/frozen_{e}_fold2_final.pt"
    torch.save({"model": sd, "arch": arch, "res": 224, "lab": LAB, "global_pool": gp, "img_size": 224, "partial": "frozen",
                "epoch": "best", "fold": 2, "run": f"frozen_{e}_fold2", "head_sha256": hh}, fd)
    mf, _ = ns["load_model"](fd, arch, 224, "cpu"); msd = mf.state_dict()          # strict=True inside load_model
    enc_eq = all(torch.equal(msd[f"backbone.{k}"], v) for k, v in bb.state_dict().items())
    head_eq = all(torch.equal(msd[k], v) for k, v in head.items())
    torch.manual_seed(0); x = torch.rand(6, 3, 224, 224)
    with torch.no_grad(): fdiff = float((bb(x) - mf.backbone(x)).abs().max())
    rep["models"][e] = {"X_file": os.path.basename(xd), "X_sha256": hx, "F_file": os.path.basename(fd), "F_sha256": sha(fd), "head_sha256": hh,
                        "F_encoder_bit_identical": enc_eq, "F_head_bit_identical": head_eq, "F_keys_equal": set(msd) == set(sd),
                        "F_backbone_output_max_abs_diff": fdiff}
    assert enc_eq and head_eq and set(msd) == set(sd) and fdiff == 0.0, rep["models"][e]
    del bb, mf, head, sd; gc.collect()
print(json.dumps(rep, indent=1))
if REPORT: json.dump(rep, open(REPORT, "w"), indent=1)

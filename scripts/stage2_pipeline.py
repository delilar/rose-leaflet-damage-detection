"""Stage 2 v1: isolated nested proposals, C1-C8 training, OOF evaluation.

Run --preflight before --all. Inputs are read only. This implementation is a
dated protocol amendment, not evidence that experiments have been performed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

VARIANTS = [f"C{i}" for i in range(1, 9)]


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def json_hash(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_manifest(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ["width", "height", "fold", "coarse_fold", "num_boxes"]:
            r[k] = int(r[k])
    return rows


@dataclass
class Config:
    classifier_epochs: int = 20
    detector_epochs: int = 60
    classifier_batch: int = 16
    detector_batch: int = 16
    workers: int = 2
    alpha: float = .5
    aux_weight: float = .5
    tau_prior: float = 0.
    crop_padding_per_side: float = .10
    negative_max_iou: float = .35
    positive_min_iou: float = .50
    negative_min_conf: float = .05
    max_negatives_per_image: int = 10
    detector_conf: float = .001
    detector_nms: float = .65
    max_candidates: int = 100
    lr: float = 1e-4
    weight_decay: float = .01
    seed: int = 20261210
    fold_column: str = "fold"
    annotation_policy: str = "implicit_background_no_manual_recheck_user_2026-12-10"
    tuning: str = "fixed_defaults_no_outer_test_selection"
    final_checkpoint_storage: str = "float16_model_only"
    crop_cache_root: str = "/content/rose_stage2_crop_cache"


def preflight(data, stage1, output, cfg):
    errors, warnings = [], []
    if cfg.tau_prior != 0:
        errors.append("This fixed-default amendment requires tau_prior=0; no fitted prior calibration is implemented")
    manifest = stage1 / "clean_manifest_v35_frozen.csv"
    required_cols = {"filename", "stem", "sha256", "width", "height", "fold", "coarse_fold", "group_id", "coarse_group_id", "domain", "num_boxes"}
    rows = []
    if not manifest.is_file():
        errors.append(f"Missing frozen manifest: {manifest}")
    else:
        try:
            rows = read_manifest(manifest)
            if not rows or not required_cols.issubset(rows[0]):
                errors.append("Frozen manifest schema is incomplete")
            if len({r["filename"] for r in rows}) != len(rows):
                errors.append("Repeated filename in manifest")
            if len({r["stem"] for r in rows}) != len(rows):
                errors.append("Repeated annotation stem in manifest")
            if set(r[cfg.fold_column] for r in rows) != set(range(1, 6)):
                errors.append("Exactly five frozen folds are required")
            group_col = "coarse_group_id" if cfg.fold_column == "coarse_fold" else "group_id"
            groups = {}
            for r in rows:
                groups.setdefault(r[group_col], set()).add(r[cfg.fold_column])
                if Path(r["filename"]).name != r["filename"] or Path(r["stem"]).name != r["stem"]:
                    errors.append("Unsafe filename/stem in manifest")
                    break
            if any(len(v) != 1 for v in groups.values()):
                errors.append(f"Related {group_col} occurs in different folds")
            if cfg.fold_column == "coarse_fold":
                fine_groups = {}
                for r in rows:
                    fine_groups.setdefault(r["group_id"], set()).add(r["coarse_fold"])
                if any(len(v) != 1 for v in fine_groups.values()):
                    errors.append("Frozen coarse folds split a fine group. Build a separate union-group manifest first; automatic coarse sensitivity is blocked")
            missing_images = [r["filename"] for r in rows if not (data / "images" / r["filename"]).is_file()]
            missing_labels = [r["stem"] for r in rows if not (data / "labels" / (r["stem"] + ".txt")).is_file()]
            if missing_images:
                errors.append(f"Missing images: {len(missing_images)}; first={missing_images[:3]}")
            if missing_labels:
                errors.append(f"Missing labels: {len(missing_labels)}; first={missing_labels[:3]}")
            if cfg.fold_column == "fold":
                for k in range(1, 6):
                    pt = stage1 / "trained_weights_ema" / "yolo11s_800" / f"fold_{k}_ema_last.pt"
                    if not pt.is_file():
                        errors.append(f"Missing outer detector checkpoint: {pt}")
            else:
                warnings.append("Coarse CV requires new outer detectors; fine-fold checkpoints are never reused")
        except (ValueError, KeyError) as e:
            errors.append(f"Manifest invalid: {e}")
    packages = {p: importlib.util.find_spec(p) is not None for p in ["torch", "torchvision", "timm", "numpy", "pandas", "PIL", "ultralytics", "torchmetrics", "pycocotools", "cv2"]}
    if not all(packages.values()):
        errors.append("ML dependencies are missing: " + ", ".join(k for k, v in packages.items() if not v))
    warnings.append("Unannotated candidates below IoU .35 are implicit negatives by user instruction; their true class and effect are unverified")
    warnings.append("Stage-1 OOF candidates are NEVER used as classifier training input")
    report = {"time_utc": utc(), "status": "ready" if not errors else "not_ready", "images": len(rows), "packages": packages, "errors": errors, "warnings": warnings, "config": asdict(cfg)}
    write_json(output / "preflight.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report, rows


def load_ml():
    global np, torch, cv2, Image, T, DataLoader, Dataset, models
    import numpy as np
    import torch
    import cv2
    from PIL import Image
    from torchvision import transforms as T
    from torch.utils.data import DataLoader, Dataset
    import stage2_models as models
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for full training. Use Colab T4; CPU is allowed only for --smoke")


def fix_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


class Run:
    def __init__(self, data, stage1, output, rows, cfg, variants, folds):
        self.data, self.stage1, self.output = data, stage1, output
        self.rows, self.cfg, self.variants, self.folds = rows, cfg, variants, folds
        self.by_name = {r["filename"]: r for r in rows}
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.gt = {}
        label_hashes = {}
        for r in rows:
            path = data / "labels" / (r["stem"] + ".txt")
            label_hashes[r["stem"]] = digest(path)
            boxes, labels = [], []
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                if not line.strip():
                    continue
                p = line.split()
                if len(p) != 5 or int(p[0]) not in (0, 1, 2):
                    raise ValueError(f"Invalid annotation: {path}: {line}")
                c = int(p[0]); x, y, w, h = map(float, p[1:])
                if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
                    raise ValueError(f"Invalid box: {path}")
                W, H = r["width"], r["height"]
                b = [max(0., (x-w/2)*W), max(0., (y-h/2)*H), min(float(W), (x+w/2)*W), min(float(H), (y+h/2)*H)]
                if b[2] <= b[0] or b[3] <= b[1]:
                    raise ValueError(f"Degenerate annotation: {path}")
                boxes.append(b); labels.append(c)
            if len(boxes) != r["num_boxes"]:
                raise ValueError(f"Annotation count changed: {path}")
            self.gt[r["filename"]] = {"boxes": boxes, "labels": labels}
        signature = {"config": asdict(cfg), "manifest_sha256": digest(stage1 / "clean_manifest_v35_frozen.csv"), "label_hashes": label_hashes,
                     "code": {p.name: digest(p) for p in [Path(__file__), Path(models.__file__)]}}
        self.run_hash = json_hash(signature)
        identity_file = output / "run_identity.json"
        if identity_file.is_file() and json.loads(identity_file.read_text(encoding="utf-8"))["run_hash"] != self.run_hash:
            raise RuntimeError("Output belongs to different inputs/config/code. Choose a new --output directory; no checkpoint was overwritten")
        write_json(identity_file, {"time_utc": utc(), "run_hash": self.run_hash, **signature})
        self.status("initialized")

    def status(self, phase, **kwargs):
        write_json(self.output / "status.json", {"time_utc": utc(), "phase": phase, "run_hash": self.run_hash, **kwargs})
        print(f"[{utc()}] {phase} {kwargs}", flush=True)

    def split_rows(self, fold, excluded=()):
        return [r for r in self.rows if r[self.cfg.fold_column] == fold and r[self.cfg.fold_column] not in excluded]

    def validate_images(self):
        marker = self.output / "image_integrity.json"
        if marker.is_file() and json.loads(marker.read_text())["run_hash"] == self.run_hash:
            return
        for i, r in enumerate(self.rows):
            path = self.data / "images" / r["filename"]
            if digest(path) != r["sha256"]:
                raise ValueError(f"Image SHA-256 mismatch: {path}")
            with Image.open(path) as im:
                if im.size != (r["width"], r["height"]):
                    raise ValueError(f"Image geometry mismatch: {path}")
            if i % 50 == 0:
                print(f"Image integrity {i}/{len(self.rows)}", flush=True)
        write_json(marker, {"time_utc": utc(), "run_hash": self.run_hash, "verified": len(self.rows)})

    def detector(self, excluded):
        """Fit a fresh detector excluding every outer/inner test fold.

        An unordered excluded pair is shared by two outer folds, which reduces
        duplicate work without changing training membership.
        """
        from ultralytics import YOLO
        excluded = tuple(sorted(set(excluded)))
        train_rows = [r for r in self.rows if r[self.cfg.fold_column] not in excluded]
        if not train_rows:
            raise ValueError("Empty detector train set")
        tag = "exclude_" + "_".join(map(str, excluded))
        directory = self.output / "nested_detectors" / tag
        directory.mkdir(parents=True, exist_ok=True)
        signature = {"run_hash": self.run_hash, "excluded_folds": excluded,
                     "train_files": sorted(r["filename"] for r in train_rows), "epochs": self.cfg.detector_epochs}
        sig = json_hash(signature)
        marker = directory / "complete.json"
        last = directory / "fit" / "weights" / "last.pt"
        configfile = directory / "membership.json"
        if configfile.is_file() and json.loads(configfile.read_text())["signature"] != sig:
            raise RuntimeError(f"Detector membership mismatch: {directory}")
        write_json(configfile, {"signature": sig, **signature})
        if marker.is_file():
            saved = json.loads(marker.read_text())
            if not last.is_file() or saved["checkpoint_sha256"] != digest(last):
                raise RuntimeError(f"Detector checkpoint integrity failed: {last}")
            return last
        txt = directory / "train.txt"
        dummy = directory / "train_dummy_val.txt"
        imagepaths = [str((self.data / "images" / r["filename"]).resolve()) for r in train_rows]
        txt.write_text("\n".join(imagepaths) + "\n", encoding="utf-8")
        dummy.write_text("\n".join(imagepaths[:16]) + "\n", encoding="utf-8")
        import yaml
        yamlpath = directory / "train.yaml"
        yamlpath.write_text(yaml.safe_dump({"path": str(self.data.resolve()), "train": str(txt.resolve()), "val": str(dummy.resolve()),
                                             "names": {0: "Infectious", 1: "Sunburn", 2: "Mixed"}}), encoding="utf-8")
        # Test paths are absent from YAML and from the trainer's val list.
        self.status("nested_detector_training", excluded=list(excluded), train_images=len(train_rows))
        if last.is_file():
            logs_path = directory / "fit" / "results.csv"
            prior_logs = []
            if logs_path.is_file():
                with logs_path.open(encoding="utf-8") as f:
                    prior_logs = list(csv.DictReader(f))
            if len(prior_logs) >= self.cfg.detector_epochs:
                # Colab may stop between final trainer save and our marker.
                # Ultralytics final last.pt is stripped and cannot be resumed.
                checked_model = YOLO(str(last))
                del checked_model
                write_json(marker, {"time_utc": utc(), "signature": sig, "checkpoint_sha256": digest(last), "epochs": len(prior_logs), "recovered_final_save": True})
                return last
            ck = torch.load(last, map_location="cpu", weights_only=False)
            if ck.get("epoch", -1) < 0 or ck.get("optimizer") is None:
                raise RuntimeError(f"Checkpoint is stripped but final epoch evidence is absent: {last}; keep it for inspection")
            del ck
            YOLO(str(last)).train(resume=True)
        else:
            YOLO("yolo11s.pt").train(data=str(yamlpath), epochs=self.cfg.detector_epochs, imgsz=800,
                batch=self.cfg.detector_batch, nbs=16, workers=self.cfg.workers,
                seed=self.cfg.seed + sum(17**i * v for i, v in enumerate(excluded)), deterministic=True,
                optimizer="AdamW", lr0=.001, cos_lr=True, warmup_epochs=3., patience=0,
                val=False, save=True, save_period=-1, plots=False, verbose=False,
                project=str(directory), name="fit", exist_ok=True, close_mosaic=10,
                mosaic=1., mixup=0., auto_augment=None, erasing=0., hsv_h=.015,
                hsv_s=.3, hsv_v=.3, degrees=5., fliplr=.5, flipud=0.)
        if not last.is_file():
            raise RuntimeError(f"No final detector checkpoint: {last}")
        # Ultralytics may retain best.pt, but only final last.pt is ever loaded.
        with (directory / "fit" / "results.csv").open(encoding="utf-8") as f:
            logs = list(csv.DictReader(f))
        if len(logs) < self.cfg.detector_epochs:
            raise RuntimeError(f"Detector has only {len(logs)} completed epochs; not marked complete")
        write_json(marker, {"time_utc": utc(), "signature": sig, "checkpoint_sha256": digest(last), "epochs": len(logs)})
        torch.cuda.empty_cache()
        return last

    def proposals(self, checkpoint, rows, destination, excluded):
        from ultralytics import YOLO
        from torchvision.ops import nms
        from ultralytics.utils.ops import xywh2xyxy
        pt_hash = digest(checkpoint)
        expected = {"run_hash": self.run_hash, "checkpoint_sha256": pt_hash, "excluded_folds": list(excluded), "filenames": sorted(r["filename"] for r in rows)}
        sidecar = destination.with_suffix(".provenance.json")
        if destination.is_file() and sidecar.is_file():
            saved = json.loads(sidecar.read_text())
            if saved.get("signature") != json_hash(expected) or saved.get("payload_sha256") != digest(destination):
                raise RuntimeError(f"Proposal cache provenance mismatch: {destination}")
            return json.loads(destination.read_text(encoding="utf-8"))
        if any(r[self.cfg.fold_column] not in excluded for r in rows):
            raise AssertionError("Proposal image occurred in generator training")
        detector = YOLO(str(checkpoint)).model.to(self.device).float().eval()
        result = {}
        for i, r in enumerate(rows):
            im = cv2.imread(str(self.data / "images" / r["filename"]))
            if im is None:
                raise ValueError(f"Cannot decode {r['filename']}")
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            H, W = im.shape[:2]
            ratio = min(800/H, 800/W)
            nw, nh = round(W*ratio), round(H*ratio)
            dw, dh = (800-nw)/2, (800-nh)/2
            left, top = round(dw-.1), round(dh-.1)
            rgb = cv2.resize(im, (nw, nh))
            rgb = cv2.copyMakeBorder(rgb, top, round(dh+.1), left, round(dw+.1), cv2.BORDER_CONSTANT, value=(114,114,114))
            inp = torch.from_numpy(rgb).permute(2,0,1)[None].float().to(self.device)/255
            with torch.inference_mode():
                raw = detector(inp)
                pred = raw[0] if isinstance(raw, (tuple,list)) else raw
                pred = pred[0]
                if pred.shape[0] < pred.shape[1]:
                    pred = pred.T
                if pred.ndim != 2 or pred.shape[1] != 7:
                    raise RuntimeError(f"Unexpected YOLO11 decoder shape {tuple(pred.shape)}; no silent adapter")
                boxes = xywh2xyxy(pred[:,:4])
                boxes[:,[0,2]] = ((boxes[:,[0,2]]-left)/ratio).clamp(0,W)
                boxes[:,[1,3]] = ((boxes[:,[1,3]]-top)/ratio).clamp(0,H)
                scores = pred[:,4:7].clamp(0,1)
                loc = scores.max(1).values
                valid = (loc >= self.cfg.detector_conf) & (boxes[:,2]>boxes[:,0]+1) & (boxes[:,3]>boxes[:,1]+1)
                boxes, scores, loc = boxes[valid], scores[valid], loc[valid]
                keep = nms(boxes,loc,self.cfg.detector_nms)[:self.cfg.max_candidates]
                result[r["filename"]] = {"boxes_xyxy": boxes[keep].cpu().tolist(), "loc_scores": loc[keep].cpu().tolist(), "m0_scores_3": scores[keep].cpu().tolist(), "fold": r[self.cfg.fold_column]}
            if i % 25 == 0:
                print(f"Proposals {destination.name}: {i}/{len(rows)}", flush=True)
        del detector
        torch.cuda.empty_cache()
        write_json(destination, result)
        write_json(sidecar, {"signature": json_hash(expected), **expected, "payload_sha256": digest(destination)})
        return result

    def prepare(self):
        self.validate_images()
        for outer in self.folds:
            bank_path = self.output / f"fold_{outer}" / "train_bank.json"
            if bank_path.is_file():
                bank = json.loads(bank_path.read_text(encoding="utf-8"))
                if bank["run_hash"] != self.run_hash:
                    raise RuntimeError("Train bank signature mismatch")
                continue
            bank = []
            for r in self.rows:
                if r[self.cfg.fold_column] == outer:
                    continue
                for gi,(b,c) in enumerate(zip(self.gt[r["filename"]]["boxes"], self.gt[r["filename"]]["labels"])):
                    bank.append({"filename":r["filename"], "box":b, "target":c+1, "kind":"GT", "id":f"{r['filename']}::gt::{gi}"})
            for inner in range(1,6):
                if inner == outer:
                    continue
                excluded = tuple(sorted((outer,inner)))
                checkpoint = self.detector(excluded)
                pred = self.proposals(checkpoint, self.split_rows(inner), self.output / "nested_proposals" / f"outer_{outer}_inner_{inner}.json", excluded)
                for filename,p in pred.items():
                    g = self.gt[filename]
                    pb = np.asarray(p["boxes_xyxy"],dtype=np.float32).reshape(-1,4)
                    gb = np.asarray(g["boxes"],dtype=np.float32).reshape(-1,4)
                    overlaps = iou_matrix(pb,gb)
                    neg_count=0
                    for j,b in enumerate(pb):
                        best = float(overlaps[j].max()) if len(gb) else 0.
                        if best >= self.cfg.positive_min_iou:
                            target = g["labels"][int(overlaps[j].argmax())]+1
                            kind="matched_proposal"
                        elif best < self.cfg.negative_max_iou and p["loc_scores"][j]>=self.cfg.negative_min_conf and neg_count<self.cfg.max_negatives_per_image:
                            target=0; kind="implicit_background"; neg_count+=1
                        else:
                            continue
                        bank.append({"filename":filename,"box":b.tolist(),"target":target,"kind":kind,"id":f"{filename}::inner{inner}::{j}"})
            if any(self.by_name[x["filename"]][self.cfg.fold_column] == outer for x in bank):
                raise AssertionError("Outer test entered classifier train bank")
            write_json(bank_path,{"run_hash":self.run_hash,"outer_fold":outer,"annotation_policy":self.cfg.annotation_policy,"samples":bank})
            self.status("train_bank_prepared",outer_fold=outer,samples=len(bank))
        self.status("prepared")

    def fit(self):
        from torch.utils.data import Dataset, DataLoader
        cfg=self.cfg
        class Crops(Dataset):
            def __init__(self, run, samples, size, training):
                self.run,self.samples=run,samples
                self.size=size
                self.cache_root=Path(cfg.crop_cache_root)/run.run_hash/f"fold_{outer}"/str(size)
                ops=[]
                if training:
                    ops.extend([T.RandomHorizontalFlip(.5),T.RandomRotation(5)])
                ops.extend([T.ToTensor(),T.Normalize((.485,.456,.406),(.229,.224,.225))])
                self.transform=T.Compose(ops)
            def __len__(self): return len(self.samples)
            def __getitem__(self,i):
                s=self.samples[i]
                key=json_hash({"sample_id":s["id"],"box":s["box"],"size":self.size,"padding":cfg.crop_padding_per_side})
                path=self.cache_root/key[:2]/(key+".png")
                crop=load_cached_resized_crop(self.run.data/"images"/s["filename"],s["box"],cfg.crop_padding_per_side,self.size,path)
                return self.transform(crop),s["target"]
        for outer in self.folds:
            bank=json.loads((self.output/f"fold_{outer}"/"train_bank.json").read_text(encoding="utf-8"))
            samples=bank["samples"]
            for variant in self.variants:
                directory=self.output/f"fold_{outer}"/variant
                directory.mkdir(parents=True,exist_ok=True)
                last=directory/"last.pt"; completed=directory/"complete.json"
                if completed.is_file():
                    m=json.loads(completed.read_text())
                    if m["run_hash"]!=self.run_hash or not last.is_file() or m["checkpoint_sha256"]!=digest(last):
                        raise RuntimeError("Classifier checkpoint signature mismatch")
                    continue
                fix_seed(cfg.seed+outer)
                model=models.make_model(variant,pretrained=not last.is_file()).to(self.device)
                opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=cfg.weight_decay)
                scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=cfg.classifier_epochs)
                scaler=torch.amp.GradScaler("cuda",enabled=self.device=="cuda")
                start=0; history=[]
                if last.is_file():
                    ck=torch.load(last,map_location="cpu",weights_only=False)
                    if ck["run_hash"]!=self.run_hash or ck["variant"]!=variant or ck["outer_fold"]!=outer:
                        raise RuntimeError("Refusing classifier resume on different inputs")
                    if recover_completed_classifier(ck,model,last,completed,self.run_hash,variant,outer,cfg.classifier_epochs):
                        del ck,model,opt,scheduler,scaler
                        torch.cuda.empty_cache()
                        continue
                    model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
                    scheduler.load_state_dict(ck["scheduler"]); scaler.load_state_dict(ck["scaler"])
                    start=ck["epoch"]+1; history=ck["history"]
                    torch.set_rng_state(ck["torch_rng"].cpu())
                    if ck.get("cuda_rng") is not None: torch.cuda.set_rng_state_all([s.cpu() for s in ck["cuda_rng"]])
                    random.setstate(ck["python_rng"]); np.random.set_state(ck["numpy_rng"])
                    del ck
                dataset=Crops(self,samples,model.input_size,True)
                for epoch in range(start,cfg.classifier_epochs):
                    generator=torch.Generator().manual_seed(cfg.seed+outer*1000+epoch)
                    loader=DataLoader(dataset,batch_size=cfg.classifier_batch,shuffle=True,num_workers=cfg.workers,pin_memory=self.device=="cuda",generator=generator)
                    model.train(); total=0.; n=0; t0=time.perf_counter()
                    for x,y in loader:
                        x,y=x.to(self.device,non_blocking=True),y.to(self.device,non_blocking=True)
                        opt.zero_grad(set_to_none=True)
                        with torch.autocast(device_type=self.device,enabled=self.device=="cuda"):
                            out=model(x)
                            loss=models.loss(out,y,variant,aux_weight=cfg.aux_weight)
                        if not torch.isfinite(loss): raise FloatingPointError("Nonfinite training loss")
                        scaler.scale(loss).backward(); scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
                        scaler.step(opt); scaler.update()
                        total+=float(loss.detach())*len(x); n+=len(x)
                        del out,loss,x,y
                    scheduler.step()
                    history.append({"epoch":epoch+1,"loss":total/n,"seconds":time.perf_counter()-t0})
                    ck={"run_hash":self.run_hash,"variant":variant,"outer_fold":outer,"epoch":epoch,
                        "model":model.state_dict(),"optimizer":opt.state_dict(),"scheduler":scheduler.state_dict(),"scaler":scaler.state_dict(),"history":history,
                        "torch_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state_all() if self.device=="cuda" else None,
                        "python_rng":random.getstate(),"numpy_rng":np.random.get_state()}
                    tmp=last.with_suffix(".tmp.pt"); torch.save(ck,tmp); os.replace(tmp,last)
                    del ck,loader
                    write_csv(directory/"history.csv",history)
                    self.status("classifier_training",outer_fold=outer,variant=variant,epoch=epoch+1,total_epochs=cfg.classifier_epochs,loss=total/n)
                save_compact_classifier(last,model,self.run_hash,variant,outer,cfg.classifier_epochs-1,history)
                write_json(completed,{"run_hash":self.run_hash,"checkpoint_sha256":digest(last),"epochs":cfg.classifier_epochs,"storage_dtype":"float16","time_utc":utc()})
                del model,opt,scheduler,scaler,dataset
                torch.cuda.empty_cache()
        self.status("trained")

    def outer_candidates(self,outer):
        test=self.split_rows(outer)
        if self.cfg.fold_column=="fold":
            pt=self.stage1/"trained_weights_ema"/"yolo11s_800"/f"fold_{outer}_ema_last.pt"
        else:
            pt=self.detector((outer,))
        # Recompute from frozen weights for explicit provenance and decoder checks;
        # the historical global cache is retained untouched.
        return self.proposals(pt,test,self.output/f"fold_{outer}"/"outer_candidates.json",(outer,))

    def infer(self,outer,variant,candidates):
        directory=self.output/f"fold_{outer}"/variant
        complete=json.loads((directory/"complete.json").read_text())
        pt=directory/"last.pt"
        if complete["run_hash"]!=self.run_hash or complete["checkpoint_sha256"]!=digest(pt): raise RuntimeError("Invalid final classifier")
        model=models.make_model(variant,pretrained=False).to(self.device).eval()
        ck=torch.load(pt,map_location="cpu",weights_only=False); model.load_state_dict(ck["model"])
        del ck
        transform=T.Compose([T.Resize((model.input_size,model.input_size)),T.ToTensor(),T.Normalize((.485,.456,.406),(.229,.224,.225))])
        prediction={}; oracle=[]; matched=[]; attention_rows=[]
        attention_directory=directory/"attention"
        for r in self.split_rows(outer):
            fn=r["filename"]; p=candidates[fn]; g=self.gt[fn]
            with Image.open(self.data/"images"/fn) as opened:
                im=opened.convert("RGB")
                boxes=p["boxes_xyxy"]
                q=[]
                for start in range(0,len(boxes),self.cfg.classifier_batch):
                    batch=boxes[start:start+self.cfg.classifier_batch]
                    x=torch.stack([transform(crop_rgb(im,b,self.cfg.crop_padding_per_side)) for b in batch]).to(self.device)
                    with torch.inference_mode(),torch.autocast(device_type=self.device,enabled=self.device=="cuda"):
                        probs=models.probabilities(model(x),variant,tau_prior=self.cfg.tau_prior)
                    q.extend(probs.float().cpu().tolist())
                q=np.asarray(q,dtype=np.float32).reshape(-1,4)
                loc=np.asarray(p["loc_scores"],dtype=np.float32)
                scores=loc[:,None]**(1-self.cfg.alpha)*q[:,1:]**self.cfg.alpha
                # A and B are both given exactly the same explicit Bg rejection.
                rejected=q.argmax(1)==0
                scores[rejected]=0.
                prediction[fn]={"boxes_xyxy":boxes,"scores_3":scores.tolist(),"q_4":q.tolist(),"loc_scores":p["loc_scores"],"background_rejected":rejected.tolist(),"outer_fold":outer}
                overlap=iou_matrix(np.asarray(boxes,dtype=np.float32).reshape(-1,4),np.asarray(g["boxes"],dtype=np.float32).reshape(-1,4))
                for pi,gi in match_geometry(overlap):
                    matched.append({"filename":fn,"true":g["labels"][gi]+1,"q":q[pi].tolist()})
                # GT-only classification is separate from detector end-to-end AP.
                for start in range(0,len(g["boxes"]),self.cfg.classifier_batch):
                    batch=g["boxes"][start:start+self.cfg.classifier_batch]
                    x=torch.stack([transform(crop_rgb(im,b,self.cfg.crop_padding_per_side)) for b in batch]).to(self.device)
                    with torch.inference_mode(),torch.autocast(device_type=self.device,enabled=self.device=="cuda"):
                        output=model(x)
                        oq=models.probabilities(output,variant,tau_prior=self.cfg.tau_prior).float().cpu().numpy()
                    for j,prob in enumerate(oq):
                        gi=start+j; oracle.append({"filename":fn,"true":g["labels"][gi]+1,"q":prob.tolist()})
                        if variant in ("C5","C7") and g["labels"][gi]==2 and output.get("attention") is not None:
                            A=output["attention"][j].float().detach().cpu().numpy().reshape(2,-1)
                            A=A/np.maximum(A.sum(1,keepdims=True),1e-12)
                            middle=.5*(A[0]+A[1])
                            jsd=.5*float(np.sum(A[0]*np.log(np.maximum(A[0],1e-12)/np.maximum(middle,1e-12)))+np.sum(A[1]*np.log(np.maximum(A[1],1e-12)/np.maximum(middle,1e-12))))
                            attention_directory.mkdir(parents=True,exist_ok=True)
                            name=hashlib.sha256(f"{fn}::{gi}".encode()).hexdigest()[:20]
                            np.savez_compressed(attention_directory/(name+".npz"),attention=A,box=np.asarray(batch[j]),q=prob)
                            attention_rows.append({"filename":fn,"gt_index":gi,"coarse_group_id":r["coarse_group_id"],"jsd_nats":jsd,"map_file":str(Path("attention")/(name+".npz"))})
        write_json(directory/"predictions.json",{"run_hash":self.run_hash,"variant":variant,"prediction":prediction})
        write_json(directory/"oracle_gt_classification.json",oracle)
        write_json(directory/"matched_classification.json",matched)
        write_csv(directory/"attention_jsd.csv",attention_rows)
        del model
        torch.cuda.empty_cache()
        return prediction,oracle,matched

    def evaluate(self):
        all_predictions={v:{} for v in self.variants}
        all_predictions["M0_agn"]={}
        tables=[]; cls_tables=[]
        for outer in self.folds:
            candidates=self.outer_candidates(outer)
            all_predictions["M0_agn"].update({fn:{"boxes_xyxy":p["boxes_xyxy"],"scores_3":p["m0_scores_3"]} for fn,p in candidates.items()})
            for variant in self.variants:
                self.status("evaluating",outer_fold=outer,variant=variant)
                pred,oracle,matched=self.infer(outer,variant,candidates)
                all_predictions[variant].update(pred)
                for mode in ("A","B"):
                    for subset in ("All","Author","External"):
                        names=[r["filename"] for r in self.split_rows(outer) if subset=="All" or r["domain"]==subset]
                        if names: tables.append({"model":variant,"fold":outer,"subset":subset,"mode":mode,**evaluate_ap(pred,self.gt,names,mode)})
                for name,samples in [("Oracle_GT",oracle),("Matched_IoU0.5",matched)]:
                    cls_tables.append({"model":variant,"fold":outer,"task":name,**classification_metrics(samples)})
        names=[r["filename"] for r in self.rows if r[self.cfg.fold_column] in self.folds]
        for model,pred in all_predictions.items():
            for mode in ("A","B"):
                for subset in ("All","Author","External"):
                    subnames=[fn for fn in names if subset=="All" or self.by_name[fn]["domain"]==subset]
                    if subnames: tables.append({"model":model,"fold":"pooled","subset":subset,"mode":mode,**evaluate_ap(pred,self.gt,subnames,mode)})
        write_csv(self.output/"metrics_detection.csv",tables)
        write_csv(self.output/"metrics_classification.csv",cls_tables)
        means=[]
        for v in self.variants:
            for subset in ("All","Author","External"):
                for mode in ("A","B"):
                    vals=[r["map_50_95"] for r in tables if r["model"]==v and r["subset"]==subset and r["mode"]==mode and isinstance(r["fold"],int)]
                    if vals: means.append({"model":v,"subset":subset,"mode":mode,"n_folds":len(vals),"fold_mean_map_50_95":float(np.mean(vals)),"fold_sd_map_50_95":float(np.std(vals,ddof=1)) if len(vals)>1 else None})
        write_csv(self.output/"metrics_fold_mean_sd.csv",means)
        write_json(self.output/"all_oof_predictions.json",all_predictions)
        write_json(self.output/"targets.json",{n:self.gt[n] for n in names})
        if set(self.folds)==set(range(1,6)):
            self.status("bootstrap",replicates=2000)
            run_bootstrap(self.rows,all_predictions,self.gt,self.output,self.cfg.seed)
        self.status("evaluation_complete",folds=self.folds,variants=self.variants,
            unresolved=["MobileSAM mask review not performed", "Pointing Game requires 120 independent annotations", "Healthy-control FP/image and latency curve not measured", "Fine and coarse CV are separate jobs; this job uses "+self.cfg.fold_column,
                        "Incomplete annotations accepted without recheck; error magnitude is unknown"])


def save_compact_classifier(path,model,run_hash,variant,outer_fold,epoch,history):
    """Atomically serialize FINISHED weights only; partial checkpoints stay full.

    FP16 storage is a prospective disk-quota amendment shared by C1-C8. Model
    training remains FP32/AMP. Loading converts stored weights back to FP32;
    small quantization changes in later inference are possible and disclosed.
    """
    state={}
    for name,value in model.state_dict().items():
        tensor=value.detach().cpu()
        tensor=tensor.to(dtype=torch.float16) if torch.is_floating_point(tensor) else tensor.clone()
        if torch.is_floating_point(tensor) and not bool(torch.isfinite(tensor).all()):
            raise FloatingPointError(f"Cannot serialize nonfinite compact parameter: {name}")
        state[name]=tensor
    checkpoint={"run_hash":run_hash,"variant":variant,"outer_fold":outer_fold,"epoch":epoch,
        "completed_epochs":epoch+1,"history":history,"model":state,
        "completed_checkpoint":True,"storage_dtype":"float16"}
    path=Path(path)
    tmp=path.with_suffix(".compact.tmp.pt")
    torch.save(checkpoint,tmp)
    os.replace(tmp,path)


def recover_completed_classifier(checkpoint,model,path,marker,run_hash,variant,outer_fold,epochs):
    """Recover a final-save/marker interruption without optimizer or training."""
    if not checkpoint.get("completed_checkpoint",False):
        return False
    if (checkpoint.get("run_hash")!=run_hash or checkpoint.get("variant")!=variant
        or checkpoint.get("outer_fold")!=outer_fold or checkpoint.get("epoch")!=epochs-1
        or checkpoint.get("completed_epochs")!=epochs or checkpoint.get("storage_dtype")!="float16"):
        raise RuntimeError("Invalid completed classifier metadata; refusing resume")
    history=checkpoint.get("history",[])
    if len(history)!=epochs or any(row.get("epoch")!=i+1 for i,row in enumerate(history)):
        raise RuntimeError("Completed classifier has incomplete epoch evidence")
    state=checkpoint.get("model",{})
    expected=model.state_dict()
    if set(state)!=set(expected):
        raise RuntimeError("Completed classifier state keys differ from the architecture")
    for name,value in state.items():
        ref=expected[name]
        if not isinstance(value,torch.Tensor) or value.shape!=ref.shape:
            raise RuntimeError(f"Invalid completed classifier tensor: {name}")
        wanted=torch.float16 if torch.is_floating_point(ref) else ref.dtype
        if value.dtype!=wanted or (torch.is_floating_point(value) and not bool(torch.isfinite(value).all())):
            raise RuntimeError(f"Invalid completed classifier dtype/value: {name}")
    model.load_state_dict(state,strict=True)
    write_json(marker,{"run_hash":run_hash,"checkpoint_sha256":digest(path),"epochs":epochs,
        "storage_dtype":"float16","recovered_completed_checkpoint":True,"time_utc":utc()})
    return True


def load_cached_resized_crop(source,box,padding,size,cache_path):
    """Lossless local PNG cache of the EXACT Resize-before-augmentation pixels."""
    cache_path=Path(cache_path)
    if cache_path.is_file():
        try:
            with Image.open(cache_path) as opened:
                cached=opened.convert("RGB")
                if cached.size!=(size,size):
                    raise ValueError(f"Cached crop has wrong dimensions: {cache_path}")
                return cached
        except OSError:
            # Rebuild only this derived cache file if an earlier write failed.
            pass
    with Image.open(source) as opened:
        crop=crop_rgb(opened.convert("RGB"),box,padding)
        resized=T.Resize((size,size))(crop)
    cache_path.parent.mkdir(parents=True,exist_ok=True)
    tmp=cache_path.with_name(cache_path.stem+f".{os.getpid()}.tmp.png")
    resized.save(tmp,format="PNG")
    os.replace(tmp,cache_path)
    return resized


def crop_rgb(im,box,padding):
    x1,y1,x2,y2=box; w,h=x2-x1,y2-y1
    bounds=(max(0,int(math.floor(x1-padding*w))),max(0,int(math.floor(y1-padding*h))),min(im.width,int(math.ceil(x2+padding*w))),min(im.height,int(math.ceil(y2+padding*h))))
    if bounds[2]<=bounds[0] or bounds[3]<=bounds[1]: raise ValueError("Degenerate crop")
    return im.crop(bounds)


def iou_matrix(a,b):
    if not len(a) or not len(b): return np.zeros((len(a),len(b)),dtype=np.float32)
    lo=np.maximum(a[:,None,:2],b[None,:,:2]); hi=np.minimum(a[:,None,2:],b[None,:,2:])
    inter=np.maximum(hi-lo,0).prod(2)
    aa=np.maximum(a[:,2:]-a[:,:2],0).prod(1); bb=np.maximum(b[:,2:]-b[:,:2],0).prod(1)
    return inter/np.maximum(aa[:,None]+bb[None,:]-inter,1e-12)


def match_geometry(iou,threshold=.5):
    pi,gi=np.where(iou>=threshold)
    order=np.argsort(-iou[pi,gi],kind="stable")
    usedp,usedg=set(),set(); matches=[]
    for k in order:
        p,g=int(pi[k]),int(gi[k])
        if p not in usedp and g not in usedg:
            matches.append((p,g)); usedp.add(p); usedg.add(g)
    return matches


def detection_records(pred,mode):
    boxes=np.asarray(pred["boxes_xyxy"],dtype=np.float32).reshape(-1,4)
    scores=np.asarray(pred["scores_3"],dtype=np.float32).reshape(-1,3)
    if mode=="A":
        b=np.repeat(boxes,3,axis=0); s=scores.reshape(-1); c=np.tile(np.arange(3),len(boxes))
    else:
        b=boxes; s=scores.max(1) if len(scores) else np.zeros(0); c=scores.argmax(1) if len(scores) else np.zeros(0,dtype=int)
    keep=np.where(s>=.001)[0]; keep=keep[np.argsort(-s[keep],kind="stable")[:100]]
    return b[keep],s[keep],c[keep]


def evaluate_ap(predictions,targets,names,mode):
    from torchmetrics.detection.mean_ap import MeanAveragePrecision
    evaluator=MeanAveragePrecision(box_format="xyxy",iou_type="bbox",class_metrics=True,max_detection_thresholds=[1,10,100])
    ps,ts=[],[]
    for fn in names:
        b,s,c=detection_records(predictions[fn],mode)
        ps.append({"boxes":torch.as_tensor(b,dtype=torch.float32),"scores":torch.as_tensor(s,dtype=torch.float32),"labels":torch.as_tensor(c,dtype=torch.int64)})
        gt=targets[fn]
        ts.append({"boxes":torch.as_tensor(gt["boxes"],dtype=torch.float32).reshape(-1,4),"labels":torch.as_tensor(gt["labels"],dtype=torch.int64)})
    evaluator.update(ps,ts); out=evaluator.compute()
    result={"images":len(names),"map_50_95":float(out["map"]),"map_50":float(out["map_50"]),"AP_Inf":None,"AP_Sun":None,"AP_Mixed":None}
    for c,ap in zip(out["classes"].reshape(-1).tolist(),out["map_per_class"].reshape(-1).tolist()):
        result[["AP_Inf","AP_Sun","AP_Mixed"][c]]=ap
    return result


def classification_metrics(samples):
    if not samples: return {"objects":0,"macro_f1_3target":None,"recall_mixed":None,"ECE15":None,"background_rejections":0}
    true=np.asarray([x["true"] for x in samples]); q=np.asarray([x["q"] for x in samples])
    predicted=q.argmax(1); conf=q.max(1); correct=predicted==true
    fs=[]
    for c in (1,2,3):
        tp=((predicted==c)&(true==c)).sum(); fp=((predicted==c)&(true!=c)).sum(); fn=((predicted!=c)&(true==c)).sum()
        fs.append(float(2*tp/max(2*tp+fp+fn,1)))
    ece=0.
    for i in range(15):
        idx=(conf>=i/15)&((conf<(i+1)/15) if i<14 else (conf<=1))
        if idx.any(): ece+=idx.mean()*abs(float(correct[idx].mean()-conf[idx].mean()))
    return {"objects":len(samples),"macro_f1_3target":float(np.mean(fs)),"recall_mixed":float((predicted[true==3]==3).mean()) if (true==3).any() else None,"ECE15":ece,"background_rejections":int((predicted==0).sum())}


def precompute_ap(predictions,targets,names,mode):
    """COCO area=all, maxDets100, three classes, 10 IoUs; cache image TP flags."""
    all_classes=[]
    thresholds=np.round(np.linspace(.5,.95,10),2)
    for c in range(3):
        scores=[]; tps=[]; image_ids=[]; gt_counts=[]
        for image_id,fn in enumerate(names):
            b,s,labels=detection_records(predictions[fn],mode)
            mask=labels==c; b,s=b[mask],s[mask]
            target=targets[fn]; gb=np.asarray(target["boxes"],dtype=np.float32).reshape(-1,4)
            gb=gb[np.asarray(target["labels"],dtype=int)==c]
            # COCO promotes its float32 input coordinates to double for IoU.
            # Double here also prevents IoU=.95 becoming .949999988 in float32.
            gt_counts.append(len(gb)); ious=iou_matrix(b.astype(np.float64),gb.astype(np.float64))
            tp=np.zeros((len(b),10),dtype=np.float64)
            for ti,t in enumerate(thresholds):
                used=set()
                for pi in range(len(b)):
                    best=-1; value=min(t,1-1e-10)
                    for gi in range(len(gb)):
                        if gi in used or ious[pi,gi]<value: continue
                        best=gi; value=ious[pi,gi]
                    if best>=0: used.add(best); tp[pi,ti]=1
            scores.extend(s.tolist()); tps.extend(tp.tolist()); image_ids.extend([image_id]*len(s))
        order=np.argsort(-np.asarray(scores),kind="stable")
        all_classes.append({"tp":np.asarray(tps,dtype=np.float64).reshape(-1,10)[order],"image":np.asarray(image_ids,dtype=int)[order],"gt":np.asarray(gt_counts,dtype=np.float64)})
    return all_classes


def weighted_ap(cache,weights):
    ap=[]
    for c in cache:
        ng=float(c["gt"]@weights)
        if ng==0: continue
        w=weights[c["image"]]
        active=w>0
        tp=c["tp"][active]*w[active,None]; fp=(1-c["tp"][active])*w[active,None]
        tp=np.cumsum(tp,axis=0); fp=np.cumsum(fp,axis=0)
        if not len(tp): ap.append(0.); continue
        recall=tp/ng; precision=tp/np.maximum(tp+fp,1e-12)
        precision=np.maximum.accumulate(precision[::-1],axis=0)[::-1]
        sampled=[]
        for ti in range(10):
            indices=np.searchsorted(recall[:,ti],np.linspace(0,1,101),side="left")
            values=np.zeros(101); ok=indices<len(precision); values[ok]=precision[indices[ok],ti]
            sampled.append(values.mean())
        ap.append(float(np.mean(sampled)))
    return float(np.mean(ap)) if ap else float("nan")


def run_bootstrap(rows,predictions,targets,output,seed,B=2000):
    names=[r["filename"] for r in rows]
    if "C7" not in predictions: return
    groups=sorted({r["coarse_group_id"] for r in rows}); gi={g:i for i,g in enumerate(groups)}
    membership=np.asarray([gi[r["coarse_group_id"]] for r in rows])
    rng=np.random.default_rng(seed)
    counts=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=B)
    reports=[]
    for mode in ("A","B"):
        models_to_compare=[v for v in ["M0_agn","C2","C3","C4"] if v in predictions]
        cache={v:precompute_ap(predictions[v],targets,names,mode) for v in ["C7"]+models_to_compare}
        # Fail closed if the fast bootstrap evaluator does not reproduce COCO.
        for v in cache:
            fast=weighted_ap(cache[v],np.ones(len(names)))
            exact=evaluate_ap(predictions[v],targets,names,mode)["map_50_95"]
            if abs(fast-exact)>2e-5:
                raise RuntimeError(f"Bootstrap evaluator differs from COCO: {v}/{mode}: {fast} vs {exact}")
        base=weighted_ap(cache["C7"],np.ones(len(names)))
        distribution={v:[] for v in models_to_compare}
        for bi,count in enumerate(counts):
            weights=count[membership]; c7=weighted_ap(cache["C7"],weights)
            for v in models_to_compare: distribution[v].append(c7-weighted_ap(cache[v],weights))
            if bi%100==0: print(f"Bootstrap {mode}: {bi}/{B}",flush=True)
        family=[]
        for v in models_to_compare:
            d=np.asarray(distribution[v]); lo,hi=np.quantile(d,[.025,.975])
            p=min(1.,2*min((int((d<=0).sum())+1)/(B+1),(int((d>=0).sum())+1)/(B+1)))
            family.append({"mode":mode,"comparison":"C7 vs "+v,"metric":"pooled_mAP50_95","delta":base-weighted_ap(cache[v],np.ones(len(names))),"CI95_low":float(lo),"CI95_high":float(hi),"bootstrap_tail_diagnostic":p,"holm_adjusted_tail_diagnostic":None,"groups":len(groups),"B":B})
        order=sorted(range(len(family)),key=lambda i:family[i]["bootstrap_tail_diagnostic"]); running=0.
        for rank,i in enumerate(order):
            running=max(running,min(1.,(len(order)-rank)*family[i]["bootstrap_tail_diagnostic"]))
            family[i]["holm_adjusted_tail_diagnostic"]=running
        reports.extend(family)
    write_csv(output/"paired_cluster_bootstrap.csv",reports)
    write_json(output/"bootstrap_method.json",{"resampling_unit":"coarse_group_id","replicates":B,"note":"Percentile paired cluster bootstrap, conditional on this fitted OOF system. Tail proportions and Holm-adjusted tail proportions are descriptive bootstrap diagnostics, not calibrated null-hypothesis randomization p-values. No claim about training-seed variability.","time_utc":utc()})


def smoke(output):
    # No pretrained weight download. Shapes, normalization and backward loss.
    import numpy as _np
    import torch as _torch
    import stage2_models as m
    results=[]
    device="cuda" if _torch.cuda.is_available() else "cpu"
    for v in VARIANTS:
        model=m.make_model(v,pretrained=False).to(device)
        x=_torch.rand(1,3,model.input_size,model.input_size,device=device)
        out=model(x); q=m.probabilities(out,v)
        assert q.shape==(1,4) and _torch.isfinite(q).all()
        assert _torch.allclose(q.sum(1),_torch.ones(1,device=device),atol=1e-5)
        loss=m.loss(out,_torch.tensor([3],device=device),v,aux_weight=.5)
        loss.backward(); assert _torch.isfinite(loss)
        results.append({"variant":v,"shape":list(q.shape),"loss":float(loss.detach()),"device":device})
        del model,x,out,q,loss
        if device=="cuda": _torch.cuda.empty_cache()
    write_json(output/"smoke.json",{"time_utc":utc(),"synthetic_only":True,"results":results})
    print(json.dumps(results,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=Path("/content/drive/MyDrive/roses_education"))
    p.add_argument("--data",type=Path)
    p.add_argument("--stage1",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--fold-column",choices=["fold","coarse_fold"],default="fold")
    p.add_argument("--folds",nargs="+",type=int,default=[1,2,3,4,5])
    p.add_argument("--variants",nargs="+",choices=VARIANTS,default=VARIANTS)
    p.add_argument("--classifier-batch",type=int,default=16)
    p.add_argument("--workers",type=int,default=2)
    for action in ["preflight","prepare","train","evaluate","all","smoke"]: p.add_argument("--"+action,action="store_true")
    args=p.parse_args()
    data=args.data or args.base/"clean_dataset_v2"; stage1=args.stage1 or args.base/"stage1_v35_benchmark"
    output=args.output or args.base/("stage2_v1" if args.fold_column=="fold" else "stage2_v1_coarse")
    cfg=Config(classifier_batch=args.classifier_batch,workers=args.workers,fold_column=args.fold_column)
    if args.classifier_batch < 1 or args.workers < 0:
        p.error("classifier-batch must be positive and workers nonnegative")
    if not set(args.folds).issubset(range(1,6)) or not args.folds: p.error("folds must be within 1..5")
    if args.smoke:
        smoke(output)
        if not any([args.all,args.prepare,args.train,args.evaluate,args.preflight]): return 0
    report,rows=preflight(data,stage1,output,cfg)
    if not any([args.all,args.prepare,args.train,args.evaluate]): return 0 if report["status"]=="ready" else 1
    if report["errors"]: raise RuntimeError("Preflight failed; read preflight.json")
    load_ml(); fix_seed(cfg.seed)
    run=Run(data,stage1,output,rows,cfg,args.variants,sorted(set(args.folds)))
    try:
        if args.prepare or args.all: run.prepare()
        if args.train or args.all: run.fit()
        if args.evaluate or args.all: run.evaluate()
    except BaseException as e:
        run.status("failed_or_interrupted",error=repr(e))
        raise
    return 0


if __name__=="__main__":
    raise SystemExit(main())

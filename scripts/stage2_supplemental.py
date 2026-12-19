"""Read-only supplement to the frozen stage-2 run: paired JSD and real latency.

Never imports Run or changes training state. Results go to a separate output.
--jsd requires complete OOF attention artifacts; --latency requires actual
completed checkpoints and CUDA. --self-test uses only synthetic NumPy arrays.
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
import sys
import time
from datetime import datetime, timezone

import numpy as np

FROZEN_CORE_SHA = "cba760b1fe759a44f2e31a0572cbf61db64cfff2a4fd5df643ea7f2a29c16bd0"
FROZEN_RUN_HASH = "b24aa118fc2cf7344b621e56c5dcacf18e6478a0ce793e3b5c3ccb51b8ac0463"


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def jhash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def guard_output_location(output, protected):
    output = Path(output).resolve()
    for root in protected:
        root = Path(root).resolve()
        if output.is_relative_to(root) or root.is_relative_to(output):
            raise RuntimeError(f"Supplemental output must be disjoint from protected input tree: {root}")


def jsd_nats(attention):
    """Jensen-Shannon divergence of two normalized nonnegative spatial maps."""
    a = np.asarray(attention, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != 2 or not np.isfinite(a).all() or (a < 0).any():
        raise ValueError("Expected two finite nonnegative flattened attention maps")
    totals = a.sum(axis=1, keepdims=True)
    if (totals <= 0).any():
        raise ValueError("Attention map has zero mass")
    a = a / totals
    middle = (a[0] + a[1]) / 2
    value = 0.
    for k in (0, 1):
        mask = a[k] > 0
        value += .5 * float(np.sum(a[k, mask] * np.log(a[k, mask] / middle[mask])))
    return value


def paired_cluster_mean(differences, group_ids, all_groups, B=2000, seed=20261210):
    """Object-weighted paired mean; resample entire coarse clusters together.

    Groups without Mixed remain in the sampling frame with count zero. An
    undefined draw containing no observations is explicitly discarded/reported.
    """
    differences = np.asarray(differences, dtype=np.float64)
    if differences.ndim != 1 or len(differences) != len(group_ids) or not len(differences) or not np.isfinite(differences).all():
        raise ValueError("Invalid paired differences")
    groups = sorted(set(all_groups))
    lookup = {g: i for i, g in enumerate(groups)}
    indices = np.asarray([lookup[g] for g in group_ids], dtype=int)
    counts = np.bincount(indices, minlength=len(groups)).astype(float)
    sums = np.bincount(indices, weights=differences, minlength=len(groups))
    rng = np.random.default_rng(seed)
    distribution = []
    discarded = 0
    while len(distribution) < B:
        w = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)))
        n = float(w @ counts)
        if n == 0:
            discarded += 1
            continue
        distribution.append(float((w @ sums) / n))
    distribution = np.asarray(distribution)
    lo, hi = np.quantile(distribution, [.025, .975])
    tail = min(1., 2 * min(((distribution <= 0).sum() + 1) / (B + 1),
                         ((distribution >= 0).sum() + 1) / (B + 1)))
    return {"objects": len(differences), "groups_sampling_frame": len(groups),
            "groups_with_objects": int((counts > 0).sum()), "delta_object_weighted_mean": float(differences.mean()),
            "CI95_low": float(lo), "CI95_high": float(hi), "B_valid": B,
            "undefined_draws_discarded": discarded, "bootstrap_tail_diagnostic": float(tail),
            "seed": seed}, distribution


class Context:
    def __init__(self, main, stage1, data, output, core_dir, expected_hash):
        self.main, self.stage1, self.data, self.output, self.core_dir = map(Path, (main, stage1, data, output, core_dir))
        guard_output_location(self.output, (self.main, self.stage1, self.data, self.core_dir))
        self.output.mkdir(parents=True, exist_ok=True)
        self.identity = read_json(self.main / "run_identity.json")
        self.run_hash = self.identity["run_hash"]
        if expected_hash and self.run_hash != expected_hash:
            raise RuntimeError("Different main run: no implicit transfer of protocol")
        signed = {k: self.identity[k] for k in ["config", "manifest_sha256", "label_hashes", "code"]}
        if jhash(signed) != self.run_hash:
            raise RuntimeError("Main run identity does not reproduce its hash")
        if self.identity["code"].get("stage2_pipeline.py") != FROZEN_CORE_SHA:
            raise RuntimeError("Supplement has not been reviewed for this core version")
        for name, expected in self.identity["code"].items():
            if sha(self.core_dir / name) != expected:
                raise RuntimeError(f"Frozen code differs: {name}")
        status = read_json(self.main / "status.json")
        if status.get("run_hash") != self.run_hash or status.get("phase") != "evaluation_complete":
            raise RuntimeError("Run the supplement after the main evaluation has completed")
        manifest = self.stage1 / "clean_manifest_v35_frozen.csv"
        if sha(manifest) != self.identity["manifest_sha256"]:
            raise RuntimeError("Frozen manifest changed")
        self.rows = csv_rows(manifest)
        self.by_name = {r["filename"]: r for r in self.rows}
        if len(self.by_name) != len(self.rows):
            raise RuntimeError("Repeated manifest filename")
        self.cfg = self.identity["config"]
        self.fold_column = self.cfg["fold_column"]
        self.gt = {}
        for r in self.rows:
            for key in ("width", "height", "fold", "coarse_fold", "num_boxes"):
                r[key] = int(r[key])
            if Path(r["filename"]).name != r["filename"] or Path(r["stem"]).name != r["stem"]:
                raise RuntimeError("Unsafe manifest filename")
            label = self.data / "labels" / (r["stem"] + ".txt")
            if sha(label) != self.identity["label_hashes"][r["stem"]]:
                raise RuntimeError(f"Frozen annotation changed: {label}")
            boxes, classes = [], []
            for line in label.read_text(encoding="utf-8-sig").splitlines():
                if not line.strip():
                    continue
                values = line.split()
                if len(values) != 5 or int(values[0]) not in (0, 1, 2):
                    raise RuntimeError(f"Unexpected GT: {label}")
                c = int(values[0]); x, y, w, h = map(float, values[1:])
                W, H = r["width"], r["height"]
                box = [max(0., (x-w/2)*W), max(0., (y-h/2)*H), min(float(W), (x+w/2)*W), min(float(H), (y+h/2)*H)]
                if box[2] <= box[0] or box[3] <= box[1]:
                    raise RuntimeError("Invalid GT box")
                boxes.append(box); classes.append(c)
            if len(boxes) != r["num_boxes"]:
                raise RuntimeError("GT count differs from the frozen manifest")
            self.gt[r["filename"]] = {"boxes": boxes, "labels": classes}
        self.verified = {"run_hash": self.run_hash, "main_identity_sha256": sha(self.main / "run_identity.json"),
                         "manifest_sha256": sha(manifest), "supplement_sha256": sha(__file__), "checkpoints": {}, "files": {}}
        fine_to_coarse = {}
        for r in self.rows:
            fine_to_coarse.setdefault(r["group_id"], set()).add(r["coarse_group_id"])
        self.split_fine_groups = {g: sorted(c) for g, c in fine_to_coarse.items() if len(c) > 1}
        self.verified["original_grouping_diagnostics"] = {
            "coarse_ids": len({r["coarse_group_id"] for r in self.rows}),
            "fine_groups_split_across_original_coarse_ids": self.split_fine_groups,
            "resampling_policy": "Original frozen coarse IDs retained; no silent union or claim of independent sessions"}
        self.hash_cache = {}
        self.checked_classifier_metadata = set()

    def checkpoint_hash(self, path):
        key = str(Path(path).resolve())
        if key not in self.hash_cache:
            self.hash_cache[key] = sha(path)
        self.verified["checkpoints"][str(path)] = self.hash_cache[key]
        return self.hash_cache[key]

    def names(self, fold):
        return sorted(r["filename"] for r in self.rows if r[self.fold_column] == fold)

    def checkpoint(self, fold, variant):
        path = self.main / f"fold_{fold}" / variant / "last.pt"
        marker = read_json(path.parent / "complete.json")
        actual = self.checkpoint_hash(path)
        if marker.get("run_hash") != self.run_hash or marker.get("checkpoint_sha256") != actual or marker.get("epochs") != self.cfg["classifier_epochs"]:
            raise RuntimeError(f"Final checkpoint provenance failed: {path}")
        if str(path) not in self.checked_classifier_metadata:
            import torch
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            if (checkpoint.get("run_hash") != self.run_hash or checkpoint.get("variant") != variant
                or checkpoint.get("outer_fold") != fold or not checkpoint.get("completed_checkpoint")
                or checkpoint.get("completed_epochs") != self.cfg["classifier_epochs"]
                or checkpoint.get("epoch") != self.cfg["classifier_epochs"]-1
                or checkpoint.get("storage_dtype") != "float16"):
                raise RuntimeError("Classifier checkpoint does not identify the expected final outer-fold model")
            history = checkpoint.get("history", [])
            if len(history) != self.cfg["classifier_epochs"] or any(r.get("epoch") != i+1 for i, r in enumerate(history)):
                raise RuntimeError("Classifier checkpoint has incomplete epoch evidence")
            state = checkpoint.get("model", {})
            if not state or any(not isinstance(v, torch.Tensor) or
                (torch.is_floating_point(v) and (v.dtype != torch.float16 or not bool(torch.isfinite(v).all()))) for v in state.values()):
                raise RuntimeError("Classifier checkpoint has invalid stored tensors")
            del checkpoint
            self.checked_classifier_metadata.add(str(path))
        self.verified["checkpoints"][str(path)] = actual
        return path

    def verify_outer_provenance(self, fold, variants):
        bank = read_json(self.main / f"fold_{fold}" / "train_bank.json")
        if bank.get("run_hash") != self.run_hash or bank.get("outer_fold") != fold:
            raise RuntimeError("Classifier train-bank provenance failed")
        if any(self.by_name[s["filename"]][self.fold_column] == fold for s in bank["samples"]):
            raise RuntimeError("Outer test entered the classifier bank")
        for inner in range(1, 6):
            if inner == fold:
                continue
            excluded = sorted((fold, inner))
            directory = self.main / "nested_detectors" / ("exclude_" + "_".join(map(str, excluded)))
            member = read_json(directory / "membership.json")
            body = {k: member[k] for k in ["run_hash", "excluded_folds", "train_files", "epochs"]}
            expected_files = sorted(r["filename"] for r in self.rows if r[self.fold_column] not in excluded)
            if body != {"run_hash": self.run_hash, "excluded_folds": excluded,
                        "train_files": expected_files, "epochs": self.cfg["detector_epochs"]} or jhash(body) != member["signature"]:
                raise RuntimeError("Nested detector membership failed")
            proposal = self.main / "nested_proposals" / f"outer_{fold}_inner_{inner}.json"
            side = read_json(proposal.with_suffix(".provenance.json"))
            side_body = {k: side[k] for k in ["run_hash", "checkpoint_sha256", "excluded_folds", "filenames"]}
            if side.get("run_hash") != self.run_hash or side.get("excluded_folds") != excluded or side.get("filenames") != self.names(inner) or side.get("payload_sha256") != sha(proposal) or jhash(side_body) != side.get("signature"):
                raise RuntimeError("Nested training proposals failed provenance")
            completed = read_json(directory / "complete.json")
            nested_sha = self.checkpoint_hash(directory / "fit/weights/last.pt")
            if completed.get("signature") != member["signature"] or completed.get("checkpoint_sha256") != side.get("checkpoint_sha256") or nested_sha != side.get("checkpoint_sha256") or int(completed.get("epochs", -1)) < self.cfg["detector_epochs"]:
                raise RuntimeError("Nested checkpoint identity differs from mined proposals")
        for variant in variants:
            self.checkpoint(fold, variant)
            pred = read_json(self.main / f"fold_{fold}" / variant / "predictions.json")
            if pred.get("run_hash") != self.run_hash or pred.get("variant") != variant or sorted(pred["prediction"]) != self.names(fold):
                raise RuntimeError("OOF prediction provenance failed")
            if any(p.get("outer_fold") != fold for p in pred["prediction"].values()):
                raise RuntimeError("OOF prediction has a wrong external fold")

    def outer_candidates(self, fold):
        path = self.main / f"fold_{fold}" / "outer_candidates.json"
        side = read_json(path.with_suffix(".provenance.json"))
        side_body = {k: side[k] for k in ["run_hash", "checkpoint_sha256", "excluded_folds", "filenames"]}
        if side.get("run_hash") != self.run_hash or side.get("excluded_folds") != [fold] or side.get("filenames") != self.names(fold) or side.get("payload_sha256") != sha(path) or jhash(side_body) != side.get("signature"):
            raise RuntimeError("Outer candidate provenance failed")
        detector = self.stage1 / "trained_weights_ema" / "yolo11s_800" / f"fold_{fold}_ema_last.pt"
        if self.fold_column != "fold":
            detector = self.main / "nested_detectors" / f"exclude_{fold}" / "fit/weights/last.pt"
        if self.checkpoint_hash(detector) != side.get("checkpoint_sha256"):
            raise RuntimeError("Outer candidates refer to different detector weights")
        predictions = read_json(path)
        if sorted(predictions) != self.names(fold) or any(p.get("fold") != fold for p in predictions.values()):
            raise RuntimeError("Outer candidate membership failed")
        self.verified["checkpoints"][str(detector)] = side["checkpoint_sha256"]
        return detector, predictions


def run_jsd(ctx, expected_mixed=885, B=2000, seed=20261210):
    expected = {(fn, i) for fn, g in ctx.gt.items() for i, c in enumerate(g["labels"]) if c == 2}
    if len(expected) != expected_mixed:
        raise RuntimeError(f"Expected {expected_mixed} Mixed GT objects, found {len(expected)}; no silent subset")
    mapped = {"C5": {}, "C7": {}}
    for fold in range(1, 6):
        ctx.verify_outer_provenance(fold, ("C5", "C7"))
        for variant in ("C5", "C7"):
            directory = ctx.main / f"fold_{fold}" / variant
            table = directory / "attention_jsd.csv"
            ctx.verified["files"][str(table)] = sha(table)
            for row in csv_rows(table):
                fn, gi = row["filename"], int(row["gt_index"])
                key = (fn, gi)
                if key not in expected or key in mapped[variant] or ctx.by_name[fn][ctx.fold_column] != fold or row["coarse_group_id"] != ctx.by_name[fn]["coarse_group_id"]:
                    raise RuntimeError(f"Attention row is duplicated, not Mixed, or not OOF: {key}")
                name = hashlib.sha256(f"{fn}::{gi}".encode()).hexdigest()[:20] + ".npz"
                path = directory / "attention" / name
                if Path(row["map_file"]).as_posix() != "attention/" + name:
                    raise RuntimeError("Attention map filename differs from the frozen core convention")
                with np.load(path, allow_pickle=False) as saved:
                    attention = np.asarray(saved["attention"], dtype=float)
                    if attention.shape != (2, 144) or not np.allclose(attention.sum(1), 1, atol=1e-5):
                        raise RuntimeError("Expected normalized 2x12x12 attention")
                    if not np.allclose(saved["box"], ctx.gt[fn]["boxes"][gi], rtol=0, atol=1e-6):
                        raise RuntimeError("Attention crop does not match this GT index")
                    q = np.asarray(saved["q"], dtype=float)
                    if q.shape != (4,) or not np.isfinite(q).all() or (q < 0).any() or not np.isclose(q.sum(), 1, atol=1e-5):
                        raise RuntimeError("Invalid saved classification probabilities")
                    value = jsd_nats(attention)
                if not math.isfinite(float(row["jsd_nats"])) or abs(value - float(row["jsd_nats"])) > 1e-5:
                    raise RuntimeError("Saved JSD differs from its attention maps")
                mapped[variant][key] = value
                ctx.verified["files"][str(path)] = sha(path)
    if set(mapped["C5"]) != expected or set(mapped["C7"]) != expected:
        raise RuntimeError("C5/C7 maps do not cover exactly the same complete Mixed GT set")
    paired = []
    for fn, gi in sorted(expected):
        paired.append({"filename": fn, "gt_index": gi, "outer_fold": ctx.by_name[fn][ctx.fold_column],
            "coarse_group_id": ctx.by_name[fn]["coarse_group_id"], "JSD_C5_nats": mapped["C5"][(fn, gi)],
            "JSD_C7_nats": mapped["C7"][(fn, gi)], "delta_C7_minus_C5_nats": mapped["C7"][(fn, gi)] - mapped["C5"][(fn, gi)]})
    summary, distribution = paired_cluster_mean([r["delta_C7_minus_C5_nats"] for r in paired],
        [r["coarse_group_id"] for r in paired], [r["coarse_group_id"] for r in ctx.rows], B, seed)
    summary.update({"run_hash": ctx.run_hash, "mean_JSD_C5_nats": float(np.mean([r["JSD_C5_nats"] for r in paired])),
        "mean_JSD_C7_nats": float(np.mean([r["JSD_C7_nats"] for r in paired])), "all_expected_Mixed_paired": True,
        "provenance": "Frozen manifest/GT/weights, held-out fold prediction membership, train bank and nested exclusions checked structurally",
        "split_fine_groups_in_original_coarse_ids": ctx.split_fine_groups,
        "limitations": "JSD is attention separation, not proof of symptom specialization. Original coarse IDs contain split fine groups; this percentile interval is descriptive conditional resampling, not validated independent-session uncertainty. Frozen original IDs are retained without silently unioning them. Tail proportion is descriptive, not a calibrated null-test p-value."})
    write_csv(ctx.output / "attention_jsd_paired.csv", paired)
    write_json(ctx.output / "attention_jsd_cluster_bootstrap.json", summary)
    np.save(ctx.output / "attention_jsd_bootstrap_distribution.npy", distribution)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def import_core(ctx):
    sys.path.insert(0, str(ctx.core_dir))
    spec = importlib.util.spec_from_file_location("rose_stage2_frozen_supplement", ctx.core_dir / "stage2_pipeline.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.load_ml()
    module.fix_seed(ctx.cfg["seed"])
    return module


def load_classifier(core, ctx, fold, variant):
    path = ctx.checkpoint(fold, variant)
    checkpoint = core.torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("run_hash") != ctx.run_hash or checkpoint.get("variant") != variant or checkpoint.get("outer_fold") != fold:
        raise RuntimeError("Classifier checkpoint metadata failed")
    model = core.models.make_model(variant, pretrained=False).cuda().eval()
    # Validate compact final metadata without calling the recovery helper, which
    # would write to the main output. The main files are strictly read-only.
    if checkpoint.get("completed_checkpoint"):
        if checkpoint.get("storage_dtype") != "float16" or checkpoint.get("completed_epochs") != ctx.cfg["classifier_epochs"] or checkpoint.get("epoch") != ctx.cfg["classifier_epochs"]-1:
            raise RuntimeError("Incomplete compact classifier")
    model.load_state_dict(checkpoint["model"], strict=True)
    del checkpoint
    return model


def detect_real_image(core, detector, source, cfg):
    """Same FP32 YOLO11 raw decoder/preprocessing/NMS as frozen proposals()."""
    torch, cv2 = core.torch, core.cv2
    from torchvision.ops import nms
    from ultralytics.utils.ops import xywh2xyxy
    rgb = cv2.imread(str(source))
    if rgb is None:
        raise ValueError(f"Cannot decode image: {source}")
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
    H, W = rgb.shape[:2]
    ratio = min(800/H, 800/W)
    nw, nh = round(W*ratio), round(H*ratio)
    dw, dh = (800-nw)/2, (800-nh)/2
    left, top = round(dw-.1), round(dh-.1)
    rgb = cv2.resize(rgb, (nw, nh))
    rgb = cv2.copyMakeBorder(rgb, top, round(dh+.1), left, round(dw+.1), cv2.BORDER_CONSTANT, value=(114,114,114))
    inp = torch.from_numpy(rgb).permute(2,0,1)[None].float().cuda()/255
    with torch.inference_mode():
        raw = detector(inp)
        pred = raw[0] if isinstance(raw, (tuple,list)) else raw
        pred = pred[0]
        if pred.shape[0] < pred.shape[1]:
            pred = pred.T
        if pred.ndim != 2 or pred.shape[1] != 7:
            raise RuntimeError("Unexpected YOLO11 decoder shape")
        boxes = xywh2xyxy(pred[:,:4])
        boxes[:,[0,2]] = ((boxes[:,[0,2]]-left)/ratio).clamp(0,W)
        boxes[:,[1,3]] = ((boxes[:,[1,3]]-top)/ratio).clamp(0,H)
        scores = pred[:,4:7].clamp(0,1)
        loc = scores.max(1).values
        valid = (loc >= cfg["detector_conf"]) & (boxes[:,2]>boxes[:,0]+1) & (boxes[:,3]>boxes[:,1]+1)
        boxes, scores, loc = boxes[valid], scores[valid], loc[valid]
        keep = nms(boxes,loc,cfg["detector_nms"])[:cfg["max_candidates"]]
        return boxes[keep].cpu().numpy(), scores[keep].cpu().numpy(), loc[keep].cpu().numpy()


def full_single_image(core, detector, classifier, source, cfg, cap, mode):
    """Fresh real decode+detector+NMS+crop+classifier+fusion on every call."""
    boxes, det_scores, loc = detect_real_image(core, detector, source, cfg)
    available = len(boxes)
    if cap is not None:
        if available < cap:
            raise RuntimeError("Real detector produced fewer proposals than the requested controlled budget")
        boxes, det_scores, loc = boxes[:cap], det_scores[:cap], loc[:cap]
    scores = det_scores
    if classifier is not None and len(boxes):
        transform = core.T.Compose([core.T.Resize((classifier.input_size,classifier.input_size)), core.T.ToTensor(),
            core.T.Normalize((.485,.456,.406),(.229,.224,.225))])
        q = []
        # A second PIL decode mirrors the actual frozen detector/crop paths.
        # No training crop-cache or saved logits are used for inference timing.
        with core.Image.open(source) as opened:
            im = opened.convert("RGB")
            for start in range(0,len(boxes),cfg["classifier_batch"]):
                batch = boxes[start:start+cfg["classifier_batch"]]
                x = core.torch.stack([transform(core.crop_rgb(im,b,cfg["crop_padding_per_side"])) for b in batch]).cuda()
                with core.torch.inference_mode(), core.torch.autocast("cuda"):
                    probabilities = core.models.probabilities(classifier(x), classifier.variant, tau_prior=cfg["tau_prior"])
                q.extend(probabilities.float().cpu().tolist())
        q = np.asarray(q,dtype=np.float32).reshape(-1,4)
        scores = loc[:,None]**(1-cfg["alpha"])*q[:,1:]**cfg["alpha"]
        scores[q.argmax(1)==0] = 0
    b, s, c = core.detection_records({"boxes_xyxy": boxes, "scores_3": scores},mode)
    return {"available_candidates": available,"processed_candidates":len(boxes),"emitted_hypotheses":len(s)}


def select_panels(ctx, predictions, panel_per_fold, natural_per_gt_count, max_n, seed):
    rank = lambda fn: hashlib.sha256(f"{seed}::{fn}".encode()).hexdigest()
    controlled = []
    for fold in range(1,6):
        eligible = [fn for fn in ctx.names(fold) if len(predictions[fold][fn]["boxes_xyxy"]) >= max_n]
        chosen = sorted(eligible,key=rank)[:panel_per_fold]
        if len(chosen) < panel_per_fold:
            raise RuntimeError(f"Fold {fold} lacks {panel_per_fold} real images with >={max_n} proposals; grid is not fabricated")
        controlled.extend(chosen)
    natural = []
    missing_gt_counts = []
    for n in range(1,max_n+1):
        eligible = [r["filename"] for r in ctx.rows if r["num_boxes"] == n]
        chosen = sorted(eligible,key=rank)[:natural_per_gt_count]
        if not chosen:
            missing_gt_counts.append(n)
        natural.extend(chosen)
    return controlled,natural,missing_gt_counts


def run_latency(ctx,warmup=3,repeats=10,panel_per_fold=1,natural_per_gt_count=1,max_n=43,mode="B",seed=20261210):
    core = import_core(ctx)
    torch = core.torch
    from ultralytics import YOLO
    detectors, predictions = {}, {}
    for fold in range(1,6):
        ctx.verify_outer_provenance(fold,("C2","C7"))
        detectors[fold],predictions[fold] = ctx.outer_candidates(fold)
    controlled,natural,missing_gt = select_panels(ctx,predictions,panel_per_fold,natural_per_gt_count,max_n,seed)
    selected = sorted(set(controlled+natural))
    for fn in selected:
        if sha(ctx.data/"images"/fn) != ctx.by_name[fn]["sha256"]:
            raise RuntimeError(f"Latency source image changed: {fn}")
    panel = {"run_hash":ctx.run_hash,"selection_seed":seed,"controlled_common_panel":controlled,
        "natural_GT_count_panel":natural,"missing_natural_GT_counts":missing_gt,
        "max_N":max_n,"controlled_definition":"N is the number of actual top-N post-NMS proposals processed, not the number of true leaflets",
        "natural_definition":"No candidate cap; grouped by annotated GT count and actual proposal count, both recorded"}
    write_json(ctx.output/"latency_panel.json",panel)
    raw_path = ctx.output/"latency_raw.csv"
    if raw_path.exists():
        raise RuntimeError("Latency raw output already exists; choose a new --output for a clean benchmark")
    fieldnames = ["workload","model","outer_fold","filename","N_gt","requested_candidate_budget",
        "available_candidates","processed_candidates","emitted_hypotheses","repeat","latency_ms","peak_allocated_GiB","mode"]
    rows = []
    with raw_path.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fieldnames); writer.writeheader(); f.flush()
        for fold in range(1,6):
            detector=YOLO(str(detectors[fold])).model.cuda().float().eval()
            fold_names=[fn for fn in selected if ctx.by_name[fn][ctx.fold_column]==fold]
            # Check a fresh detector execution against the stored OOF proposal
            # cache. The timed repeats below still execute the full network.
            for fn in fold_names:
                boxes,scores,loc=detect_real_image(core,detector,ctx.data/"images"/fn,ctx.cfg)
                saved=predictions[fold][fn]
                saved_boxes=np.asarray(saved["boxes_xyxy"]).reshape(-1,4)
                saved_scores=np.asarray(saved["m0_scores_3"]).reshape(-1,3)
                if boxes.shape!=saved_boxes.shape or not np.allclose(boxes,saved_boxes,rtol=0,atol=1e-3) or not np.allclose(scores,saved_scores,rtol=0,atol=1e-5) or not np.allclose(loc,saved["loc_scores"],rtol=0,atol=1e-5):
                    raise RuntimeError("Benchmark decoder differs from the frozen actual OOF proposals")
            model_order=np.random.default_rng(seed+fold).permutation(["M0_agn","C2","C7"]).tolist()
            for variant in model_order:
                classifier=None if variant=="M0_agn" else load_classifier(core,ctx,fold,variant)
                cases=[]
                for fn in controlled:
                    if fn in fold_names:
                        cases.extend(("controlled_topN",fn,n) for n in range(1,max_n+1))
                cases.extend(("natural_by_GT_count",fn,None) for fn in natural if fn in fold_names)
                rng=np.random.default_rng(seed+fold*100+model_order.index(variant))
                cases=[cases[i] for i in rng.permutation(len(cases))]
                for workload,fn,cap in cases:
                    source=ctx.data/"images"/fn
                    for _ in range(warmup):
                        full_single_image(core,detector,classifier,source,ctx.cfg,cap,mode)
                    torch.cuda.synchronize()
                    for rep in range(repeats):
                        torch.cuda.reset_peak_memory_stats()
                        torch.cuda.synchronize()
                        started=time.perf_counter()
                        info=full_single_image(core,detector,classifier,source,ctx.cfg,cap,mode)
                        torch.cuda.synchronize()
                        ms=(time.perf_counter()-started)*1000
                        row={"workload":workload,"model":variant,"outer_fold":fold,"filename":fn,
                            "N_gt":ctx.by_name[fn]["num_boxes"],"requested_candidate_budget":cap,
                            **info,"repeat":rep+1,"latency_ms":ms,
                            "peak_allocated_GiB":torch.cuda.max_memory_allocated()/1024**3,"mode":mode}
                        writer.writerow(row); f.flush(); rows.append(row)
                    print(f"[{utc()}] latency {variant} fold={fold} {workload} {fn} N={cap} done",flush=True)
                if classifier is not None: del classifier
                torch.cuda.empty_cache()
            del detector
            torch.cuda.empty_cache()
    summary=[]
    for workload in ("controlled_topN","natural_by_GT_count"):
        for variant in ("M0_agn","C2","C7"):
            for n in range(1,max_n+1):
                sub=[r for r in rows if r["workload"]==workload and r["model"]==variant and
                     (r["processed_candidates"]==n if workload=="controlled_topN" else r["N_gt"]==n)]
                times=np.asarray([r["latency_ms"] for r in sub])
                summary.append({"workload":workload,"model":variant,"N":n,"N_definition":"processed_candidate_budget" if workload=="controlled_topN" else "annotated_GT_count",
                    "measured_iterations":len(sub),"images":len({r["filename"] for r in sub}),
                    "median_ms":float(np.median(times)) if len(times) else None,"p95_ms":float(np.quantile(times,.95)) if len(times) else None,
                    "mean_ms":float(times.mean()) if len(times) else None,"median_actual_candidates":float(np.median([r["processed_candidates"] for r in sub])) if sub else None,
                    "peak_allocated_GiB":max(r["peak_allocated_GiB"] for r in sub) if sub else None})
    write_csv(ctx.output/"latency_summary.csv",summary)
    write_json(ctx.output/"latency_method.json",{"run_hash":ctx.run_hash,"warmup_per_case":warmup,"repeats_per_case":repeats,
        "mode":mode,"gpu":torch.cuda.get_device_name(0),"torch":torch.__version__,"cuda":torch.version.cuda,
        "input":"Actual immutable dataset JPEG/PNG, local source files; normal OS file cache after warmup",
        "includes":"Fresh cv2 decode, letterbox, CPU->GPU transfer, FP32 detector, raw decode/NMS, actual top-N cap if controlled, PIL decode and crop/Resize/Normalize, AMP classifier in frozen batches, score fusion, Bg rejection and output ranking, final CUDA synchronize",
        "excludes":"Checkpoint loading, pretrained downloads, training, GT IO, writes of results/logs, rendering",
        "timing":"Wall clock bracketed by CUDA synchronization; models resident; no replayed logits, cached inference crops, or synthetic RGB",
        "interpretation":"Controlled N is a proposal-processing budget, not biological leaf count; natural GT-count bins with no real image remain unmeasured. Warm repeated measurements are hardware/workload diagnostics, not a statistical guarantee of deployment tail latency.",
        "time_utc":utc()})


def self_test(output):
    assert jsd_nats([[.5,.5],[.5,.5]])==0
    assert np.isclose(jsd_nats([[1,0],[0,1]]),np.log(2))
    a=jsd_nats([[.1,.2,.7],[.8,.1,.1]])
    assert np.isclose(a,jsd_nats([[.8,.1,.1],[.1,.2,.7]]))
    summary,dist=paired_cluster_mean([.1,.1,.1],["A","A","B"],["A","B","C"],B=1000,seed=17)
    assert np.allclose(dist,.1) and np.isclose(summary["delta_object_weighted_mean"],.1)
    # The estimator is object-weighted, not an unannounced mean of group means.
    summary2,_=paired_cluster_mean([0,0,1],["A","A","B"],["A","B"],B=1000,seed=17)
    assert np.isclose(summary2["delta_object_weighted_mean"],1/3)
    report={"status":"passed","synthetic_math_only":True,"checks":["identical JSD zero","disjoint JSD ln2","JSD symmetry","paired coarse bootstrap constant shift","object-weighted estimand"],
        "limits":"No real attention artifacts, checkpoint provenance, CUDA latency, healthy pool or training was executed"}
    write_json(Path(output)/"supplemental_math_validation.json",report)
    print(json.dumps(report,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--main",type=Path,required=False)
    p.add_argument("--stage1",type=Path)
    p.add_argument("--data",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--core-dir",type=Path,default=Path(__file__).resolve().parent)
    p.add_argument("--expected-run-hash",default=FROZEN_RUN_HASH)
    p.add_argument("--jsd",action="store_true")
    p.add_argument("--latency",action="store_true")
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--expected-mixed",type=int,default=885)
    p.add_argument("--bootstrap",type=int,default=2000)
    p.add_argument("--seed",type=int,default=20261210)
    p.add_argument("--warmup",type=int,default=3)
    p.add_argument("--repeats",type=int,default=10)
    p.add_argument("--panel-per-fold",type=int,default=1)
    p.add_argument("--natural-per-gt-count",type=int,default=1)
    p.add_argument("--max-n",type=int,default=43)
    p.add_argument("--mode",choices=["A","B"],default="B")
    args=p.parse_args()
    if args.jsd or args.latency:
        if not all((args.main,args.stage1,args.data)):
            p.error("--main, --stage1 and --data are required for actual artifacts")
        if min(args.bootstrap,args.repeats,args.panel_per_fold,args.natural_per_gt_count,args.max_n)<1 or args.warmup<1:
            p.error("Use positive counts, including at least one warmup")
    # Apply before any self-test write, including combined CLI invocations.
    guard_output_location(args.output,[r for r in (args.main,args.stage1,args.data,args.core_dir) if r is not None])
    if args.self_test:
        self_test(args.output)
    if args.jsd or args.latency:
        ctx=Context(args.main,args.stage1,args.data,args.output,args.core_dir,args.expected_run_hash)
        if args.jsd: run_jsd(ctx,args.expected_mixed,args.bootstrap,args.seed)
        if args.latency: run_latency(ctx,args.warmup,args.repeats,args.panel_per_fold,args.natural_per_gt_count,args.max_n,args.mode,args.seed)
        write_json(ctx.output/"supplemental_provenance.json",ctx.verified)
    elif not args.self_test:
        p.print_help()


if __name__=="__main__":
    main()

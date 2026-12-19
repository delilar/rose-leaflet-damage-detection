"""Prospective extra C7-C5 AP contrast and union80 resampling sensitivity.

NumPy + standard library only. Reads completed fitted main OOF artifacts;
never invokes Run/load_ml, training, inference, Torch or CUDA. Writes a new
separate analysis directory and leaves the original family of four unchanged.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

RUN_HASH = "b24aa118fc2cf7344b621e56c5dcacf18e6478a0ce793e3b5c3ccb51b8ac0463"
CORE_SHA = "cba760b1fe759a44f2e31a0572cbf61db64cfff2a4fd5df643ea7f2a29c16bd0"
UNION_SHA = "a4a21f988a794ea221e424d93c6ede73b85699c25c56e5069d236457cf64a9e5"
PLAN_SHA = "3a4f04992c3d1ec86cedf3fdba7de22fc0846e34d1e244d798b42cbb65668504"
MODELS = ("C7", "M0_agn", "C2", "C5")
ORIGINAL_REFERENCES = ("M0_agn", "C2")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def jhash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


def import_core(path):
    if sha(path) != CORE_SHA:
        raise RuntimeError("Frozen core hash differs; no analysis started")
    name = "rose_extra_C5_frozen_numeric_core"
    spec = importlib.util.spec_from_file_location(name, path)
    core = importlib.util.module_from_spec(spec)
    sys.modules[name] = core
    spec.loader.exec_module(core)
    # The frozen functions used here require only np. No load_ml/Run is called.
    core.np = np
    return core


def verify_union(original, derived):
    if len(original) != len(derived):
        raise RuntimeError("Union manifest row count differs")
    by_name = {r["filename"]: r for r in derived}
    if len(by_name) != len(original) or set(by_name) != {r["filename"] for r in original}:
        raise RuntimeError("Union manifest image identities differ")
    for r in original:
        d = by_name[r["filename"]]
        for k, value in r.items():
            preserved = k+"_frozen" if k in ("coarse_group_id", "coarse_fold") else k
            if d[preserved] != value:
                raise RuntimeError(f"Union manifest changes source metadata: {r['filename']}/{k}")
    # Verify exact connected components, not just a declared group count.
    parent = list(range(len(original)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for column in ("group_id", "coarse_group_id"):
        first = {}
        for i, r in enumerate(original):
            if r[column] in first:
                a, b = find(i), find(first[r[column]])
                if a != b: parent[b] = a
            else: first[r[column]] = i
    components, declared = {}, {}
    for i, r in enumerate(original):
        components.setdefault(find(i), set()).add(r["filename"])
        declared.setdefault(by_name[r["filename"]]["coarse_group_id"], set()).add(r["filename"])
    if {frozenset(v) for v in components.values()} != {frozenset(v) for v in declared.values()}:
        raise RuntimeError("Derived IDs do not equal union(fine, original coarse) components")
    if len(declared) != 80 or len({r["coarse_group_id"] for r in original}) != 82:
        raise RuntimeError("Expected exactly original82 and union80")
    return by_name


def load_inputs(args):
    tracked = {}
    def track(path):
        path = Path(path).resolve(); tracked[str(path)] = sha(path); return path
    track(__file__)
    if sha(track(args.plan)) != PLAN_SHA:
        raise RuntimeError("Reduced protocol amendment differs from its recorded pre-OOF bytes")
    identity = read_json(track(args.main/"run_identity.json"))
    signed = {k: identity[k] for k in ("config", "manifest_sha256", "label_hashes", "code")}
    if identity["run_hash"] != RUN_HASH or jhash(signed) != RUN_HASH:
        raise RuntimeError("Expected the exact immutable fitted main run")
    if identity["config"]["fold_column"] != "fold":
        raise RuntimeError("This analysis concerns the fitted fine-fold main run")
    for name, expected in identity["code"].items():
        if sha(track(args.core_dir/name)) != expected:
            raise RuntimeError(f"Frozen code differs: {name}")
    if identity["code"]["stage2_pipeline.py"] != CORE_SHA:
        raise RuntimeError("Different numeric evaluator")
    status = read_json(track(args.main/"status.json"))
    if status.get("run_hash") != RUN_HASH or status.get("phase") != "evaluation_complete" or set(status.get("folds", [])) != set(range(1, 6)):
        raise RuntimeError("Wait for all five main OOF folds and evaluation to finish")
    manifest = track(args.stage1/"clean_manifest_v35_frozen.csv")
    if sha(manifest) != identity["manifest_sha256"]:
        raise RuntimeError("Frozen manifest differs")
    original = read_csv(manifest)
    if len(original) != 416:
        raise RuntimeError("Expected the complete 416-image main corpus")
    track(args.union_manifest)
    if sha(args.union_manifest) != UNION_SHA:
        raise RuntimeError("Union80 differs from the prospectively fixed derived manifest")
    union = verify_union(original, read_csv(args.union_manifest))
    names = [r["filename"] for r in original]
    targets = read_json(track(args.main/"targets.json"))
    if set(targets) != set(names):
        raise RuntimeError("Targets do not cover exactly the complete corpus")
    for r in original:
        if Path(r["filename"]).name != r["filename"] or Path(r["stem"]).name != r["stem"]:
            raise RuntimeError("Unsafe source filename")
        label = track(args.data/"labels"/(r["stem"]+".txt"))
        if sha(label) != identity["label_hashes"][r["stem"]]:
            raise RuntimeError("Actual source GT differs from signed main labels")
        boxes, classes = [], []
        for line in label.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip(): continue
            p = line.split()
            if len(p) != 5 or int(p[0]) not in (0, 1, 2):
                raise RuntimeError("Invalid signed GT")
            x, y, w, h = map(float, p[1:]); W, H = int(r["width"]), int(r["height"])
            boxes.append([max(0., (x-w/2)*W), max(0., (y-h/2)*H), min(float(W), (x+w/2)*W), min(float(H), (y+h/2)*H)])
            classes.append(int(p[0]))
        if len(boxes) != int(r["num_boxes"]) or targets[r["filename"]] != {"boxes": boxes, "labels": classes}:
            raise RuntimeError("targets.json is not the exact signed source GT")
    predictions = read_json(track(args.main/"all_oof_predictions.json"))
    if not set(MODELS).issubset(predictions):
        raise RuntimeError("All selected C7/M0/C2/C5 models are required; no silent subset")
    for model in MODELS:
        if set(predictions[model]) != set(names):
            raise RuntimeError(f"Incomplete OOF model: {model}")
        for p in predictions[model].values():
            boxes = np.asarray(p["boxes_xyxy"], dtype=float).reshape(-1, 4)
            scores = np.asarray(p["scores_3"], dtype=float).reshape(-1, 3)
            if len(boxes) != len(scores) or not np.isfinite(boxes).all() or not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
                raise RuntimeError(f"Invalid OOF predictions: {model}")
        for fold in range(1, 6):
            expected_names = sorted(r["filename"] for r in original if int(r["fold"]) == fold)
            if model == "M0_agn":
                path = args.main/f"fold_{fold}"/"outer_candidates.json"
                side = read_json(track(path.with_suffix(".provenance.json")))
                body = {k: side[k] for k in ("run_hash", "checkpoint_sha256", "excluded_folds", "filenames")}
                if side["run_hash"] != RUN_HASH or side["excluded_folds"] != [fold] or side["filenames"] != expected_names or side["signature"] != jhash(body) or sha(track(path)) != side["payload_sha256"]:
                    raise RuntimeError("M0 OOF proposal provenance failed")
                raw = read_json(path)
                if sorted(raw) != expected_names or any(p["fold"] != fold for p in raw.values()):
                    raise RuntimeError("M0 held-out membership differs")
                subset = {fn: {"boxes_xyxy": p["boxes_xyxy"], "scores_3": p["m0_scores_3"]} for fn, p in raw.items()}
            else:
                path = args.main/f"fold_{fold}"/model/"predictions.json"
                wrapper = read_json(track(path))
                if wrapper.get("run_hash") != RUN_HASH or wrapper.get("variant") != model or sorted(wrapper["prediction"]) != expected_names or any(p.get("outer_fold") != fold for p in wrapper["prediction"].values()):
                    raise RuntimeError("Classifier OOF prediction wrapper differs")
                subset = wrapper["prediction"]
            if any(predictions[model][fn] != p for fn, p in subset.items()):
                raise RuntimeError("Aggregated OOF differs from signed-fold prediction files")
    metrics = read_csv(track(args.main/"metrics_detection.csv"))
    return original, union, names, targets, predictions, metrics, tracked


def bootstrap_contrasts(core, caches, membership, refs, B, seed, required_classes=(0, 1, 2)):
    membership = np.asarray(membership, dtype=int)
    groups = int(membership.max())+1
    draws = np.random.default_rng(seed).multinomial(groups, np.full(groups, 1/groups), size=B)
    base = {m: core.weighted_ap(caches[m], np.ones(len(membership))) for m in ("C7", *refs)}
    distributions = {m: np.empty(B) for m in refs}
    for i, count in enumerate(draws):
        weights = count[membership]
        if any(caches["C7"][c]["gt"] @ weights <= 0 for c in required_classes):
            raise RuntimeError("A resample has no GT for a required class; do not silently change the three-class estimand")
        treat = core.weighted_ap(caches["C7"], weights)
        for ref in refs:
            distributions[ref][i] = treat-core.weighted_ap(caches[ref], weights)
        if i % 100 == 0: print(f"Bootstrap groups={groups}: {i}/{B}", flush=True)
    rows = []
    for ref, d in distributions.items():
        if not np.isfinite(d).all(): raise RuntimeError("Undefined bootstrap AP difference")
        low, high = np.quantile(d, [.025, .975])
        tail = min(1., 2*min(((d <= 0).sum()+1)/(B+1), ((d >= 0).sum()+1)/(B+1)))
        rows.append({"comparison": "C7 vs "+ref, "metric": "pooled_mAP50_95", "groups": groups,
                     "B": B, "delta": base["C7"]-base[ref], "CI95_low": float(low), "CI95_high": float(high),
                     "tail_sign_proportion_diagnostic": float(tail), "seed": seed})
    return rows, distributions


def analyze(args):
    output = args.output.resolve()
    protected = [args.main, args.stage1, args.data, args.core_dir, args.union_manifest.parent]
    if any(output.is_relative_to(p.resolve()) or p.resolve().is_relative_to(output) for p in protected):
        raise RuntimeError("Analysis output must be disjoint from every protected input tree")
    if output.exists() and any(output.iterdir()):
        raise RuntimeError("Use a new empty analysis output; existing analysis was not overwritten")
    original, union, names, targets, predictions, metrics, tracked = load_inputs(args)
    core = import_core(args.core_dir/"stage2_pipeline.py")
    regimes = {
        "original82_reduced": ([r["coarse_group_id"] for r in original], (*ORIGINAL_REFERENCES, "C5")),
        "union80_fitted_main_sensitivity": ([union[fn]["coarse_group_id"] for fn in names], (*ORIGINAL_REFERENCES, "C5")),
    }
    results, distributions, checks = [], {}, []
    for mode in ("A", "B"):
        caches = {m: core.precompute_ap(predictions[m], targets, names, mode) for m in MODELS}
        for model, cache in caches.items():
            row = [r for r in metrics if r["model"] == model and r["fold"] == "pooled" and r["subset"] == "All" and r["mode"] == mode]
            if len(row) != 1: raise RuntimeError("Expected one actual COCO-derived pooled/All metrics row")
            exact = float(row[0]["map_50_95"]); fast = core.weighted_ap(cache, np.ones(len(names)))
            if not np.isfinite([fast, exact]).all() or abs(fast-exact) > 2e-5:
                raise RuntimeError(f"Fast AP differs from actual COCO-derived row: {model}/{mode}: {fast}/{exact}")
            checks.append({"model": model, "mode": mode, "fast_AP": fast, "saved_COCO_AP": exact, "tolerance": 2e-5})
        for regime, (ids, refs) in regimes.items():
            lookup = {g: i for i, g in enumerate(sorted(set(ids)))}
            rows, values = bootstrap_contrasts(core, caches, [lookup[g] for g in ids], refs, args.bootstrap, args.seed)
            for row in rows: results.append({"analysis": regime, "mode": mode, **row})
            for ref, values_for_ref in values.items():
                distributions[f"{regime}_{mode}_C7minus{ref}"] = values_for_ref
    # Reject any input changes that happened while CPU resampling was running.
    if any(sha(Path(path)) != expected for path, expected in tracked.items()):
        raise RuntimeError("An input changed during analysis; no final result was written")
    output.mkdir(parents=True, exist_ok=True)
    with (output/"additional_C5_union80_CI.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0])); writer.writeheader(); writer.writerows(results)
    np.savez_compressed(output/"paired_bootstrap_distributions.npz", **distributions)
    write_json(output/"analysis_provenance.json", {"run_hash": RUN_HASH, "script_sha256": sha(__file__),
        "input_sha256": tracked, "core_COCO_crosschecks": checks, "prospective_plan": "reduced_plan_20261211.md: user-approved reduction after training began, before OOF evaluation",
        "bootstrap_replicates": args.bootstrap, "seed": args.seed,
        "metric": "pooled mAP50:95, same fixed three target classes and A/B predictions as the main evaluator",
        "method": "Paired percentile cluster bootstrap conditional on the SAME fitted main OOF system; B=2000 by plan, seed=20261210",
        "original_family": "Original four contrasts and all original outputs are read-only and unchanged; no additional Holm or p-values computed here",
        "limitations": "Union80 changes resampling weights only, not model training/test membership. This is NOT independent coarse CV, not a session-isolation fix, and not a training-seed uncertainty estimate. Tail sign proportions are descriptive diagnostics, not calibrated null-hypothesis p-values."})
    print(f"Wrote {len(results)} additional descriptive contrast rows to {output}", flush=True)


def self_test(core_path, output):
    core = import_core(core_path)
    names = [f"image_{i}" for i in range(6)]
    targets = {fn: {"boxes": [[0, 0, 10, 10]], "labels": [0]} for fn in names}
    perfect = {fn: {"boxes_xyxy": [[0, 0, 10, 10]], "scores_3": [[1, 0, 0]]} for fn in names}
    half_recall = {fn: (perfect[fn] if i < 3 else {"boxes_xyxy": [], "scores_3": []}) for i, fn in enumerate(names)}
    checks = []
    for mode in ("A", "B"):
        good = core.precompute_ap(perfect, targets, names, mode)
        half = core.precompute_ap(half_recall, targets, names, mode)
        assert np.isclose(core.weighted_ap(good, np.ones(6)), 1)
        assert np.isclose(core.weighted_ap(half, np.ones(6)), 51/101)
        assert np.isclose(core.weighted_ap(half, np.array([1, 1, 1, 0, 0, 0])), 1)
        assert np.isclose(core.weighted_ap(half, np.array([0, 0, 0, 1, 1, 1])), 0)
        rows, d = bootstrap_contrasts(core, {"C7": good, "C5": good}, [0, 0, 1, 1, 2, 2], ("C5",), 100, 17, (0,))
        assert np.all(d["C5"] == 0) and rows[0]["CI95_low"] == rows[0]["CI95_high"] == 0
        a, da = bootstrap_contrasts(core, {"C7": good, "C5": half}, [0, 0, 1, 1, 2, 2], ("C5",), 100, 17, (0,))
        b, db = bootstrap_contrasts(core, {"C7": good, "C5": half}, [0, 0, 1, 1, 2, 2], ("C5",), 100, 17, (0,))
        assert a == b and np.array_equal(da["C5"], db["C5"])
        assert np.isclose(a[0]["delta"], 1-51/101)
        # A different grouping changes weights, not the full-data point effect.
        c, dc = bootstrap_contrasts(core, {"C7": good, "C5": half}, [0, 0, 0, 1, 1, 1], ("C5",), 100, 17, (0,))
        assert np.isclose(c[0]["delta"], a[0]["delta"])
        assert not np.array_equal(dc["C5"], da["C5"])
        checks.append({"mode": mode, "perfect_AP": 1, "half_recall_AP": 51/101, "weighted_extremes_checked": True,
                       "identical_models_zero_CI": True, "paired_seed_reproducible": True, "grouping_changes_resamples_not_point_estimate": True})
    if "torch" in sys.modules:
        raise AssertionError("Synthetic numeric check unexpectedly imported Torch")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output/"synthetic_validation.json", {"status": "passed", "synthetic_only": True,
        "core_sha256": CORE_SHA, "torch_imported": False, "checks": checks,
        "limitations": "No actual main predictions or metrics were read; no training, inference, GPU or scientific effect was evaluated."})
    print("Synthetic AP/paired-resampling checks passed without Torch")


def main():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--main", type=Path)
    p.add_argument("--stage1", type=Path)
    p.add_argument("--data", type=Path)
    p.add_argument("--union-manifest", type=Path, default=here.parent/"research"/"stage2_2026-12-10"/"supplemental_coarse"/"supplemental_manifest_union80.csv")
    p.add_argument("--core-dir", type=Path, default=here)
    p.add_argument("--plan", type=Path, default=here.parent/"research"/"stage2_2026-12-10"/"reduced_plan_20261211.md")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=20261210)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test(args.core_dir/"stage2_pipeline.py", args.output)
    else:
        if not all((args.main, args.stage1, args.data)): p.error("Actual analysis requires --main, --stage1 and --data")
        if args.bootstrap != 2000 or args.seed != 20261210:
            p.error("Actual prospective analysis fixes bootstrap=2000 and seed=20261210; use --self-test for a short synthetic check")
        analyze(args)


if __name__ == "__main__":
    main()

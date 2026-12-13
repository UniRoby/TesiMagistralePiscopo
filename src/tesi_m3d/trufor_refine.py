"""Frozen TruFor context followed by native-resolution residual 3D refinement."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch
import yaml

from .dataset import read_records
from .trufor import restored_model, verify_inputs
from .trufor_data import atomic_json, inspect_scan, load_manifest, validate_external
from .trufor_evaluation import autocast, file_hash, select_threshold
from .trufor_refine_data import (base_probability, cache_contract, checked_config,
    load_volume, patch_plan, preparation_summary, prepare_cache)
from .trufor_refine_evaluation import evaluate_refiner, summarized, summarize_xai, validate_calibration
from .trufor_refine_model import CORE, HALO, PATCH, Refiner3D, crop, refine_tiles
from .trufor_refine_training import batch_loss, restore_refiner, train_refiner
from .trufor_training import SessionBudget, seed_everything

ROOT = Path("outputs/trufor/refine3d")


def safe_output(output, entries, checkpoint):
    destination = Path(output).resolve()
    protected = [Path(checkpoint).resolve().parent]
    protected += [Path(e[k]).resolve() for e in entries for k in ("scan", "mask") if e.get(k)]
    for source in protected:
        if destination.is_relative_to(source) or source.is_relative_to(destination):
            raise ValueError(f"Output/cache must be separate from source runs and CT data: {output}")


def source_model(args, device, manifest=None):
    model, contract = restored_model(args.base_checkpoint, args.upstream, device)
    if contract["mode"] != "context" or (manifest and contract["manifest"] != manifest["fingerprint"]):
        raise ValueError("Source must be a TruFor context checkpoint using this manifest")
    model.requires_grad_(False)
    return model.eval(), contract


def profile(args, manifest, config, source_contract, device):
    seed_everything(config["seed"])
    teacher, _ = source_model(args, device, manifest)
    selected = [next(e for e in manifest["entries"] if e["split"] == "train" and e["real"] == real)
                for real in (False, True)]
    patches, targets, validity, spacing = [], [], [], []
    loading = time.monotonic()
    for entry in selected:
        prior = base_probability(teacher, entry, device)
        image, mask = load_volume(entry)
        plan, _ = patch_plan(entry, prior, mask, config)
        for item in plan[:2]:
            start = item["start"]
            outer = tuple(s - HALO for s in start)
            patches.append(np.stack([crop(a, outer, (PATCH,) * 3, edge=True) for a in (image, prior)]))
            targets.append(crop(mask, start, (CORE,) * 3)[None])
            validity.append(crop(np.ones(mask.shape, dtype=bool), start, (CORE,) * 3)[None])
            spacing.append(entry["spacing"])
        del prior, image, mask
    loading = time.monotonic() - loading
    del teacher
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    batch = [torch.from_numpy(np.stack(a)) for a in (patches, targets, validity, spacing)]
    batch[-1] = batch[-1].float()
    model = Refiner3D().to(device)
    with torch.no_grad():
        actual = model(batch[0].to(device), batch[-1].to(device)).sigmoid().cpu()
        identity_error = float((actual - batch[0][:, 1:2]).abs().max())
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and not torch.cuda.is_bf16_supported())
    n = args.overfit_steps or args.steps
    started = time.monotonic()
    before = float(batch_loss(model, batch, device).detach())
    for step in range(n):
        optimizer.zero_grad(set_to_none=True)
        loss = batch_loss(model, batch, device)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite profile loss")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        scaler.step(optimizer)
        scaler.update()
        if (step + 1) % 10 == 0:
            print(f"Refiner profile {step+1}/{n}, loss={float(loss.detach()):.5f}", flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = time.monotonic() - started
    with torch.no_grad():
        prediction = model(batch[0].to(device), batch[-1].to(device)).sigmoid().cpu()
        center = prediction[:, :, HALO:HALO+CORE, HALO:HALO+CORE, HALO:HALO+CORE]
        pred, truth, valid = center >= .5, batch[1].bool(), batch[2].bool()
        positive = truth.flatten(1).any(1)
        tp = int((pred & truth & valid)[positive].sum())
        fp = int((pred & ~truth & valid)[positive].sum())
        fn = int((~pred & truth & valid)[positive].sum())
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        negative_fraction = float((pred & valid)[~positive].sum() / valid[~positive].sum().clamp_min(1))
        pred_099 = center >= .99
        tp_099 = int((pred_099 & truth & valid)[positive].sum())
        fp_099 = int((pred_099 & ~truth & valid)[positive].sum())
        fn_099 = int((~pred_099 & truth & valid)[positive].sum())
        after = float(batch_loss(model, batch, device))
    # Nonzero learned weights exercise context, unlike the identity-only check.
    small = batch[0][0].numpy()
    tiled = np.empty((PATCH,) * 3, dtype=np.float32)
    for slices, p in refine_tiles(model, small[0], small[1], spacing[0], device, (16, 16, 16)):
        tiled[slices] = p
    with torch.no_grad(), autocast(device):
        direct = model(batch[0][:1].to(device), batch[-1][:1].to(device)).sigmoid().cpu()
    precision_error = float((direct - prediction[:1]).abs().max())
    direct = direct[0, 0, HALO:HALO+CORE, HALO:HALO+CORE, HALO:HALO+CORE].numpy()
    tile_error = float(np.max(np.abs(tiled[HALO:HALO+CORE, HALO:HALO+CORE, HALO:HALO+CORE] - direct)))
    passed = f1 >= .8 and negative_fraction <= .01 and after <= before / 2
    report = dict(contract=source_contract, steps=n, before_loss=before, after_loss=after,
                  positive_f1_05=f1, negative_fraction_05=negative_fraction,
                  positive_f1_099=2 * tp_099 / max(1, 2 * tp_099 + fp_099 + fn_099),
                  negative_fraction_099=float((pred_099 & valid)[~positive].sum() / valid[~positive].sum().clamp_min(1)),
                  identity_max_error=identity_error, tile_max_error=tile_error, precision_max_error=precision_error,
                  geometry_passed=identity_error <= 2e-6 and tile_error <= .005,
                  overfit_passed=passed if args.overfit_steps else None,
                  seconds=seconds, seconds_per_training_patch=seconds / (4*n),
                  initial_loading_seconds=loading,
                  estimated_prepare_hours=loading / sum(e["shape"][0] for e in selected) * sum(
                      e["shape"][0] for e in manifest["entries"] if e["split"] == "train" or e["id"] in source_contract["panel"]) / 3600,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)
    atomic_json(args.output, report)
    print(json.dumps(report, indent=2), flush=True)
    if not report["geometry_passed"] or (args.overfit_steps and not passed):
        raise RuntimeError(f"Refinement profile failed; inspect {args.output}")


def evaluate(args, manifest, device, base_hash):
    external = args.command == "evaluate-external"
    source = load_manifest(args.source_manifest) if external else manifest
    if external:
        validate_external(manifest, source)
    entries = [e for e in manifest["entries"] if e["split"] == args.split]
    ids = {e["id"] for e in entries if not e["real"]}
    heatmap_cases = args.heatmap_cases
    if heatmap_cases is None:
        heatmap_cases = [case for kind in ("inj", "rem") for case in sorted(
            e["id"] for e in entries if e["kind"] == kind)[:3]] if external else []
    if set(heatmap_cases) - ids:
        raise ValueError("Heatmap cases must belong to the manipulated evaluation split")
    if heatmap_cases and not args.xai_slice_report:
        raise ValueError("Heatmaps require --xai-slice-report")
    coordinates = None
    if args.xai_slice_report:
        from .trufor_refine_evaluation import slice_xai
        slice_xai(np.zeros((1, 1), dtype=np.float32), np.zeros((1, 1), dtype=bool))
        coordinates = {f"{r.mod}/{r.img_id}": r.coord_z for r in read_records(args.metadata_dir)
                       if r.split == args.split and f"{r.mod}/{r.img_id}" in ids}
    identity = dict(checkpoint_sha256=file_hash(args.checkpoint), manifest=source["fingerprint"],
                    base_checkpoint_sha256=base_hash)
    calibration = None
    if args.split == "test":
        calibration = json.loads(Path(args.calibration).read_text())
        threshold = validate_calibration(calibration, identity)
    preview_options = {}
    if external:
        source_threshold = calibration.get("source_threshold", float("nan"))
        for value in (source_threshold, threshold):
            if (not np.isfinite(value) or not 0 < value < 1
                    or not np.isclose(value * 100, round(value * 100), atol=1e-5, rtol=0)):
                raise ValueError("Invalid calibrated threshold: expected the validation grid")
        identity = dict(identity, evaluation_manifest=manifest["fingerprint"],
                        calibration_sha256=file_hash(args.calibration))
        preview_options = dict(preview_thresholds=(source_threshold, threshold))
    model, contract = restore_refiner(args.checkpoint, source["fingerprint"], base_hash, device)
    teacher, _ = source_model(args, device, source)
    with SessionBudget(args.session_hours) as budget:
        rows = evaluate_refiner(model, entries, device, Path(args.output) / "volumes", identity,
                                base_model=teacher, expired=budget.expired, coordinates=coordinates,
                                heatmap_cases=heatmap_cases, **preview_options)
    if rows is None:
        print("Evaluation paused. Repeat the same evaluate command (no --resume).", flush=True)
        return
    baseline = [r["baseline"] for r in rows]
    if args.split == "valid":
        threshold = select_threshold(rows)
        source_threshold = select_threshold(baseline)
    else:
        source_threshold = calibration["source_threshold"]
    refined_summary, base_summary = summarized(rows, threshold), summarized(baseline, source_threshold)
    gain = refined_summary["groups"]["all_fake"]["macro_f1"] - base_summary["groups"]["all_fake"]["macro_f1"]
    fp_change = (refined_summary["groups"]["real"]["false_positive_voxels"]
                 - base_summary["groups"]["real"]["false_positive_voxels"]
                 if "real" in refined_summary["groups"] else None)
    if args.split == "valid":
        calibration = dict(identity=identity, split="valid", complete=True, threshold=threshold,
                           source_threshold=source_threshold, volumes=len(rows),
                           objective="macro F1 on manipulated whole CT volumes",
                           promoted=bool(gain > 0 and fp_change <= 0))
        atomic_json(Path(args.output) / "calibration.json", calibration)
    report = dict(identity=identity, split=args.split, complete=True, calibrated=refined_summary,
                  baseline=base_summary, fixed_099=summarized(rows, .99),
                  comparison=dict(macro_f1_gain=gain, real_fp_voxel_change=fp_change,
                                  validation_promoted=calibration["promoted"]),
                  dataset_exclusions=manifest.get("exclusions", []),
                  limitations=["Training priors are in-sample; no cross-fitting", "Test split was previously inspected"])
    if external:
        report.update(experiment="frozen_cross_generator", source_generator="pix2pix",
                      target_generator=manifest["external"]["generator"],
                      patients=len({e["orig_id"] for e in entries}),
                      limitations=["Training priors are in-sample; no cross-fitting",
                                   "Source and target generators share the LIDC dataset domain",
                                   "Manipulated CTs only; authentic false positives were evaluated separately"])
    if args.xai_slice_report:
        xai = summarize_xai(rows)
        atomic_json(Path(args.output) / "xai_slice_report.json", dict(
            protocol="coord_z only; gaussian sigma=max(1,0.03*max(H,W)), min-max normalization; not volumetric IoU",
            split=args.split, identity=identity, complete=True, **xai,
            heatmaps=[dict(id=r["id"], **r["heatmaps"]) for r in rows if "heatmaps" in r]))
        report["xai_slice"] = dict(report="xai_slice_report.json", evaluated=xai["evaluated"],
                                  excluded=len(xai["excluded"]), groups=xai["groups"])
    atomic_json(Path(args.output) / "report.json", report)
    print(json.dumps(report["comparison"], indent=2), flush=True)


def predict(args, device, base_hash):
    calibration = json.loads(Path(args.calibration).read_text())
    identity = dict(checkpoint_sha256=file_hash(args.checkpoint),
                    manifest=calibration["identity"]["manifest"], base_checkpoint_sha256=base_hash)
    threshold = validate_calibration(calibration, identity)
    model, _ = restore_refiner(args.checkpoint, identity["manifest"], base_hash, device)
    if not all(np.isfinite(v) and v > 0 for v in args.spacing_zyx):
        raise ValueError("Spacing must have three positive finite values")
    scan = dict(scan=str(Path(args.scan_dir).resolve()), mask=None)
    for checkpoint in (args.checkpoint, args.base_checkpoint):
        safe_output(args.output, [scan], checkpoint)
        safe_output(args.cache_dir, [scan], checkpoint)
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Prediction output must be empty: {output}")
    teacher, contract = source_model(args, device)
    if contract["manifest"] != identity["manifest"]:
        raise ValueError("Source checkpoint manifest differs from calibration")
    entry = dict(**scan, spacing=args.spacing_zyx, **inspect_scan(scan["scan"], args.cache_dir))
    image, _ = load_volume(entry, with_mask=False)
    prior = base_probability(teacher, entry, device)
    del teacher
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    output.mkdir(parents=True, exist_ok=True)
    probabilities = np.lib.format.open_memmap(output / "probabilities.npy", mode="w+", dtype=np.float32,
                                               shape=tuple(entry["shape"]))
    masks = np.lib.format.open_memmap(output / "mask.npy", mode="w+", dtype=np.bool_, shape=tuple(entry["shape"]))
    for slices, probability in refine_tiles(model, image, prior, entry["spacing"], device):
        probabilities[slices] = probability
        masks[slices] = probability >= threshold
    probabilities.flush()
    masks.flush()
    del probabilities, masks
    atomic_json(output / "prediction.json", dict(complete=True, identity=identity, axes="z,y,x",
                shape=entry["shape"], spacing_zyx=entry["spacing"], bounds=entry["bounds"], threshold=threshold))


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    for name in ("prepare", "profile", "train", "evaluate", "evaluate-external", "predict"):
        p = commands.add_parser(name)
        p.add_argument("--base-checkpoint", default="outputs/trufor/context/best.pt")
        p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
        p.add_argument("--upstream", default="external/TruFor")
        p.add_argument("--cache-dir", default=str(ROOT / "cache"))
        p.add_argument("--manifest", default="outputs/trufor/manifest.json")
        p.add_argument("--config", default="configs/trufor_refine3d.yaml")
        p.add_argument("--session-hours", type=float, default=4)
        if name in ("profile", "train", "evaluate", "evaluate-external", "predict"):
            p.add_argument("--output", default=str(ROOT / ("profile.json" if name == "profile" else "run"))
                           if name in ("profile", "train") else None, required=name in ("predict", "evaluate-external"))
        if name == "profile":
            p.add_argument("--steps", type=int, default=8)
            p.add_argument("--overfit-steps", type=int, default=0)
        if name == "train":
            p.add_argument("--resume", action="store_true")
            p.add_argument("--profile-check", default=str(ROOT / "profile.json"))
        if name in ("evaluate", "evaluate-external", "predict"):
            p.add_argument("--checkpoint", default=str(ROOT / "run/best.pt"))
            p.add_argument("--calibration", default=str(ROOT / "valid/calibration.json"))
        if name == "evaluate":
            p.add_argument("--split", choices=("valid", "test"), required=True)
        if name in ("evaluate", "evaluate-external"):
            p.add_argument("--xai-slice-report", action="store_true")
            p.add_argument("--metadata-dir", default="metadata/m3dsynth")
            p.add_argument("--heatmap-cases", nargs="+", help="Case IDs; external default: first 3 inj and 3 rem IDs")
        if name == "evaluate-external":
            p.add_argument("--source-manifest", required=True)
            p.set_defaults(split="test", xai_slice_report=True)
        if name == "predict":
            p.add_argument("--scan-dir", required=True)
            p.add_argument("--spacing-zyx", nargs=3, type=float, required=True)
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    if not np.isfinite(args.session_hours) or args.session_hours <= 0:
        raise ValueError("session-hours must be positive and finite")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; verify the lab environment or explicitly use --device cpu")
    base_hash = file_hash(args.base_checkpoint)
    if args.command == "predict":
        predict(args, device, base_hash)
        return
    manifest = load_manifest(args.manifest)
    if args.command == "evaluate" and not args.output:
        args.output = str(ROOT / args.split)
    for output in [args.cache_dir, getattr(args, "output", args.cache_dir)]:
        safe_output(output, manifest["entries"], args.base_checkpoint)
    if args.command != "prepare":
        cache, output = Path(args.cache_dir).resolve(), Path(args.output).resolve()
        if output.is_relative_to(cache) or cache.is_relative_to(output):
            raise ValueError("Output must be separate from the refinement cache")
    verify_inputs(manifest, [args.cache_dir, getattr(args, "output", args.cache_dir)])
    if args.command in ("evaluate", "evaluate-external"):
        safe_output(args.output, manifest["entries"], args.checkpoint)
        evaluate(args, manifest, device, base_hash)
        return
    config = checked_config(yaml.safe_load(Path(args.config).read_text()))
    contract = cache_contract(manifest, base_hash, config)
    if args.command == "profile":
        if args.steps < 1 or args.overfit_steps < 0:
            raise ValueError("Invalid profile steps")
        profile(args, manifest, config, contract, device)
    elif args.command == "prepare":
        teacher, _ = source_model(args, device, manifest)
        with SessionBudget(args.session_hours) as budget:
            result = prepare_cache(teacher, manifest, config, args.cache_dir, contract, device, budget.expired)
        if result["complete"]:
            selected = [e for e in manifest["entries"] if e["split"] == "train" or e["id"] in contract["panel"]]
            atomic_json(Path(args.cache_dir) / "summary.json", preparation_summary(args.cache_dir, selected))
    else:
        check = json.loads(Path(args.profile_check).read_text())
        if check.get("contract") != contract or not check.get("geometry_passed") or not check.get("overfit_passed"):
            raise ValueError("Run a passing profile --overfit-steps 200 for this source checkpoint and cache protocol")
        with SessionBudget(args.session_hours) as budget:
            train_refiner(manifest, config, args.cache_dir, contract, args.output, device, budget, args.resume)


if __name__ == "__main__":
    main()

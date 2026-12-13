"""Paired, calibrated slice review of existing TruFor validation checkpoints."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from .trufor import restored_model, verify_inputs
from .trufor_data import atomic_json, load_manifest, normalized_slice, read_slice
from .trufor_evaluation import file_hash, metrics, predict_slices


def review_slices(entry, previews):
    depth = entry["shape"][0]
    positives = sorted(set(entry["positives"]))
    intervals = []
    if not entry["real"] and not positives:
        raise ValueError(f"No annotated slices: {entry['id']}")
    for z in positives:
        if not 0 <= z < depth:
            raise ValueError(f"Annotation outside CT: {entry['id']}, z={z}")
        if intervals and z == intervals[-1][1] + 1:
            intervals[-1][1] = z
        else:
            intervals.append([z, z])
    selected = set(previews)
    if entry["real"]:
        selected.update(z + offset for z in previews for offset in (-1, 1))
    else:
        for start, end in intervals:
            selected.update((start - 3, start - 1, start, start + 1, (start + end) // 2,
                             end - 1, end, end + 1, end + 3))
    return sorted(z for z in selected if 0 <= z < depth), intervals


def save_comparison(path, entry, z, masks, thresholds, modes=("2d", "context")):
    gray = np.uint8(normalized_slice(entry, z) * 255)
    base = np.repeat(gray[..., None], 3, axis=-1)
    truth = (read_slice(entry["mask"], z) != 0 if entry["mask"] else
             np.zeros(gray.shape, dtype=bool))
    height, width = gray.shape
    canvas = Image.new("RGB", (4 * width, height + 80), "black")
    draw = ImageDraw.Draw(canvas)
    state = "positive" if truth.any() else "negative"
    draw.text((8, 3), f"{entry['id']} | z={z} (zero-based) | annotation={state}", fill="white")
    legend = "GT=green | predictions: TP=green FP=red FN=blue | slice statistics only"
    draw.text((8, 19), legend, fill="white")
    panels = [base, base.copy()]
    panels[1][truth] = (0.5 * base[truth] + np.array([0, 127, 0])).astype(np.uint8)
    labels = ["CT", f"Annotation: {int(truth.sum())} pixels"]
    scores = {}
    for mode, prediction in zip(modes, masks):
        if prediction.shape != truth.shape:
            raise ValueError(f"Prediction/annotation shape mismatch: {entry['id']}, z={z}")
        tp, fp, fn = prediction & truth, prediction & ~truth, ~prediction & truth
        panel = base.copy()
        for region, color in ((tp, [0, 255, 0]), (fp, [255, 0, 0]), (fn, [0, 100, 255])):
            panel[region] = (0.5 * base[region] + 0.5 * np.array(color)).astype(np.uint8)
        panels.append(panel)
        counts = [int(region.sum()) for region in (tp, fp, fn)]
        f1, iou = metrics(counts)
        scores[mode] = dict(tp=counts[0], fp=counts[1], fn=counts[2],
                            f1=float(f1) if truth.any() else None,
                            iou=float(iou) if truth.any() else None)
        labels.append(f"{mode} threshold={thresholds[mode]:.6g}\n"
                      f"TP={counts[0]} FP={counts[1]} FN={counts[2]}")
    for column, (panel, label) in enumerate(zip(panels, labels)):
        canvas.paste(Image.fromarray(panel), (column * width, 80))
        draw.text((column * width + 8, 39), label, fill="white")
    canvas.save(path)
    return dict(z=z, annotation_pixels=int(truth.sum()), **scores)


def save_heatmaps(path, entry, z, image, mask, probabilities, heatmaps):
    """Native slice panels with a shared [0,1] hot scale, separate from binary masks."""
    gray = np.uint8(image * 255)
    base = np.repeat(gray[..., None], 3, axis=-1)
    truth = base.copy()
    truth[mask] = (0.5 * base[mask] + np.array([0, 127, 0])).astype(np.uint8)
    def color(values):
        return np.uint8(np.clip(np.stack([3 * values, 3 * values - 1, 3 * values - 2], axis=-1), 0, 1) * 255)
    panels = [base, truth] + [color(p) for p in probabilities + heatmaps]
    labels = ["CT", "GT (green)", "context P", "refined P", "context XAI", "refined XAI"]
    height, width = gray.shape
    canvas = Image.new("RGB", (6 * width, height + 100), "black")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 3), f"{entry['id']} | z={z} | P=raw probability; XAI=smoothed, min-max", fill="white")
    for index, (panel, label) in enumerate(zip(panels, labels)):
        canvas.paste(Image.fromarray(panel), (index * width, 45))
        draw.text((index * width + 4, 23), label, fill="white")
    ramp = np.repeat(np.linspace(0, 1, 6 * width, dtype=np.float32)[None], 12, axis=0)
    canvas.paste(Image.fromarray(color(ramp)), (0, height + 55))
    draw.text((4, height + 72), "0 black -> red -> yellow -> white 1 (shared scale)", fill="white")
    canvas.save(path)


def visualize(args):
    manifest = load_manifest(args.manifest)
    entries = {e["id"]: e for e in manifest["entries"]}
    ids = list(dict.fromkeys(args.cases))
    for case in ids:
        if case not in entries or entries[case]["split"] != "valid":
            raise ValueError(f"Visual review requires a case from validation: {case}")
    output = Path(args.output).resolve()
    runs = {"2d": Path(args.baseline_run).resolve(), "context": Path(args.context_run).resolve()}
    if any(output.is_relative_to(run) for run in runs.values()):
        raise ValueError("Use a separate output directory outside the training runs")
    if output.exists():
        raise ValueError(f"Visual review output already exists; choose a new directory: {output}")
    selected = {**manifest, "entries": [entries[k] for k in ids]}
    verify_inputs(selected, [output])
    identities, thresholds, reports = {}, {}, {}
    for mode, run in runs.items():
        checkpoint = run / "best.pt"
        identity = dict(checkpoint_sha256=file_hash(checkpoint), manifest=manifest["fingerprint"])
        calibration = json.loads((run / "valid/calibration.json").read_text())
        report = json.loads((run / "valid/report.json").read_text())
        if (calibration.get("identity") != identity or not calibration.get("complete")
                or calibration.get("split") != "valid" or report.get("identity") != identity
                or report.get("split") != "valid"):
            raise ValueError(f"Checkpoint, validation report or calibration mismatch: {run}")
        threshold = calibration["threshold"]
        if (not np.isfinite(threshold) or not 0 < threshold < 1
                or report["calibrated"]["threshold"] != threshold):
            raise ValueError(f"Invalid calibrated threshold: {run}")
        identities[mode], thresholds[mode] = identity, threshold
        reports[mode] = {v["id"]: v for v in report["calibrated"]["volumes"]}
        if any(case not in reports[mode] for case in ids):
            raise ValueError(f"Selected case missing from validation report: {run}")
    plan = []
    for i, case in enumerate(ids, 1):
        previews = [reports[mode][case]["preview_z"] for mode in runs]
        indices, intervals = review_slices(entries[case], previews)
        plan.append(dict(id=case, directory=f"case-{i:02d}", slices=indices,
                         annotated_intervals=intervals, previous_preview_z=previews))
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; verify PyTorch or pass --device cpu")
    output.mkdir(parents=True)
    summary = dict(complete=False, identities=identities, thresholds=thresholds, cases=plan,
                   slice_selection="annotation boundaries/midpoints; union of previous previews",
                   scope="selected validation slices only; not a whole-volume evaluation")
    atomic_json(output / "review.json", summary)
    for mode, run in runs.items():
        print(f"Loading {mode}; threshold={thresholds[mode]:.6g}", flush=True)
        model, contract = restored_model(run / "best.pt", args.upstream, device)
        if contract["manifest"] != manifest["fingerprint"] or contract["mode"] != mode:
            raise ValueError(f"Wrong checkpoint mode or manifest: {run}")
        for i, case in enumerate(plan, 1):
            directory = output / case["directory"]
            directory.mkdir(exist_ok=True)
            for z, probability in predict_slices(model, entries[case["id"]], device, case["slices"]):
                mask = np.uint8(probability >= thresholds[mode]) * 255
                Image.fromarray(mask).save(directory / f"{mode}-z{z:04d}.png")
            print(f"{mode}: {i}/{len(plan)} {case['id']}, {len(case['slices'])} slices", flush=True)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    for case in plan:
        directory = output / case["directory"]
        rows = []
        for z in case["slices"]:
            masks = []
            for mode in runs:
                with Image.open(directory / f"{mode}-z{z:04d}.png") as image:
                    masks.append(np.array(image) != 0)
            rows.append(save_comparison(directory / f"compare-z{z:04d}.png", entries[case["id"]],
                                        z, masks, thresholds))
        atomic_json(directory / "slices.json", dict(**case, thresholds=thresholds, measurements=rows))
    summary["complete"] = True
    atomic_json(output / "review.json", summary)
    print(f"Visual review complete: {output}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="outputs/trufor/manifest.json")
    parser.add_argument("--baseline-run", default="outputs/trufor/continue_2d")
    parser.add_argument("--context-run", default="outputs/trufor/context")
    parser.add_argument("--upstream", default="external/TruFor")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    visualize(parser.parse_args(argv))


if __name__ == "__main__":
    main()

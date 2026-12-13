"""Whole-CT paired evaluation with a frozen source model and fixed test calibration."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .trufor_data import atomic_json, digest
from .trufor_evaluation import summarize, threshold_counts
from .trufor_refine_data import base_probability, case_directory, load_volume
from .trufor_refine_model import refine_tiles
from .trufor_visualize import save_comparison


def summarized(rows, threshold):
    result = summarize(rows, threshold)
    for kind in ("all_fake", "inj", "rem"):
        selected = [r for r in result["volumes"] if r["kind"] != "real" and (kind == "all_fake" or r["kind"] == kind)]
        if selected:
            tp, fp, fn = [sum(r[key] for r in selected) for key in ("tp", "fp", "fn")]
            result["groups"][kind].update(tp=tp, fp=fp, fn=fn,
                precision=tp / max(1, tp + fp), recall=tp / max(1, tp + fn))
    return result


def slice_xai(probability, mask):
    try:
        from scipy.ndimage import gaussian_filter
    except ImportError as exc:
        raise ImportError("--xai-slice-report requires scipy; install the existing .[train] extra") from exc
    heatmap = gaussian_filter(probability.astype(np.float32), sigma=max(1., max(probability.shape) * .03))
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    values = {}
    for threshold in (.3, .5, .7):
        predicted = heatmap >= threshold
        values[f"iou_{threshold:.1f}"] = float((predicted & mask).sum() / max(1, (predicted | mask).sum()))
    values["pointing_game"] = float(mask[np.unravel_index(heatmap.argmax(), heatmap.shape)])
    return values


def evaluate_refiner(model, entries, device, output, identity, *, base_model=None, cache=None,
                     expired=lambda: False, core_shape=(16, 128, 128), coordinates=None,
                     preview_thresholds=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    protocol = dict(identity=identity, entries=digest([(e["id"], e["signature"]) for e in entries]),
                    core_shape=list(core_shape), xai_coordinates=coordinates)
    if preview_thresholds is not None:
        protocol["preview_thresholds"] = list(preview_thresholds)
    source_threshold, refined_threshold = preview_thresholds or (.99, .99)
    path = output / "evaluation_protocol.json"
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError(f"Evaluation output belongs to another protocol: {output}")
    atomic_json(path, protocol)
    rows = []
    for index, entry in enumerate(entries, 1):
        key = digest([identity, entry["id"], entry["signature"]])
        destination = output / f"{key}.json"
        if destination.exists():
            row = json.loads(destination.read_text())
        else:
            if expired():
                return None
            image, mask = load_volume(entry)
            prior_path = case_directory(cache, entry) / "prior.npy" if cache else None
            if prior_path and prior_path.exists():
                prior = np.load(prior_path, mmap_mode="r", allow_pickle=False)
            elif base_model is not None:
                prior = base_probability(base_model, entry, device)
            else:
                raise FileNotFoundError(f"No source probabilities for {entry['id']}")
            if prior.shape != image.shape:
                raise ValueError("Source probability volume has the wrong shape")
            counts, base_counts = (np.zeros((3, 99), dtype=np.int64) for _ in range(2))
            preview_z = int(mask.sum(axis=(1, 2)).argmax()) if not entry["real"] else 0
            if entry["real"]:
                preview_z = int((prior >= source_threshold).sum(axis=(1, 2)).argmax())
            preview = np.empty(image.shape[1:], dtype=np.float32)
            z_xai = coordinates.get(entry["id"]) if coordinates else None
            xai_plane = np.empty_like(preview) if z_xai is not None else None
            for slices, probability in refine_tiles(model, image, prior, entry["spacing"], device, core_shape):
                counts += threshold_counts(probability, mask[slices])
                base_counts += threshold_counts(prior[slices], mask[slices])
                z, y, x = slices
                if z.start <= preview_z < z.stop:
                    preview[y, x] = probability[preview_z - z.start]
                if z_xai is not None and z.start <= z_xai < z.stop:
                    xai_plane[y, x] = probability[z_xai - z.start]
            png = output / f"{key}.png"
            save_comparison(png, entry, preview_z,
                            [prior[preview_z] >= source_threshold, preview >= refined_threshold],
                            {"source": source_threshold, "refined": refined_threshold}, modes=("source", "refined"))
            common = dict(id=entry["id"], orig_id=entry["orig_id"], kind=entry["kind"], real=entry["real"],
                          voxels=int(np.prod(entry["shape"])), preview=str(png), preview_z=preview_z)
            row = dict(**common, counts=counts.tolist(), baseline=dict(**common, counts=base_counts.tolist()))
            if z_xai is not None and not entry["real"] and 0 <= z_xai < len(mask) and mask[z_xai].any():
                row["xai_slice"] = dict(z=z_xai, source=slice_xai(prior[z_xai], mask[z_xai]),
                                        refined=slice_xai(xai_plane, mask[z_xai]))
            atomic_json(destination, row)
            del image, mask, prior
        rows.append(row)
        print(f"Refined {index}/{len(entries)}: {entry['id']}", flush=True)
    return rows


def validate_calibration(calibration, identity):
    if (calibration.get("identity") != identity or calibration.get("split") != "valid"
            or not calibration.get("complete")):
        raise ValueError("Calibration does not match the refinement/source checkpoint and validation manifest")
    threshold = calibration.get("threshold", float("nan"))
    if not np.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError("Invalid calibrated threshold")
    return float(threshold)

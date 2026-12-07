"""Bounded disk cache of native CT/prior patches and reproducible sample tokens."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from .trufor_data import atomic_json, digest, normalized_slice, read_slice, validation_panel
from .trufor_evaluation import predict_slices, threshold_counts, metrics
from .trufor_refine_model import CORE, HALO, PATCH, crop

DEFAULTS = dict(seed=42, epochs=10, batch_size=16, num_workers=4, lr=1e-3,
                weight_decay=1e-4, warmup_fraction=0.05, max_hours=24,
                checkpoint_steps=100)


def checked_config(config=None):
    config = config or {}
    if set(config) - set(DEFAULTS):
        raise ValueError(f"Unknown refinement settings: {sorted(set(config) - set(DEFAULTS))}")
    result = {**DEFAULTS, **config}
    for key in ("seed", "epochs", "batch_size", "num_workers", "checkpoint_steps"):
        if type(result[key]) is not int or result[key] < (0 if key in ("seed", "num_workers") else 1):
            raise ValueError(f"Invalid {key}")
    for key in ("lr", "weight_decay", "max_hours"):
        if not np.isfinite(result[key]) or result[key] <= 0:
            raise ValueError(f"Invalid {key}")
    if not 0 < result["warmup_fraction"] < 1:
        raise ValueError("Invalid warmup_fraction")
    return result


def cache_contract(manifest, base_hash, config):
    return dict(version=1, manifest=manifest["fingerprint"], base_checkpoint_sha256=base_hash,
                seed=config["seed"], epochs=config["epochs"], patch=PATCH, core=CORE,
                samples_per_epoch=4, hard_threshold=0.99,
                panel=[e["id"] for e in validation_panel(manifest["entries"], config["seed"])])


def case_directory(cache, entry):
    return Path(cache) / "volumes" / digest([entry["id"], entry["signature"]])


def load_cache(cache, expected, *, complete=True):
    path = Path(cache) / "cache.json"
    if not path.exists():
        raise FileNotFoundError(f"Refinement cache missing: {path}; run trufor_refine prepare")
    info = json.loads(path.read_text())
    if info.get("contract") != expected or (complete and not info.get("complete")):
        raise ValueError("Refinement cache is incomplete or belongs to a different checkpoint/protocol")
    return info


def load_volume(entry, *, with_mask=True):
    image = np.stack([normalized_slice(entry, z) for z in range(entry["shape"][0])])
    mask = None
    if with_mask:
        mask = (np.stack([read_slice(entry["mask"], z) != 0 for z in range(entry["shape"][0])])
                if entry.get("mask") else np.zeros(entry["shape"], dtype=bool))
    return image, mask


def base_probability(model, entry, device):
    result = np.empty(entry["shape"], dtype=np.float32)
    for z, probability in predict_slices(model, entry, device):
        result[z] = probability
        if (z + 1) % 64 == 0 or z + 1 == len(result):
            print(f"Source {entry.get('id', entry['scan'])}: slice {z+1}/{len(result)}", flush=True)
    return result


def patch_plan(entry, prior, mask, config):
    rng = np.random.default_rng(int(digest([config["seed"], entry["id"]])[:16], 16))
    positives = np.flatnonzero(mask) if not entry["real"] else np.empty(0, dtype=np.int64)
    # Cap candidates per slice instead of materializing all false-positive coordinates.
    hard = []
    for z in range(len(prior)):
        yx = np.argwhere((prior[z] >= 0.99) & ~mask[z])
        if len(yx):
            take = yx[rng.choice(len(yx), min(256, len(yx)), replace=False)]
            hard.extend((z, int(y), int(x)) for y, x in take)
    if len(hard) > 8192:
        hard = [hard[i] for i in rng.choice(len(hard), 8192, replace=False)]
    plan = []
    fallback = 0
    hard_set = set(hard)
    for epoch in range(config["epochs"]):
        for slot in range(4):
            positive = not entry["real"] and slot < 2
            difficult = (entry["real"] and slot < 2) or (not entry["real"] and slot == 2)
            if positive:
                if not len(positives):
                    raise ValueError(f"Empty training mask: {entry['id']}")
                center = np.unravel_index(int(rng.choice(positives)), mask.shape)
            else:
                center = None
                if difficult and hard:
                    for index in rng.permutation(len(hard))[:128]:
                        candidate = hard[int(index)]
                        start = tuple(int(c) - CORE // 2 for c in candidate)
                        if not crop(mask, start, (CORE,) * 3).any():
                            center = candidate
                            break
                if center is None:
                    fallback += int(difficult)
                    for _ in range(4096):
                        candidate = tuple(int(rng.integers(n)) for n in mask.shape)
                        start = tuple(c - CORE // 2 for c in candidate)
                        if not crop(mask, start, (CORE,) * 3).any():
                            center = candidate
                            break
                if center is None:
                    raise ValueError(f"Cannot sample a clean core: {entry['id']}")
            plan.append(dict(epoch=epoch, start=[int(c) - CORE // 2 for c in center],
                             positive=positive, hard=difficult and not positive and center in hard_set))
    return plan, fallback


def validate_case(cache, entry, contract):
    root = case_directory(cache, entry)
    path = root / "complete.json"
    if not path.exists():
        return False
    info = json.loads(path.read_text())
    if info.get("contract") != contract or info.get("signature") != entry["signature"]:
        raise ValueError(f"Cache identity mismatch: {entry['id']}")
    arrays = ({"inputs": ((4 * contract["epochs"], 2, PATCH, PATCH, PATCH), np.float32),
               "targets": ((4 * contract["epochs"], CORE, CORE, CORE), np.bool_)}
              if entry["split"] == "train" else {"prior": (tuple(entry["shape"]), np.float32)})
    for name, (shape, dtype) in arrays.items():
        array = np.load(root / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        if array.shape != shape or array.dtype != dtype:
            raise ValueError(f"Invalid cache array: {root / name}")
        del array
    return True


def prepare_cache(model, manifest, config, cache, contract, device, expired=lambda: False):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    if (cache / "cache.json").exists():
        load_cache(cache, contract, complete=False)
    elif any(cache.iterdir()):
        raise ValueError(f"Cache directory is not empty: {cache}")
    selected = [e for e in manifest["entries"] if e["split"] == "train"]
    selected += [e for e in manifest["entries"] if e["id"] in contract["panel"]]
    expected_bytes = sum((config["epochs"] * 4 * (2 * PATCH**3 * 4 + CORE**3)
                          if e["split"] == "train" else int(np.prod(e["shape"])) * 4) for e in selected)
    existing_bytes = sum(p.stat().st_size for p in cache.rglob("*.npy"))
    remaining = max(0, expected_bytes - existing_bytes)
    if shutil.disk_usage(cache).free < remaining + 1024**3:
        raise OSError(f"Not enough cache disk space: need approximately {remaining / 1024**3:.1f} GiB more, plus 1 GiB reserve")
    print(f"Cache estimate: {expected_bytes / 1024**3:.2f} GiB, additional {remaining / 1024**3:.2f} GiB", flush=True)
    status = dict(contract=contract, complete=False, completed=0, total=len(selected))
    atomic_json(cache / "cache.json", status)
    for index, entry in enumerate(selected, 1):
        if not validate_case(cache, entry, contract):
            if expired():
                print("Preparation paused. Repeat the same prepare command.", flush=True)
                return status
            started = time.monotonic()
            prior = base_probability(model, entry, device)
            image, mask = load_volume(entry)
            root = case_directory(cache, entry)
            root.mkdir(parents=True, exist_ok=True)
            info = dict(contract=contract, signature=entry["signature"], id=entry["id"])
            if entry["split"] == "train":
                plan, fallback = patch_plan(entry, prior, mask, config)
                inputs = np.lib.format.open_memmap(root / "inputs.npy", mode="w+", dtype=np.float32,
                                                   shape=(len(plan), 2, PATCH, PATCH, PATCH))
                targets = np.lib.format.open_memmap(root / "targets.npy", mode="w+", dtype=np.bool_,
                                                    shape=(len(plan), CORE, CORE, CORE))
                for j, item in enumerate(plan):
                    outer = tuple(s - HALO for s in item["start"])
                    inputs[j] = np.stack([crop(a, outer, (PATCH,) * 3, edge=True) for a in (image, prior)])
                    targets[j] = crop(mask, item["start"], (CORE,) * 3)
                inputs.flush()
                targets.flush()
                del inputs, targets
                info.update(plan=plan, hard_fallbacks=fallback)
            else:
                np.save(root / "prior.npy", prior, allow_pickle=False)
            counts = sum((threshold_counts(prior[z], mask[z]) for z in range(len(prior))),
                         np.zeros((3, 99), dtype=np.int64))
            info.update(base_counts=counts.tolist(), preparation_seconds=time.monotonic() - started,
                        shape=entry["shape"], foreground_voxels=int(mask.sum()))
            atomic_json(root / "complete.json", info)
            del image, mask, prior
        status["completed"] = index
        atomic_json(cache / "cache.json", status)
        print(f"Cached {index}/{len(selected)}: {entry['split']} {entry['id']}", flush=True)
    status["complete"] = True
    atomic_json(cache / "cache.json", status)
    return status


def epoch_tokens(entries, epoch, seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
    return [(int(i), epoch * 4 + j, int(rng.integers(4)), int(rng.integers(2)), int(rng.integers(2)))
            for i in rng.permutation(len(entries)) for j in range(4)]


class RefinementDataset:
    def __init__(self, cache, entries):
        self.cache, self.entries = str(cache), entries

    def __len__(self):
        return len(self.entries) * 4

    def __getitem__(self, token):
        index, sample, rotation, flip_y, flip_x = token
        entry = self.entries[index]
        root = case_directory(self.cache, entry)
        inputs = np.load(root / "inputs.npy", mmap_mode="r", allow_pickle=False)
        targets = np.load(root / "targets.npy", mmap_mode="r", allow_pickle=False)
        image, target = inputs[sample].copy(), targets[sample].copy()
        del inputs, targets
        if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
            raise ValueError(f"Invalid cached CT/prior values: {entry['id']}")
        info = json.loads((root / "complete.json").read_text())
        start = info["plan"][sample]["start"]
        axes = [((np.arange(CORE) + s >= 0) & (np.arange(CORE) + s < n))
                for s, n in zip(start, entry["shape"])]
        valid = axes[0][:, None, None] & axes[1][None, :, None] & axes[2][None, None, :]
        def transformed(a):
            a = np.rot90(a, rotation, axes=(-2, -1))
            if flip_y:
                a = np.flip(a, -2)
            if flip_x:
                a = np.flip(a, -1)
            return torch.from_numpy(a.copy())
        spacing = np.asarray(entry["spacing"], dtype=np.float32).copy()
        if spacing.shape != (3,) or not np.isfinite(spacing).all() or (spacing <= 0).any():
            raise ValueError(f"Invalid voxel spacing: {entry['id']}")
        if rotation % 2:
            spacing[[1, 2]] = spacing[[2, 1]]
        return transformed(image), transformed(target)[None], transformed(valid)[None], torch.from_numpy(spacing)


def preparation_summary(cache, entries):
    groups = {}
    for split in ("train", "valid"):
        rows = [json.loads((case_directory(cache, e) / "complete.json").read_text())
                for e in entries if e["split"] == split]
        fake = [r for r in rows if r["foreground_voxels"] > 0]
        groups[split] = dict(volumes=len(rows), hard_fallbacks=sum(r.get("hard_fallbacks", 0) for r in rows),
                             base_macro_f1_099=float(np.mean([metrics(r["base_counts"])[0][-1] for r in fake]))
                             if fake else None)
    return groups

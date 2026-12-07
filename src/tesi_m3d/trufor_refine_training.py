"""Checkpointed training of the small refiner; source probabilities stay fixed."""
from __future__ import annotations

import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .trufor_data import atomic_json, digest, validation_panel
from .trufor_evaluation import autocast
from .trufor_refine_data import (RefinementDataset, case_directory, checked_config,
                                 epoch_tokens, load_cache, validate_case)
from .trufor_refine_evaluation import evaluate_refiner, summarized
from .trufor_refine_model import HALO, CORE, Refiner3D, refinement_loss
from .trufor_training import atomic_checkpoint, load_checkpoint, restore_rng, rng_state, seed_everything


def batch_loss(model, batch, device):
    image, target, valid, spacing = [a.to(device, non_blocking=True) for a in batch]
    with autocast(device):
        logits = model(image, spacing)[:, :, HALO:HALO + CORE, HALO:HALO + CORE, HALO:HALO + CORE]
        loss = refinement_loss(logits, target, valid)
    return loss


def restore_refiner(path, manifest_hash, base_hash, device):
    saved = load_checkpoint(path)
    contract = saved["contract"]
    if (contract.get("manifest") != manifest_hash or contract.get("base_checkpoint_sha256") != base_hash
            or contract.get("version") != 1):
        raise ValueError("Refiner, source checkpoint and manifest identities differ")
    model = Refiner3D().to(device)
    model.load_state_dict(saved["model"], strict=True)
    return model.eval(), contract


def train_refiner(manifest, config, cache, source_contract, output, device, budget, resume=False):
    config = checked_config(config)
    info = load_cache(cache, source_contract)
    entries = [e for e in manifest["entries"] if e["split"] == "train"]
    panel = validation_panel(manifest["entries"], config["seed"])
    if not entries:
        raise ValueError("No training entries")
    for entry in entries + panel:
        if not validate_case(cache, entry, source_contract):
            raise ValueError(f"Incomplete case cache: {entry['id']}")
    output = Path(output)
    last = output / "last.pt"
    if not resume and output.exists() and any(output.iterdir()):
        raise ValueError(f"Run directory is not empty; use --resume: {output}")
    saved = load_checkpoint(last) if resume else None
    contract = dict(version=1, config=config, cache=digest(info["contract"]),
                    manifest=manifest["fingerprint"], base_checkpoint_sha256=source_contract["base_checkpoint_sha256"])
    if saved and saved["contract"] != contract:
        raise ValueError("Refinement resume protocol differs from the saved checkpoint")
    seed_everything(config["seed"])
    model = Refiner3D().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    steps = math.ceil(len(entries) * 4 / config["batch_size"]) * config["epochs"]
    warmup = max(1, round(steps * config["warmup_fraction"]))
    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        return .5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and not torch.cuda.is_bf16_supported())
    progress = dict(epoch=0, cursor=0, step=0, phase="initial", best=-1., best_epoch=0,
                    loss_sum=0., elapsed_seconds=0.)
    if saved:
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        progress = saved["progress"]
        restore_rng(saved["rng"])
    if progress["phase"] in ("complete", "budget_exhausted"):
        print(f"Run {progress['phase']}: {output / 'best.pt'}", flush=True)
        return
    sampler = []
    kwargs = dict(batch_size=config["batch_size"], sampler=sampler, num_workers=config["num_workers"],
                  pin_memory=device.type == "cuda", generator=torch.Generator().manual_seed(config["seed"]))
    if config["num_workers"]:
        kwargs.update(persistent_workers=True, prefetch_factor=1, timeout=120)
    loader = DataLoader(RefinementDataset(cache, entries), **kwargs)
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / "protocol.json", dict(**contract, source=source_contract,
                dataset_exclusions=manifest.get("exclusions", []), validation_panel=[e["id"] for e in panel],
                presentations_per_epoch=len(entries) * 4,
                training_priors="in-sample; no cross-fitting", test_status="previously inspected"))
    accounted = time.monotonic()
    def elapsed():
        return progress["elapsed_seconds"] + time.monotonic() - accounted
    def expired():
        return budget.expired() or elapsed() >= config["max_hours"] * 3600
    def save(best=False):
        nonlocal accounted
        now = time.monotonic()
        progress["elapsed_seconds"] += now - accounted
        accounted = now
        payload = dict(contract=contract, model=model.state_dict(), progress=progress.copy())
        if not best:
            payload.update(optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                           scaler=scaler.state_dict(), rng=rng_state())
        atomic_checkpoint(output / ("best.pt" if best else "last.pt"), payload)
        atomic_json(output / "run.json", progress)
    def pause():
        if elapsed() >= config["max_hours"] * 3600:
            progress["phase"] = "budget_exhausted"
        save()
        print("Training budget exhausted; keep best.pt." if progress["phase"] == "budget_exhausted"
              else "Session saved. Repeat train with --resume.", flush=True)
    if progress["phase"] == "initial":
        rows = []
        for entry in panel:
            meta = json.loads((case_directory(cache, entry) / "complete.json").read_text())
            rows.append(dict(id=entry["id"], kind=entry["kind"], real=entry["real"], counts=meta["base_counts"],
                             voxels=int(np.prod(entry["shape"])), preview="", preview_z=0))
        report = summarized(rows, .99)
        progress.update(best=report["groups"]["all_fake"]["macro_f1"], phase="train")
        atomic_json(output / "epoch-000.json", dict(epoch=0, source_identity=True, calibrated=report))
        save(best=True)
        save()
    while progress["epoch"] < config["epochs"]:
        if expired():
            pause()
            return
        tokens = epoch_tokens(entries, progress["epoch"], config["seed"])
        if progress["phase"] == "train":
            sampler[:] = tokens[progress["cursor"]:]
            model.train()
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = batch_loss(model, batch, device)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite refinement loss; use the last safe checkpoint")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                n = len(batch[0])
                progress.update(cursor=progress["cursor"] + n, step=progress["step"] + 1,
                                loss_sum=progress["loss_sum"] + float(loss.detach()) * n)
                if progress["step"] % 10 == 0 or progress["cursor"] == len(tokens):
                    fraction = progress["cursor"] / len(tokens)
                    filled = int(20 * fraction)
                    print(f"refine3d epoch={progress['epoch'] + 1}/{config['epochs']} "
                          f"[{'#' * filled}{'-' * (20-filled)}] {100*fraction:5.1f}% "
                          f"samples={progress['cursor']}/{len(tokens)} updates={progress['step']}/{steps} "
                          f"loss={progress['loss_sum']/progress['cursor']:.5f}", flush=True)
                if progress["step"] % config["checkpoint_steps"] == 0 or time.monotonic() - accounted >= 600:
                    save()
                if expired():
                    pause()
                    return
            progress["phase"] = "validate"
            save()
        identity = dict(run=digest(contract), epoch=progress["epoch"] + 1)
        rows = evaluate_refiner(model, panel, device, output / "validation" / f"epoch-{progress['epoch']+1:03d}",
                                identity, cache=cache, expired=expired)
        if rows is None:
            pause()
            return
        report = summarized(rows, .99)
        score = report["groups"]["all_fake"]["macro_f1"]
        atomic_json(output / f"epoch-{progress['epoch']+1:03d}.json", dict(epoch=progress["epoch"]+1,
                    calibrated=report, mean_train_loss=progress["loss_sum"] / len(tokens),
                    presentations=len(tokens), sample_order_sha256=digest(tokens)))
        if score > progress["best"]:
            progress.update(best=score, best_epoch=progress["epoch"] + 1)
            save(best=True)
        print(f"Validation F1 @0.99={score:.5f}; best={progress['best']:.5f}", flush=True)
        progress.update(epoch=progress["epoch"] + 1, cursor=0, phase="train", loss_sum=0.)
        save()
    progress["phase"] = "complete"
    save()
    print(f"Completed: {output / 'best.pt'}", flush=True)

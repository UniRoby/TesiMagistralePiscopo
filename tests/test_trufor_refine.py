"""Geometry, cache provenance, dense supervision and resumable refinement."""
import json

import numpy as np
from PIL import Image
import pytest

torch = pytest.importorskip("torch")
from tesi_m3d import trufor_refine_data as data
from tesi_m3d import trufor_refine_training as training
from tesi_m3d.trufor_data import atomic_json, digest
from tesi_m3d.trufor_refine_evaluation import evaluate_refiner, validate_calibration
from tesi_m3d.trufor_refine_model import CORE, HALO, PATCH, Refiner3D, crop, refinement_loss, refine_tiles


@pytest.fixture(autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    entries = []
    for split in ("train", "valid", "test"):
        for real in (False, True):
            path = tmp_path / split / str(real)
            scan, labels = path / "scan", path / "label"
            scan.mkdir(parents=True)
            if not real:
                labels.mkdir()
            mask = np.zeros((8, 32, 32), dtype=bool)
            if not real:
                mask[2:6, 14:18, 14:18] = True
            for z in range(len(mask)):
                image = np.full((32, 32), 100, dtype=np.uint16)
                image[mask[z]] = 800
                Image.fromarray(image).save(scan / f"slide{z:04d}.tiff")
                if not real:
                    Image.fromarray(mask[z]).save(labels / f"slide{z:04d}.tiff")
            entries.append(dict(id=f"{split}/{real}", scan=str(scan), mask=None if real else str(labels),
                                real=real, kind="real" if real else "inj", orig_id=split,
                                signature=digest([split, real]), shape=list(mask.shape), bounds=[0., 1000.],
                                positives=[] if real else [2, 3, 4, 5], spacing=[2.5, .7, .8], split=split))
    manifest = dict(entries=entries, fingerprint=digest(entries))
    config = data.checked_config(dict(epochs=2, batch_size=4, num_workers=0, checkpoint_steps=1))
    contract = data.cache_contract(manifest, "source-hash", config)
    cache = tmp_path / "cache"
    def prior(_model, entry, _device):
        image, mask = data.load_volume(entry)
        p = np.where(mask, .95, .001).astype(np.float32)
        p[:, :3, :3] = .999
        return p
    monkeypatch.setattr(data, "base_probability", prior)
    data.prepare_cache(None, manifest, config, cache, contract, torch.device("cpu"))
    return manifest, config, contract, cache


def test_zero_identity_and_dense_loss():
    model = Refiner3D()
    x = torch.rand(2, 2, PATCH, PATCH, PATCH)
    x[:, 1] = x[:, 1] * .98 + .01
    spacing = torch.tensor([[2.5, .7, .7], [1., .8, .8]])
    prediction = model(x, spacing)
    torch.testing.assert_close(prediction.sigmoid(), x[:, 1:2], atol=2e-6, rtol=0)
    center = prediction[:, :, 8:24, 8:24, 8:24]
    target = torch.zeros_like(center)
    target[0, :, 3:8, 4:9, 5:10] = 1
    valid = torch.ones_like(target, dtype=torch.bool)
    loss = refinement_loss(center, target, valid)
    loss.backward()
    assert torch.isfinite(loss) and model.head.weight.grad.abs().sum() > 0
    # Invalid padded voxels must not affect supervision.
    valid[:, :, :2] = False
    changed = target.clone()
    changed[:, :, :2] = 1
    torch.testing.assert_close(refinement_loss(center, changed, valid), refinement_loss(center, target, valid))


def test_tiles_match_large_block_and_cover_small_borders():
    rng = np.random.default_rng(42)
    image = rng.random((9, 21, 25), dtype=np.float32)
    prior = rng.random(image.shape, dtype=np.float32) * .98 + .01
    model = Refiner3D().eval()
    torch.nn.init.normal_(model.head.weight, std=.1)
    spacing = [2.5, .7, .8]
    padded = np.stack([np.pad(a, HALO, mode="edge") for a in (image, prior)])
    with torch.no_grad():
        direct = model(torch.from_numpy(padded)[None], torch.tensor([spacing])).sigmoid()[
            0, 0, HALO:-HALO, HALO:-HALO, HALO:-HALO].numpy()
    for tile in [(5, 9, 10), (16, 128, 128)]:
        result = np.empty_like(prior)
        coverage = np.zeros(prior.shape, dtype=np.uint8)
        for slices, p in refine_tiles(model, image, prior, spacing, torch.device("cpu"), tile):
            result[slices] = p
            coverage[slices] += 1
        assert np.all(coverage == 1)
        np.testing.assert_allclose(result, direct, atol=2e-6, rtol=0)


def test_cache_provenance_targets_and_reuse(prepared, monkeypatch):
    manifest, config, contract, cache = prepared
    assert data.load_cache(cache, contract)["complete"]
    with pytest.raises(ValueError, match="different"):
        data.load_cache(cache, dict(contract, base_checkpoint_sha256="other"))
    monkeypatch.setattr(data, "base_probability", lambda *_: pytest.fail("Completed CT was recomputed"))
    data.prepare_cache(None, manifest, config, cache, contract, torch.device("cpu"))
    entries = [e for e in manifest["entries"] if e["split"] == "train"]
    dataset = data.RefinementDataset(cache, entries)
    tokens = data.epoch_tokens(entries, 0, config["seed"])
    assert tokens == data.epoch_tokens(entries, 0, config["seed"])
    assert tokens != data.epoch_tokens(entries, 1, config["seed"])
    for token in tokens:
        image, target, valid, spacing = dataset[token]
        assert image.shape == (2, 32, 32, 32) and target.shape == (1, 16, 16, 16)
        assert valid.any() and torch.isfinite(image).all()
        if not entries[token[0]]["real"] and token[1] < 2:
            assert target.any()
        else:
            assert not target.any()
        assert sorted(spacing.tolist()) == sorted(torch.tensor(entries[token[0]]["spacing"]).tolist())
    # Halos replicate image/prior, while mask padding stays negative and invalid.
    entry = entries[0]
    meta = json.loads((data.case_directory(cache, entry) / "complete.json").read_text())
    targets = np.load(data.case_directory(cache, entry) / "targets.npy")
    _, mask = data.load_volume(entry)
    np.testing.assert_array_equal(targets[0], crop(mask, meta["plan"][0]["start"], (CORE,) * 3))


class Budget:
    def __init__(self, stop=100000):
        self.calls, self.stop = 0, stop

    def expired(self):
        self.calls += 1
        return self.calls >= self.stop


@pytest.mark.parametrize("stop", [2, 5])
def test_exact_resume_in_training_and_validation(prepared, tmp_path, stop):
    manifest, config, contract, cache = prepared
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    def run(output, resume=False, budget=None):
        training.train_refiner(manifest, config, cache, contract, output, torch.device("cpu"),
                               budget or Budget(), resume)
    run(full)
    run(resumed, budget=Budget(stop))
    assert training.load_checkpoint(resumed / "last.pt")["progress"]["phase"] != "complete"
    run(resumed, resume=True)
    a, b = [training.load_checkpoint(p / "last.pt") for p in (full, resumed)]
    for k in a["model"]:
        torch.testing.assert_close(a["model"][k], b["model"][k], atol=0, rtol=0)
    assert a["scheduler"] == b["scheduler"]
    assert a["progress"]["best"] == b["progress"]["best"]
    assert b["progress"]["phase"] == "complete"
    assert (resumed / "epoch-000.json").exists()


def test_evaluation_counts_and_pause(prepared, tmp_path):
    manifest, config, contract, cache = prepared
    entries = [e for e in manifest["entries"] if e["split"] == "valid"]
    model = Refiner3D()
    output = tmp_path / "evaluation"
    assert evaluate_refiner(model, entries, torch.device("cpu"), output, {"model": "test"},
                            cache=cache, expired=Budget(2).expired) is None
    rows = evaluate_refiner(model, entries, torch.device("cpu"), output, {"model": "test"}, cache=cache)
    assert len(rows) == len(entries)
    for row in rows:
        np.testing.assert_array_equal(row["counts"], row["baseline"]["counts"])
    with pytest.raises(ValueError, match="another protocol"):
        evaluate_refiner(model, entries, torch.device("cpu"), output, {"model": "different"}, cache=cache)


def test_calibration_and_output_boundaries(tmp_path):
    from tesi_m3d.trufor_refine import safe_output
    identity = dict(checkpoint_sha256="refiner", base_checkpoint_sha256="source", manifest="data")
    calibration = dict(identity=identity, complete=True, split="valid", threshold=.99)
    assert validate_calibration(calibration, identity) == .99
    with pytest.raises(ValueError):
        validate_calibration(calibration, dict(identity, base_checkpoint_sha256="other"))
    with pytest.raises(ValueError):
        validate_calibration(dict(calibration, threshold=float("nan")), identity)
    source = tmp_path / "source" / "best.pt"
    with pytest.raises(ValueError, match="separate"):
        safe_output(source.parent / "cache", [], source)
    with pytest.raises(ValueError, match="separate"):
        safe_output(tmp_path, [], source)
    safe_output(tmp_path / "new", [], source)


def test_cli_round_trip_and_prediction_without_annotations(prepared, tmp_path, monkeypatch):
    from tesi_m3d import trufor_refine as cli
    from tesi_m3d import trufor_refine_evaluation as evaluation
    from tesi_m3d.trufor_evaluation import file_hash
    manifest, config, _, cache = prepared
    base = tmp_path / "source" / "best.pt"
    base.parent.mkdir()
    base.write_bytes(b"mock source checkpoint")
    contract = data.cache_contract(manifest, file_hash(base), config)
    # Rebuild the tiny cache under the actual checkpoint identity.
    cache = tmp_path / "actual-cache"
    data.prepare_cache(None, manifest, config, cache, contract, torch.device("cpu"))
    teacher_contract = dict(mode="context", manifest=manifest["fingerprint"])
    monkeypatch.setattr(cli, "source_model", lambda *_: (torch.nn.Identity(), teacher_contract))
    monkeypatch.setattr(evaluation, "base_probability", data.base_probability)
    monkeypatch.setattr(cli, "base_probability", data.base_probability)
    monkeypatch.setattr(cli, "verify_inputs", lambda *_: None)
    manifest_path = tmp_path / "manifest.json"
    atomic_json(manifest_path, dict(version=1, **manifest))
    config_path = tmp_path / "config.json"
    atomic_json(config_path, config)
    profile_path = tmp_path / "profile.json"
    atomic_json(profile_path, dict(contract=contract, geometry_passed=True, overfit_passed=True))
    common = ["--device", "cpu", "--base-checkpoint", str(base), "--manifest", str(manifest_path),
              "--cache-dir", str(cache), "--config", str(config_path)]
    run = tmp_path / "run"
    cli.main(["train", *common, "--output", str(run), "--profile-check", str(profile_path)])
    for split in ("valid", "test"):
        cli.main(["evaluate", *common, "--checkpoint", str(run / "best.pt"), "--split", split,
                  "--output", str(tmp_path / split / "evaluation"),
                  "--calibration", str(tmp_path / "valid/evaluation/calibration.json")])
        result = json.loads((tmp_path / split / "evaluation/report.json").read_text())
        assert result["complete"] and result["identity"]["base_checkpoint_sha256"] == file_hash(base)
    scan = next(e for e in manifest["entries"] if e["split"] == "test" and not e["real"])["scan"]
    original_volume = cli.load_volume
    def unannotated(entry, **kwargs):
        assert entry["mask"] is None and kwargs["with_mask"] is False
        return original_volume(entry, **kwargs)
    monkeypatch.setattr(cli, "load_volume", unannotated)
    output = tmp_path / "prediction"
    cli.main(["predict", *common, "--checkpoint", str(run / "best.pt"), "--scan-dir", scan,
              "--spacing-zyx", "2.5", ".7", ".8", "--output", str(output),
              "--calibration", str(tmp_path / "valid/evaluation/calibration.json")])
    assert np.load(output / "mask.npy").shape == (8, 32, 32)
    assert json.loads((output / "prediction.json").read_text())["complete"]


def test_profile_overfits_few_examples(prepared, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from tesi_m3d import trufor_refine as cli
    manifest, config, contract, _ = prepared
    monkeypatch.setattr(cli, "source_model", lambda *_: (torch.nn.Identity(), {}))
    monkeypatch.setattr(cli, "base_probability", data.base_probability)
    output = tmp_path / "profile.json"
    args = SimpleNamespace(steps=8, overfit_steps=80, output=str(output))
    cli.profile(args, manifest, config, contract, torch.device("cpu"))
    report = json.loads(output.read_text())
    assert report["overfit_passed"] and report["geometry_passed"]


def test_profile_compares_tiles_at_same_precision(prepared, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from tesi_m3d import trufor_refine as cli
    from tesi_m3d import trufor_refine_model as model_module
    manifest, config, contract, _ = prepared
    monkeypatch.setattr(cli, "source_model", lambda *_: (torch.nn.Identity(), {}))
    monkeypatch.setattr(cli, "base_probability", data.base_probability)
    mixed = lambda _device: torch.autocast(device_type="cpu", dtype=torch.bfloat16)
    monkeypatch.setattr(cli, "autocast", mixed)
    monkeypatch.setattr(model_module, "autocast", mixed)
    output = tmp_path / "profile.json"
    cli.profile(SimpleNamespace(steps=8, overfit_steps=80, output=str(output)),
                manifest, config, contract, torch.device("cpu"))
    report = json.loads(output.read_text())
    assert report["precision_max_error"] > 0
    assert report["geometry_passed"] and report["tile_max_error"] <= .005


def test_training_budget_keeps_identity_best(prepared, tmp_path, monkeypatch):
    manifest, config, contract, cache = prepared
    config = dict(config, max_hours=1e-9)
    monkeypatch.setattr(training, "batch_loss", lambda *_: pytest.fail("Exceeded the training budget"))
    output = tmp_path / "budget"
    training.train_refiner(manifest, config, cache, contract, output, torch.device("cpu"), Budget())
    state = training.load_checkpoint(output / "last.pt")
    assert state["progress"]["phase"] == "budget_exhausted"
    assert state["progress"]["best_epoch"] == 0
    assert (output / "best.pt").exists()


def test_four_spawn_workers_are_reproducible(prepared):
    manifest, config, contract, cache = prepared
    entries = [e for e in manifest["entries"] if e["split"] == "train"]
    dataset = data.RefinementDataset(cache, entries)
    tokens = data.epoch_tokens(entries, 0, config["seed"])
    loader = torch.utils.data.DataLoader(dataset, batch_size=2, sampler=tokens, num_workers=4,
                                         multiprocessing_context="spawn", persistent_workers=True,
                                         prefetch_factor=1, timeout=30)
    for epoch in range(2):
        tokens[:] = data.epoch_tokens(entries, epoch, config["seed"])
        for batch_index, batch in enumerate(loader):
            for j in range(len(batch[0])):
                expected = dataset[tokens[2*batch_index+j]]
                for actual, wanted in zip(batch, expected):
                    torch.testing.assert_close(actual[j], wanted)

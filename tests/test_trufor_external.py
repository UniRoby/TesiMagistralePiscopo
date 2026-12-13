"""Frozen cross-generator protocol on tiny TIFF volumes, without official weights."""
import json
import numpy as np
from PIL import Image
import pytest

torch = pytest.importorskip("torch")
from tesi_m3d import trufor, trufor_data as data, trufor_refine as cli
from tesi_m3d import trufor_refine_evaluation as evaluation
from tesi_m3d.trufor_evaluation import file_hash
from tesi_m3d.trufor_refine_model import Refiner3D


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    metadata = tmp_path / "metadata"
    metadata.mkdir()
    (metadata / "sets.csv").write_text("orig_id,set\nsource,train\ntarget,test\nunused,valid\n")
    (metadata / "data.csv").write_text(
        "img_id,ty,mod,orig_id,sdir_id,coord_z,coord_y,coord_x\n"
        "inj_1,inj,diffusion,target,s,0,1,1\n"
        "rem_2,rem,diffusion,target,s,0,1,1\n"
        "missing,inj,diffusion,unused,s,0,1,1\n"
        "missing,inj,pix2pix,target,s,0,1,1\n"
        "missing,inj,real,target,s,0,1,1\n")
    (metadata / "LIDC.csv").write_text(
        "orig_id,sdir_id,spacing_z,spacing_y,spacing_x\ntarget,s,2.5,0.7,0.8\n")
    root = tmp_path / "diffusion"
    for name in ("inj_1", "rem_2"):
        image = np.full((4, 4), 100, dtype=np.uint16)
        image[1:3, 1:3] = 800
        for folder, array in (("scan", image), ("label", image > 100)):
            path = root / "diffusion" / folder / name
            path.mkdir(parents=True)
            Image.fromarray(array).save(path / "slide0000.tiff")
    entries = [dict(id="pix2pix/train", orig_id="source", split="train", real=False)]
    source = dict(version=1, entries=entries, fingerprint=data.digest(entries))
    source_path = tmp_path / "source-manifest.json"
    data.atomic_json(source_path, source)
    output = tmp_path / "external"
    manifest_path = output / "manifest.json"
    prepare = ["prepare-external", "--generator", "diffusion", "--metadata-dir", str(metadata),
               "--source-manifest", str(source_path), "--data-root", str(root),
               "--cache-dir", str(output / "cache"), "--output", str(manifest_path)]
    base, refiner = tmp_path / "source-run/best.pt", tmp_path / "refiner-run/best.pt"
    base.parent.mkdir()
    refiner.parent.mkdir()
    base.write_bytes(b"context")
    contract = dict(version=1, manifest=source["fingerprint"], base_checkpoint_sha256=file_hash(base))
    torch.save(dict(contract=contract, model=Refiner3D().state_dict()), refiner)
    calibration = tmp_path / "calibration.json"
    identity = dict(manifest=source["fingerprint"], base_checkpoint_sha256=file_hash(base),
                    checkpoint_sha256=file_hash(refiner))
    data.atomic_json(calibration, dict(identity=identity, split="valid", complete=True,
                    threshold=.97, source_threshold=.99, promoted=True))
    monkeypatch.setattr(cli, "restored_model", lambda *_: (
        torch.nn.Identity(), dict(mode="context", manifest=source["fingerprint"])))
    evaluate = ["evaluate-external", "--device", "cpu", "--source-manifest", str(source_path),
                "--manifest", str(manifest_path), "--base-checkpoint", str(base),
                "--checkpoint", str(refiner), "--calibration", str(calibration),
                "--output", str(output / "test")]
    yield dict(prepare=prepare, evaluate=evaluate, source=source_path, manifest=manifest_path,
               calibration=calibration, output=output, base=base, refiner=refiner)
    torch.set_num_threads(previous)


def test_prepare_external_selects_official_test_and_nested_paths(experiment):
    trufor.main(experiment["prepare"])
    manifest = data.load_manifest(experiment["manifest"])
    assert {e["id"] for e in manifest["entries"]} == {"diffusion/inj_1", "diffusion/rem_2"}
    assert all(e["split"] == "test" and not e["real"] for e in manifest["entries"])
    assert all("diffusion/diffusion/scan" in e["scan"] for e in manifest["entries"])
    assert manifest["entries"][0]["spacing"] == [2.5, .7, .8]


def test_external_leakage_fails_before_reading_ct(experiment, monkeypatch):
    source = data.load_manifest(experiment["source"])
    source["entries"][0]["orig_id"] = "target"
    source["fingerprint"] = data.digest(source["entries"])
    data.atomic_json(experiment["source"], source)
    monkeypatch.setattr(data, "inspect_scan", lambda *_: pytest.fail("Read leaking CT"))
    with pytest.raises(ValueError, match="leakage"):
        trufor.main(experiment["prepare"])
    assert not experiment["manifest"].exists()


def test_external_empty_masks_require_explicit_exclusion(experiment):
    root = experiment["manifest"].parents[1] / "diffusion/diffusion/label"
    Image.fromarray(np.zeros((4, 4), dtype=bool)).save(root / "inj_1/slide0000.tiff")
    with pytest.raises(ValueError, match="empty masks"):
        trufor.main(experiment["prepare"])
    assert not experiment["manifest"].exists()
    trufor.main([*experiment["prepare"], "--empty-mask-policy", "exclude"])
    manifest = data.load_manifest(experiment["manifest"])
    assert [e["id"] for e in manifest["entries"]] == ["diffusion/rem_2"]
    assert manifest["exclusions"][0]["id"] == "diffusion/inj_1"


def test_external_frozen_thresholds_previews_and_resume(experiment, monkeypatch):
    trufor.main(experiment["prepare"])
    calls, previews = [], []
    def prior(_model, entry, _device):
        calls.append(entry["id"])
        image = data.normalized_slice(entry, 0)
        return np.where(image[None] > .5, .98, .001).astype(np.float32)
    monkeypatch.setattr(evaluation, "base_probability", prior)
    monkeypatch.setattr(cli, "select_threshold", lambda *_: pytest.fail("Recalibrated target test"))
    def preview(_path, _entry, _z, masks, thresholds, **_kwargs):
        previews.append(thresholds)
        assert not masks[0].any() and masks[1].any()
    monkeypatch.setattr(evaluation, "save_comparison", preview)
    class PausedBudget:
        def __init__(self, _hours):
            self.calls = 0
        def __enter__(self):
            return self
        def __exit__(self, *_):
            pass
        def expired(self):
            self.calls += 1
            return self.calls > 1
    with monkeypatch.context() as pause:
        pause.setattr(cli, "SessionBudget", PausedBudget)
        cli.main(experiment["evaluate"])
    assert not (experiment["output"] / "test/report.json").exists()
    assert len(calls) == 1
    cli.main(experiment["evaluate"])
    cli.main(experiment["evaluate"])
    assert len(calls) == 2 and len(previews) == 2
    report = json.loads((experiment["output"] / "test/report.json").read_text())
    assert report["complete"] and report["patients"] == 1
    assert report["baseline"]["threshold"] == pytest.approx(.99)
    assert report["calibrated"]["threshold"] == pytest.approx(.97)
    assert report["baseline"]["groups"]["all_fake"]["macro_f1"] == 0
    assert report["calibrated"]["groups"]["all_fake"]["macro_f1"] == 1
    assert "real" not in report["calibrated"]["groups"]
    assert report["comparison"]["real_fp_voxel_change"] is None
    assert report["identity"]["manifest"] != report["identity"]["evaluation_manifest"]
    cal = json.loads(experiment["calibration"].read_text())
    cal["threshold"] = .96
    data.atomic_json(experiment["calibration"], cal)
    with pytest.raises(ValueError, match="another protocol"):
        cli.main(experiment["evaluate"])


@pytest.mark.parametrize("broken", ["calibration", "source_threshold", "refined_threshold", "refiner", "context", "target_split", "target_source"])
def test_external_rejects_incompatible_protocol(experiment, monkeypatch, broken):
    trufor.main(experiment["prepare"])
    monkeypatch.setattr(evaluation, "base_probability", lambda *_: pytest.fail("Inferred invalid protocol"))
    if broken in ("calibration", "source_threshold", "refined_threshold"):
        cal = json.loads(experiment["calibration"].read_text())
        if broken == "calibration":
            cal["identity"]["manifest"] = "wrong"
        elif broken == "source_threshold":
            cal["source_threshold"] = float("nan")
        else:
            cal["threshold"] = .975
        # JSON NaN is deliberately an untrusted external input.
        experiment["calibration"].write_text(json.dumps(cal))
    elif broken == "refiner":
        state = torch.load(experiment["refiner"], weights_only=True)
        state["contract"]["manifest"] = "wrong"
        torch.save(state, experiment["refiner"])
        cal = json.loads(experiment["calibration"].read_text())
        cal["identity"]["checkpoint_sha256"] = file_hash(experiment["refiner"])
        data.atomic_json(experiment["calibration"], cal)
    elif broken == "context":
        monkeypatch.setattr(cli, "restored_model", lambda *_: (
            torch.nn.Identity(), dict(mode="context", manifest="wrong")))
    else:
        manifest = data.load_manifest(experiment["manifest"])
        if broken == "target_split":
            for e in manifest["entries"]:
                e["split"] = "valid"
        else:
            manifest["external"]["source_manifest"] = "wrong"
        manifest["fingerprint"] = data.digest(manifest["entries"])
        data.atomic_json(experiment["manifest"], manifest)
    with pytest.raises(ValueError):
        cli.main(experiment["evaluate"])

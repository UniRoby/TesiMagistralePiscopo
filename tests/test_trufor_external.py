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
                "--metadata-dir", str(metadata),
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
    xai = json.loads((experiment["output"] / "test/xai_slice_report.json").read_text())
    assert xai["eligible"] == xai["evaluated"] == 2 and xai["excluded"] == []
    assert xai["groups"]["inj"]["n"] == xai["groups"]["rem"]["n"] == 1
    assert xai["groups"]["all_fake"]["source"]["pointing_game"] == 1
    assert xai["groups"]["all_fake"]["source"] == xai["groups"]["all_fake"]["refined"]
    assert report["xai_slice"]["groups"] == xai["groups"]
    assert len(xai["heatmaps"]) == 2
    for item in xai["heatmaps"]:
        with Image.open(item["preview"]) as png:
            assert png.size == (24, 104)
        for path in item["probabilities"].values():
            plane = np.load(path, allow_pickle=False)
            assert plane.shape == (4, 4) and plane.max() == pytest.approx(.98)
    with pytest.raises(ValueError, match="another protocol"):
        cli.main([*experiment["evaluate"], "--heatmap-cases", "diffusion/inj_1"])
    cal = json.loads(experiment["calibration"].read_text())
    cal["threshold"] = .96
    data.atomic_json(experiment["calibration"], cal)
    with pytest.raises(ValueError, match="another protocol"):
        cli.main(experiment["evaluate"])


def test_slice_xai_thresholds_and_constant_map():
    probability = np.zeros((9, 9), dtype=np.float32)
    probability[4, 4] = 1
    mask = probability.astype(bool)
    scores = evaluation.slice_xai(probability, mask)
    assert scores == pytest.approx({
        "iou_0.3": 1 / 9, "iou_0.5": 1 / 5, "iou_0.7": 1., "pointing_game": 1.})
    constant = evaluation.slice_xai(np.ones_like(probability), mask)
    assert all(v == 0 for v in constant.values())


def test_xai_exclusions_and_empty_groups(tmp_path, monkeypatch):
    entries = [dict(id=name, orig_id=name, real=False, kind="inj", signature=name,
                    shape=[1, 9, 9], spacing=[1, 1, 1]) for name in ("valid", "missing", "outside", "empty")]
    mask = np.zeros((1, 9, 9), dtype=bool)
    mask[0, 4, 4] = True
    image = mask.astype(np.float32)
    monkeypatch.setattr(evaluation, "load_volume", lambda e: (
        image, np.zeros_like(mask) if e["id"] == "empty" else mask))
    monkeypatch.setattr(evaluation, "base_probability", lambda *_: image)
    monkeypatch.setattr(evaluation, "save_comparison", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(evaluation, "refine_tiles", lambda *_: iter([
        ((slice(0, 1), slice(0, 9), slice(0, 9)), image)]))
    rows = evaluation.evaluate_refiner(None, entries, torch.device("cpu"), tmp_path / "evaluation", {},
        base_model=True, coordinates={"valid": 0, "outside": 2, "empty": 0})
    summary = evaluation.summarize_xai(rows)
    assert summary["evaluated"] == 1 and summary["eligible"] == 4
    assert {r["reason"] for r in summary["excluded"]} == {
        "missing_coord_z", "coord_z_outside_volume", "empty_mask_on_coord_z"}
    assert summary["groups"]["rem"] == dict(n=0, source=None, refined=None)
    all_excluded = evaluation.summarize_xai(rows[1:])
    assert all_excluded["evaluated"] == 0 and all_excluded["groups"]["all_fake"]["source"] is None


def test_xai_means_weight_each_ct_equally():
    keys = ("iou_0.3", "iou_0.5", "iou_0.7", "pointing_game")
    rows = [dict(id=str(i), orig_id="same_patient", real=False, kind=kind,
                 xai_slice=dict(z=0, source=dict.fromkeys(keys, value), refined=dict.fromkeys(keys, 1.)))
            for i, (kind, value) in enumerate((("inj", 0.), ("inj", 1.), ("rem", 1.)))]
    groups = evaluation.summarize_xai(rows)["groups"]
    assert groups["all_fake"]["source"]["pointing_game"] == pytest.approx(2 / 3)
    assert groups["inj"]["source"]["iou_0.5"] == .5
    assert groups["all_fake"]["refined"]["iou_0.7"] == 1.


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

"""Stage B (kugiri.refine): Stage A run -> refined run -> report, on a tiny synthetic KM base."""

import json

import numpy as np
import pyarrow.parquet as pq
import pytest
import soundfile as sf

torch = pytest.importorskip("torch")

from refine_synth import make_song  # noqa: E402
from test_eval_run import ASS, KID, make_base  # noqa: E402

from kugiri.align.common import AlignResult, SylHyp, load_result, save_result  # noqa: E402
from kugiri.data.ass import parse_ass_text  # noqa: E402
from kugiri.eval.metrics import offset_scored_mask, units_from_lines  # noqa: E402
from kugiri.refine import classes as C  # noqa: E402
from kugiri.refine import dataset as D  # noqa: E402
from kugiri.refine import features as F  # noqa: E402
from kugiri.refine import infer as I  # noqa: E402
from kugiri.refine import report as RP  # noqa: E402
from kugiri.refine.model import Refiner, decode_offsets  # noqa: E402
from kugiri.refine.train import TrainConfig, train_model, val_errors  # noqa: E402


def _stage_a_run(tmp_path, shift=70):
    """A Stage A run dir on the tiny synthetic KM base (hypotheses = reference + shift)."""
    base, audio = make_base(tmp_path)
    run = tmp_path / "runs" / "A"
    run.mkdir(parents=True)
    from kugiri.eval.run import load_reference

    lines, dur = load_reference(KID, base)
    res = AlignResult(kid=KID, mode="global", audio_source="mix", model="fake", device="cpu", audio_dur_s=1.0)
    for ln in lines:
        for si, s in enumerate(ln.syllables):
            if not s.is_gap:
                res.hyps.append(SylHyp(ln.line_id, si, s.text, s.start_ms + shift, s.end_ms + shift, False, 0.5))
    save_result(res, run / f"{KID}.json")
    np.save(run / f"{KID}.emission.npy", np.log(np.full((50, 4), 0.25, dtype=np.float32)))
    (run / f"{KID}.emission.vocab.json").write_text(json.dumps({"vocab": {}, "blank": 0, "frame_ms": 20.0}))
    (run / "run_config.json").write_text(json.dumps({"mode": "global", "audio_source": "mix", "model": "fake",
                                                     "snap_ends": True}))
    return base, audio, run


def test_refine_run_model_and_bias_end_to_end(tmp_path):
    base, audio, run = _stage_a_run(tmp_path)
    feats = tmp_path / "feats"
    model = Refiner(c_sig=128 + 4 + D.N_BUMPS + 1, win_bins=33, d=32)
    # untrained network: the point is the plumbing + never losing a syllable
    agg = I.refine_run(run, tmp_path / "runs" / "B", [KID], method="model", device="cpu", kmbase=base,
                       feats_dir=feats, audio_dir=audio, loaded_model=(model, {"sources": ["mix"]}),
                       model_path=tmp_path / "m" / "model.pt")
    d = tmp_path / "runs" / "B"
    assert agg["n_completed"] == 1
    for name in (f"{KID}.json", f"{KID}.hyp.ass", "scores.parquet", "summary.md", "run_config.json"):
        assert (d / name).exists(), name
    cfg = json.loads((d / "run_config.json").read_text())
    assert cfg["method"] == "model" and cfg["base_run"] == "A" and cfg["snap_ends"] is True
    out = load_result(d / f"{KID}.json")
    inp = load_result(run / f"{KID}.json")
    assert len(out.hyps) == len(inp.hyps) == 5
    assert all(h.end_ms >= h.start_ms for h in out.hyps)
    assert all(a.start_ms <= b.start_ms for a, b in zip(out.hyps, out.hyps[1:]))
    row = pq.read_table(d / "scores.parquet").to_pylist()[0]
    assert row["kid"] == KID and row["completed"]
    assert "Stage B skipped" not in (d / "summary.md").read_text(encoding="utf-8")

    # bias baseline learns -70 ms from "train" songs and removes it exactly
    bias = I.fit_bias([D.build_song(KID, parse_ass_text(ASS).lines, inp, dur_ms=8000)])
    assert bias["onset"] == -70
    bpath = tmp_path / "bias.json"
    bpath.write_text(json.dumps(bias))
    agg2 = I.refine_run(run, tmp_path / "runs" / "C", [KID], method="bias", bias_path=bpath, kmbase=base)
    assert agg2["micro"]["onset_hit_50"] == 1.0 and agg2["micro"]["onset_mae"] == 0.0


def test_refine_run_keeps_stage_a_when_features_missing(tmp_path):
    base, audio, run = _stage_a_run(tmp_path)
    (audio / f"{KID}.flac").unlink()
    model = Refiner(c_sig=128 + 4 + D.N_BUMPS + 1, win_bins=33, d=32)
    agg = I.refine_run(run, tmp_path / "runs" / "B", [KID], method="model", device="cpu", kmbase=base,
                       feats_dir=tmp_path / "feats", audio_dir=audio, loaded_model=(model, {}),
                       model_path=tmp_path / "m.pt")
    out = load_result(tmp_path / "runs" / "B" / f"{KID}.json")
    inp = load_result(run / f"{KID}.json")
    assert [h.start_ms for h in out.hyps] == [h.start_ms for h in inp.hyps]
    assert agg["n_completed"] == 1
    assert "Stage B skipped" in (tmp_path / "runs" / "B" / "summary.md").read_text(encoding="utf-8")


def test_report_compares_runs(tmp_path):
    base, audio, run = _stage_a_run(tmp_path)
    bias = tmp_path / "bias.json"
    bias.write_text(json.dumps({"onset": -70.0, "end_gap": -70.0, "end_line": -70.0}))
    I.refine_run(run, tmp_path / "runs" / "C", [KID], method="bias", bias_path=bias, kmbase=base)
    splits = tmp_path / "splits.parquet"
    import pyarrow as pa

    pq.write_table(pa.Table.from_pylist([{"kid": KID, "split": "test"}]), splits)
    md = RP.build_report(["A", "C"], ["Stage A", "Bias"], ["test"], tmp_path / "runs", splits, base)
    assert "## test: 1/1 songs" in md and "| onset MAE (ms) | 70.0 | 0.0 |" in md
    assert "paired song-level bootstrap" in md and "1 better, 0 worse" in md


def test_failed_stage_a_result_is_not_loadable(tmp_path):
    base, audio, run = _stage_a_run(tmp_path)
    res = load_result(run / f"{KID}.json")
    res.failed, res.error = True, "CUDA error"
    save_result(res, run / f"{KID}.json")
    with pytest.raises(ValueError, match="Stage A failed"):
        D.load_song(KID, run, kmbase=base, feats_dir=tmp_path / "feats", audio_dir=audio)
    # the run writer keeps the (failed) Stage A result and says so, instead of refining even spacing
    model = Refiner(c_sig=128 + 4 + D.N_BUMPS + 1, win_bins=33, d=32)
    I.refine_run(run, tmp_path / "runs" / "B", [KID], method="model", device="cpu", kmbase=base,
                 feats_dir=tmp_path / "feats", audio_dir=audio, loaded_model=(model, {}), model_path=tmp_path / "m.pt")
    assert "Stage A failed" in (tmp_path / "runs" / "B" / "summary.md").read_text(encoding="utf-8")


def test_unusable_songs_are_excluded_everywhere(tmp_path):
    import pyarrow as pa

    splits = tmp_path / "s.parquet"
    pq.write_table(pa.Table.from_pylist([
        {"kid": "a", "split": "test", "usable": True}, {"kid": "b", "split": "test", "usable": False},
        {"kid": "c", "split": "train", "usable": True}]), splits)
    assert I.pick_kids("test", splits, None, []) == ["a"]
    assert RP.split_kids(splits) == {"test": ["a"], "train": ["c"]}


def test_report_three_way_has_bias_pair_ci_and_per_song_table(tmp_path):
    import pyarrow as pa

    base, audio, run = _stage_a_run(tmp_path)
    for name, b in (("C", -70.0), ("D", -50.0)):
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps({"onset": b, "end_gap": b, "end_line": b}))
        I.refine_run(run, tmp_path / "runs" / name, [KID], method="bias", bias_path=p, kmbase=base)
    splits = tmp_path / "splits.parquet"
    pq.write_table(pa.Table.from_pylist([{"kid": KID, "split": "test"}]), splits)
    md = RP.build_report(["A", "C", "D"], ["Stage A", "Bias", "Stage B"], ["test"], tmp_path / "runs", splits, base)
    assert "Stage B − Bias** (bias-corrected Stage A)" in md and "Stage B − Stage A**" in md
    assert "1 worse" in md  # D (-50) is worse than the exact bias (-70) on onset MAE
    assert f"| {KID[:8]} | 70 / 70 | 0 / 0 | 20 / 20 |" in md


def test_report_compare_to_and_line_end_table(tmp_path):
    import pyarrow as pa

    base, audio, run = _stage_a_run(tmp_path)
    for name, b in (("C", -70.0), ("D", -50.0)):
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps({"onset": b, "end_gap": b, "end_line": b}))
        I.refine_run(run, tmp_path / "runs" / name, [KID], method="bias", bias_path=p, kmbase=base)
    splits = tmp_path / "splits.parquet"
    pq.write_table(pa.Table.from_pylist([{"kid": KID, "split": "test"}]), splits)
    md = RP.build_report(["A", "C", "D"], ["Stage A", "v0", "v1"], ["test"], tmp_path / "runs", splits, base,
                         compare=[1], title="T", extra_stats=True)
    assert md.startswith("# T")
    assert "**v1 − v0**" in md and "**v1 − Stage A**" not in md
    assert "| line ends | Stage A | v0 | v1 |" in md and "| MAE (ms) | 70.0 | 0.0 | 20.0 |" in md
    assert "line-end hit ≤100 ms" in md and "pre-gap + line-end MAE (ms)" in md


def test_refine_run_with_end_model_no_hint_end_to_end(tmp_path):
    base, audio, run = _stage_a_run(tmp_path)
    feats = tmp_path / "feats"
    c_sig = 128 + 4 + D.N_BUMPS + 1
    on_m = Refiner(c_sig=c_sig, win_bins=33, d=32)
    on_m.kinds = (0,)
    end_m = Refiner(c_sig=c_sig, win_bins=65, d=32, n_left=10)
    end_m.kinds = (1, 2)
    ck = {"sources": ["mix"], "train_cfg": {"gap_hint": False}, "kinds": [0]}
    eck = {"train_cfg": {"gap_hint": False}, "kinds": [1, 2], "infer": {"q": 0.5, "line_clip_ms": 250.0}}
    agg = I.refine_run(run, tmp_path / "runs" / "N", [KID], method="model", device="cpu", kmbase=base,
                       feats_dir=feats, audio_dir=audio, loaded_model=(on_m, ck), model_path=None,
                       end_model_path=None)
    cfg = json.loads((tmp_path / "runs" / "N" / "run_config.json").read_text())
    assert cfg["gap_hint"] is False and cfg["end_model"] is False  # no end model given -> onsets only
    assert agg["n_completed"] == 1
    # end model checkpoint on disk, referenced from the onset checkpoint
    import torch as T

    mdir = tmp_path / "m"
    mdir.mkdir()
    T.save({"state": end_m.state_dict(), "model_cfg": end_m.cfg, "kinds": [1, 2], **eck}, mdir / "end_model.pt")
    T.save({"state": on_m.state_dict(), "model_cfg": on_m.cfg, **ck, "end_model": "end_model.pt"}, mdir / "model.pt")
    agg = I.refine_run(run, tmp_path / "runs" / "N2", [KID], method="model", device="cpu", kmbase=base,
                       feats_dir=feats, audio_dir=audio, model_path=mdir / "model.pt")
    cfg = json.loads((tmp_path / "runs" / "N2" / "run_config.json").read_text())
    assert cfg["gap_hint"] is False and cfg["end_model"] is True and cfg["line_clip_ms"] == 250.0
    out = load_result(tmp_path / "runs" / "N2" / f"{KID}.json")
    assert len(out.hyps) == 5 and all(h.end_ms >= h.start_ms for h in out.hyps)
    # mismatched hint settings between the two heads are refused
    T.save({"state": end_m.state_dict(), "model_cfg": end_m.cfg, "kinds": [1, 2], "train_cfg": {"gap_hint": True}},
           mdir / "end_model.pt")
    with pytest.raises(ValueError, match="gap-hint"):
        I.refine_run(run, tmp_path / "runs" / "N3", [KID], method="model", device="cpu", kmbase=base,
                     feats_dir=feats, audio_dir=audio, model_path=mdir / "model.pt")


def test_train_cli_merge_and_tune(tmp_path, monkeypatch):
    """End-to-end test for ``kugiri.refine.train --merge`` (seed ensemble + val re-tuning)."""
    import pyarrow as pa

    from kugiri.refine import train as TR

    base, audio, run = _stage_a_run(tmp_path)
    splits = tmp_path / "splits.parquet"
    pq.write_table(pa.Table.from_pylist([{"kid": KID, "split": "val", "usable": True}]), splits)
    c_sig = 128 + 4 + D.N_BUMPS + 1
    m1 = Refiner(c_sig=c_sig, win_bins=33, d=32)
    m2 = Refiner(c_sig=c_sig, win_bins=33, d=32)
    ck_dir = tmp_path / "ckpts"
    ck_dir.mkdir()
    p1, p2 = ck_dir / "s0.pt", ck_dir / "s1.pt"
    common = {"model_cfg": m1.cfg, "decode": "median", "sources": ["mix"], "kinds": [0, 1, 2]}
    torch.save({**common, "state": m1.state_dict(), "train_cfg": {"gap_hint": False, "seed": 0}}, p1)
    torch.save({**common, "state": m2.state_dict(), "train_cfg": {"gap_hint": False, "seed": 1}}, p2)

    # load_song needs audio_dir/feats_dir for the synthetic KID
    real_load_song = TR.load_song

    def _patched_load_song(kid, run_dir, **kw):
        kw.setdefault("feats_dir", tmp_path / "feats")
        kw.setdefault("audio_dir", audio)
        return real_load_song(kid, run_dir, **kw)

    monkeypatch.setattr(TR, "load_song", _patched_load_song)
    monkeypatch.setattr(TR, "lower_priority", lambda: None)

    out_dir = tmp_path / "ens"
    rc = TR.main([
        "--run-name", "A",
        "--runs-dir", str(tmp_path / "runs"),
        "--splits-file", str(splits),
        "--kmbase", str(base),
        "--device", "cpu",
        "--half-ms", "120",
        "--no-gap-hint",
        "--merge", str(p1), str(p2),
        "--out", str(out_dir),
    ])
    assert rc == 0
    assert (out_dir / "model.pt").exists()
    assert (out_dir / "infer_config.json").exists()
    ck = torch.load(out_dir / "model.pt", map_location="cpu", weights_only=False)
    assert len(ck["members"]) == 2 and ck["seeds"] == [0, 1]
    assert set(ck["infer"]) == {"decode", "iters", "monotone"}
    cfg = json.loads((out_dir / "infer_config.json").read_text(encoding="utf-8"))
    assert "table" in cfg and cfg["decode"] == ck["infer"]["decode"]
    # merged ensemble runs through load_model and refine_run
    agg = I.refine_run(run, tmp_path / "runs" / "ENS", [KID], method="model", device="cpu", kmbase=base,
                       feats_dir=tmp_path / "feats", audio_dir=audio, model_path=out_dir / "model.pt")
    assert agg["n_completed"] == 1
    out_cfg = json.loads((tmp_path / "runs" / "ENS" / "run_config.json").read_text(encoding="utf-8"))
    assert out_cfg["gap_hint"] is False


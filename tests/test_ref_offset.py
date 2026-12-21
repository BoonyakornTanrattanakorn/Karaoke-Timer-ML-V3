"""kugiri.data.ref_offset: estimators on synthetic data and the whole pipeline on a synthetic KM base."""

import json

import numpy as np
import pyarrow.parquet as pq
import pytest

from asshelp import SYLS, make_ass
from kugiri.align.common import AlignResult, SylHyp, save_result
from kugiri.data import ref_offset as R


def test_mora_class():
    assert [R.mora_class(t) for t in ("a", "ka", "shi", "chi", "tsu", "sa", "na", "ra", "ya", "N", "Q", "kya", "ha", None)] == [
        "V", "stop", "fric", "fric", "fric", "fric", "nasal", "liquid", "glide", "N", "Q", "stop", "fric", "other"]


def test_robust_center_ignores_outliers_and_mad():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(100, 20, 300), rng.uniform(-3000, 3000, 60)])
    c, inl = R.robust_center(x)
    assert abs(c - 100) < 8 and inl.sum() >= 250
    assert abs(R.mad_sigma(x[inl]) - 20) < 8


def test_theil_sen_slope_recovers_line_with_outliers():
    rng = np.random.default_rng(1)
    t = np.sort(rng.uniform(0, 200_000, 500))
    y = 0.001 * t + rng.normal(0, 10, 500)  # 1 ms per second
    y[::25] += 900
    assert R.theil_sen_slope(t, y) == pytest.approx(0.001, abs=2e-4)
    assert np.isnan(R.theil_sen_slope(t[:2], y[:2]))


def samples(shift=0.0, slope_per_min=0.0, n=300, noise=15.0, seed=0, conf=0.6, kid="k"):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, 180_000, n)).astype(np.float32)
    d = shift + slope_per_min * t / 60000.0 + rng.normal(0, noise, n)
    return R.SongSamples(kid, d.astype(np.float32), t, np.full(n, conf, np.float32), np.zeros(n, bool),
                         rng.integers(0, 5, n).astype(np.int8), 180.0)


def test_song_estimate_detects_shift_and_drift():
    bias = np.zeros(len(R.CLASSES))
    e0 = R.song_estimate(samples(0.0), bias)
    assert e0["reliable"] and abs(e0["offset_ms"]) < 5 and abs(e0["drift_ms"]) < 20
    e1 = R.song_estimate(samples(120.0, seed=1), bias)
    assert e1["offset_ms"] == pytest.approx(120, abs=6) and e1["spread_ms"] == pytest.approx(15, abs=5)
    e2 = R.song_estimate(samples(0.0, slope_per_min=60.0, seed=2), bias)  # 60 ms per minute -> ~180 ms over the song
    assert e2["drift_ms"] == pytest.approx(180, rel=0.15)
    assert e2["spread_detrended_ms"] < 0.6 * e2["spread_ms"]


def test_unreliable_when_alignment_is_lost_or_too_few():
    bias = np.zeros(len(R.CLASSES))
    rng = np.random.default_rng(3)
    s = samples(0.0)
    s.d = rng.uniform(-20_000, 20_000, len(s.d)).astype(np.float32)  # no cluster
    assert not R.song_estimate(s, bias)["reliable"]
    s2 = samples(0.0, n=10)
    assert not R.song_estimate(s2, bias)["reliable"]
    s3 = samples(0.0)
    s3.flagged[:] = True  # everything flagged: nothing to judge
    assert R.song_estimate(s3, bias)["n_cand"] == 0


def test_class_bias_removes_composition_effect():
    # glide-initial syllables are 30 ms earlier than the rest in every song; one song is 150 ms shifted
    ss = []
    for i in range(12):
        s = samples(20.0 if i == 0 else 0.0, seed=10 + i, kid=f"s{i}")
        s.d = s.d - 30 * (s.cls == 4) + (150 if i == 3 else 0)
        ss.append(s)
    raws = [R.raw_estimate(s) for s in ss]
    bias, g = R.class_bias(ss, raws)
    assert bias[4] - bias[0] == pytest.approx(-30, abs=8)
    est = [R.song_estimate(s, bias) for s in ss]
    thr = R.choose_thresholds(est)
    flags = [R.verdict({**e, "offset_ms": e["offset_ms"] - thr.center_ms}, thr) for e in est]
    assert [i for i, (sus, _) in enumerate(flags) if sus] == [3]  # only the 150 ms song; 20 ms is under the 40 ms floor


def test_thresholds_floor_and_verdict():
    base = {"reliable": True, "offset_ms": 0.0, "se_ms": 2.0, "drift_ms": 0.0, "spread_ms": 20.0, "spread_detrended_ms": 20.0}
    est = [{**base, "offset_ms": float(v), "drift_ms": float(v) / 4} for v in np.linspace(-8, 8, 40)]
    thr = R.choose_thresholds(est)
    assert thr.shift_ms == 40.0 and thr.drift_ms == 60.0  # floors dominate a tight bulk
    assert R.verdict({**base, "offset_ms": 45.0}, thr) == (True, "shift")
    assert R.verdict({**base, "offset_ms": 30.0}, thr) == (False, "")
    assert R.verdict({**base, "offset_ms": 45.0, "se_ms": 20.0}, thr)[0] is False  # not significant
    assert R.verdict({**base, "drift_ms": -90.0, "spread_detrended_ms": 12.0}, thr) == (True, "drift")
    assert R.verdict({**base, "drift_ms": -90.0}, thr)[0] is False  # the line does not explain the scatter
    assert R.verdict({**base, "reliable": False}, thr) == (False, "unreliable")


# ---------------------------------------------------------------------------- pipeline on a synthetic base


def make_world(tmp_path, shifts):
    base, run = tmp_path / "base", tmp_path / "run"
    (base / "karaokes").mkdir(parents=True)
    (base / "lyrics").mkdir()
    run.mkdir()
    rng = np.random.default_rng(5)
    kids = []
    for i, shift in enumerate(shifts):
        kid = f"{i:08d}-0000-0000-0000-000000000000"
        kids.append(kid)
        lines = []
        for li in range(6):
            t0 = 2000 + li * 6000
            lines.append((t0, [(SYLS[(li * 7 + k) % len(SYLS)], 200 + 20 * (k % 3)) for k in range(12)]))
        (base / "lyrics" / f"{kid}.ass").write_text(make_ass(lines), encoding="utf-8")
        doc = {"data": {"kid": kid, "songname": "t"},
               "medias": [{"filename": "m.mp4", "filesize": 1, "duration": 45, "default": True,
                           "lyrics": [{"filename": f"{kid}.ass", "default": True}]}]}
        (base / "karaokes" / f"{kid}.kara.json").write_text(json.dumps(doc), encoding="utf-8")
        res = AlignResult(kid=kid, mode="global", audio_dur_s=45.0)
        t = 2000
        li = 0
        for line_i, (t0, syl) in enumerate(lines):
            t = t0
            for si, (txt, dur) in enumerate(syl):
                a = int(t + shift + rng.normal(0, 12))
                res.hyps.append(SylHyp(line_i, si, txt, a, a + dur, False, 0.6, ""))
                t += dur
        save_result(res, run / f"{kid}.json")
    return base, run, kids


def test_compute_flags_only_the_shifted_song(tmp_path):
    shifts = [-5, 0, 3, -2, 4, 120, 1, -4, 2, 0]
    base, run, kids = make_world(tmp_path, shifts)
    assert R.list_kids(run) == kids
    rows, thr, bias, g = R.compute(run, kids, kmbase=base, workers=1)
    sus = [r["kid"] for r in rows if r["suspicious"]]
    assert sus == [kids[5]]
    r5 = rows[5]
    assert r5["offset_ms"] == pytest.approx(120, abs=15) and r5["severity"] == "strong" and r5["flag"] == "shift"
    assert all(r["reliable"] for r in rows) and g == pytest.approx(0, abs=5)
    out = tmp_path / "ro.parquet"
    R.write_rows(rows, out)
    t = pq.read_table(out)
    assert {"kid", "offset_ms", "spread_ms", "slope_ms_per_min", "n", "suspicious"} <= set(t.column_names)


def test_cli_writes_parquet_and_summary_by_split(tmp_path):
    base, run, kids = make_world(tmp_path, [0, 1, -3, 2, 90, -1, 3, 0])
    splits = tmp_path / "splits.parquet"
    import pyarrow as pa

    pq.write_table(pa.Table.from_pylist([{"kid": k, "split": "test" if i == 4 else "train"} for i, k in enumerate(kids)]), splits)
    out = tmp_path / "ref_offset.parquet"
    assert R.main(["--run-dir", str(run), "--out", str(out), "--kmbase", str(base), "--splits", str(splits), "--workers", "1"]) == 0
    s = json.loads(out.with_suffix(".summary.json").read_text(encoding="utf-8"))
    assert s["n_suspicious"] == 1 and s["by_split"]["splits.parquet"]["test"]["suspicious"] == 1
    assert s["by_split"]["splits.parquet"]["train"]["suspicious"] == 0
    rows = pq.read_table(out).to_pylist()
    assert [r["kid"] for r in rows if r["suspicious"]] == [kids[4]]


def test_missing_reference_is_reported_not_raised(tmp_path):
    base, run, kids = make_world(tmp_path, [0, 1, -2, 0, 3, 1, 0, 2])
    (base / "lyrics" / f"{kids[0]}.ass").unlink()
    rows, *_ = R.compute(run, kids, kmbase=base, workers=1)
    assert rows[0]["flag"].startswith("error") and not rows[0]["suspicious"] and not rows[0]["reliable"]

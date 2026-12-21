"""Tests for kugiri.eval.run with a fake aligner and a synthetic KM base (no model, no data dir)."""

import json

import numpy as np
import pyarrow.parquet as pq
import pytest
import soundfile as sf

from kugiri.align.common import AlignResult, SylHyp, load_result
from kugiri.data.ass import parse_ass
from kugiri.eval import run as R

ASS = """[Script Info]
ScriptType: v4.00+

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Comment: 0,0:00:01.00,0:00:03.00,Default,,0,0,0,karaoke,{\\k50}ka{\\k50}ra{\\k50}{\\k50}o
Comment: 0,0:00:05.00,0:00:06.60,Default,,0,0,0,karaoke,{\\k80}ta{\\k80}ke
"""
KID = "11111111-2222-3333-4444-555555555555"


def make_base(tmp_path, kids=(KID,), with_audio=True):
    base, audio = tmp_path / "base", tmp_path / "audio"
    (base / "karaokes").mkdir(parents=True)
    (base / "lyrics").mkdir()
    audio.mkdir()
    for kid in kids:
        doc = {"data": {"kid": kid, "songname": "t"},
               "medias": [{"filename": "m.mp4", "filesize": 1, "duration": 8, "default": True,
                           "lyrics": [{"filename": f"{kid}.ass", "default": True}]}]}
        (base / "karaokes" / f"{kid}.kara.json").write_text(json.dumps(doc), encoding="utf-8")
        (base / "lyrics" / f"{kid}.ass").write_text(ASS, encoding="utf-8")
        if with_audio:
            sf.write(audio / f"{kid}.flac", np.zeros(8000, dtype=np.float32), 8000)
    return base, audio


class FakeAligner:
    """Returns the reference times shifted by ``shift`` ms; counts calls."""

    def __init__(self, shift=0):
        self.shift, self.calls = shift, 0

    def __call__(self, audio_path, lines, emitter=None, *, mode, kid="", audio_source="", emission_out=None, **kw):
        self.calls += 1
        res = AlignResult(kid=kid, mode=mode, audio_source=audio_source, model="fake", device="cpu",
                          audio_dur_s=8.0, elapsed_s=0.5, peak_rss_mb=100.0,
                          uses_reference_times=(mode == "oracle-lines"))
        for ln in lines:
            for si, s in enumerate(ln.syllables):
                if not s.is_gap:
                    res.hyps.append(SylHyp(ln.line_id, si, s.text, s.start_ms + self.shift, s.end_ms + self.shift))
        if emission_out:
            np.save(emission_out, np.zeros((4, 3), dtype=np.float32))
        return res, None


def do_run(tmp_path, base, audio, aligner, kids=(KID,), name="r", **kw):
    args = dict(mode="global", audio_source="mix", device="cpu", audio_dir=audio, kmbase=base,
                emitter=object(), align_fn=aligner)
    args.update(kw)
    return R.run(list(kids), tmp_path / "runs" / name, **args)


def test_run_scores_caches_and_resumes(tmp_path):
    base, audio = make_base(tmp_path)
    al = FakeAligner(shift=60)
    agg = do_run(tmp_path, base, audio, al, save_emissions=True)
    d = tmp_path / "runs" / "r"
    assert al.calls == 1 and agg["n_completed"] == 1
    for name in (f"{KID}.json", f"{KID}.hyp.ass", f"{KID}.emission.npy", "scores.parquet", "summary.md", "run_config.json"):
        assert (d / name).exists(), name
    row = pq.read_table(d / "scores.parquet").to_pylist()[0]
    assert row["kid"] == KID and row["completed"] and row["n_ref"] == 5
    assert row["onset_hit_50"] == 0.0 and row["onset_hit_100"] == 1.0 and row["onset_bias"] == 60.0
    assert row["line_end_bias"] == 60.0 and row["elapsed_s"] == 0.5 and row["mode"] == "global"
    assert "onset hit ≤100 ms" in (d / "summary.md").read_text(encoding="utf-8")
    assert len(parse_ass(d / f"{KID}.hyp.ass").lines) == 2
    assert load_result(d / f"{KID}.json").mode == "global"
    # resume: nothing recomputed, same numbers
    agg2 = do_run(tmp_path, base, audio, al)
    assert al.calls == 1 and agg2["micro"]["onset_mae"] == agg["micro"]["onset_mae"]


def test_run_perfect_hypothesis_and_oracle_label(tmp_path):
    base, audio = make_base(tmp_path)
    agg = do_run(tmp_path, base, audio, FakeAligner(), mode="oracle-lines", name="o")
    assert agg["micro"]["onset_hit_50"] == 1.0 and agg["micro"]["needs_fix"] == 0
    assert "diagnostic" in (tmp_path / "runs" / "o" / "summary.md").read_text(encoding="utf-8")


def test_run_missing_audio_and_unknown_kid_are_reported_not_fatal(tmp_path):
    base, audio = make_base(tmp_path, with_audio=False)
    agg = do_run(tmp_path, base, audio, FakeAligner(), kids=(KID, "nope"))
    assert agg["n_songs"] == 2 and agg["n_completed"] == 0
    rows = pq.read_table(tmp_path / "runs" / "r" / "scores.parquet").to_pylist()
    assert "missing audio" in rows[0]["error"] and "nope" in rows[1]["error"]
    assert not (tmp_path / "runs" / "r" / f"{KID}.json").exists()  # not cached: audio may appear later


def test_run_refuses_config_change(tmp_path):
    base, audio = make_base(tmp_path)
    do_run(tmp_path, base, audio, FakeAligner())
    with pytest.raises(SystemExit):
        do_run(tmp_path, base, audio, FakeAligner(), mode="oracle-lines")


def test_stale_cache_length_mismatch_is_unscored(tmp_path):
    base, audio = make_base(tmp_path)
    do_run(tmp_path, base, audio, FakeAligner())
    p = tmp_path / "runs" / "r" / f"{KID}.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    d["lines"][0]["syllables"].pop()
    p.write_text(json.dumps(d), encoding="utf-8")
    agg = do_run(tmp_path, base, audio, FakeAligner())
    assert agg["n_completed"] == 0


def test_read_kids_and_cli_args(tmp_path):
    f = tmp_path / "k.txt"
    f.write_bytes(b"a\r\n\r\n# c\r\nb # x\r\n")
    assert R.read_kids(f) == ["a", "b"]
    assert R.audio_path_for("k", "vocals").parts[-2:] == ("vocals", "k.flac")


def test_failed_alignment_is_not_cached_and_cuda_failure_stops(tmp_path):
    base, audio = make_base(tmp_path)

    class Failing(FakeAligner):
        error = "ValueError: x"

        def __call__(self, *a, **kw):
            res, em = super().__call__(*a, **kw)
            res.failed, res.error = True, self.error
            return res, em

    al = Failing()
    do_run(tmp_path, base, audio, al)
    cache = tmp_path / "runs" / "r" / f"{KID}.json"
    assert not cache.exists()
    al.error = "AcceleratorError: CUDA error: out of memory"
    with pytest.raises(SystemExit, match="CUDA failed"):
        do_run(tmp_path, base, audio, al)
    assert not cache.exists()


def test_parse_shard():
    import argparse

    from kugiri.eval.run import parse_shard

    assert parse_shard("0/3") == (0, 3)
    for bad in ("3/3", "-1/2", "1", "a/b", "0/0"):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_shard(bad)


def test_shards_cover_all_kids_and_keep_scores_apart(tmp_path):
    import pyarrow.parquet as pq

    kids = [f"kid{i}" for i in range(5)]  # no such songs: each becomes a "skipped" row
    for i in range(2):
        do_run(tmp_path, tmp_path / "base", tmp_path / "audio", None, kids=kids, shard=(i, 2))
    d = next(p for p in tmp_path.rglob("run_config.json")).parent
    got = [pq.read_table(d / f"scores.shard_{i}.parquet").column("kid").to_pylist() for i in range(2)]
    assert got == [kids[0::2], kids[1::2]]
    assert not (d / "scores.parquet").exists()


def test_threads_give_the_same_scores_in_the_same_order(tmp_path):
    import pyarrow.parquet as pq

    kids = [f"kid{i}" for i in range(9)]
    make_base(tmp_path, kids[:-1])
    rows = []
    for threads in (1, 4):
        d = tmp_path / f"t{threads}"
        do_run(tmp_path, tmp_path / "base", tmp_path / "audio", FakeAligner(60), kids=[*kids[:4], "nope", *kids[4:]],
               name=d.name, threads=threads)
        found = list(tmp_path.rglob(f"{d.name}/scores.parquet"))
        rows.append(pq.read_table(found[0]).select(["kid", "error", "onset_mae"]).to_pylist())
    assert [r["kid"] for r in rows[1]] == [*kids[:4], "nope", *kids[4:]]
    assert repr(rows[0]) == repr(rows[1])

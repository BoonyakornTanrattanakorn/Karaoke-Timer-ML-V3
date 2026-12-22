"""Tests for kugiri.data.separate with a fake separator (no model download, no GPU)."""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from kugiri.data import separate as sep

pytest.importorskip("soxr", reason="comes with the 'sep' extra")


class FakeSeparator:
    """Mimics Separator.separate_numpy: stereo stems at 44.1 kHz; vocals = 0.5 * mix."""

    sample_rate = 44100

    def __init__(self, fail_on: int | None = None, stem_names=("Vocals", "Instrumental")):
        self.calls: list[tuple[int, int]] = []
        self.fail_on = fail_on
        self.stem_names = stem_names

    def separate_numpy(self, audio, sample_rate):
        assert audio.ndim == 1 and audio.dtype == np.float32  # mono in, like prepare_mix expects
        self.calls.append((len(audio), sample_rate))
        if self.fail_on is not None and len(self.calls) == self.fail_on:
            raise RuntimeError("CUDA out of memory (fake)")
        n44 = int(round(len(audio) * self.sample_rate / sample_rate)) + 3  # models pad slightly
        t = np.arange(n44) / self.sample_rate
        voc = (0.1 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        inst = (0.05 * np.sin(2 * np.pi * 110 * t)).astype(np.float32)
        stereo = lambda x: np.stack([x, x * 0.9], axis=1)  # noqa: E731
        return {self.stem_names[0]: stereo(voc), self.stem_names[1]: stereo(inst)}


def make_audio(dirpath, kid, sr=48000, seconds=2.0, subtype="PCM_16"):
    t = np.arange(int(sr * seconds)) / sr
    x = (0.3 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    sf.write(dirpath / f"{kid}.flac", x, sr, subtype=subtype)
    return x


@pytest.fixture
def dirs(tmp_path):
    a, v, i = tmp_path / "audio", tmp_path / "vocals", tmp_path / "inst"
    a.mkdir()
    return a, v, i


@pytest.mark.parametrize("sr", [44100, 48000])
def test_separate_mono_preserves_length_and_rate(sr):
    audio = np.random.default_rng(0).normal(0, 0.1, int(sr * 1.5)).astype(np.float32)
    v, inst = sep.separate_mono(FakeSeparator(), audio, sr, want_instrumental=True)
    assert v.shape == audio.shape == inst.shape
    assert v.dtype == np.float32
    # 440 Hz tone amplitude 0.1; stereo average of (1, 0.9) -> 0.095
    assert np.abs(v).max() == pytest.approx(0.095, abs=0.01)


def test_instrumental_off_by_default():
    _, inst = sep.separate_mono(FakeSeparator(), np.zeros(4410, np.float32) + 0.1, 44100)
    assert inst is None


def test_pick_stems_name_case_and_other():
    voc, other = sep.pick_stems({"Vocals": np.ones((4, 2)), "other": np.zeros((4, 2))})
    assert voc.sum() == 8 and other.sum() == 0
    with pytest.raises(KeyError):
        sep.pick_stems({"Drums": np.ones((4, 2))})


def test_fit_length():
    x = np.arange(10, dtype=np.float32)
    assert len(sep.fit_length(x, 7)) == 7
    y = sep.fit_length(x, 12)
    assert len(y) == 12 and y[-1] == 0


def test_write_flac_atomic_no_partial_on_failure(tmp_path, monkeypatch):
    out = tmp_path / "o" / "k.flac"

    def boom(*a, **k):
        # simulate a crash after the temp file was created
        (tmp_path / "o" / "k.flac.part").write_bytes(b"junk")
        raise OSError("disk full")

    monkeypatch.setattr(sep.sf, "write", boom)
    with pytest.raises(OSError):
        sep.write_flac_atomic(out, np.zeros(100, np.float32), 44100)
    assert not out.exists()
    assert not list(out.parent.glob("*.part"))


def test_run_writes_outputs_and_state(dirs, tmp_path):
    a, v, i = dirs
    make_audio(a, "k1", 48000, 2.0)
    make_audio(a, "k2", 44100, 1.0)
    state = sep.State(tmp_path / "s.sqlite")
    fake = FakeSeparator()
    stats = sep.run(["k1", "k2"], separator=fake, state=state, model="m", device="cpu",
                    audio_dir=a, out_dir=v, inst_dir=i)
    assert stats == {"done": 2, "skipped": 0, "failed": 0, "missing": 0}
    for kid, sr, frames in [("k1", 48000, 96000), ("k2", 44100, 44100)]:
        info = sf.info(v / f"{kid}.flac")
        assert (info.samplerate, info.channels, info.frames) == (sr, 1, frames)
        assert sf.info(i / f"{kid}.flac").frames == frames
    assert not list(v.glob("*.part"))
    assert state.counts() == {"done": 2}
    row = state._db.execute("SELECT * FROM separated WHERE kid='k1'").fetchone()
    assert row["model"] == "m" and row["device"] == "cpu" and row["sample_rate"] == 48000
    assert row["audio_s"] == pytest.approx(2.0) and row["seconds"] > 0 and row["out_bytes"] > 0
    assert row["vocals_rms_db"] < 0 and row["mix_rms_db"] < 0
    state.close()


def test_run_is_resumable(dirs, tmp_path):
    a, v, _ = dirs
    make_audio(a, "k1")
    make_audio(a, "k2")
    state = sep.State(tmp_path / "s.sqlite")
    fake = FakeSeparator()
    sep.run(["k1"], separator=fake, state=state, model="m", device="cpu", audio_dir=a, out_dir=v)
    stats = sep.run(["k1", "k2"], separator=fake, state=state, model="m", device="cpu", audio_dir=a, out_dir=v)
    assert stats["skipped"] == 1 and stats["done"] == 1
    assert len(fake.calls) == 2  # k1 not recomputed
    stats = sep.run(["k1"], separator=fake, state=state, model="m", device="cpu", audio_dir=a, out_dir=v, force=True)
    assert stats["done"] == 1 and len(fake.calls) == 3
    state.close()


def test_run_continues_after_error_and_missing(dirs, tmp_path):
    a, v, _ = dirs
    for k in ("k1", "k2", "k3"):
        make_audio(a, k)
    state = sep.State(tmp_path / "s.sqlite")
    fake = FakeSeparator(fail_on=1)
    stats = sep.run(["k1", "nope", "k2", "k3"], separator=fake, state=state, model="m", device="cpu",
                    audio_dir=a, out_dir=v)
    assert stats == {"done": 2, "skipped": 0, "failed": 1, "missing": 1}
    assert not (v / "k1.flac").exists() and (v / "k2.flac").exists() and (v / "k3.flac").exists()
    err = state._db.execute("SELECT error FROM separated WHERE kid='k1'").fetchone()[0]
    assert "out of memory" in err
    # a failed song is retried on the next run
    stats = sep.run(["k1"], separator=FakeSeparator(), state=state, model="m", device="cpu", audio_dir=a, out_dir=v)
    assert stats["done"] == 1
    assert state._db.execute("SELECT status, error FROM separated WHERE kid='k1'").fetchone()[:] == ("done", None)
    state.close()


def test_stereo_input_is_downmixed(dirs, tmp_path):
    a, v, _ = dirs
    x = np.random.default_rng(1).normal(0, 0.1, (44100, 2)).astype(np.float32)
    sf.write(a / "st.flac", x, 44100)
    state = sep.State(tmp_path / "s.sqlite")
    sep.run(["st"], separator=FakeSeparator(), state=state, model="m", device="cpu", audio_dir=a, out_dir=v)
    assert sf.info(v / "st.flac").channels == 1
    state.close()


def test_read_kids_and_stale_cleanup(tmp_path):
    f = tmp_path / "kids.txt"
    f.write_text("a\n\n# comment\nb.flac\na\n", encoding="utf-8")
    assert sep.read_kids(f) == ["a", "b"]
    (tmp_path / "x.flac.part").write_bytes(b"1")
    (tmp_path / "y.flac").write_bytes(b"1")
    assert sep.clean_stale_parts(tmp_path) == 1
    assert (tmp_path / "y.flac").exists()


def test_main_with_mocked_model(dirs, tmp_path, monkeypatch):
    a, v, _ = dirs
    make_audio(a, "k1")
    make_audio(a, "k2")
    kids = tmp_path / "kids.txt"
    kids.write_text("k1\nk2\n")
    monkeypatch.setattr(sep, "resolve_device", lambda d: "cpu")
    monkeypatch.setattr(sep, "make_separator", lambda *a_, **k: FakeSeparator())
    argv = ["--kids-file", str(kids), "--audio-dir", str(a), "--out-dir", str(v),
            "--state", str(tmp_path / "s.sqlite"), "--limit", "1"]
    assert sep.main(argv) == 0
    assert (v / "k1.flac").exists() and not (v / "k2.flac").exists()
    assert sep.main(argv) == 0  # --limit counts only unfinished songs
    assert (v / "k2.flac").exists()
    assert sep.main(argv) == 0  # nothing left: model is not even loaded
    assert sep.main(["--status", "--state", str(tmp_path / "s.sqlite")]) == 0

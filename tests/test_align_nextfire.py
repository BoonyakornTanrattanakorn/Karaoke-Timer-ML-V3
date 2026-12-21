"""Tests for kugiri.align (no model download: emissions are synthetic)."""

import numpy as np
import pytest

from kugiri.align import nextfire as nf
from kugiri.align.common import AlignResult, load_result, save_result, snap_ends, to_units
from kugiri.align.write_ass import build_ass
from kugiri.data.ass import parse_ass_text
from kugiri.data.mora import syllable_to_mora
from kugiri.eval.metrics import units_from_lines
from kugiri.types import Line, Syllable

VOCAB = {c: i + 1 for i, c in enumerate("abcdefghijklmnopqrstuvwxyz'")}  # blank = 0
BLANK = 0
FRAME_MS = 20.0


def syl(text, start, dur, gap=False):
    return Syllable(text, start, start + dur, "k", gap or text.strip() == "")


def make_line(line_id, start, specs):
    """specs: [(text, dur_ms)] -> Line with contiguous syllables."""
    syls, t = [], start
    for text, dur in specs:
        syls.append(syl(text, t, dur))
        t += dur
    return Line(line_id, start, t, "Default", "", syls)


def synth_emission(n_frames, token_frames):
    """token_frames: {frame: char}. Peaky CTC emission, blank elsewhere."""
    em = np.full((n_frames, len(VOCAB) + 1), np.log(1e-3), dtype=np.float32)
    em[:, BLANK] = np.log(0.97)
    for f, c in token_frames.items():
        em[f, :] = np.log(1e-3)
        em[f, VOCAB[c]] = np.log(0.95)
        em[f, BLANK] = np.log(0.04)
    return em


@pytest.mark.parametrize(
    "text,expected",
    [("Ka", "ka"), ("ROCK", "rock"), (" ra ", "ra"), ("-", ""), ("...", ""), ("’", ""), ("don't", "don't"),
     ("い", ""), ("ka1", "ka")],
)
def test_syllable_letters(text, expected):
    assert nf.syllable_letters(text) == expected


def test_syllable_letters_nonascii_uses_mora():
    g = syllable_to_mora("かっ")
    assert nf.syllable_letters("かっ", g) == "ka"  # Q contributes no letters
    g = syllable_to_mora("きょ")
    assert nf.syllable_letters("きょ", g) == "kyo"
    assert nf.syllable_letters("kō") == "ko"  # no group: NFKD fallback strips the macron


def test_ctc_spans_matches_torchaudio():
    from torchaudio.functional import forced_align, merge_tokens
    import torch

    em = synth_emission(40, {5: "k", 10: "a", 20: "r", 30: "a"})
    toks = [VOCAB[c] for c in "kara"]
    spans = nf.ctc_spans(em, toks, BLANK)
    aligned, scores = forced_align(torch.from_numpy(em)[None], torch.tensor([toks], dtype=torch.int32), blank=BLANK)
    ref = merge_tokens(aligned[0], scores[0].exp(), blank=BLANK)
    assert [(s.start, s.end) for s in spans] == [(s.start, s.end) for s in ref]
    assert [s.start for s in spans] == [5, 10, 20, 30]


def _song():
    # frames at 20 ms: line 0 syllables "ka" "ra" (gap) "o"; line 1 "ta" "-" "ke"
    l0 = make_line(0, 1000, [("ka", 400), ("ra", 400), ("", 200), ("o", 400)])
    l1 = make_line(1, 3000, [("ta", 400), ("-", 300), ("ke", 400)])
    tf = {50: "k", 52: "a", 60: "r", 62: "a", 80: "o", 150: "t", 152: "a", 170: "k", 172: "e"}
    return [l0, l1], synth_emission(200, tf)


def test_global_alignment_timing_and_flags():
    lines, em = _song()
    res = nf.align_lines(lines, em, VOCAB, BLANK, mode="global", audio_dur_s=4.0)
    assert not res.failed and not res.uses_reference_times
    assert len(res.hyps) == len(units_from_lines(lines)) == 6  # gap skipped, "-" kept
    starts = [h.start_ms for h in res.hyps]
    assert starts[:4] == [1000, 1200, 1600, 3000] and starts[5] == 3400
    ta, dash, ke = res.hyps[3], res.hyps[4], res.hyps[5]
    assert (ta.start_ms, ke.start_ms) == (3000, 3400)
    assert dash.flagged and dash.reason == "empty" and dash.start_ms == dash.end_ms == ta.end_ms
    assert not ta.flagged and 0.5 < ta.conf <= 1.0
    # ends: raw token end vs snapped to next syllable start inside the line
    assert snap_ends(lines, res.hyps)[0] == res.hyps[1].start_ms
    u = to_units(lines, res)
    assert [x.start_ms for x in u] == starts and u[0].end_ms == 1200


def test_oracle_lines_uses_window_and_isolates_lines():
    lines, em = _song()
    res = nf.align_lines(lines, em, VOCAB, BLANK, mode="oracle-lines", audio_dur_s=4.0, margin_ms=100)
    assert res.uses_reference_times and res.n_fallback_lines == 0
    assert [h.start_ms for h in res.hyps if h.reason != "empty"] == [1000, 1200, 1600, 3000, 3400]
    # leading/trailing gap syllables (display lead-in) do not widen the window
    gl = [make_line(0, 400, [("", 600), ("ka", 400), ("ra", 400), ("", 300)])]
    res = nf.align_lines(gl, em, VOCAB, BLANK, mode="oracle-lines", audio_dur_s=4.0, margin_ms=100)
    assert [h.start_ms for h in res.hyps] == [1000, 1200]
    # a line whose window holds no room for its tokens falls back to even spacing (flagged)
    bad = [make_line(0, 1000, [("kara", 40)])]
    res = nf.align_lines(bad, em, VOCAB, BLANK, mode="oracle-lines", audio_dur_s=4.0, margin_ms=0)
    assert res.n_fallback_lines == 1 and all(h.flagged and h.reason == "fallback" for h in res.hyps)


def test_global_failure_falls_back_never_raises():
    lines, _ = _song()
    res = nf.align_lines(lines, synth_emission(3, {}), VOCAB, BLANK, mode="global", audio_dur_s=4.0)
    assert res.failed and res.error
    assert len(res.hyps) == 6 and all(h.flagged for h in res.hyps)
    assert res.hyps[0].start_ms == 0 and res.hyps[-1].end_ms == 4000
    assert [h.start_ms for h in res.hyps] == sorted(h.start_ms for h in res.hyps)
    with pytest.raises(ValueError):
        nf.align_lines(lines, synth_emission(3, {}), VOCAB, BLANK, mode="nope", audio_dur_s=4.0)


def test_chars_outside_vocab_are_dropped():
    line = make_line(0, 0, [("k@a", 100), ("rá", 100)])
    sy = nf._prepare([line], VOCAB)[0]
    assert [s.letters for s in sy] == ["ka", "ra"]
    assert [len(s.ids) for s in sy] == [2, 2]
    assert nf._prepare([line], {"k": 1})[0][0].ids == [1]  # tiny vocab: unknown letters dropped


def test_emit_chunked_matches_whole():
    rng = np.random.default_rng(0)
    wav = rng.standard_normal(16000 * 30).astype(np.float32)

    def fn(x):  # strictly local "model": frame j depends only on samples [320 j, 320 j + 400)
        n = (len(x) - 400) // 320 + 1
        return np.stack([x[j * 320 : j * 320 + 400].reshape(4, 100).mean(1) for j in range(n)]).astype(np.float32)

    whole = nf.emit_chunked(fn, wav, 0)
    chunked = nf.emit_chunked(fn, wav, 8.0, 2.0)
    assert chunked.shape == whole.shape
    np.testing.assert_allclose(chunked, whole)


def test_align_song_end_to_end_with_fake_emitter(tmp_path):
    import soundfile as sf

    lines, em = _song()
    wav = tmp_path / "a.wav"
    sf.write(wav, np.zeros(16000 * 4, dtype=np.float32), 16000)

    class Fake:
        device, vocab, blank = "cpu", VOCAB, BLANK

        def __call__(self, w):
            assert w.dtype == np.float32 and len(w) == 64000
            return em

    out = tmp_path / "x" / "k.emission.npy"
    res, emission = nf.align_song(wav, lines, Fake(), mode="global", kid="k", audio_source="mix", emission_out=out)
    assert not res.failed and res.kid == "k" and res.device == "cpu" and res.audio_dur_s == pytest.approx(4.0)
    assert res.elapsed_s > 0 and res.emission_s > 0
    assert np.load(out).shape == em.shape and out.with_suffix(".vocab.json").exists()
    assert [h.start_ms for h in res.hyps][:3] == [1000, 1200, 1600]
    # json round trip
    save_result(res, tmp_path / "r.json")
    back = load_result(tmp_path / "r.json")
    assert back.hyps == res.hyps and back.mode == "global"


def test_align_song_never_raises(tmp_path):
    lines, _ = _song()
    res, emission = nf.align_song(tmp_path / "missing.flac", lines, nf.NextFireEmitter.__new__(nf.NextFireEmitter))
    assert res.failed and emission is None and len(res.hyps) == 6 and all(h.flagged for h in res.hyps)


def test_write_ass_roundtrip():
    lines, em = _song()
    res = nf.align_lines(lines, em, VOCAB, BLANK, mode="global", audio_dur_s=4.0)
    parsed = parse_ass_text(build_ass(lines, res))
    assert len(parsed.lines) == 2
    got = [s.start_ms for ln in parsed.lines for s in ln.syllables if not s.is_gap]
    want = [h.start_ms for h in res.hyps]
    assert len(got) == len(want) and all(abs(g - w) <= 10 for g, w in zip(got, want))
    # the inner gap syllable survived as a gap
    assert any(s.is_gap for s in parsed.lines[0].syllables)


def test_failed_yohane_import_is_tried_only_once(monkeypatch):
    calls = []

    def fail(name):
        calls.append(name)
        raise ModuleNotFoundError(name)

    nf._yohane.cache_clear()
    monkeypatch.setattr(nf.importlib, "import_module", fail)
    try:
        assert [nf.syllable_letters(t) for t in ("Ka", "shi'", "?")] == ["ka", "shi'", ""]
    finally:
        nf._yohane.cache_clear()
    assert calls == ["yohane.lyrics"]


def test_keep_memory_frees_only_for_a_song_that_does_not_fit(monkeypatch):
    import types

    import torch

    log = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: log.append("free"))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d: types.SimpleNamespace(total_memory=8 * 2**30))
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda f, d: log.append(f))
    em = nf.NextFireEmitter("cuda", keep_memory=True)
    em.half, em._model = True, object()
    em._processor = lambda audio, **kw: {"x": torch.from_numpy(audio)}

    def forward(inputs):
        if len(inputs["x"]) > 5 and log[-1] != 1.0:
            raise torch.cuda.OutOfMemoryError("full")
        return inputs["x"].numpy()

    monkeypatch.setattr(em, "_forward", forward)
    assert len(em(np.zeros(3, np.float32))) == 3 and log == [0.75]
    log.clear()
    assert len(em(np.zeros(9, np.float32))) == 9 and log == [0.75, "free", 1.0, "free"]
    log.clear()  # a long song goes straight to the whole card
    monkeypatch.setattr(em, "ROOMY_S", 2 / nf.SAMPLE_RATE)
    assert len(em(np.zeros(3, np.float32))) == 3 and log == [0.75, "free", 1.0, "free"]

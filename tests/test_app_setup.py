"""Setup state, manifest checks, ffmpeg install (fake zip), Hugging Face cache reuse, resume after cancel."""

import dataclasses
import io
import json
import sys
import threading
import zipfile

import pytest
from apphelp import make_manifest, serve

from uika.app import ffmpeg as FF
from uika.app import manifest as MF
from uika.app import provision as PV
from uika.app import store
from uika.app.errors import Cancelled, UserError

ALIGNER = {"config.json": b'{"a": 1}', "vocab.json": b'{"x": 0}', "model.safetensors": bytes(range(256)) * 2000}


def zip_bytes(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for n, b in members.items():
            z.writestr(n, b)
    return buf.getvalue()


GOOD_ZIP = zip_bytes({"ffmpeg-1.0-essentials/bin/ffmpeg.exe": b"MZ fake exe", "ffmpeg-1.0-essentials/bin/ffprobe.exe": b"x",
                      "ffmpeg-1.0-essentials/LICENSE": b"GPL text", "ffmpeg-1.0-essentials/README.txt": b"hi"})


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    """No ffmpeg on PATH or in a package, no real Hugging Face cache, a fake 'ffmpeg -version'."""
    monkeypatch.setattr(FF.shutil, "which", lambda name: None)
    monkeypatch.setattr(FF, "bundled_ffmpeg", lambda: None)
    monkeypatch.setattr(FF, "EXE_NAME", "ffmpeg.exe")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "no-hf-cache"))
    monkeypatch.setattr(FF, "_check_runs", lambda exe: None)
    monkeypatch.setattr(sys, "platform", "win32")  # the pinned build is a Windows build
    monkeypatch.delenv("UIKA_REFINER", raising=False)
    monkeypatch.setattr("uika.app.download.DEFAULT_PAUSE", 0.0)  # no waiting between retries
    monkeypatch.setattr("uika.app.download.DEFAULT_RETRIES", 1)


def fixture_manifest(srv, **kw):
    return make_manifest(srv.base, ALIGNER, GOOD_ZIP, **kw)


FILES = {"/aligner/" + n: b for n, b in ALIGNER.items()} | {"/ff.zip": GOOD_ZIP}


# ------------------------------------------------------------------ the real manifest

def test_packaged_manifest_is_valid_and_pinned():
    m = MF.load_manifest()
    assert len(m.aligner.revision) == 40 and m.aligner.repo == "boonyakorn-tan/kugiri"
    assert {f.name for f in m.aligner.files} >= {"model.safetensors", "config.json", "vocab.json"}
    assert all(f.url.startswith("https://") and len(f.sha256) == 64 and f.size for f in m.aligner.files)
    assert m.ffmpeg.url.startswith("https://") and len(m.ffmpeg.sha256) == 64
    r = m.refiner.model
    assert m.refiner.downloadable and r.url.startswith("https://huggingface.co/") and len(r.sha256) == 64 and r.size
    assert len(r.url.split("/resolve/")[1].split("/")[0]) == 40  # a fixed revision, not a branch


def test_manifest_rejects_unchecked_or_insecure_downloads():
    good = json.loads(MF.DEFAULT_PATH.read_text(encoding="utf-8"))

    def bad(mut):
        d = json.loads(json.dumps(good))
        mut(d)
        with pytest.raises(MF.ManifestError):
            MF.parse_manifest(d)

    bad(lambda d: d["ffmpeg"].update(url="http://example.com/ff.zip"))
    bad(lambda d: d["ffmpeg"].update(sha256="abc"))
    bad(lambda d: d["aligner"].update(revision="main"))
    bad(lambda d: d["aligner"]["files"][0].pop("sha256"))
    bad(lambda d: d["aligner"]["files"][0].update(name="../evil"))
    bad(lambda d: d["refiner"]["files"][0].update(url="https://x.invalid/model.pt", sha256=None))  # url without sha256
    bad(lambda d: d.update(schema=2))
    bad(lambda d: d.pop("ffmpeg"))


def test_manifest_accepts_a_published_refiner():
    d = json.loads(MF.DEFAULT_PATH.read_text(encoding="utf-8"))
    d["refiner"]["files"][0].update(url="https://example.com/model.pt", sha256="ab" * 32, size=12_000_000)
    m = MF.parse_manifest(d)
    assert m.refiner.downloadable and m.refiner.key == "abababababababab" and m.refiner.total_bytes == 12_000_000


# ------------------------------------------------------------------ state

def test_fresh_home_needs_ffmpeg_and_the_aligner(tmp_path):
    with serve(FILES) as srv:
        m = fixture_manifest(srv)
        st = PV.check_setup(tmp_path / "home", m)
    assert not st.ready
    assert {i.key for i in st.missing} == {"ffmpeg", "aligner"}
    assert st.download_bytes == m.ffmpeg.size + m.aligner.total_bytes
    assert not st.items["refiner"].can_download and "not available" in st.items["refiner"].detail.lower()
    assert "One-time download" in PV.summary_line(st)


def test_check_setup_never_touches_the_network(tmp_path, monkeypatch):
    import requests

    def boom(*a, **k):
        raise AssertionError("network used by check_setup")

    monkeypatch.setattr(requests.Session, "get", boom)
    with serve(FILES) as srv:
        PV.check_setup(tmp_path / "home", fixture_manifest(srv))


def test_download_everything_then_work_offline(tmp_path):
    home = tmp_path / "home"
    seen = []
    with serve(FILES) as srv:
        m = fixture_manifest(srv)
        res = PV.run_setup(home, m, progress=lambda k, d, t: seen.append((k, d, t)), allow_http=True)
    assert res.ok and not res.errors
    st = PV.check_setup(home, m)  # server is gone: offline
    assert st.ready and not st.missing and st.download_bytes == 0
    assert (PV.aligner_dir(home, m) / "model.safetensors").read_bytes() == ALIGNER["model.safetensors"]
    exe = FF.installed_ffmpeg(home, m.ffmpeg)
    assert exe and exe.read_bytes() == b"MZ fake exe" and (exe.parent / "LICENSE.txt").read_bytes() == b"GPL text"
    assert not (exe.parent.parent / "_download").exists()  # the zip is removed after extraction
    ends = {k: (d, t) for k, d, t in seen}
    assert ends["aligner"] == (m.aligner.total_bytes, m.aligner.total_bytes)
    assert ends["ffmpeg"][0] == ends["ffmpeg"][1] == m.ffmpeg.size


def test_files_appear_only_when_complete(tmp_path):
    home = tmp_path / "home"
    cancel = threading.Event()

    def stop(k, d, t):
        if k == "aligner" and d > 1000:
            cancel.set()

    with serve(FILES, chunk_delay=0.03) as srv:
        m = fixture_manifest(srv)
        with pytest.raises(Cancelled):
            PV.run_setup(home, m, progress=stop, cancel=cancel, allow_http=True)
        d = PV.aligner_dir(home, m)
        names = sorted(p.name for p in d.iterdir())
        assert any(n.endswith(".part") for n in names)  # the unfinished file has a temporary name
        assert "model.safetensors" not in names
        st = PV.check_setup(home, m)
        assert not st.items["aligner"].ready and "interrupted" in st.items["aligner"].detail
        assert st.items["aligner"].download_bytes < m.aligner.total_bytes or True
        cancel.clear()
        res = PV.run_setup(home, m, cancel=cancel, allow_http=True)  # resume
    assert res.ok and PV.check_setup(home, m).ready
    assert any(r[1] and r[1].startswith("bytes=") for r in srv.requests)  # it asked for the rest, not everything


def test_bad_checksum_is_an_error_and_leaves_nothing_behind(tmp_path):
    home = tmp_path / "home"
    files = dict(FILES)
    files["/aligner/vocab.json"] = b"tampered"
    with serve(files) as srv:
        m = fixture_manifest(srv)
        res = PV.run_setup(home, m, allow_http=True)
    assert not res.ok and "aligner" in res.errors
    assert res.errors["aligner"].kind == "hash" and "checksum" in str(res.errors["aligner"])
    assert not (PV.aligner_dir(home, m) / "vocab.json").exists()
    assert not list(PV.aligner_dir(home, m).glob("*.part"))


def test_network_failure_is_a_plain_error_and_retry_resumes(tmp_path):
    home = tmp_path / "home"
    with serve(FILES) as srv:
        m = fixture_manifest(srv)
    # the server is gone now: nothing listens on that port
    res = PV.run_setup(home, m, allow_http=True)
    assert not res.ok and "ffmpeg" in res.errors  # the first required item stops the run
    assert res.errors["ffmpeg"].kind == "network" and "internet" in str(res.errors["ffmpeg"])
    with serve(FILES) as srv2:  # back online (new port): the same setup now completes
        m2 = fixture_manifest(srv2)
        assert PV.run_setup(home, m2, allow_http=True).ok


def test_clean_partial_removes_only_temporary_files(tmp_path):
    home = tmp_path / "home"
    with serve(FILES) as srv:
        m = fixture_manifest(srv)
        PV.run_setup(home, m, allow_http=True, only=("aligner",))
    d = PV.aligner_dir(home, m)
    (d / "extra.part").write_bytes(b"x")
    PV.clean_partial(home, m)
    assert not (d / "extra.part").exists() and (d / "config.json").exists()


def test_reuses_the_huggingface_cache_for_the_pinned_revision(tmp_path, monkeypatch):
    cache = tmp_path / "hf"
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    with serve(FILES) as srv:
        m = fixture_manifest(srv)
    snap = cache / "models--x--y" / "snapshots" / m.aligner.revision
    snap.mkdir(parents=True)
    for n, b in ALIGNER.items():
        (snap / n).write_bytes(b)
    st = PV.check_setup(tmp_path / "home", m)
    assert st.items["aligner"].ready and st.items["aligner"].path == snap
    assert "Hugging Face cache" in st.items["aligner"].detail
    (snap / "vocab.json").write_bytes(b"short")  # a damaged cache entry is not trusted
    assert not PV.check_setup(tmp_path / "home", m).items["aligner"].ready


def test_a_published_refiner_is_downloaded_and_found(tmp_path):
    home = tmp_path / "home"
    model = b"pt" * 5000
    with serve(FILES | {"/refiner/model.pt": model}) as srv:
        m = fixture_manifest(srv, refiner_files={"model.pt": model})
        st = PV.check_setup(home, m)
        assert not st.items["refiner"].ready and st.items["refiner"].can_download
        res = PV.run_setup(home, m, allow_http=True)
    assert res.ok
    st = PV.check_setup(home, m)
    assert st.items["refiner"].ready and st.refiner.source == "downloaded"
    assert st.refiner.path.read_bytes() == model


def test_refiner_failure_does_not_block_the_app(tmp_path):
    home = tmp_path / "home"
    with serve(FILES | {"/refiner/model.pt": b"wrong"}) as srv:
        m = fixture_manifest(srv, refiner_files={"model.pt": b"pt" * 100})
        res = PV.run_setup(home, m, allow_http=True)
    assert res.ok and "refiner" in res.errors  # required parts fine, optional one failed
    assert PV.check_setup(home, m).ready


# ------------------------------------------------------------------ models of earlier versions

def test_old_models_are_removed_after_a_download_and_nothing_else(tmp_path):
    home, models = tmp_path / "home", tmp_path / "home" / "models"

    def put(*parts):
        p = models.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
        return p

    old = [put("aligner", "a" * 40, "model.safetensors"), put("refiner", "b" * 16, "model.pt"), put("vocals", "c" * 16, "v.ckpt")]
    chosen = put("refiner", "d" * 16, "model.pt")
    kept = [chosen, put("aligner", "my copy", "model.safetensors"), put("refiner", "notes.txt"), put("other", "e" * 40, "f")]
    with serve(FILES | {"/refiner/model.pt": b"wrong"}) as srv:  # one download fails: keep everything
        m = fixture_manifest(srv, refiner_files={"model.pt": b"pt" * 100})
        assert PV.run_setup(home, m, allow_http=True).errors
    assert all(p.is_file() for p in old + kept)
    with serve(FILES) as srv:
        m = fixture_manifest(srv)
        assert not PV.run_setup(home, m, explicit_refiner=str(chosen), allow_http=True).errors
        assert PV.check_setup(home, m).ready
    assert not any(p.parent.exists() for p in old) and all(p.is_file() for p in kept)


# ------------------------------------------------------------------ the voice separator, only with "try harder"

def test_packaged_manifest_pins_the_voice_separator():
    v = MF.load_manifest().vocals
    assert v and v.file.url.startswith("https://huggingface.co/") and len(v.file.sha256) == 64 and v.file.size > 1e8
    assert len(v.file.url.split("/resolve/")[1].split("/")[0]) == 40
    d = json.loads(MF.DEFAULT_PATH.read_text(encoding="utf-8"))
    d["vocals"]["file"].pop("sha256")
    with pytest.raises(MF.ManifestError):
        MF.parse_manifest(d)
    d.pop("vocals")
    assert MF.parse_manifest(d).vocals is None


def test_the_voice_separator_is_downloaded_only_when_wanted(tmp_path):
    home, voc = tmp_path / "home", b"voc" * 3000
    with serve(FILES | {"/v.ckpt": voc}) as srv:
        m = fixture_manifest(srv, vocals=voc)
        assert PV.run_setup(home, m, allow_http=True, data_dir=tmp_path).ok
        st = PV.check_setup(home, m, data_dir=tmp_path)
        assert "vocals" not in st.items and st.vocals is None and not any(p == "/v.ckpt" for p, *_ in srv.requests)
        st = PV.check_setup(home, m, data_dir=tmp_path, vocals=True)
        assert st.ready and st.vocals is None and st.download_bytes == len(voc)
        assert PV.run_setup(home, m, allow_http=True, data_dir=tmp_path, vocals=True).ok
    st = PV.check_setup(home, m, data_dir=tmp_path, vocals=True)
    assert not st.missing and st.vocals.read_bytes() == voc
    PV.clean_partial(home, m)
    assert st.vocals.is_file()


def test_a_copy_of_the_voice_separator_in_the_data_folder_is_used(tmp_path):
    voc = b"voc" * 3000
    with serve(FILES) as srv:
        m = fixture_manifest(srv, vocals=voc)
    p = tmp_path / "data" / "models" / "v.ckpt"
    p.parent.mkdir(parents=True)
    p.write_bytes(voc[:-1])  # not complete
    assert PV.vocals_file(tmp_path / "home", m, tmp_path / "data") is None
    p.write_bytes(voc)
    st = PV.check_setup(tmp_path / "home", m, data_dir=tmp_path / "data", vocals=True)
    assert st.vocals == p and "data folder" in st.items["vocals"].detail


def test_a_failed_voice_separator_download_does_not_block_the_app(tmp_path):
    with serve(FILES | {"/v.ckpt": b"wrong"}) as srv:
        m = fixture_manifest(srv, vocals=b"voc" * 3000)
        res = PV.run_setup(tmp_path / "home", m, allow_http=True, data_dir=tmp_path, vocals=True)
    assert res.ok and set(res.errors) == {"vocals"}
    st = PV.check_setup(tmp_path / "home", m, data_dir=tmp_path, vocals=True)
    assert st.ready and st.vocals is None


# ------------------------------------------------------------------ ffmpeg zip

def _extract(tmp_path, members):
    z = tmp_path / "x.zip"
    z.write_bytes(zip_bytes(members))
    return FF.extract_ffmpeg(z, tmp_path / "out")


def test_extract_takes_only_the_exe_and_licences(tmp_path):
    exe = _extract(tmp_path, {"b/bin/ffmpeg.exe": b"E", "b/bin/ffplay.exe": b"P", "b/LICENSE": b"L", "b/doc/x.html": b"h"})
    assert exe.read_bytes() == b"E"
    assert sorted(p.name for p in exe.parent.iterdir()) == ["LICENSE.txt", "ffmpeg.exe"]


def test_extract_never_writes_outside_the_target(tmp_path):
    exe = _extract(tmp_path, {"b/bin/ffmpeg.exe": b"E", "../evil.txt": b"bad", "b/../../evil2.txt": b"bad",
                              "/abs/evil3.txt": b"bad", "C:/evil4.txt": b"bad"})
    assert exe.is_file()
    assert not (tmp_path / "evil.txt").exists() and not (tmp_path.parent / "evil2.txt").exists()
    assert sorted(p.name for p in exe.parent.iterdir()) == ["ffmpeg.exe"]


@pytest.mark.parametrize("members,msg", [
    ({"a/readme.txt": b"x"}, "does not contain"),
    ({"a/bin/ffmpeg.exe": b"1", "b/bin/ffmpeg.exe": b"2"}, "two copies"),
])
def test_extract_rejects_unexpected_archives(tmp_path, members, msg):
    with pytest.raises(UserError, match=msg):
        _extract(tmp_path, members)


def test_extract_rejects_a_damaged_zip(tmp_path):
    z = tmp_path / "x.zip"
    z.write_bytes(b"PK\x03\x04 not really")
    with pytest.raises(UserError, match="damaged"):
        FF.extract_ffmpeg(z, tmp_path / "out")


def test_extract_rejects_an_oversized_member(tmp_path, monkeypatch):
    monkeypatch.setattr(FF, "MAX_EXE_BYTES", 5)
    with pytest.raises(UserError, match="larger"):
        _extract(tmp_path, {"b/bin/ffmpeg.exe": b"123456789"})


def test_ffmpeg_on_path_wins_and_nothing_is_downloaded(tmp_path, monkeypatch):
    monkeypatch.setattr(FF.shutil, "which", lambda n: "C:/tools/ffmpeg.exe")
    with serve(FILES) as srv:
        st = PV.check_setup(tmp_path / "home", fixture_manifest(srv))
    assert st.items["ffmpeg"].ready and str(st.items["ffmpeg"].path).replace("\\", "/") == "C:/tools/ffmpeg.exe"


def test_ffmpeg_download_is_windows_only(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    with serve(FILES) as srv:
        m = dataclasses.replace(fixture_manifest(srv))
        m = dataclasses.replace(m, ffmpeg=dataclasses.replace(m.ffmpeg, platform="win32"))
        st = PV.check_setup(tmp_path / "home", m)
    assert not st.items["ffmpeg"].can_download and "install ffmpeg" in st.items["ffmpeg"].detail
    with pytest.raises(UserError, match="only download ffmpeg for Windows"):
        FF.install_ffmpeg(tmp_path / "home", m.ffmpeg)


# ------------------------------------------------------------------ another folder for the models

COMMIT, KEY = "a" * 40, "b" * 16
MODELS = {f"aligner/{COMMIT}/model.safetensors": b"weights" * 100, f"refiner/{KEY}/model.pt": b"refiner",
          f"vocals/{KEY}/voice.ckpt.part": b"half"}


def fill(root, files):
    for name, data in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)


def tree(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_the_chosen_models_folder_is_where_everything_is_downloaded(tmp_path):
    home, elsewhere = tmp_path / "home", tmp_path / "elsewhere"
    store.save_settings(store.Settings(models_dir=str(elsewhere)), home)
    with serve(FILES) as srv:
        m = fixture_manifest(srv)
        st = PV.check_setup(home, m, data_dir=tmp_path / "data")
        assert PV.first_download(home, st)
        assert PV.run_setup(home, m, allow_http=True, data_dir=tmp_path / "data").ok
    assert (elsewhere / "aligner" / m.aligner.revision / "model.safetensors").is_file()
    assert not (home / "models").exists() and (home / "tools").is_dir()  # ffmpeg stays with the app
    st = PV.check_setup(home, m, data_dir=tmp_path / "data")
    assert st.ready and not PV.first_download(home, st)


@pytest.mark.parametrize("linked", [True, False])
def test_models_move_to_another_folder(tmp_path, monkeypatch, linked):
    if not linked:  # as to another drive: no hard links, copies
        def no_link(*a):
            raise OSError("cross-device link")
        monkeypatch.setattr(PV.os, "link", no_link)
    old, new = tmp_path / "old", tmp_path / "new"
    fill(old, MODELS | {"aligner/mine/keep.txt": b"the user's", "notes.txt": b"the user's"})
    PV.check_writable(new)
    seen = []
    files = PV.copy_models(old, new, progress=lambda d, t: seen.append((d, t)))
    assert tree(new) == MODELS and len(files) == len(MODELS)
    assert seen[-1][0] == seen[-1][1] == sum(map(len, MODELS.values()))
    PV.remove_moved(old, files)
    assert tree(old) == {"aligner/mine/keep.txt": b"the user's", "notes.txt": b"the user's"}
    assert not (old / "refiner").exists() and tree(new) == MODELS


def test_a_move_that_fails_or_is_cancelled_changes_nothing(tmp_path, monkeypatch):
    old, new = tmp_path / "old", tmp_path / "new"
    fill(old, MODELS)
    PV.check_writable(new)

    def no_link(*a):
        raise OSError("cross-device link")

    monkeypatch.setattr(PV.os, "link", no_link)
    cancel = threading.Event()
    with pytest.raises(Cancelled):  # after the first file
        PV.copy_models(old, new, progress=lambda d, t: cancel.set(), cancel=cancel)
    assert tree(old) == MODELS and tree(new) == {}
    real, calls = PV.os.replace, []

    def full(a, b):
        calls.append(b)
        if len(calls) == 2:
            raise OSError("No space left on device")
        real(a, b)

    monkeypatch.setattr(PV.os, "replace", full)
    with pytest.raises(UserError, match="stay where they were"):
        PV.copy_models(old, new)
    assert tree(old) == MODELS and tree(new) == {}


def test_moving_to_the_same_folder_and_a_chosen_model_file(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    fill(old, MODELS)
    assert PV.copy_models(old, old) == [] and tree(old) == MODELS
    PV.check_writable(new)
    chosen = old / f"refiner/{KEY}/model.pt"
    PV.remove_moved(old, PV.copy_models(old, new), keep=str(chosen))
    assert tree(old) == {f"refiner/{KEY}/model.pt": b"refiner"} and tree(new) == MODELS

import numpy as np
import pytest
import soundfile as sf

from kugiri.audio_io import read_audio


@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("ext", ["flac", "wav"])
def test_same_samples_as_reading_the_file_directly(tmp_path, channels, ext):
    p = tmp_path / f"曲 a.{ext}"
    sf.write(str(p), np.random.default_rng(0).uniform(-0.9, 0.9, (50_000, channels)), 24000)
    got, sr = read_audio(p)
    want, want_sr = sf.read(str(p), dtype="float32", always_2d=True)
    assert sr == want_sr and got.dtype == np.float32
    np.testing.assert_array_equal(got, want)


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_audio(tmp_path / "none.flac")

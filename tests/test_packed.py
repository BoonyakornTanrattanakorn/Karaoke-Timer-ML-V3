"""Small model files (kugiri.packed): what is written comes back, and the loaders accept both kinds of file."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from kugiri import packed as P  # noqa: E402


def matrix(rows=6, cols=64, seed=0):
    return torch.randn(rows, cols, generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("bits, group, worst", [(8, 0, 0.008), (8, 32, 0.007), (4, 32, 0.16)])
def test_round_trip_is_close(tmp_path, bits, group, worst):
    w = matrix()
    P.save_packed(tmp_path / "m.safetensors", {"a.weight": w}, lambda n, t: (bits, group))
    back = P.load_packed(tmp_path / "m.safetensors")["a.weight"]
    assert back.shape == w.shape and back.dtype == torch.float32
    assert float((back - w).norm() / w.norm()) < worst


def test_known_scales_give_back_the_same_numbers(tmp_path):
    q = torch.randint(-8, 8, (5, 32), generator=torch.Generator().manual_seed(1)).char()
    s = torch.tensor([[0.5, 0.013], [1e-3, 2.0], [0.1, 0.2], [3.0, 0.7], [0.01, 0.02]]).half()
    w = P.dequantize(q, s)
    P.save_packed(tmp_path / "m.safetensors", {"w": w}, lambda n, t: (4, 16), scales={"w": s})
    assert torch.equal(P.load_packed(tmp_path / "m.safetensors")["w"], w)


def test_other_tensors_and_sizes(tmp_path):
    state = {"w": matrix(64, 256), "bias": torch.arange(4.0), "steps": torch.tensor([3])}
    P.save_packed(tmp_path / "m.safetensors", state, lambda n, t: (4, 32) if n == "w" else None, meta={"from": "test"})
    back = P.load_packed(tmp_path / "m.safetensors")
    assert set(back) == set(state)
    assert torch.equal(back["bias"], state["bias"]) and torch.equal(back["steps"], state["steps"])
    assert (tmp_path / "m.safetensors").stat().st_size < 64 * 256 * 0.6 + 600  # 4 bits, scales, header
    assert P.load_packed(tmp_path / "m.safetensors", torch.float16)["w"].dtype == torch.float16


def test_empty_rows_and_bad_plans(tmp_path):
    w = matrix(3, 8)
    w[1] = 0
    P.save_packed(tmp_path / "m.safetensors", {"w": w}, lambda n, t: (8, 0))
    assert not P.load_packed(tmp_path / "m.safetensors")["w"][1].any()
    with pytest.raises(ValueError, match="groups"):
        P.quantize(w, 4, 5)
    with pytest.raises(ValueError, match="matrices"):
        P.quantize(w[0], 8)
    with pytest.raises(ValueError, match="even"):
        P.save_packed(tmp_path / "x.safetensors", {"w": matrix(2, 7)}, lambda n, t: (4, 0))
    with pytest.raises(ValueError, match="half precision"):
        P.quantize(w * 1e9, 8)


def test_what_counts_as_packed(tmp_path):
    from safetensors.torch import save_file

    save_file({"w": matrix()}, str(tmp_path / "plain.safetensors"))
    torch.save({"w": matrix()}, tmp_path / "model.ckpt")
    (tmp_path / "short").write_bytes(b"abc")
    for name in ("plain.safetensors", "model.ckpt", "short", "missing"):
        assert not P.is_packed(tmp_path / name)
    with pytest.raises(ValueError, match="not a packed"):
        P.load_packed(tmp_path / "plain.safetensors")


def test_speech_model_from_a_packed_folder(tmp_path):
    transformers = pytest.importorskip("transformers")
    from kugiri.align.nextfire import load_packed_ctc

    cfg = transformers.Wav2Vec2Config(vocab_size=12, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                                      intermediate_size=64, conv_dim=(16, 16), conv_stride=(5, 4), conv_kernel=(10, 8),
                                      num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=4, do_stable_layer_norm=True)
    torch.manual_seed(0)
    model = transformers.Wav2Vec2ForCTC(cfg).eval()
    model.save_pretrained(tmp_path / "plain")
    assert load_packed_ctc(tmp_path / "plain") is None
    assert load_packed_ctc("someone/a-model-on-the-hub") is None
    small = tmp_path / "small"
    small.mkdir()
    cfg.save_pretrained(small)
    P.save_packed(small / "model.safetensors", model.state_dict(),
                  lambda n, t: (8, 0) if "encoder.layers" in n and t.ndim == 2 else None)
    again = load_packed_ctc(small).eval()
    x = torch.from_numpy(np.random.default_rng(0).standard_normal((1, 4000)).astype(np.float32))
    with torch.inference_mode():
        a, b = model(x).logits, again(x).logits
    assert float((a - b).abs().max()) < 0.05 * float(a.abs().max())
    state = {k: v for k, v in model.state_dict().items() if k != "lm_head.bias"}
    P.save_packed(small / "model.safetensors", state, lambda n, t: None)
    with pytest.raises((ValueError, RuntimeError)):
        load_packed_ctc(small)


def test_separator_from_a_packed_file(tmp_path, monkeypatch):
    from kugiri.output import vocals as V

    monkeypatch.setattr(V, "DIM", 64)  # the same network, narrower: quick to write and read
    torch.manual_seed(0)
    model = V.MelBandRoformer()
    torch.save(model.state_dict(), tmp_path / "plain.ckpt")
    P.save_packed(tmp_path / "small.safetensors", model.state_dict(), lambda n, t: (8, 0) if t.ndim == 2 else None)
    a, b = V.load_separator(tmp_path / "plain.ckpt", "cpu"), V.load_separator(tmp_path / "small.safetensors", "cpu")
    for (n, x), (m, y) in zip(a.named_parameters(), b.named_parameters()):
        assert n == m and torch.allclose(x, y, atol=0.02 * float(x.detach().abs().max()) + 1e-6)
    assert dict(b.named_buffers()).keys() == dict(a.named_buffers()).keys()
    assert (tmp_path / "small.safetensors").stat().st_size < 0.3 * (tmp_path / "plain.ckpt").stat().st_size


def test_fine_timing_model_as_a_small_file(tmp_path):
    from kugiri.joint import infer as I
    from kugiri.joint.model import JointModel
    from kugiri.output.adapter import load_refiner

    torch.manual_seed(0)
    model = JointModel(n_tok=20, n_ssl=16, d=64, layers=1)
    ck = {"kind": "joint", "cfg": model.cfg, "infer": {"passes": 1}, "note": "test",
          "members": [{k: v.half() for k, v in model.state_dict().items()}],
          "pca": {"mean_6": torch.randn(8), "proj_6": torch.randn(8, 4)}}
    torch.save(ck, tmp_path / "model.pt")
    I.save_small(ck, tmp_path / "small.pt")
    (a, x), (b, y) = I.load_model(tmp_path / "model.pt", "cpu"), load_refiner(tmp_path / "small.pt", "cpu")
    assert len(b) == 1 and not b[0].training
    assert (y["kind"], y["cfg"]["d"], y["infer"], y["note"]) == ("joint", 64, {"passes": 1}, "test")
    assert torch.allclose(x["pca"]["proj_6"].float(), y["pca"]["proj_6"], atol=2e-3)
    for (n, p), (m, q) in zip(a[0].state_dict().items(), b[0].state_dict().items()):
        assert n == m and p.shape == q.shape and torch.allclose(p, q, atol=0.01 * float(p.abs().max()) + 1e-6), n
    assert (tmp_path / "small.pt").stat().st_size < 0.65 * (tmp_path / "model.pt").stat().st_size


def test_convolutions_in_8_bits(tmp_path):
    w = torch.randn(6, 8, 5, generator=torch.Generator().manual_seed(2))
    P.save_packed(tmp_path / "m.safetensors", {"w": w}, lambda n, t: (8, 0), {"info": "x"})
    back = P.load_packed(tmp_path / "m.safetensors")["w"]
    assert back.shape == w.shape and float((back - w).norm() / w.norm()) < 0.008
    assert P.read_meta(tmp_path / "m.safetensors")["info"] == "x"
    with pytest.raises(ValueError, match="matrix"):
        P.save_packed(tmp_path / "m.safetensors", {"w": w}, lambda n, t: (4, 0))

"""Shape and round-trip tests with a tiny randomly initialised RoBERTa, so they
run on CPU in seconds with no downloads."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from misinfo import hybrid  # noqa: E402

TOKENIZER_DIR = Path(__file__).parent / "fixtures" / "roberta_tokenizer"


def tiny_backbone():
    cfg = transformers.RobertaConfig(vocab_size=50265, hidden_size=32, num_hidden_layers=2,
                                     num_attention_heads=2, intermediate_size=64, max_position_embeddings=130)
    return transformers.RobertaModel(cfg, add_pooling_layer=False)


@pytest.mark.parametrize("cls", [hybrid.GatedFusionModel, hybrid.BaselineModel])
def test_forward_shapes(cls):
    model = cls(tiny_backbone()).eval()
    ids = torch.randint(5, 1000, (3, 12))
    logits, gate = model(ids, torch.ones_like(ids), torch.randn(3, 8), return_gate=True)
    assert logits.shape == (3, 2)
    if cls is hybrid.GatedFusionModel:
        assert gate.shape == (3, 256)
        assert ((gate > 0) & (gate < 1)).all()


def test_save_load_and_explain(tmp_path):
    tok = transformers.AutoTokenizer.from_pretrained(TOKENIZER_DIR)
    model = hybrid.GatedFusionModel(tiny_backbone()).eval()
    hybrid.save(model, tok, tmp_path, "hybrid", "tiny-test", np.zeros(8), np.ones(8), max_len=64)

    pred = hybrid.Predictor(str(tmp_path))
    text = "Officials said on Tuesday that the SHOCKING report was wrong!"
    out = pred.analyze(text)
    assert 0.0 <= out["p_fake"] <= 1.0
    assert out["label"] in {"real", "fake"}
    assert len(out["style"]) == 8
    assert out["all_terms"], "expected word-level attributions"
    assert {"officials", "tuesday"} <= {t["term"] for t in out["all_terms"]}

    # same weights after reload
    with torch.no_grad():
        ids = torch.tensor([tok(text)["input_ids"]])
        f = torch.zeros(1, 8)
        a = model(ids, torch.ones_like(ids), f)
        b = pred.model(ids, torch.ones_like(ids), f)
    assert torch.allclose(a, b, atol=1e-5)

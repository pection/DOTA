"""Tokenizer, adaptive dropout, metrics and retrieval."""

import math

import pytest
import torch
from torch import nn

from dota import DOTA, DOTAConfig, Tokenizer
from dota.adaptive_dropout import AdaptiveDropout, AdaptiveDropoutController
from dota.metrics import edit_distance, score_predictions
from dota.retrieval import LexiconRetriever, retrieval_augmented_decode

# --- tokenizer -------------------------------------------------------------


def test_encode_layout():
    tok = Tokenizer("36", max_length=8)
    ids = tok.encode("Coffee")
    assert ids.shape == (9,)
    assert tok.decode(ids) == "coffee"
    assert ids[6] == tok.EOS and ids[7:].eq(tok.PAD).all()


def test_case_sensitive_charset():
    tok = Tokenizer("94", max_length=10)
    assert tok.decode(tok.encode("Hi!")) == "Hi!"


def test_validity():
    tok = Tokenizer("36", max_length=5)
    assert tok.is_valid("ABC12")
    assert not tok.is_valid("")
    assert not tok.is_valid("toolong")
    assert not tok.is_valid("it's")
    with pytest.raises(ValueError):
        tok.encode("it's")
    assert tok.filter("It's-OK") == "itsok"


def test_decode_stops_at_eos():
    tok = Tokenizer("36", max_length=5)
    a, b = tok.stoi["a"], tok.stoi["b"]
    assert tok.decode([a, tok.PAD, b, tok.EOS, a, a]) == "ab"


# --- adaptive dropout ------------------------------------------------------


def test_adaptive_dropout_follows_the_gap():
    model = nn.Sequential(AdaptiveDropout(0.1), nn.Linear(2, 2), AdaptiveDropout(0.1))
    ctrl = AdaptiveDropoutController(model, p_min=0.0, p_max=0.2, step=0.05, tolerance=0.1)
    assert ctrl.update(train_loss=1.0, val_loss=1.5) == pytest.approx(0.15)  # overfitting
    assert ctrl.update(train_loss=1.0, val_loss=1.5) == pytest.approx(0.2)
    assert ctrl.update(train_loss=1.0, val_loss=1.5) == pytest.approx(0.2)  # clipped
    assert ctrl.update(train_loss=1.0, val_loss=1.05) == pytest.approx(0.2)  # inside tolerance
    assert ctrl.update(train_loss=1.0, val_loss=0.9) == pytest.approx(0.15)  # no overfitting
    assert all(float(m.p) == pytest.approx(0.15) for m in ctrl.layers)


def test_adaptive_dropout_is_identity_in_eval():
    layer = AdaptiveDropout(0.5).eval()
    x = torch.randn(10, 10)
    assert torch.equal(layer(x), x)
    layer.train()
    assert (layer(x) == 0).any()


def test_dropout_rate_is_saved_in_state_dict():
    layer = AdaptiveDropout(0.1)
    layer.p.fill_(0.25)
    other = AdaptiveDropout(0.0)
    other.load_state_dict(layer.state_dict())
    assert float(other.p) == pytest.approx(0.25)


# --- metrics ---------------------------------------------------------------


def test_edit_distance():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("", "abc") == 3
    assert edit_distance("same", "same") == 0


def test_score_predictions_uses_benchmark_normalization():
    tok = Tokenizer("36")
    r = score_predictions(["COFFEE", "it's", "bar"], ["coffee", "its", "baz"], tok)
    assert r["accuracy"] == pytest.approx(200 / 3)
    assert r["count"] == 3
    assert r["ned"] == pytest.approx(100 * (1 + 1 + 2 / 3) / 3)


# --- retrieval-augmented decoding ------------------------------------------


@pytest.fixture
def retriever():
    tok = Tokenizer("36")
    return LexiconRetriever(["Coffee", "coffee", "toffee", "market", "meat", "it's"], tok)


def test_lexicon_is_normalized(retriever):
    assert retriever.words == ["coffee", "toffee", "market", "meat", "its"]
    assert "COFFEE" in retriever


def test_retrieve_ranks_by_similarity(retriever):
    words = [w for w, _ in retriever.retrieve("cofee", k=2)]
    assert words[0] == "coffee"
    assert [w for w, _ in retriever.retrieve("markte", k=1)] == ["market"]
    assert len(retriever.retrieve("zzzz", k=0)) == len(retriever)


def emissions_for(model, text, strength=8.0):
    """Emissions that strongly prefer `text` at every position."""
    target = model.tokenizer.encode(text)
    em = torch.zeros(1, len(target), model.tokenizer.num_classes)
    em[0, torch.arange(len(target)), target] = strength
    return em


def test_rag_corrects_to_a_close_lexicon_word(retriever):
    model = DOTA(DOTAConfig.from_preset("tiny", use_crf=False)).eval()
    em = emissions_for(model, "cofee")
    # The image says "cofee" with "coffee"'s last letters still likely.
    out = retrieval_augmented_decode(model, em, ["cofee"], retriever, k=5, margin=math.inf)
    assert out == ["coffee"]


def test_rag_margin_keeps_confident_out_of_lexicon_words(retriever):
    model = DOTA(DOTAConfig.from_preset("tiny", use_crf=False)).eval()
    em = emissions_for(model, "cofee", strength=20.0)
    out = retrieval_augmented_decode(model, em, ["cofee"], retriever, k=5, margin=1.0)
    assert out == ["cofee"]


def test_rag_keeps_words_already_in_lexicon(retriever):
    model = DOTA(DOTAConfig.from_preset("tiny")).eval()
    em = emissions_for(model, "meat")
    assert retrieval_augmented_decode(model, em, ["meat"], retriever) == ["meat"]

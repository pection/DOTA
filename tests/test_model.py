import pytest
import torch

from dota import DOTA, DOTAConfig, load_checkpoint, save_checkpoint
from dota.backbone import Bottleneck, ResNetBackbone
from dota.deform_conv import DeformableConv2d
from dota.gradcam import grad_cam, overlay
from dota.model import feature_map_size


def tiny(**kw):
    return DOTA(DOTAConfig.from_preset("tiny", **kw))


# --- backbone --------------------------------------------------------------


def test_deformable_only_in_stages_3_and_4():
    backbone = ResNetBackbone(layers=(1, 1, 1, 1), width=8)
    for i in range(1, 5):
        stage = getattr(backbone, "layer%d" % i)
        kinds = {type(b.conv2) for b in stage if isinstance(b, Bottleneck)}
        assert kinds == ({DeformableConv2d} if i >= 3 else {torch.nn.Conv2d}), i


def test_resnet50_parameter_names_match_torchvision():
    """Same names and shapes as torchvision's resnet50, plus the offset predictors."""
    ours = ResNetBackbone().state_dict()
    try:
        from torchvision.models import resnet50

        theirs = {k: v for k, v in resnet50().state_dict().items() if not k.startswith("fc.")}
    except Exception:
        pytest.skip("torchvision not available")
    extra = {k for k in ours if ".offset." in k}
    assert set(ours) - extra == set(theirs)
    for k, v in theirs.items():
        assert ours[k].shape == v.shape, k
    assert len(extra) == 2 * (6 + 3)  # weight + bias for every block of stages 3-4


def test_feature_map_size_matches_backbone():
    cfg = DOTAConfig.from_preset("tiny")
    model = DOTA(cfg).eval()
    with torch.no_grad():
        feats = model.backbone(torch.zeros(1, 3, cfg.img_height, cfg.img_width))
    assert tuple(feats.shape[-2:]) == feature_map_size(cfg) == (2, 32)


def test_too_few_tokens_is_an_error():
    with pytest.raises(ValueError):
        tiny(img_width=32)


# --- model -----------------------------------------------------------------


@pytest.mark.parametrize("use_crf", [True, False])
def test_forward_loss_predict(use_crf):
    model = tiny(use_crf=use_crf)
    images = torch.randn(3, 3, 32, 128)
    targets = model.tokenizer.encode_batch(["coffee", "a1", "exit"])
    emissions = model(images)
    assert emissions.shape == (3, 26, model.tokenizer.num_classes)
    loss = model.loss(emissions, targets)
    assert torch.isfinite(loss) and loss > 0
    loss.backward()
    assert model.proj.weight.grad is not None
    texts, conf = model.eval().predict(images)
    assert len(texts) == 3 and all(0.0 <= c <= 1.0 for c in conf)


def test_prediction_is_the_most_likely_sequence():
    model = tiny().eval()
    emissions = model(torch.randn(1, 3, 32, 128))
    best = model.decode_ids(emissions)
    other = model.tokenizer.encode_batch(["coffee"])
    assert model.sequence_log_prob(emissions, best) >= model.sequence_log_prob(emissions, other)


def test_checkpoint_round_trip(tmp_path):
    model = tiny().eval()
    model.encoder.blocks[0].attn.attn_drop.p.fill_(0.2)
    path = tmp_path / "model.pt"
    save_checkpoint(path, model, iteration=7)
    loaded, ckpt = load_checkpoint(path)
    assert ckpt["iteration"] == 7
    assert loaded.config == model.config
    x = torch.randn(2, 3, 32, 128)
    with torch.no_grad():
        torch.testing.assert_close(loaded(x), model(x))
    assert float(loaded.encoder.blocks[0].attn.attn_drop.p) == pytest.approx(0.2)


def test_grad_cam():
    from PIL import Image

    model = tiny()
    text, heat = grad_cam(model, torch.randn(1, 3, 32, 128))
    assert isinstance(text, str)
    assert heat.shape == (32, 128) and heat.min() >= 0 and heat.max() <= 1
    img = overlay(Image.new("RGB", (100, 30), "white"), heat)
    assert img.size == (100, 30)
    assert model.training  # grad_cam restores the mode

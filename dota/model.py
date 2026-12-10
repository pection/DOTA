"""DOTA model (Fig. 1).

    image (3 x 32 x 128)
      -> ResNet-50, deformable convolutions in stages 3 and 4   local features
      -> feature map (2048 x 2 x 32) flattened to 64 tokens
      -> linear projection + learnable class token + position embeddings
      -> Transformer encoder (L pre-norm blocks)                 global context
      -> first max_length + 1 output tokens -> character scores ("emissions")
      -> CRF (optional)                                          sequence decoding

Output position t predicts the t-th character, then [EOS], then [PAD], as in
Fig. 1 ("coffee [eos]").
"""

from dataclasses import asdict, dataclass, fields

import torch
from torch import nn
from torch.nn import functional as F

from .adaptive_dropout import AdaptiveDropout
from .backbone import ResNetBackbone, load_imagenet_weights
from .crf import CRF
from .tokenizer import Tokenizer
from .transformer import TransformerEncoder


@dataclass
class DOTAConfig:
    # Text
    charset: str = "36"
    max_length: int = 25
    # Input image
    img_height: int = 32
    img_width: int = 128
    in_channels: int = 3
    # ResNet backbone (ResNet-50 by default)
    resnet_layers: tuple = (3, 4, 6, 3)
    resnet_width: int = 64
    deformable_stages: tuple = (3, 4)
    stage_strides: tuple = ((1, 1), (2, 1), (2, 1), (1, 1))
    # Transformer encoder
    embed_dim: int = 384
    depth: int = 6
    num_heads: int = 6
    mlp_ratio: float = 4.0
    # Starting rate of the adaptive dropout layers
    dropout: float = 0.1
    # Decode with a CRF ("DOTA + CRF"); False gives plain per-position softmax
    use_crf: bool = True

    PRESETS = {
        # ResNet-50 + 6-layer Transformer, about 35.5M parameters.
        "base": {},
        # About 2.8M parameters: the quick demo on synthetic data.
        "small": dict(
            resnet_layers=(2, 2, 2, 2),
            resnet_width=16,
            embed_dim=192,
            depth=4,
            num_heads=4,
        ),
        # About 0.3M parameters: unit tests and smoke tests.
        "tiny": dict(
            resnet_layers=(1, 1, 1, 1),
            resnet_width=8,
            embed_dim=64,
            depth=2,
            num_heads=4,
        ),
    }

    @classmethod
    def from_preset(cls, name, **overrides):
        if name not in cls.PRESETS:
            raise ValueError("unknown preset %r; choose from %s" % (name, list(cls.PRESETS)))
        values = dict(cls.PRESETS[name])
        values.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**values)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, values):
        names = {f.name for f in fields(cls)}
        values = {k: v for k, v in values.items() if k in names}
        for key in ("resnet_layers", "deformable_stages"):
            if key in values:
                values[key] = tuple(values[key])
        if "stage_strides" in values:
            values["stage_strides"] = tuple(tuple(s) for s in values["stage_strides"])
        return cls(**values)


def feature_map_size(config):
    """(height, width) of the backbone output for the configured image size."""

    def conv(size, kernel, stride, pad):
        return (size + 2 * pad - kernel) // stride + 1

    h = conv(conv(config.img_height, 7, 2, 3), 3, 2, 1)
    w = conv(conv(config.img_width, 7, 2, 3), 3, 2, 1)
    for sh, sw in config.stage_strides:
        h, w = conv(h, 3, sh, 1), conv(w, 3, sw, 1)
    return h, w


class DOTA(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config = config or DOTAConfig()
        self.tokenizer = Tokenizer(config.charset, config.max_length)
        num_classes = self.tokenizer.num_classes

        self.backbone = ResNetBackbone(
            in_channels=config.in_channels,
            layers=config.resnet_layers,
            width=config.resnet_width,
            deformable_stages=config.deformable_stages,
            stage_strides=config.stage_strides,
        )
        self.feature_size = feature_map_size(config)
        num_tokens = self.feature_size[0] * self.feature_size[1]
        if num_tokens + 1 < self.tokenizer.seq_len:
            raise ValueError(
                "the backbone gives %d tokens, but max_length %d needs at least %d; "
                "use a wider image or smaller strides"
                % (num_tokens, config.max_length, self.tokenizer.seq_len - 1)
            )

        dim = config.embed_dim
        self.proj = nn.Linear(self.backbone.out_channels, dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens + 1, dim))
        self.pos_drop = AdaptiveDropout(config.dropout)
        self.encoder = TransformerEncoder(
            dim, config.depth, config.num_heads, config.mlp_ratio, config.dropout
        )
        self.head = nn.Linear(dim, num_classes)
        self.crf = CRF(num_classes) if config.use_crf else None

        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        for module in [self.proj, self.encoder, self.head]:
            for m in module.modules():
                if isinstance(m, nn.Linear):
                    nn.init.trunc_normal_(m.weight, std=0.02)
                    nn.init.zeros_(m.bias)

    def load_imagenet_backbone(self, progress=True):
        """Start the ResNet-50 backbone from torchvision's ImageNet weights."""
        if tuple(self.config.resnet_layers) != (3, 4, 6, 3) or self.config.resnet_width != 64:
            raise ValueError("ImageNet weights exist only for the ResNet-50 backbone")
        return load_imagenet_weights(self.backbone, progress=progress)

    def encode(self, images):
        """Transformer output for every token, (B, 1 + h*w, D). Token 0 is the class token."""
        feats = self.backbone(images)  # (B, C, h, w)
        tokens = self.proj(feats.flatten(2).transpose(1, 2))  # row by row, left to right
        cls = self.cls_token.expand(tokens.size(0), -1, -1)
        x = self.pos_drop(torch.cat([cls, tokens], dim=1) + self.pos_embed)
        return self.encoder(x)

    def forward(self, images):
        """Emission scores, (B, max_length + 1, num_classes)."""
        return self.head(self.encode(images)[:, : self.tokenizer.seq_len])

    def loss(self, emissions, targets):
        if self.crf is not None:
            return self.crf(emissions, targets)
        return F.cross_entropy(emissions.flatten(0, 1), targets.flatten())

    def decode_ids(self, emissions):
        if self.crf is not None:
            return self.crf.decode(emissions)
        return emissions.argmax(-1)

    def sequence_log_prob(self, emissions, targets):
        """log p(targets | image) for each sample, (B,)."""
        if self.crf is not None:
            return self.crf.log_likelihood(emissions, targets)
        logp = emissions.log_softmax(-1).gather(2, targets.unsqueeze(-1)).squeeze(-1)
        return logp.sum(1)

    @torch.no_grad()
    def predict(self, images):
        """Return (texts, confidences); confidence = p(predicted sequence | image)."""
        emissions = self(images)
        ids = self.decode_ids(emissions)
        conf = self.sequence_log_prob(emissions, ids).exp()
        return self.tokenizer.decode_batch(ids), conf.tolist()


def save_checkpoint(path, model, **extra):
    torch.save({"config": model.config.to_dict(), "model": model.state_dict(), **extra}, path)


def load_checkpoint(path, map_location="cpu"):
    """Return (model, checkpoint dict). The model is in eval mode."""
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    model = DOTA(DOTAConfig.from_dict(ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    return model.eval(), ckpt

"""ResNet backbone with deformable convolutions in stages 3 and 4.

The paper replaces the standard convolutions of the third and fourth ResNet
blocks with deformable convolutions (Table 2: "RES50-DEF-(L3~L4)"). Here that
means the 3x3 convolution of every bottleneck in layer3 and layer4.

Text images are wide and short (32 x 128 by default), so the later stages
downsample only the height. With the default strides a 32 x 128 image gives a
2 x 32 feature map: 64 tokens for the Transformer, in left-to-right order.

Module and parameter names follow torchvision's ResNet, so ImageNet weights
from torchvision load directly (see load_imagenet_weights).
"""

from torch import nn
from torch.hub import load_state_dict_from_url

from .deform_conv import DeformableConv2d

# torchvision ResNet-50 ImageNet weights (IMAGENET1K_V1).
RESNET50_URL = "https://download.pytorch.org/models/resnet50-0676ba61.pth"


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None, deformable=False):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        if deformable:
            self.conv2 = DeformableConv2d(planes, planes, 3, stride=stride, padding=1)
        else:
            self.conv2 = nn.Conv2d(planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return self.relu(out + identity)


class ResNetBackbone(nn.Module):
    """ResNet feature extractor without the classification head.

    layers:            bottleneck blocks per stage; (3, 4, 6, 3) is ResNet-50
    width:             channels of the stem; 64 in ResNet-50
    deformable_stages: stages (1-4) whose 3x3 convolutions are deformable
    stage_strides:     (height, width) stride of each stage
    """

    def __init__(
        self,
        in_channels=3,
        layers=(3, 4, 6, 3),
        width=64,
        deformable_stages=(3, 4),
        stage_strides=((1, 1), (2, 1), (2, 1), (1, 1)),
    ):
        super().__init__()
        if len(layers) != 4 or len(stage_strides) != 4:
            raise ValueError("need four stages")
        self.conv1 = nn.Conv2d(in_channels, width, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)

        self.inplanes = width
        stages = [
            self._make_stage(
                width * 2 ** (i - 1), blocks, tuple(stride), deformable=i in deformable_stages
            )
            for i, (blocks, stride) in enumerate(zip(layers, stage_strides), start=1)
        ]
        self.layer1, self.layer2, self.layer3, self.layer4 = stages
        self.out_channels = self.inplanes

        # Offset predictors keep their zero init (see DeformableConv2d).
        offset_convs = {id(m.offset) for m in self.modules() if isinstance(m, DeformableConv2d)}
        for m in self.modules():
            if isinstance(m, nn.Conv2d) and id(m) not in offset_convs:
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        # Start each residual branch near zero, as in torchvision's zero_init_residual.
        for m in self.modules():
            if isinstance(m, Bottleneck):
                nn.init.zeros_(m.bn3.weight)

    def _make_stage(self, planes, blocks, stride, deformable):
        downsample = None
        if stride != (1, 1) or self.inplanes != planes * Bottleneck.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(
                    self.inplanes, planes * Bottleneck.expansion, 1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(planes * Bottleneck.expansion),
            )
        stage = [Bottleneck(self.inplanes, planes, stride, downsample, deformable)]
        self.inplanes = planes * Bottleneck.expansion
        for _ in range(1, blocks):
            stage.append(Bottleneck(self.inplanes, planes, deformable=deformable))
        return nn.Sequential(*stage)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return self.layer4(x)


def load_imagenet_weights(backbone, url=RESNET50_URL, progress=True):
    """Load torchvision's ImageNet ResNet-50 weights into a ResNet-50 backbone.

    Strides and input channels do not change any weight shape except conv1 for
    in_channels != 3; the deformable offset predictors keep their zero init.
    Returns the names of parameters that were not in the checkpoint.
    """
    state = load_state_dict_from_url(url, progress=progress, map_location="cpu")
    state = {k: v for k, v in state.items() if not k.startswith("fc.")}
    if backbone.conv1.weight.shape != state["conv1.weight"].shape:
        state.pop("conv1.weight")
    missing, unexpected = backbone.load_state_dict(state, strict=False)
    if unexpected:
        raise RuntimeError("unexpected keys in ResNet checkpoint: %s" % unexpected)
    return missing

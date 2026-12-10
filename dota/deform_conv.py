"""Deformable convolution (Dai et al., ICCV 2017), used in ResNet stages 3 and 4.

Each kernel tap samples the input at its regular grid position plus a learned
offset (dy, dx), predicted per output location by a small convolution. Values
at fractional positions are bilinearly interpolated; positions outside the
image read zero.

Two code paths give the same result:

* torchvision.ops.deform_conv2d: fast CUDA kernel, used on CUDA when
  torchvision is installed and works with the installed torch.
* a pure PyTorch version built on grid_sample, used on CPU and Apple MPS (on
  CPU it is about 5x faster than torchvision's CPU kernel) and as a fallback.

The offset predictor starts at zero, so a new DeformableConv2d computes exactly
what nn.Conv2d with the same weights computes. Pretrained ResNet weights can
therefore be loaded into it unchanged.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.modules.utils import _pair

try:  # pragma: no cover - depends on the local install
    from torchvision.ops import deform_conv2d as _tv_deform_conv2d

    _tv_deform_conv2d(torch.zeros(1, 1, 3, 3), torch.zeros(1, 18, 1, 1), torch.zeros(1, 1, 3, 3))
except Exception:  # torchvision missing, or built for another torch version
    _tv_deform_conv2d = None


def torchvision_available():
    return _tv_deform_conv2d is not None


def deform_conv2d_torch(x, offset, weight, bias=None, stride=1, padding=0, dilation=1):
    """Deformable convolution in plain PyTorch.

    x:      (B, C_in, H, W)
    offset: (B, 2 * kh * kw, H_out, W_out), pairs (dy, dx) per kernel tap, in
            the same layout as torchvision.ops.deform_conv2d
    weight: (C_out, C_in, kh, kw)
    """
    stride, padding, dilation = _pair(stride), _pair(padding), _pair(dilation)
    b, c, h, w = x.shape
    c_out, c_in, kh, kw = weight.shape
    if c_in != c:
        raise ValueError("grouped deformable convolution is not supported")
    k = kh * kw
    h_out = (h + 2 * padding[0] - dilation[0] * (kh - 1) - 1) // stride[0] + 1
    w_out = (w + 2 * padding[1] - dilation[1] * (kw - 1) - 1) // stride[1] + 1
    if offset.shape != (b, 2 * k, h_out, w_out):
        raise ValueError(
            "offset must have shape %s, got %s" % ((b, 2 * k, h_out, w_out), tuple(offset.shape))
        )

    dtype, device = x.dtype, x.device
    # Regular sampling grid: top-left corner of each window plus each kernel tap.
    ys = torch.arange(h_out, device=device, dtype=dtype) * stride[0] - padding[0]
    xs = torch.arange(w_out, device=device, dtype=dtype) * stride[1] - padding[1]
    tap_y = (torch.arange(kh, device=device, dtype=dtype) * dilation[0]).repeat_interleave(kw)
    tap_x = (torch.arange(kw, device=device, dtype=dtype) * dilation[1]).repeat(kh)
    base_y = tap_y.view(k, 1, 1) + ys.view(1, h_out, 1)  # (k, h_out, 1)
    base_x = tap_x.view(k, 1, 1) + xs.view(1, 1, w_out)  # (k, 1, w_out)

    offset = offset.view(b, k, 2, h_out, w_out)
    pos_y = base_y + offset[:, :, 0]  # (b, k, h_out, w_out)
    pos_x = base_x + offset[:, :, 1]

    # Pixel coordinates -> grid_sample coordinates (align_corners=False).
    grid = torch.stack(((2 * pos_x + 1) / w - 1, (2 * pos_y + 1) / h - 1), dim=-1).view(
        b, k * h_out, w_out, 2
    )
    sampled = F.grid_sample(
        x, grid, mode="bilinear", padding_mode="zeros", align_corners=False
    ).view(b, c, k, h_out, w_out)

    out = torch.einsum("bckhw,ock->bohw", sampled, weight.reshape(c_out, c, k))
    if bias is not None:
        out = out + bias.view(1, -1, 1, 1)
    return out


class DeformableConv2d(nn.Module):
    """Drop-in replacement for a bias-free nn.Conv2d (groups=1).

    The convolution weight is stored as ``weight`` (same name and shape as in
    nn.Conv2d) and the offset predictor as ``offset``, so a torchvision ResNet
    state dict loads into a model that uses this layer.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        padding=1,
        dilation=1,
        bias=False,
        backend="auto",
    ):
        super().__init__()
        if backend not in ("auto", "torch", "torchvision"):
            raise ValueError("backend must be auto, torch or torchvision")
        kh, kw = _pair(kernel_size)
        self.stride = _pair(stride)
        self.padding = _pair(padding)
        self.dilation = _pair(dilation)
        self.backend = backend
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, kh, kw))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.offset = nn.Conv2d(
            in_channels,
            2 * kh * kw,
            (kh, kw),
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            bias=True,
        )
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)

    def _use_torchvision(self, x):
        if self.backend == "torch":
            return False
        if self.backend == "torchvision":
            if _tv_deform_conv2d is None:
                raise RuntimeError("torchvision.ops.deform_conv2d is not available")
            return True
        return _tv_deform_conv2d is not None and x.device.type == "cuda"

    def forward(self, x):
        offset = self.offset(x)
        if self._use_torchvision(x):
            return _tv_deform_conv2d(
                x,
                offset,
                self.weight,
                self.bias,
                stride=self.stride,
                padding=self.padding,
                dilation=self.dilation,
            )
        return deform_conv2d_torch(
            x, offset, self.weight, self.bias, self.stride, self.padding, self.dilation
        )

    def extra_repr(self):
        return "{}, {}, kernel_size={}, stride={}, padding={}, dilation={}".format(
            self.weight.shape[1],
            self.weight.shape[0],
            tuple(self.weight.shape[2:]),
            self.stride,
            self.padding,
            self.dilation,
        )

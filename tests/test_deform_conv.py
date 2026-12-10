import pytest
import torch
from torch import nn
from torch.nn import functional as F

from dota.deform_conv import DeformableConv2d, deform_conv2d_torch, torchvision_available


@pytest.mark.parametrize("stride", [1, 2, (2, 1)])
@pytest.mark.parametrize("dilation", [1, 2])
def test_equals_regular_conv_at_init(stride, dilation):
    """Zero offsets: exactly nn.Conv2d with the same weights."""
    conv = nn.Conv2d(6, 5, 3, stride=stride, padding=dilation, dilation=dilation, bias=False)
    deform = DeformableConv2d(
        6, 5, 3, stride=stride, padding=dilation, dilation=dilation, backend="torch"
    )
    deform.weight.data.copy_(conv.weight.data)
    x = torch.randn(2, 6, 9, 13)
    torch.testing.assert_close(deform(x), conv(x), rtol=1e-4, atol=1e-5)


def test_integer_offset_shifts_the_input():
    """Offset dx = +1 at every tap reads the input one pixel to the right."""
    x = torch.randn(1, 3, 6, 8)
    weight = torch.randn(4, 3, 3, 3)
    offset = torch.zeros(1, 18, 6, 8)
    offset[:, 1::2] = 1.0  # (dy, dx) pairs -> every dx = 1
    # Output column j reads x[..., j : j + 3]: like padding 0 on the left, 2 on the right.
    expected = F.conv2d(F.pad(x, (0, 2, 1, 1)), weight)
    torch.testing.assert_close(
        deform_conv2d_torch(x, offset, weight, padding=1), expected, rtol=1e-4, atol=1e-5
    )


def test_fractional_offset_interpolates():
    x = torch.arange(10.0).view(1, 1, 1, 10)
    weight = torch.zeros(1, 1, 1, 1)
    weight[0, 0, 0, 0] = 1.0
    offset = torch.zeros(1, 2, 1, 10)
    offset[:, 1] = 0.25
    out = deform_conv2d_torch(x, offset, weight)
    torch.testing.assert_close(out[0, 0, 0, :9], torch.arange(9.0) + 0.25)
    # Past the last pixel the far neighbour reads zero.
    assert out[0, 0, 0, 9].item() == pytest.approx(9.0 * 0.75)


def test_offsets_learn():
    layer = DeformableConv2d(4, 4, 3, padding=1, backend="torch")
    x = torch.randn(2, 4, 8, 8)
    layer(x).pow(2).mean().backward()
    assert layer.offset.weight.grad.abs().sum() > 0
    assert layer.weight.grad.abs().sum() > 0


def test_rejects_bad_offset_shape():
    with pytest.raises(ValueError):
        deform_conv2d_torch(
            torch.randn(1, 2, 5, 5), torch.zeros(1, 18, 4, 4), torch.randn(2, 2, 3, 3), padding=1
        )


@pytest.mark.skipif(not torchvision_available(), reason="torchvision deform_conv2d not available")
@pytest.mark.parametrize("stride", [1, (2, 1)])
def test_matches_torchvision(stride):
    from torchvision.ops import deform_conv2d

    x = torch.randn(2, 5, 7, 11)
    weight = torch.randn(3, 5, 3, 3)
    bias = torch.randn(3)
    h_out = (7 + 2 - 3) // (stride if isinstance(stride, int) else stride[0]) + 1
    w_out = (11 + 2 - 3) // (stride if isinstance(stride, int) else stride[1]) + 1
    offset = torch.randn(2, 18, h_out, w_out) * 1.5
    expected = deform_conv2d(x, offset, weight, bias, stride=stride, padding=1)
    got = deform_conv2d_torch(x, offset, weight, bias, stride=stride, padding=1)
    torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-4)

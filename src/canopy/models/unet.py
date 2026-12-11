"""A compact U-Net for binary building-footprint segmentation."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional


class _DoubleConv(nn.Module):
    """Apply two convolution, normalization, and activation stages."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        """Build a feature block with two same-resolution convolutions.

        Args:
            in_channels: Number of input feature channels.
            out_channels: Number of output feature channels.
        """
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        """Transform a feature map without changing its spatial dimensions.

        Args:
            inputs: Feature tensor from the previous network block.

        Returns:
            Feature map with the configured output channel count.
        """
        return self.layers(inputs)


class _UpBlock(nn.Module):
    """Upsample decoder features, join a skip connection, and refine them."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        """Build a decoder block for one encoder skip connection.

        Args:
            in_channels: Number of channels in the lower-resolution input.
            skip_channels: Number of channels in the encoder skip map.
            out_channels: Number of channels in the refined output.
        """
        super().__init__()
        self.refine = _DoubleConv(in_channels + skip_channels, out_channels)

    def forward(self, inputs: Tensor, skip: Tensor) -> Tensor:
        """Resize decoder features to the skip map and combine both maps.

        Args:
            inputs: Lower-resolution decoder feature map.
            skip: Encoder feature map at the target spatial resolution.

        Returns:
            Refined feature map with the configured output channel count.
        """
        inputs = functional.interpolate(
            inputs, size=skip.shape[-2:], mode="bilinear", align_corners=False
        )
        return self.refine(torch.cat((skip, inputs), dim=1))


class UNet(nn.Module):
    """Four-level U-Net that predicts one building logit per image pixel.

    The architecture accepts arbitrary image height and width. Decoder feature
    maps are resized to their matching skip maps, so the output has the same
    spatial dimensions as the input.

    Attributes:
        in_channels: Number of input image bands.
        base_channels: Feature width at the first encoder level.
    """

    def __init__(self, in_channels: int = 3, base_channels: int = 16) -> None:
        """Initialize the encoder, decoder, and one-channel output head.

        Args:
            in_channels: Number of input image bands.
            base_channels: Number of features at the first encoder level.

        Raises:
            ValueError: If either channel count is less than one.
        """
        super().__init__()
        if in_channels < 1 or base_channels < 1:
            raise ValueError("in_channels and base_channels must be positive")
        self.in_channels = in_channels
        self.base_channels = base_channels
        widths = [base_channels * 2**level for level in range(5)]
        self.encoder1 = _DoubleConv(in_channels, widths[0])
        self.encoder2 = _DoubleConv(widths[0], widths[1])
        self.encoder3 = _DoubleConv(widths[1], widths[2])
        self.encoder4 = _DoubleConv(widths[2], widths[3])
        self.bottleneck = _DoubleConv(widths[3], widths[4])
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.decoder4 = _UpBlock(widths[4], widths[3], widths[3])
        self.decoder3 = _UpBlock(widths[3], widths[2], widths[2])
        self.decoder2 = _UpBlock(widths[2], widths[1], widths[1])
        self.decoder1 = _UpBlock(widths[1], widths[0], widths[0])
        self.output = nn.Conv2d(widths[0], 1, kernel_size=1)

    def forward(self, inputs: Tensor) -> Tensor:
        """Return binary building logits aligned to the input image grid.

        Args:
            inputs: Batch of RGB images with shape ``(batch, 3, height, width)``.

        Returns:
            Logits with shape ``(batch, 1, height, width)``.

        Raises:
            ValueError: If the input is not a four-dimensional image batch or
                has a different number of channels than configured.
        """
        if inputs.ndim != 4 or inputs.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected (batch, {self.in_channels}, height, width) input; "
                f"received {tuple(inputs.shape)}"
            )
        enc1 = self.encoder1(inputs)
        enc2 = self.encoder2(self.pool(enc1))
        enc3 = self.encoder3(self.pool(enc2))
        enc4 = self.encoder4(self.pool(enc3))
        center = self.bottleneck(self.pool(enc4))
        decoded = self.decoder4(center, enc4)
        decoded = self.decoder3(decoded, enc3)
        decoded = self.decoder2(decoded, enc2)
        decoded = self.decoder1(decoded, enc1)
        return self.output(decoded)

"""Base U-Net architecture with ASPP bottleneck for glacier SAR semantic segmentation."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Two consecutive 3x3 Conv -> GroupNorm -> LeakyReLU blocks with optional spatial dropout."""

    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0) -> None:
        """Initialize the double convolution block."""
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(
                in_channels, out_channels, kernel_size=3, padding=1, bias=False
            ),  # no bias term as normalization right after, redundant
            nn.GroupNorm(8, out_channels),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, out_channels),
            nn.LeakyReLU(0.1, inplace=True),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout2d(p=dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply two 3x3 convolutions with GroupNorm and LeakyReLU."""
        return self.block(x)


class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling bottleneck with parallel dilated 3x3 branches and global pooling."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dilations: tuple[int, ...] = (1, 2, 4),
        dropout: float = 0.0,
    ) -> None:
        """Initialize parallel dilated branches, global average pooling branch, and 1x1 fusion projection."""
        super().__init__()
        num_branches = len(dilations) + 1
        branch_channels = out_channels // num_branches
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(in_channels, branch_channels, kernel_size=3, padding=d, dilation=d, bias=False),
                    nn.GroupNorm(8, branch_channels),
                    nn.LeakyReLU(0.1, inplace=True),
                )
                for d in dilations
            ]
        )
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, branch_channels, kernel_size=1, bias=False),
            nn.GroupNorm(8, branch_channels),
            nn.LeakyReLU(0.1, inplace=True),
        )
        proj: list[nn.Module] = [
            nn.Conv2d(
                branch_channels * num_branches, out_channels, kernel_size=1, bias=False
            ),  # combine all branches into out_channels size
            nn.GroupNorm(8, out_channels),
            nn.LeakyReLU(0.1, inplace=True),
        ]
        if dropout > 0.0:
            proj.append(nn.Dropout2d(p=dropout))
        self.project = nn.Sequential(*proj)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run parallel dilated convolutions plus global pooling and fuse across scales."""
        pooled = F.interpolate(self.global_pool(x), size=x.shape[-2:], mode="bilinear", align_corners=False)
        feats = [branch(x) for branch in self.branches]
        feats.append(pooled)
        return self.project(torch.cat(feats, dim=1))


class BaseUNet(nn.Module):
    """
    4-stage U-Net with GroupNorm and an ASPP bottleneck (Gourmelon et al., 2022).

    Maps SAR tiles of shape ``(B, in_channels, H, W)`` to raw per-class logits of shape
    ``(B, num_classes, H, W)`` when ``H`` and ``W`` are divisible by 16.
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 4,
        base_channels: int = 32,
        dropout: float = 0.0,
    ) -> None:
        """Initialize encoder stages, ASPP bottleneck, decoder stages, and 1x1 output projection."""
        super().__init__()
        c = base_channels
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Encoder
        self.enc1 = DoubleConv(in_channels, c)
        self.enc2 = DoubleConv(c, c * 2)
        self.enc3 = DoubleConv(c * 2, c * 4)
        self.enc4 = DoubleConv(c * 4, c * 8, dropout=dropout)

        # Multi-scale bottleneck (CONV layer, but that can see more per scan,
        # gets more global features without compromising spatial res)
        self.bottleneck = ASPP(c * 8, c * 16, dropout=dropout)

        # Decoder
        self.up4 = nn.ConvTranspose2d(c * 16, c * 8, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(c * 16, c * 8, dropout=dropout)
        self.up3 = nn.ConvTranspose2d(c * 8, c * 4, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(c * 8, c * 4)
        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(c * 4, c * 2)
        self.up1 = nn.ConvTranspose2d(c * 2, c, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(c * 2, c)

        # Final 1x1 projection producing raw unnormalized logits
        self.out_conv = nn.Conv2d(c, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the encoder-ASPP-decoder forward pass with skip connections."""
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool(s1))
        s3 = self.enc3(self.pool(s2))
        s4 = self.enc4(self.pool(s3))

        x = self.bottleneck(self.pool(s4))

        x = self.dec4(torch.cat([self.up4(x), s4], dim=1))
        x = self.dec3(torch.cat([self.up3(x), s3], dim=1))
        x = self.dec2(torch.cat([self.up2(x), s2], dim=1))
        x = self.dec1(torch.cat([self.up1(x), s1], dim=1))
        return self.out_conv(x)

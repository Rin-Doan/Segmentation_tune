"""SLoRD's stage-2 network (You et al., IEEE JBHI 2025, Fig. 4c), as in the authors' code
(https://github.com/AlexYouXin/SLoRD-VerSe, second_stage/networks/: binary_segmentation.py,
center_regression_net.py, coefficient_regression.py):

  input (B, 4, D, H, W): CT + 3 Gaussian positional prompts (the top / middle / bottom vertebra of the patch)
  encoder1: Conv-BN-ReLU 4 -> 16 (k3), 16 -> 16 (k1)
  ResNetV2 (block units 2, 3, 3) -> deep features 256 ch @ 1/16, skips 128 @ 1/8, 64 @ 1/4, 32 @ 1/2
  mask decoder: 4 x (trilinear x2 (align_corners), concat skip, Conv-BN-ReLU k3 + k1) -> 16 ch @ 1/1 -> Conv k3 -> 2
  coefficient decoder: deep -> 2 x (Conv-BN-ReLU 256 k3 + k1) -> x4 upsampling, concat the mask embedding (16 ch,
      x0.25) -> Conv-BN-ReLU 272 k3, 272 -> k (k1) -> Conv-BN k (k3) -> AdaptiveAvgPool3d((3, 1, 1)) -> (B, k, 3)
  centre decoder: deep -> Conv-BN-ReLU 256 -> 128 -> 64 -> 32 (k3 + k1 each) -> Conv-BN 3 (k3) -> pool (3, 1, 1)
      -> (B, 3, 3)
The 3 pooled bins along axis 0 (superior -> inferior) are the 3 vertebrae.

The ResNetV2 module (vit_seg_modeling_resnet_skip) is not in the authors' repository; it is rebuilt here as
TransUNet's ResNetV2 (pre-activation bottlenecks, weight-standardised convolutions, GroupNorm) in 3D, with the
widths the decoder of the code needs (root 32 ch, blocks 64 / 128 / 256, bottleneck width = out / 4, input = the 16
channels of encoder1, max pooling with padding 1 so every size halves exactly). README: the parameter count differs
from the paper's 5.15 M "encoder of 3D UNet".
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Sequential):
    def __init__(self, cin, cout, k, padding=0, relu=True):
        layers = [nn.Conv3d(cin, cout, k, padding=padding, bias=False), nn.BatchNorm3d(cout)]
        if relu:
            layers.append(nn.ReLU(inplace=True))
        super().__init__(*layers)


def block2(cin, cout, cmid=None):
    """The code's two-layer block: Conv-BN-ReLU k3, Conv-BN-ReLU k1."""
    cmid = cmid or cout
    return nn.Sequential(ConvBNReLU(cin, cmid, 3, 1), ConvBNReLU(cmid, cout, 1, 0))


# ----------------------------------------------------------------------------------------------- ResNetV2 (3D)
class StdConv3d(nn.Conv3d):
    def forward(self, x):
        w = self.weight
        v, m = torch.var_mean(w, dim=[1, 2, 3, 4], keepdim=True, unbiased=False)
        w = (w - m) / torch.sqrt(v + 1e-5)
        return F.conv3d(x, w, self.bias, self.stride, self.padding, self.dilation, self.groups)


def gn(c):
    return nn.GroupNorm(min(32, c), c, eps=1e-6)


class PreActBottleneck(nn.Module):
    def __init__(self, cin, cout, cmid, stride=1):
        super().__init__()
        self.gn1, self.conv1 = gn(cmid), StdConv3d(cin, cmid, 1, bias=False)
        self.gn2, self.conv2 = gn(cmid), StdConv3d(cmid, cmid, 3, stride=stride, padding=1, bias=False)
        self.gn3, self.conv3 = gn(cout), StdConv3d(cmid, cout, 1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = None
        if stride != 1 or cin != cout:
            self.downsample = StdConv3d(cin, cout, 1, stride=stride, bias=False)
            self.gn_proj = nn.GroupNorm(cout, cout)

    def forward(self, x):
        residual = x if self.downsample is None else self.gn_proj(self.downsample(x))
        y = self.relu(self.gn1(self.conv1(x)))
        y = self.relu(self.gn2(self.conv2(y)))
        y = self.gn3(self.conv3(y))
        return self.relu(residual + y)


class ResNetV2(nn.Module):
    def __init__(self, block_units=(2, 3, 3), width=32, cin=16):
        super().__init__()
        self.root = nn.Sequential(StdConv3d(cin, width, 7, stride=2, padding=3, bias=False), gn(width),
                                  nn.ReLU(inplace=True))
        self.pool = nn.MaxPool3d(3, stride=2, padding=1)
        chans = [width, width * 2, width * 4, width * 8]
        self.body = nn.ModuleList()
        for i, n in enumerate(block_units):
            cin_b, cout = chans[i], chans[i + 1]
            stride = 1 if i == 0 else 2
            units = [PreActBottleneck(cin_b, cout, cout // 4, stride)]
            units += [PreActBottleneck(cout, cout, cout // 4) for _ in range(n - 1)]
            self.body.append(nn.Sequential(*units))

    def forward(self, x):
        x = self.root(x)
        features = [x]                                  # 1/2
        x = self.pool(x)
        for blk in self.body[:-1]:
            x = blk(x)
            features.append(x)                          # 1/4, 1/8
        x = self.body[-1](x)                            # 1/16
        return x, features[::-1]


# ----------------------------------------------------------------------------------------------- heads
class CoefficientDecoder(nn.Module):
    def __init__(self, dim=256, emb=16, k=200):
        super().__init__()
        self.encoder1 = block2(dim, dim)
        self.encoder2 = block2(dim, dim)
        self.encoder3 = nn.Sequential(ConvBNReLU(dim + emb, dim + emb, 3, 1), ConvBNReLU(dim + emb, k, 1, 0))
        self.encoder4 = ConvBNReLU(k, k, 3, 1, relu=False)
        self.pool = nn.AdaptiveAvgPool3d((3, 1, 1))

    def forward(self, deep, mask_embedding):
        x = self.encoder2(self.encoder1(deep))
        x = F.interpolate(x, scale_factor=4, mode='trilinear')
        e = F.interpolate(mask_embedding, size=x.shape[2:], mode='trilinear')     # x0.25
        x = self.encoder4(self.encoder3(torch.cat((x, e), 1)))
        return self.pool(x).flatten(2)                  # (B, k, 3)


class CenterDecoder(nn.Module):
    def __init__(self, dim=256, width=32):
        super().__init__()
        c = (width * 4, width * 2, width)
        self.encoder1 = block2(dim, c[0])
        self.encoder2 = block2(c[0], c[1])
        self.encoder3 = block2(c[1], c[2])
        self.encoder4 = ConvBNReLU(c[2], 3, 3, 1, relu=False)
        self.pool = nn.AdaptiveAvgPool3d((3, 1, 1))

    def forward(self, deep):
        x = self.encoder4(self.encoder3(self.encoder2(self.encoder1(deep))))
        return self.pool(x).flatten(2)                  # (B, 3 coordinates, 3 vertebrae)


class SLoRD(nn.Module):
    def __init__(self, in_channels=4, n_coef=200, width=32):
        super().__init__()
        dim, ch = width * 8, 16
        dec = (width * 4, width * 2, width)
        self.encoder1 = nn.Sequential(ConvBNReLU(in_channels, ch, 3, 1), ConvBNReLU(ch, ch, 1, 0))
        self.hybrid_model = ResNetV2((2, 3, 3), width, ch)
        self.decoder1 = block2(dim + dec[0], dec[0])
        self.decoder2 = block2(dec[0] + dec[1], dec[1])
        self.decoder3 = block2(dec[1] + dec[2], dec[2])
        self.decoder4 = block2(dec[2] + ch, ch)
        self.segmentation_head = nn.Conv3d(ch, 2, 3, padding=1)
        self.coefficient = CoefficientDecoder(dim, ch, n_coef)
        self.center_regression = CenterDecoder(dim, width)

    @staticmethod
    def up(x):
        return F.interpolate(x, scale_factor=2, mode='trilinear', align_corners=True)

    def forward(self, x):
        t1 = self.encoder1(x)
        deep, feats = self.hybrid_model(t1)
        y = self.decoder1(torch.cat((self.up(deep), feats[0]), 1))
        y = self.decoder2(torch.cat((self.up(y), feats[1]), 1))
        y = self.decoder3(torch.cat((self.up(y), feats[2]), 1))
        y = self.decoder4(torch.cat((self.up(y), t1), 1))
        mask = self.segmentation_head(y)
        return mask, self.center_regression(deep), self.coefficient(deep, y)


def n_params(model):
    return sum(p.numel() for p in model.parameters())

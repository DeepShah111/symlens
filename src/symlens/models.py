"""Model factory: pretrained-capable backbones, optional exact symmetrisation, and a properly
gridded E(2)-equivariant network.

Equivariance on a pixel grid is exact only if every stride-2 stage is grid-aligned: use ODD input
sizes (e.g. 129) and anti-aliased pooling. (The v1 network at 128 x 128 differed by about 0.05 in
logits under a 90-degree rotation; at 129 it is exact to float precision.)
"""
from __future__ import annotations
import torch
import torch.nn as nn
import timm
from .symmetry import FrameAveraged


def make_backbone(name: str = "convnext_tiny", in_chans: int = 3, num_classes: int = 3,
                  pretrained: bool = False, drop_rate: float = 0.1) -> nn.Module:
    return timm.create_model(name, pretrained=pretrained, in_chans=in_chans,
                             num_classes=num_classes, drop_rate=drop_rate)


def symmetrised(model: nn.Module, group: str = "D4", reduce: str = "logits") -> nn.Module:
    return FrameAveraged(model, group=group, reduce=reduce)


class EquivariantNet(nn.Module):
    """E(2)-equivariant CNN (cyclic C_n or dihedral D_n) with group pooling to an invariant output.

    Input: (B, 1, S, S) with S ODD. Output logits are invariant to the n rotations
    (and reflections when reflections=True) up to float precision.
    """

    def __init__(self, num_classes: int = 3, n_rot: int = 8, reflections: bool = False,
                 widths=(8, 16, 32, 32), drop: float = 0.1):
        super().__init__()
        from escnn import gspaces, nn as enn
        self.enn = enn
        gs = gspaces.flipRot2dOnR2(N=n_rot) if reflections else gspaces.rot2dOnR2(N=n_rot)
        self.in_type = enn.FieldType(gs, [gs.trivial_repr])
        layers, t_in = [], self.in_type
        for w in widths:
            t_out = enn.FieldType(gs, w * [gs.regular_repr])
            layers += [enn.R2Conv(t_in, t_out, kernel_size=5, padding=2, bias=False),
                       enn.InnerBatchNorm(t_out), enn.ReLU(t_out, inplace=True),
                       enn.PointwiseAvgPoolAntialiased(t_out, sigma=0.66, stride=2)]
            t_in = t_out
        self.body = enn.SequentialModule(*layers)
        self.gpool = enn.GroupPooling(t_in)
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(self.gpool.out_type.size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.body(self.enn.GeometricTensor(x, self.in_type))
        h = self.gpool(h).tensor.mean((2, 3))
        return self.fc(self.drop(h))

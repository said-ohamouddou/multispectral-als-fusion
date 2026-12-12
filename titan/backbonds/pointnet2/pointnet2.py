"""
PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space

Paper: NeurIPS 2017
Authors: Charles R. Qi, Li Yi, Hao Su, Leonidas J. Guibas
Source: Implementation adapted from: https://github.com/erikwijmans/Pointnet2_PyTorch
License: Public Domain
"""

import torch.nn as nn

from pointnet2_ops.pointnet2_modules import PointnetSAModule, PointnetSAModuleMSG
from ..build import MODELS
from ..base_model import BasePointCloudModel

@MODELS.register_module()
class PointNet2_MSG(BasePointCloudModel):
    def __init__(self, config, num_classes=7, channels=3, **kwargs):
        num_classes = config.num_classes
        super(PointNet2_MSG, self).__init__(config, num_classes)

        self.npoint1 = config.npoint1
        self.npoint2 = config.npoint2
        self.radii1 = config.radii1
        self.radii2 = config.radii2
        self.nsamples1 = config.nsamples1
        self.nsamples2 = config.nsamples2
        # First-stage MSG branches each take the full non-xyz feature count.
        extras = max(int(getattr(config, 'channels_input', 3)) - 3, 0)
        self.mlps1 = [[extras] + list(m)[1:] for m in config.mlps1]
        self.mlps2 = [list(m) for m in config.mlps2]
        self.mlp3 = list(config.mlp3)
        self.dropout = config.dropout

        self._build_model()

    def _build_model(self):
        self.SA_modules = nn.ModuleList()
        self.SA_modules.append(
            PointnetSAModuleMSG(
                npoint=self.npoint1,
                radii=self.radii1,
                nsamples=self.nsamples1,
                mlps=self.mlps1,
                use_xyz=True
            )
        )

        input_channels = sum([mlp[-1] for mlp in self.mlps1])
        mlps2_updated = [[input_channels] + mlp[1:] for mlp in self.mlps2]

        self.SA_modules.append(
            PointnetSAModuleMSG(
                npoint=self.npoint2,
                radii=self.radii2,
                nsamples=self.nsamples2,
                mlps=mlps2_updated,
                use_xyz=True,
            )
        )

        final_input_channels = sum([mlp[-1] for mlp in mlps2_updated])
        mlp3_updated = [final_input_channels] + self.mlp3[1:]

        self.SA_modules.append(
            PointnetSAModule(
                mlp=mlp3_updated,
                use_xyz=True,
            )
        )

        self.fc_layer = nn.Sequential(
            nn.Linear(1024, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(True),
            nn.Linear(512, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(True),
            nn.Dropout(self.dropout),
            nn.Linear(256, self.num_classes),
        )

    def _break_up_pc(self, pc):
        xyz = pc[..., 0:3].contiguous()
        features = pc[..., 3:].transpose(1, 2).contiguous() if pc.size(-1) > 3 else None

        return xyz, features

    def forward_features(self, pointcloud):
        """Return the global feature (B, 1024)."""
        if pointcloud.shape[1] == 3 or (pointcloud.dim() == 3 and pointcloud.shape[1] < pointcloud.shape[2]):
            pointcloud = pointcloud.permute(0, 2, 1)
        xyz, features = self._break_up_pc(pointcloud)
        for module in self.SA_modules:
            xyz, features = module(xyz, features)
        return features.squeeze(-1)

    def cls_head(self, feat):
        return self.fc_layer(feat)

    def forward(self, pointcloud):
        return self.cls_head(self.forward_features(pointcloud))

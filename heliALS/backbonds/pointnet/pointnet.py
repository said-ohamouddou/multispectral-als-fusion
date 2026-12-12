"""
PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation

Paper: CVPR 2017
Authors: Charles R. Qi, Hao Su, Kaichun Mo, Leonidas J. Guibas
Source: Implementation adapted from: https://github.com/charlesq34/pointnet
License: MIT
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import TNet, FeatureTransformNet
from ..build import MODELS
from ..base_model import BasePointCloudModel

@MODELS.register_module()
class PointNet(BasePointCloudModel):
    def __init__(self, config, num_classes=7, channels=3, **kwargs):
        num_classes = config.num_classes
        super(PointNet, self).__init__(config, num_classes)

        input_channels = config.channels_input if hasattr(config, 'channels_input') else config.input_channels
        emb_dims = config.emb_dims
        dropout = config.dropout
        feature_transform = config.feature_transform

        self.input_channels = input_channels
        self.emb_dims = emb_dims
        self.feature_transform = feature_transform

        self.stn = TNet(k=input_channels)

        self.conv1 = nn.Conv1d(input_channels, 64, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(64, 64, kernel_size=1, bias=False)
        self.conv3 = nn.Conv1d(64, 64, kernel_size=1, bias=False)
        self.conv4 = nn.Conv1d(64, 128, kernel_size=1, bias=False)
        self.conv5 = nn.Conv1d(128, emb_dims, kernel_size=1, bias=False)

        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(64)
        self.bn3 = nn.BatchNorm1d(64)
        self.bn4 = nn.BatchNorm1d(128)
        self.bn5 = nn.BatchNorm1d(emb_dims)

        if feature_transform:
            self.fstn = FeatureTransformNet(k=64)

        self.linear1 = nn.Linear(emb_dims, 512, bias=False)
        self.bn6 = nn.BatchNorm1d(512)
        self.dropout1 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(512, 256, bias=False)
        self.bn7 = nn.BatchNorm1d(256)
        self.dropout2 = nn.Dropout(dropout)
        self.linear3 = nn.Linear(256, num_classes)

    def forward_features(self, x):
        """Return the pre-classifier global feature (B, emb_dims)."""
        if x.shape[-1] == 3 or x.shape[-1] == self.input_channels:
            x = x.permute(0, 2, 1)

        batch_size = x.size(0)

        trans_input = self.stn(x)
        x = x.transpose(2, 1)
        x = torch.bmm(x, trans_input)
        x = x.transpose(2, 1)

        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))

        if self.feature_transform:
            trans_feat = self.fstn(x)
            self._trans_feat = trans_feat  # used by the regularizer in get_loss_acc
            x = x.transpose(2, 1)
            x = torch.bmm(x, trans_feat)
            x = x.transpose(2, 1)

        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = F.relu(self.bn5(self.conv5(x)))

        x = F.adaptive_max_pool1d(x, 1)
        return x.view(batch_size, -1)

    def cls_head(self, feat):
        """Apply the classifier on top of forward_features output."""
        x = F.relu(self.bn6(self.linear1(feat)))
        x = self.dropout1(x)
        x = F.relu(self.bn7(self.linear2(x)))
        x = self.dropout2(x)
        return self.linear3(x)

    def forward(self, x):
        return self.cls_head(self.forward_features(x))

    def get_feature_transform_regularization(self):
        """Orthogonality penalty 0.001 * mean ||I - A^T A||_F on the feature transform A of
        the latest forward pass (Qi et al., 2017). Zero without a feature transform."""
        trans_feat = getattr(self, '_trans_feat', None)
        if not self.feature_transform or trans_feat is None:
            return 0.0
        identity = torch.eye(trans_feat.shape[-1], device=trans_feat.device, dtype=trans_feat.dtype)
        loss = torch.mean(torch.norm(identity - torch.bmm(trans_feat.transpose(2, 1), trans_feat), dim=(1, 2)))
        return loss * 0.001

    def get_loss_acc(self, pred, gt, smoothing=None):
        """Cross-entropy (+ class weights / smoothing) plus the feature-transform penalty in training."""
        loss, acc = super().get_loss_acc(pred, gt, smoothing)
        if self.training:
            loss = loss + self.get_feature_transform_regularization()
        return loss, acc

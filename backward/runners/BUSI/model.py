import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights

from .config import CFG


class ASPP(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        
        self.conv2 = nn.Conv2d(in_channels, out_channels, 3, padding=6, dilation=6, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.conv3 = nn.Conv2d(in_channels, out_channels, 3, padding=12, dilation=12, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        
        self.conv4 = nn.Conv2d(in_channels, out_channels, 3, padding=18, dilation=18, bias=False)
        self.bn4 = nn.BatchNorm2d(out_channels)
        
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv_pool = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn_pool = nn.BatchNorm2d(out_channels)
        
        self.conv_out = nn.Conv2d(out_channels * 5, out_channels, 1, bias=False)
        self.bn_out = nn.BatchNorm2d(out_channels)
        self.dropout = nn.Dropout2d(0.1)
        
    def forward(self, x):
        # 并行分支
        conv1 = F.relu(self.bn1(self.conv1(x)))
        conv2 = F.relu(self.bn2(self.conv2(x)))
        conv3 = F.relu(self.bn3(self.conv3(x)))
        conv4 = F.relu(self.bn4(self.conv4(x)))
        
        # 全局池化分支
        pool = self.pool(x)
        pool = F.relu(self.bn_pool(self.conv_pool(pool)))
        pool = F.interpolate(pool, size=x.shape[-2:], mode='bilinear', align_corners=False)
        
        # 拼接并输出
        out = torch.cat([conv1, conv2, conv3, conv4, pool], dim=1)
        out = F.relu(self.bn_out(self.conv_out(out)))
        out = self.dropout(out)
        return out


class AttentionBlock(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Conv2d(F_g, F_int, 1)
        self.W_x = nn.Conv2d(F_l, F_int, 1)
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, 1),
            nn.Sigmoid()
        )

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        if g1.shape[-2:] != x1.shape[-2:]:
            g1 = F.interpolate(g1, size=x1.shape[-2:], mode='bilinear', align_corners=False)
        psi = self.psi(torch.relu(g1 + x1))
        return x * psi


class SEBlock(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


# YOLO特征引导已禁用，保留纯分割解码器结构

class Up(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2)
        self.att = AttentionBlock(out_ch, skip_ch, out_ch // 2)
        self.se = SEBlock(out_ch + skip_ch)
        self.conv = nn.Sequential(
            nn.Conv2d(out_ch + skip_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),  # 添加dropout防止过拟合
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x1, x2):
        x1 = self.up(x1)
        if x1.shape[-2:] != x2.shape[-2:]:
            x1 = F.interpolate(x1, size=x2.shape[-2:], mode='bilinear', align_corners=False)
        x2 = self.att(x1, x2)
        x = torch.cat([x2, x1], dim=1)
        x = self.se(x)  # 添加SE注意力
        return self.conv(x)


class YOLOGuidedSegmentationModel(nn.Module):
    """使用 DeepLabv3 + ResNet50 的分割模型。"""
    def __init__(self):
        super().__init__()
        try:
            from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights
            weights = DeepLabV3_ResNet50_Weights.DEFAULT
        except Exception:
            from torchvision.models.segmentation import deeplabv3_resnet50
            weights = None

        try:
            self.deeplab = deeplabv3_resnet50(weights=weights, progress=True)
        except TypeError:
            if weights is not None:
                self.deeplab = deeplabv3_resnet50(pretrained=True)
            else:
                self.deeplab = deeplabv3_resnet50(pretrained=False)

        # 适配单通道输入
        old_conv = self.deeplab.backbone.conv1.weight
        self.deeplab.backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.deeplab.backbone.conv1.weight.data = old_conv.mean(dim=1, keepdim=True)

        # 改为单通道输出
        self.deeplab.classifier = nn.Sequential(
            nn.Conv2d(2048, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 1, kernel_size=1)
        )

        if hasattr(self.deeplab, 'aux_classifier'):
            self.deeplab.aux_classifier = None

        self.presence_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(2048, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1)
        )

    def forward(self, x_gray, yolo_features=None, return_presence=False):
        features = self.deeplab.backbone(x_gray)
        presence_logit = self.presence_head(features['out'])

        seg = self.deeplab.classifier(features['out'])
        seg = F.interpolate(seg, size=x_gray.shape[-2:], mode='bilinear', align_corners=False)

        if not self.training:
            has_lesion = torch.sigmoid(presence_logit) >= 0.5
            seg = seg * has_lesion.view(-1, 1, 1, 1).float()

        if return_presence:
            return seg, presence_logit
        return seg


class SegmentationModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = YOLOGuidedSegmentationModel()
    
    def forward(self, x, yolo_features=None):
        return self.model(x, yolo_features)
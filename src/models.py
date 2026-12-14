import torch
from torch import nn
from torchvision import models

class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = torch.mean(x, dim=(2, 3), keepdim=True)
        mx = torch.amax(x, dim=(2, 3), keepdim=True)
        return x * self.sigmoid(self.mlp(avg) + self.mlp(mx))

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        mx = torch.amax(x, dim=1, keepdim=True)
        return x * self.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))

class CBAM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channel = ChannelAttention(channels)
        self.spatial = SpatialAttention()

    def forward(self, x):
        return self.spatial(self.channel(x))

class TransferModel(nn.Module):
    def __init__(self, num_classes, architecture="densenet121", use_cbam=False, pretrained=True):
        super().__init__()
        if architecture == "densenet121":
            weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
            base = models.densenet121(weights=weights)
            self.features = base.features
            feature_dim = base.classifier.in_features
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
        elif architecture == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            base = models.efficientnet_b0(weights=weights)
            self.features = base.features
            feature_dim = base.classifier[1].in_features
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
        else:
            raise ValueError("architecture must be densenet121 or efficientnet_b0")

        self.attention = CBAM(feature_dim) if use_cbam else nn.Identity()
        self.classifier = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(feature_dim, num_classes)
        )
        self.architecture = architecture
        self.use_cbam = use_cbam

    def forward(self, x):
        x = self.features(x)
        if self.architecture == "densenet121":
            x = torch.relu(x, inplace=False)
        x = self.attention(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)

def load_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = TransferModel(
        num_classes=len(checkpoint["class_names"]),
        architecture=checkpoint["architecture"],
        use_cbam=checkpoint.get("use_cbam", False),
        pretrained=False,
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    return model, checkpoint["class_names"], checkpoint.get("image_size", 224)

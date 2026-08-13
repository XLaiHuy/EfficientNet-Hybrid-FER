import torch
import torch.nn as nn

try:
    import timm
    HAS_TIMM = True
except ImportError:
    HAS_TIMM = False
    import torchvision.models as models


class EmotionCNNBaselineModel(nn.Module):
    """
    Baseline Architecture: EfficientNet-B0 Backbone + Multi-Stage CNN/Dense Head
    Consists of 3-layer MLP classifier with BatchNormalization and Dropout (0.5, 0.4, 0.3).
    """
    def __init__(self, num_classes: int = 7, pretrained: bool = True):
        super(EmotionCNNBaselineModel, self).__init__()
        
        if HAS_TIMM:
            self.backbone = timm.create_model("efficientnet_b0", pretrained=pretrained, features_only=True)
            self.feature_dim = self.backbone.feature_info[-1]['num_chs']  # 1280
            self.is_timm = True
        else:
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            eff = models.efficientnet_b0(weights=weights)
            self.backbone = eff.features
            self.feature_dim = 1280
            self.is_timm = False
            
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Linear(self.feature_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            
            nn.Linear(128, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 5:
            # Squeeze sequence dimension if present
            x = x.squeeze(1)
            
        if self.is_timm:
            features = self.backbone(x)[-1]
        else:
            features = self.backbone(x)
        x_f = self.global_pool(features).flatten(1)
        return self.head(x_f)

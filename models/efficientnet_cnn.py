import torch
import torch.nn as nn
import timm


class EmotionCNNBaselineModel(nn.Module):
    """
    Baseline Architecture: EfficientNet-B0 Backbone + Multi-Stage CNN/Dense Head
    Consists of 3-layer MLP classifier with BatchNormalization and Dropout (0.5, 0.4, 0.3).
    """
    def __init__(self, num_classes: int = 7, pretrained: bool = True):
        super(EmotionCNNBaselineModel, self).__init__()
        self.backbone = timm.create_model("efficientnet_b0", pretrained=pretrained, features_only=True)
        self.feature_dim = self.backbone.feature_info[-1]['num_chs']  # 1280
        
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
            
        features = self.backbone(x)[-1]
        x_f = self.global_pool(features).flatten(1)
        return self.head(x_f)

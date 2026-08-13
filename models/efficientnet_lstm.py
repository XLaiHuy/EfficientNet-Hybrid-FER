import torch
import torch.nn as nn
from .custom_lstm_cell import CustomLSTMCell

try:
    import timm
    HAS_TIMM = True
except ImportError:
    HAS_TIMM = False
    import torchvision.models as models


class EmotionHybridLSTMModel(nn.Module):
    """
    Hybrid Architecture: EfficientNet-B0 Backbone + Custom 4-Gate LSTM Head
    Extracts deep spatial feature maps and models sequential/spatial gate representations
    with heavy regularization (BatchNorm1d + Dropout 0.6) to prevent overfitting.
    """
    def __init__(self, num_classes: int = 7, hidden_dim: int = 256, pretrained: bool = True):
        super(EmotionHybridLSTMModel, self).__init__()
        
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
        self.lstm_cell = CustomLSTMCell(self.feature_dim, hidden_dim)
        self.bn = nn.BatchNorm1d(hidden_dim)
        self.dropout = nn.Dropout(0.6)
        self.classifier = nn.Linear(hidden_dim, num_classes)
        self.hidden_dim = hidden_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Support both (B, T, C, H, W) and (B, C, H, W)
        if x.dim() == 4:
            x = x.unsqueeze(1)
            
        batch_size, seq_len, _, _, _ = x.size()
        h_t = torch.zeros(batch_size, self.hidden_dim, device=x.device)
        c_t = torch.zeros(batch_size, self.hidden_dim, device=x.device)

        for t in range(seq_len):
            frame = x[:, t, :, :, :]
            if self.is_timm:
                features = self.backbone(frame)[-1]
            else:
                features = self.backbone(frame)
            x_f = self.global_pool(features).flatten(1)
            h_t, c_t = self.lstm_cell(x_f, (h_t, c_t))

        x_out = self.bn(h_t)
        x_out = self.dropout(x_out)
        return self.classifier(x_out)

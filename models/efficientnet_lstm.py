import torch
import torch.nn as nn
import timm
from .custom_lstm_cell import CustomLSTMCell


class EmotionHybridLSTMModel(nn.Module):
    """
    Hybrid Architecture: EfficientNet-B0 Backbone + Custom 4-Gate LSTM Head
    Extracts deep spatial feature maps and models sequential/spatial gate representations
    with heavy regularization (BatchNorm1d + Dropout 0.6) to prevent overfitting.
    """
    def __init__(self, num_classes: int = 7, hidden_dim: int = 256, pretrained: bool = True):
        super(EmotionHybridLSTMModel, self).__init__()
        self.backbone = timm.create_model("efficientnet_b0", pretrained=pretrained, features_only=True)
        self.feature_dim = self.backbone.feature_info[-1]['num_chs']  # 1280 for EfficientNet-B0
        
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
            features = self.backbone(frame)[-1]
            x_f = self.global_pool(features).flatten(1)
            h_t, c_t = self.lstm_cell(x_f, (h_t, c_t))

        x_out = self.bn(h_t)
        x_out = self.dropout(x_out)
        return self.classifier(x_out)

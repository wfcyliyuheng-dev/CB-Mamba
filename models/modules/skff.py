"""
Selective Kernel Feature Fusion (SKFF) Module.

Adaptively combines features from encoder skip connections and 
high-frequency wavelet components through learned channel-wise 
attention weights at the encoder-decoder interface.

Reference: Eq.(21)-(22) in the paper.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SKFF(nn.Module):
    """Selective Kernel Feature Fusion.
    
    Combines two feature sources through learned attention weights:
      - F1: Encoder skip connection features (fine spatial details)
      - F2: High-frequency wavelet components (edge/texture information)
    
    Uses global average pooling + FC layer + softmax to compute
    channel-wise attention weights for adaptive fusion.
    
    Reference: Eq.(21)-(22) in the paper.
    """
    
    def __init__(self, channels, reduction=4):
        """
        Args:
            channels: Number of input channels (same for both inputs)
            reduction: Channel reduction ratio for attention bottleneck
        """
        super().__init__()
        
        mid_channels = max(channels // reduction, 8)
        
        # Shared feature extraction
        self.gap = nn.AdaptiveAvgPool2d(1)
        
        # FC layer for attention (Eq.21)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, mid_channels, 1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
        )
        
        # Two attention branches for two inputs
        self.fc1 = nn.Conv2d(mid_channels, channels, 1, bias=False)
        self.fc2 = nn.Conv2d(mid_channels, channels, 1, bias=False)
    
    def forward(self, f1, f2):
        """
        Args:
            f1: Encoder features (B, C, H, W)
            f2: High-frequency features (B, C, H, W)
        
        Returns:
            Fused features (B, C, H, W)
        """
        # Element-wise sum for attention computation (Eq.21)
        feat_sum = f1 + f2
        
        # Global Average Pooling
        gap = self.gap(feat_sum)  # (B, C, 1, 1)
        
        # Shared FC
        shared = self.fc(gap)  # (B, mid_c, 1, 1)
        
        # Compute attention weights for each input
        w1 = self.fc1(shared)  # (B, C, 1, 1)
        w2 = self.fc2(shared)  # (B, C, 1, 1)
        
        # Softmax across the two weights (Eq.21)
        weights = torch.stack([w1, w2], dim=0)  # (2, B, C, 1, 1)
        weights = F.softmax(weights, dim=0)
        
        # Weighted fusion (Eq.22)
        out = weights[0] * f1 + weights[1] * f2
        
        return out

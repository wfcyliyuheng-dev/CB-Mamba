"""
Padding Convolution (PConv) Module.

Employs asymmetric padding combined with oriented convolution kernels to
create directional receptive fields for capturing body posture patterns
(vertical for standing, downward for writing, upward-diagonal for raising hands).

Reference: Eq.(18)-(19) and Fig.4 in the paper.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DirectionalConv(nn.Module):
    """Single directional convolution with asymmetric padding.
    
    Applies asymmetric padding followed by an oriented convolution kernel
    to create a directional receptive field.
    """
    
    def __init__(self, in_channels, out_channels, kernel_size, padding_config, stride=1):
        """
        Args:
            in_channels: Input channels
            out_channels: Output channels
            kernel_size: Tuple (kH, kW) for oriented kernel
            padding_config: Tuple (top, bottom, left, right) for asymmetric padding
            stride: Convolution stride
        """
        super().__init__()
        self.padding_config = padding_config  # (top, bottom, left, right)
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, 
            stride=stride, padding=0, bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)
    
    def forward(self, x):
        # Asymmetric padding (Eq.18): (left, right, top, bottom) for F.pad
        p = self.padding_config
        x = F.pad(x, (p[2], p[3], p[0], p[1]), mode='constant', value=0)
        x = self.act(self.bn(self.conv(x)))
        return x


class PConv(nn.Module):
    """Padding Convolution Module.
    
    Four directional convolutions with different asymmetric padding 
    patterns capture oriented spatial features:
      - Direction 1: Kernel (1,3), Padding (1,0,0,3) - right horizontal
      - Direction 2: Kernel (1,3), Padding (0,3,0,1) - left horizontal  
      - Direction 3: Kernel (3,1), Padding (0,1,3,0) - downward vertical
      - Direction 4: Kernel (3,1), Padding (3,0,1,0) - upward vertical
    
    Outputs are concatenated and fused via 2x2 convolution.
    
    Reference: Eq.(18)-(19) and Fig.4 in the paper.
    """
    
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        
        mid_channels = in_channels // 4
        if mid_channels == 0:
            mid_channels = 1
        
        # Four directional convolutions (Eq.18-19)
        # Padding format: (top, bottom, left, right)
        self.dir_convs = nn.ModuleList([
            DirectionalConv(in_channels, mid_channels, (1, 3), (1, 0, 0, 3), stride),
            DirectionalConv(in_channels, mid_channels, (1, 3), (0, 3, 0, 1), stride),
            DirectionalConv(in_channels, mid_channels, (3, 1), (0, 1, 3, 0), stride),
            DirectionalConv(in_channels, mid_channels, (3, 1), (3, 0, 1, 0), stride),
        ])
        
        # Fusion convolution (Eq.19)
        self.fusion = nn.Sequential(
            nn.Conv2d(mid_channels * 4, out_channels, kernel_size=2, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True)
        )
        
        # Adaptive pooling to handle size mismatch from asymmetric padding
        self.adaptive = True
    
    def forward(self, x):
        """
        Args:
            x: Input features (B, C, H, W)
        
        Returns:
            Output features (B, C_out, H, W)
        """
        B, C, H, W = x.shape
        
        # Apply four directional convolutions
        outs = [conv(x) for conv in self.dir_convs]
        
        # Align spatial dimensions (may differ due to asymmetric padding)
        min_h = min(o.shape[2] for o in outs)
        min_w = min(o.shape[3] for o in outs)
        outs = [o[:, :, :min_h, :min_w] for o in outs]
        
        # Concatenate (Eq.19)
        cat = torch.cat(outs, dim=1)
        
        # Fusion
        out = self.fusion(cat)
        
        # Resize back to input spatial dimensions if needed
        if out.shape[2] != H or out.shape[3] != W:
            out = F.interpolate(out, size=(H, W), mode='bilinear', align_corners=False)
        
        return out

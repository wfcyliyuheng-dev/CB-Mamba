"""
Micro-Feature Integration (MFI) Block.

Multi-branch architecture designed to capture micro-level discriminative 
features critical for fine-grained behavior distinction. Processes features 
at different granularities simultaneously through DSConv and ConvNeck branches.

Reference: Eq.(14)-(17) and Fig.3 in the paper.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvNeck(nn.Module):
    """ConvNeck module: two stacked 3x3 convolutions.
    
    Provides intermediate-scale receptive field for capturing 
    local behavioral details (hand position, facial orientation).
    
    Reference: Eq.(16) in the paper.
    """
    
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)
    
    def forward(self, x):
        x = self.act(self.bn1(self.conv1(x)))
        x = self.act(self.bn2(self.conv2(x)))
        return x


class DSConv(nn.Module):
    """Depthwise Separable Convolution module.
    
    Provides large-receptive-field features for capturing overall 
    body posture at low computational cost.
    
    Reference: Eq.(15) in the paper.
    """
    
    def __init__(self, in_channels, out_channels, kernel_size=5):
        super().__init__()
        self.conv1x1_in = nn.Conv2d(in_channels, in_channels, 1, bias=False)
        self.bn_in = nn.BatchNorm2d(in_channels)
        self.dw = nn.Conv2d(
            in_channels, in_channels, kernel_size, 
            padding=kernel_size // 2, groups=in_channels, bias=False
        )
        self.bn_dw = nn.BatchNorm2d(in_channels)
        self.pw = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn_pw = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)
    
    def forward(self, x):
        x = self.act(self.bn_in(self.conv1x1_in(x)))
        x = self.act(self.bn_dw(self.dw(x)))
        x = self.act(self.bn_pw(self.pw(x)))
        return x


class MFIBlock(nn.Module):
    """Micro-Feature Integration Block.
    
    Multi-branch architecture:
      - Branch 1 (identity): Pass-through of channel-adjusted features
      - Branch 2 (DSConv): Large-receptive-field body posture features
      - Branch 3..n+2 (ConvNeck): Multi-granularity local detail features
    
    All branches are concatenated and fused via 1x1 convolution.
    
    Reference: Eq.(14)-(17) and Fig.3 in the paper.
    """
    
    def __init__(self, in_channels, out_channels, n_branches=2):
        super().__init__()
        self.n_branches = n_branches
        
        # Channel adjustment: c_in -> 2c (Eq.14)
        mid_channels = out_channels
        self.conv_in = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels * 2, 1, bias=False),
            nn.BatchNorm2d(mid_channels * 2),
            nn.SiLU(inplace=True)
        )
        
        # Branch 1: DSConv (Eq.15)
        self.dsconv = DSConv(mid_channels, mid_channels, kernel_size=5)
        
        # Branch 2..n+1: ConvNeck branches (Eq.16)
        branch_channels = mid_channels // n_branches
        self.conv_necks = nn.ModuleList([
            ConvNeck(branch_channels, branch_channels)
            for _ in range(n_branches)
        ])
        
        # Fusion: concatenate all and project (Eq.17)
        total_channels = mid_channels + mid_channels + branch_channels * n_branches
        self.conv_out = nn.Sequential(
            nn.Conv2d(total_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True)
        )
    
    def forward(self, x):
        """
        Args:
            x: Input features (B, C_in, H, W)
        
        Returns:
            Output features (B, C_out, H, W)
        """
        # Channel adjustment (Eq.14)
        x_adj = self.conv_in(x)
        
        # Split into two main branches
        x1, x2 = x_adj.chunk(2, dim=1)
        
        # Branch 1: DSConv (Eq.15)
        d = self.dsconv(x1)
        
        # Branch 2: Split into n sub-branches for ConvNeck (Eq.16)
        x2_splits = x2.chunk(self.n_branches, dim=1)
        necks = [self.conv_necks[i](x2_splits[i]) for i in range(self.n_branches)]
        
        # Concatenate all branches (Eq.17)
        out = torch.cat([x1, d] + necks, dim=1)
        
        # Fusion projection
        out = self.conv_out(out)
        
        return out

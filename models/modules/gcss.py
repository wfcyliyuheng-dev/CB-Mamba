"""
Gated Convolutional State Space (GCSS) Block and VSSM.

The core building block of CB-Mamba, combining selective state space models
for global dependency modeling with gated convolutions for local refinement.

Reference: Eq.(4)-(5) and right panel of Fig.1 in the paper.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ss2d import SS2D
from .pconv import PConv


class VSSM(nn.Module):
    """Visual State Space Model.
    
    Applies SS2D with layer normalization and residual connection.
    Processes input through parallel branches with gating mechanism.
    
    Reference: Eq.(11)-(13) in the paper.
    """
    
    def __init__(self, dim, d_state=16, d_conv=3, expand=2, dt_rank='auto'):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.ss2d = SS2D(
            d_model=dim, 
            d_state=d_state, 
            d_conv=d_conv, 
            expand=expand,
            dt_rank=dt_rank
        )
    
    def forward(self, x):
        """
        Args:
            x: Input (B, C, H, W)
        
        Returns:
            Output (B, C, H, W)
        """
        B, C, H, W = x.shape
        # Reshape to (B, H, W, C) for layer norm
        x_norm = x.permute(0, 2, 3, 1)
        x_norm = self.norm(x_norm)
        
        # SS2D processing
        out = self.ss2d(x_norm)  # (B, H, W, C)
        out = out.permute(0, 3, 1, 2)  # (B, C, H, W)
        
        return out


class GCSSBlock(nn.Module):
    """Gated Convolutional State Space Block.
    
    Two sequential sub-blocks:
    1. VSSM branch: Global modeling via selective state space model
    2. Gated convolutional branch: Local refinement with adaptive gating
    
    The gating mechanism allows the network to adaptively control 
    information flow, suppressing background noise while amplifying 
    behavioral patterns.
    
    Reference: Eq.(4)-(5) in the paper.
    """
    
    def __init__(self, dim, d_state=16, d_conv=3, expand=2, dt_rank='auto'):
        super().__init__()
        
        # Sub-block 1: VSSM with residual (Eq.4)
        self.vssm = VSSM(dim, d_state, d_conv, expand, dt_rank)
        
        # Sub-block 2: Gated convolutional pathway (Eq.5)
        self.norm2 = nn.LayerNorm(dim)
        self.pconv = PConv(dim, dim, stride=1)
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=True)
        
        # Gating signal projection
        self.gate_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
    
    def forward(self, x):
        """
        Args:
            x: Input features (B, C, H, W)
        
        Returns:
            Output features (B, C, H, W)
        """
        # Sub-block 1: VSSM + residual (Eq.4)
        # F' = VSSM(LN(F_in)) + F_in
        x = self.vssm(x) + x
        
        # Sub-block 2: Gated conv + residual (Eq.5)
        B, C, H, W = x.shape
        x_norm = x.permute(0, 2, 3, 1)  # (B, H, W, C)
        x_norm = self.norm2(x_norm)
        x_norm = x_norm.permute(0, 3, 1, 2)  # (B, C, H, W)
        
        # PConv -> DWConv branch
        feat = self.dwconv(self.pconv(x_norm))
        
        # Gating signal
        gate = torch.sigmoid(self.gate_proj(x_norm))
        
        # F_out = feat * gate + F' (Eq.5)
        x = feat * gate + x
        
        return x

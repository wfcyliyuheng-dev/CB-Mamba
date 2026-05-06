"""
2D Selective Scan (SS2D) Module.

Implements the core state space model with four-directional scanning for 
comprehensive spatial dependency modeling on 2D feature maps.

Reference: Eq.(6)-(12) and Fig.2 in the paper.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class SelectiveSSM(nn.Module):
    """Selective State Space Model (S6) with input-dependent parameters.
    
    Implements the discrete SSM recurrence:
        h_k = A_bar * h_{k-1} + B_bar * x_k
        y_k = C * h_k + D * x_k
    
    where B, C, and Delta are input-dependent (selective mechanism).
    
    Reference: Eq.(6)-(10) in the paper.
    """
    
    def __init__(self, d_model, d_state=16, dt_rank='auto'):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == 'auto' else dt_rank
        
        # Input-dependent parameter projections (Eq.10)
        self.x_proj = nn.Linear(d_model, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, d_model, bias=True)
        
        # Initialize A as structured matrix (HiPPO initialization)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).repeat(d_model, 1)
        self.A_log = nn.Parameter(torch.log(A))
        
        # D parameter (skip connection)
        self.D = nn.Parameter(torch.ones(d_model))
    
    def forward(self, x):
        """
        Args:
            x: Input tensor (B, L, D)
        
        Returns:
            y: Output tensor (B, L, D)
        """
        B, L, D = x.shape
        
        # Compute input-dependent B, C, Delta (Eq.10)
        x_proj = self.x_proj(x)  # (B, L, dt_rank + 2*d_state)
        dt, B_param, C_param = torch.split(
            x_proj, [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        
        # Delta: dt_rank -> d_model, then softplus
        dt = self.dt_proj(dt)  # (B, L, D)
        dt = F.softplus(dt)
        
        # Discretize A (Eq.8)
        A = -torch.exp(self.A_log)  # (D, N)
        
        # Discretized parameters
        dA = torch.exp(dt.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))  # (B, L, D, N)
        dB = dt.unsqueeze(-1) * B_param.unsqueeze(2)  # (B, L, D, N)
        
        # Sequential scan (recurrence, Eq.9)
        h = torch.zeros(B, D, self.d_state, device=x.device, dtype=x.dtype)
        ys = []
        for i in range(L):
            h = dA[:, i] * h.unsqueeze(1).squeeze(1) + dB[:, i] * x[:, i, :].unsqueeze(-1)
            y_i = (h * C_param[:, i].unsqueeze(1)).sum(-1)  # (B, D)
            ys.append(y_i)
        
        y = torch.stack(ys, dim=1)  # (B, L, D)
        y = y + x * self.D.unsqueeze(0).unsqueeze(0)
        
        return y


class SS2D(nn.Module):
    """2D Selective Scan Module with four-directional scanning.
    
    Scans the 2D feature map along four directions to capture comprehensive
    spatial dependencies:
      - Direction 1: Top-left to bottom-right
      - Direction 2: Top-right to bottom-left
      - Direction 3: Bottom-left to top-right
      - Direction 4: Bottom-right to top-left
    
    Reference: Eq.(7) and Fig.2 in the paper.
    """
    
    def __init__(self, d_model, d_state=16, d_conv=3, expand=2, dt_rank='auto'):
        super().__init__()
        self.d_model = d_model
        self.d_inner = int(d_model * expand)
        
        # Input projection: two branches (Eq.11-12)
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        
        # Depthwise conv for local context
        self.conv2d = nn.Conv2d(
            self.d_inner, self.d_inner, 
            kernel_size=d_conv, padding=d_conv // 2, 
            groups=self.d_inner, bias=True
        )
        
        # Four directional SSMs
        self.ssm_forward = SelectiveSSM(self.d_inner, d_state, dt_rank)
        self.ssm_backward = SelectiveSSM(self.d_inner, d_state, dt_rank)
        self.ssm_forward_t = SelectiveSSM(self.d_inner, d_state, dt_rank)
        self.ssm_backward_t = SelectiveSSM(self.d_inner, d_state, dt_rank)
        
        # Layer norm and output projection
        self.norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
    
    def _scan_direction(self, x, ssm, direction):
        """Scan 2D feature map in a specific direction.
        
        Args:
            x: Flattened feature tensor (B, H*W, D)
            ssm: SSM module to apply
            direction: Scan direction index (0-3)
        
        Returns:
            Scanned output (B, H*W, D)
        """
        if direction == 0:
            # Forward (top-left to bottom-right) - default order
            return ssm(x)
        elif direction == 1:
            # Backward (bottom-right to top-left)
            return ssm(x.flip(1)).flip(1)
        elif direction == 2:
            # Transposed forward (column-major scan)
            B, L, D = x.shape
            H = W = int(math.sqrt(L))
            x_t = x.reshape(B, H, W, D).permute(0, 2, 1, 3).reshape(B, L, D)
            out = ssm(x_t)
            return out.reshape(B, W, H, D).permute(0, 2, 1, 3).reshape(B, L, D)
        elif direction == 3:
            # Transposed backward
            B, L, D = x.shape
            H = W = int(math.sqrt(L))
            x_t = x.reshape(B, H, W, D).permute(0, 2, 1, 3).reshape(B, L, D)
            out = ssm(x_t.flip(1)).flip(1)
            return out.reshape(B, W, H, D).permute(0, 2, 1, 3).reshape(B, L, D)
    
    def forward(self, x):
        """
        Args:
            x: Input features (B, H, W, C) or (B, C, H, W)
        
        Returns:
            Output features with same shape as input
        """
        input_is_chw = False
        if x.dim() == 4 and x.shape[1] == self.d_model:
            input_is_chw = True
            x = x.permute(0, 2, 3, 1)  # (B, H, W, C)
        
        B, H, W, C = x.shape
        x_flat = x.reshape(B, H * W, C)
        
        # Dual-branch projection (Eq.11-12)
        xz = self.in_proj(x_flat)  # (B, L, 2*d_inner)
        x_branch, z = xz.chunk(2, dim=-1)
        
        # Conv branch with local context
        x_conv = x_branch.reshape(B, H, W, self.d_inner).permute(0, 3, 1, 2)
        x_conv = F.silu(self.conv2d(x_conv))
        x_conv = x_conv.permute(0, 2, 3, 1).reshape(B, H * W, self.d_inner)
        
        # Four-directional SSM scan (Eq.7)
        ssms = [self.ssm_forward, self.ssm_backward, 
                self.ssm_forward_t, self.ssm_backward_t]
        y = sum(self._scan_direction(x_conv, ssms[d], d) for d in range(4)) / 4.0
        
        # Gated output (Eq.13)
        y = self.norm(y) * F.silu(z)
        
        # Output projection
        out = self.out_proj(y)
        out = out.reshape(B, H, W, C)
        
        if input_is_chw:
            out = out.permute(0, 3, 1, 2)
        
        return out

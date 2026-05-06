"""
Discrete Wavelet Transform (DWT) and Inverse DWT (IWT) modules.

Implements 2D Haar wavelet decomposition for lossless multi-scale feature 
decomposition, replacing strided convolutions to preserve fine-grained 
behavioral details during downsampling.

Reference: Eq.(1)-(3) in the paper.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DWT2d(nn.Module):
    """2D Discrete Wavelet Transform using Haar wavelets.
    
    Decomposes input features into four sub-bands:
      - LL: Low-frequency approximation (global structure)
      - LH: Horizontal high-frequency details
      - HL: Vertical high-frequency details
      - HH: Diagonal high-frequency details
    
    Output spatial resolution is halved (H/2 x W/2).
    """
    
    def __init__(self):
        super().__init__()
        # Haar wavelet filters
        ll = torch.tensor([[0.5, 0.5],
                           [0.5, 0.5]], dtype=torch.float32)
        lh = torch.tensor([[-0.5, -0.5],
                           [0.5, 0.5]], dtype=torch.float32)
        hl = torch.tensor([[-0.5, 0.5],
                           [-0.5, 0.5]], dtype=torch.float32)
        hh = torch.tensor([[0.5, -0.5],
                           [-0.5, 0.5]], dtype=torch.float32)
        
        # Stack filters: (4, 1, 2, 2)
        filters = torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1)
        self.register_buffer('filters', filters)
    
    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (B, C, H, W)
        
        Returns:
            ll: Low-frequency component (B, C, H/2, W/2)
            lh: Horizontal detail (B, C, H/2, W/2)
            hl: Vertical detail (B, C, H/2, W/2)
            hh: Diagonal detail (B, C, H/2, W/2)
        """
        B, C, H, W = x.shape
        
        # Pad if dimensions are odd
        if H % 2 != 0:
            x = F.pad(x, (0, 0, 0, 1), mode='reflect')
        if W % 2 != 0:
            x = F.pad(x, (0, 1, 0, 0), mode='reflect')
        
        # Apply DWT per channel using depthwise conv
        # Repeat filters for each channel: (4*C, 1, 2, 2)
        filters = self.filters.repeat(C, 1, 1, 1)
        
        # Reshape x: (B*C, 1, H, W) -> apply grouped conv
        x_reshape = x.reshape(B * C, 1, x.shape[2], x.shape[3])
        out = F.conv2d(x_reshape, self.filters, stride=2, groups=1)
        # out: (B*C, 4, H/2, W/2)
        
        out = out.reshape(B, C, 4, out.shape[2], out.shape[3])
        
        ll = out[:, :, 0, :, :]  # (B, C, H/2, W/2)
        lh = out[:, :, 1, :, :]
        hl = out[:, :, 2, :, :]
        hh = out[:, :, 3, :, :]
        
        return ll, lh, hl, hh


class IWT2d(nn.Module):
    """2D Inverse Discrete Wavelet Transform using Haar wavelets.
    
    Reconstructs features from four sub-bands (LL, LH, HL, HH) back to
    the original spatial resolution, enabling lossless upsampling.
    
    Reference: Eq.(3) in the paper.
    """
    
    def __init__(self):
        super().__init__()
        # Inverse Haar wavelet filters
        ll = torch.tensor([[0.5, 0.5],
                           [0.5, 0.5]], dtype=torch.float32)
        lh = torch.tensor([[-0.5, -0.5],
                           [0.5, 0.5]], dtype=torch.float32)
        hl = torch.tensor([[-0.5, 0.5],
                           [-0.5, 0.5]], dtype=torch.float32)
        hh = torch.tensor([[0.5, -0.5],
                           [-0.5, 0.5]], dtype=torch.float32)
        
        filters = torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1)
        self.register_buffer('filters', filters)
    
    def forward(self, ll, lh, hl, hh):
        """
        Args:
            ll: Low-frequency component (B, C, H, W)
            lh: Horizontal detail (B, C, H, W)
            hl: Vertical detail (B, C, H, W)
            hh: Diagonal detail (B, C, H, W)
        
        Returns:
            Reconstructed tensor of shape (B, C, 2H, 2W)
        """
        B, C, H, W = ll.shape
        
        # Stack sub-bands: (B, C, 4, H, W)
        coeffs = torch.stack([ll, lh, hl, hh], dim=2)
        coeffs = coeffs.reshape(B * C, 4, H, W)
        
        # Transpose convolution for upsampling
        out = F.conv_transpose2d(coeffs, self.filters, stride=2, groups=1)
        # out: (B*C, 1, 2H, 2W)
        
        out = out.reshape(B, C, out.shape[2], out.shape[3])
        
        return out

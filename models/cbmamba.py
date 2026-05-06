"""
CB-Mamba: Wavelet-Enhanced State Space Network for Fine-Grained 
Student Classroom Behavior Detection.

Main model definition implementing the encoder-decoder architecture with:
  - DWT/IWT for lossless multi-scale decomposition
  - GCSS blocks for global-local feature modeling
  - MFI blocks for micro-feature integration
  - LFSS blocks for low-frequency processing
  - SKFF modules for selective feature fusion
  - Multi-scale detection head

Reference: Fig.1 (Overall Architecture) in the paper.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modules import DWT2d, IWT2d, GCSSBlock, MFIBlock, PConv, SKFF


class ConvBNSiLU(nn.Module):
    """Standard Conv + BatchNorm + SiLU activation block."""
    
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)
    
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class EncoderStage(nn.Module):
    """Single encoder stage with DWT decomposition, GCSS blocks, and MFI.
    
    Pipeline: DWT -> Channel Projection -> GCSS x N -> MFI
    
    Outputs:
      - Low-frequency features (for next stage)
      - High-frequency features (for skip connection)
      - Encoded features (for skip connection)
    """
    
    def __init__(self, in_channels, out_channels, n_gcss=2, d_state=16):
        super().__init__()
        
        # DWT for lossless downsampling
        self.dwt = DWT2d()
        
        # Channel projection for low-frequency branch
        self.proj_ll = ConvBNSiLU(in_channels, out_channels, 1, 1, 0)
        
        # Channel projection for high-frequency branch (3 sub-bands concatenated)
        self.proj_hf = ConvBNSiLU(in_channels * 3, out_channels, 1, 1, 0)
        
        # GCSS blocks for global-local modeling
        self.gcss_blocks = nn.Sequential(*[
            GCSSBlock(out_channels, d_state=d_state) for _ in range(n_gcss)
        ])
        
        # MFI block for micro-feature integration
        self.mfi = MFIBlock(out_channels, out_channels, n_branches=2)
    
    def forward(self, x):
        """
        Args:
            x: Input features (B, C, H, W)
        
        Returns:
            ll_feat: Low-frequency features for next stage (B, C', H/2, W/2)
            hf_feat: High-frequency features for decoder (B, C', H/2, W/2)
            enc_feat: Encoded features for skip connection (B, C', H/2, W/2)
        """
        # DWT decomposition
        ll, lh, hl, hh = self.dwt(x)
        
        # Process low-frequency
        ll_feat = self.proj_ll(ll)
        
        # Process high-frequency (concatenate 3 sub-bands)
        hf = torch.cat([lh, hl, hh], dim=1)
        hf_feat = self.proj_hf(hf)
        
        # GCSS blocks on low-frequency features
        enc_feat = self.gcss_blocks(ll_feat)
        
        # MFI for micro-feature integration
        enc_feat = self.mfi(enc_feat)
        
        return enc_feat, hf_feat


class LFSSBlock(nn.Module):
    """Low-Frequency State Space Block.
    
    Similar to GCSS but designed for processing low-frequency features
    at the bottleneck level with deeper state space modeling.
    
    Reference: Eq.(20) in the paper.
    """
    
    def __init__(self, channels, n_blocks=2, d_state=32):
        super().__init__()
        self.blocks = nn.Sequential(*[
            GCSSBlock(channels, d_state=d_state) for _ in range(n_blocks)
        ])
    
    def forward(self, x):
        return self.blocks(x)


class DecoderStage(nn.Module):
    """Single decoder stage with IWT reconstruction, SKFF fusion, and GCSS.
    
    Pipeline: IWT(LL + HF_skip) -> SKFF(result, encoder_skip) -> GCSS x N
    """
    
    def __init__(self, in_channels, out_channels, n_gcss=2, d_state=16):
        super().__init__()
        
        # IWT for lossless upsampling
        self.iwt = IWT2d()
        
        # Channel projection after IWT
        self.proj = ConvBNSiLU(in_channels, out_channels, 1, 1, 0)
        
        # SKFF for selective feature fusion
        self.skff = SKFF(out_channels)
        
        # GCSS blocks for refinement
        self.gcss_blocks = nn.Sequential(*[
            GCSSBlock(out_channels, d_state=d_state) for _ in range(n_gcss)
        ])
    
    def forward(self, x, hf_skip, enc_skip):
        """
        Args:
            x: Input from previous decoder stage (B, C, H, W)
            hf_skip: High-frequency skip from encoder (B, C, H, W)
            enc_skip: Encoder feature skip connection (B, C_out, 2H, 2W)
        
        Returns:
            Decoded features (B, C_out, 2H, 2W)
        """
        # Use x as LL and hf_skip components for IWT
        # Need to split hf_skip into lh, hl, hh
        C = x.shape[1]
        lh = hf_skip[:, :C, :, :]
        hl = hf_skip[:, :C, :, :]
        hh = hf_skip[:, :C, :, :]
        
        # IWT reconstruction
        upsampled = self.iwt(x, lh, hl, hh)
        
        # Channel projection
        upsampled = self.proj(upsampled)
        
        # Resize if needed for SKFF
        if upsampled.shape != enc_skip.shape:
            upsampled = F.interpolate(
                upsampled, size=enc_skip.shape[2:], 
                mode='bilinear', align_corners=False
            )
        
        # SKFF fusion
        fused = self.skff(upsampled, enc_skip)
        
        # GCSS refinement
        out = self.gcss_blocks(fused)
        
        return out


class DetectionHead(nn.Module):
    """Multi-scale detection head for object detection.
    
    Produces detection outputs at three scales (P3, P4, P5)
    with box regression, class prediction, and distribution.
    """
    
    def __init__(self, in_channels_list, num_classes, reg_max=16):
        """
        Args:
            in_channels_list: List of input channels for each scale [C3, C4, C5]
            num_classes: Number of object categories
            reg_max: Maximum regression range
        """
        super().__init__()
        self.num_classes = num_classes
        self.reg_max = reg_max
        
        self.cls_heads = nn.ModuleList()
        self.reg_heads = nn.ModuleList()
        
        for in_c in in_channels_list:
            # Classification branch
            self.cls_heads.append(nn.Sequential(
                ConvBNSiLU(in_c, in_c, 3, 1, 1),
                ConvBNSiLU(in_c, in_c, 3, 1, 1),
                nn.Conv2d(in_c, num_classes, 1)
            ))
            # Regression branch
            self.reg_heads.append(nn.Sequential(
                ConvBNSiLU(in_c, in_c, 3, 1, 1),
                ConvBNSiLU(in_c, in_c, 3, 1, 1),
                nn.Conv2d(in_c, 4 * (reg_max + 1), 1)
            ))
    
    def forward(self, features):
        """
        Args:
            features: List of multi-scale features [(B,C3,H3,W3), (B,C4,H4,W4), (B,C5,H5,W5)]
        
        Returns:
            cls_outputs: List of class predictions per scale
            reg_outputs: List of box regression predictions per scale
        """
        cls_outputs = []
        reg_outputs = []
        
        for i, feat in enumerate(features):
            cls_out = self.cls_heads[i](feat)
            reg_out = self.reg_heads[i](feat)
            cls_outputs.append(cls_out)
            reg_outputs.append(reg_out)
        
        return cls_outputs, reg_outputs


class CBMamba(nn.Module):
    """CB-Mamba: Complete model architecture.
    
    Encoder-decoder structure:
      - Stem: Initial convolution (3 -> C)
      - Encoder: 3 stages with DWT + GCSS + MFI
      - Bottleneck: LFSS block
      - Decoder: 3 stages with IWT + SKFF + GCSS
      - Head: Multi-scale detection (P3, P4, P5)
    
    Reference: Fig.1 in the paper.
    """
    
    def __init__(self, num_classes, base_channels=48, d_state=16, reg_max=16):
        """
        Args:
            num_classes: Number of object categories
            base_channels: Base channel dimension C (default: 48)
            d_state: State dimension for SSM (default: 16)
            reg_max: Maximum regression range for DFL
        """
        super().__init__()
        
        C = base_channels
        channels = [C, C * 2, C * 4, C * 8]  # [48, 96, 192, 384]
        
        # Stem: 3 -> C
        self.stem = nn.Sequential(
            ConvBNSiLU(3, channels[0], 3, 2, 1),
            ConvBNSiLU(channels[0], channels[0], 3, 1, 1),
        )
        
        # Encoder stages (3 stages)
        self.encoder1 = EncoderStage(channels[0], channels[1], n_gcss=2, d_state=d_state)
        self.encoder2 = EncoderStage(channels[1], channels[2], n_gcss=2, d_state=d_state)
        self.encoder3 = EncoderStage(channels[2], channels[3], n_gcss=2, d_state=d_state)
        
        # Bottleneck: LFSS
        self.bottleneck = LFSSBlock(channels[3], n_blocks=2, d_state=d_state * 2)
        
        # Decoder stages (3 stages)
        self.decoder3 = DecoderStage(channels[3], channels[2], n_gcss=2, d_state=d_state)
        self.decoder2 = DecoderStage(channels[2], channels[1], n_gcss=2, d_state=d_state)
        self.decoder1 = DecoderStage(channels[1], channels[0], n_gcss=2, d_state=d_state)
        
        # Detection head
        self.head = DetectionHead(
            [channels[1], channels[2], channels[3]], 
            num_classes, reg_max
        )
        
        # Lateral connections for FPN-style multi-scale outputs
        self.lateral_p3 = ConvBNSiLU(channels[1], channels[1], 1, 1, 0)
        self.lateral_p4 = ConvBNSiLU(channels[2], channels[2], 1, 1, 0)
        self.lateral_p5 = ConvBNSiLU(channels[3], channels[3], 1, 1, 0)
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize model weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x):
        """
        Args:
            x: Input images (B, 3, H, W), H=W=640
        
        Returns:
            cls_outputs: List of class predictions at 3 scales
            reg_outputs: List of box regression predictions at 3 scales
        """
        # Stem: (B, 3, 640, 640) -> (B, C, 320, 320)
        x0 = self.stem(x)
        
        # Encoder
        # Stage 1: (B, C, 320, 320) -> (B, 2C, 160, 160)
        enc1, hf1 = self.encoder1(x0)
        
        # Stage 2: (B, 2C, 160, 160) -> (B, 4C, 80, 80)
        enc2, hf2 = self.encoder2(enc1)
        
        # Stage 3: (B, 4C, 80, 80) -> (B, 8C, 40, 40)
        enc3, hf3 = self.encoder3(enc2)
        
        # Bottleneck: (B, 8C, 40, 40)
        bottleneck = self.bottleneck(enc3)
        
        # Decoder
        # Stage 3: (B, 8C, 40, 40) -> (B, 4C, 80, 80)
        dec3 = self.decoder3(bottleneck, hf3, enc2)
        
        # Stage 2: (B, 4C, 80, 80) -> (B, 2C, 160, 160)
        dec2 = self.decoder2(dec3, hf2, enc1)
        
        # Stage 1: (B, 2C, 160, 160) -> (B, C, 320, 320)
        dec1 = self.decoder1(dec2, hf1, x0)
        
        # Multi-scale feature maps (P3, P4, P5)
        p3 = self.lateral_p3(dec2)   # (B, 2C, 160, 160) ~ stride 4
        p4 = self.lateral_p4(dec3)   # (B, 4C, 80, 80)   ~ stride 8
        p5 = self.lateral_p5(bottleneck)  # (B, 8C, 40, 40) ~ stride 16
        
        # Detection head
        cls_outputs, reg_outputs = self.head([p3, p4, p5])
        
        return cls_outputs, reg_outputs
    
    def get_param_count(self):
        """Return total parameter count in millions."""
        return sum(p.numel() for p in self.parameters()) / 1e6


def build_cbmamba(num_classes, base_channels=48, d_state=16):
    """Build CB-Mamba model.
    
    Args:
        num_classes: Number of detection categories
        base_channels: Base channel dimension (default: 48)
        d_state: SSM state dimension (default: 16)
    
    Returns:
        CBMamba model instance
    """
    return CBMamba(num_classes, base_channels, d_state)

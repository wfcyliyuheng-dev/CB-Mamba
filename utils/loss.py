"""
Category-Aware Weighted Loss (CAWL).

Addresses class imbalance in classroom behavior datasets by combining:
  1. CIoU loss for bounding box regression
  2. Category-Aware Focal Loss with dynamic class weights
  3. Distribution Focal Loss for refined localization

Dynamic weights consider both class frequency and per-class detection 
difficulty (AP from previous epoch) for effective rebalancing.

Reference: Eq.(20)-(25) and Algorithm 1 in the paper.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def bbox_ciou(pred, target, eps=1e-7):
    """Complete IoU (CIoU) Loss for bounding box regression.
    
    CIoU = IoU - (rho^2(b, b_gt) / c^2) - alpha * v
    
    where rho is Euclidean distance, c is diagonal of enclosing box,
    and v measures aspect ratio consistency.
    
    Reference: Eq.(23) in the paper.
    
    Args:
        pred: Predicted boxes (N, 4) in xyxy format
        target: Ground truth boxes (N, 4) in xyxy format
    
    Returns:
        CIoU loss value
    """
    # Intersection area
    inter_x1 = torch.max(pred[:, 0], target[:, 0])
    inter_y1 = torch.max(pred[:, 1], target[:, 1])
    inter_x2 = torch.min(pred[:, 2], target[:, 2])
    inter_y2 = torch.min(pred[:, 3], target[:, 3])
    inter_area = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)
    
    # Union area
    pred_area = (pred[:, 2] - pred[:, 0]) * (pred[:, 3] - pred[:, 1])
    target_area = (target[:, 2] - target[:, 0]) * (target[:, 3] - target[:, 1])
    union_area = pred_area + target_area - inter_area + eps
    
    # IoU
    iou = inter_area / union_area
    
    # Enclosing box
    enclose_x1 = torch.min(pred[:, 0], target[:, 0])
    enclose_y1 = torch.min(pred[:, 1], target[:, 1])
    enclose_x2 = torch.max(pred[:, 2], target[:, 2])
    enclose_y2 = torch.max(pred[:, 3], target[:, 3])
    
    # Diagonal of enclosing box
    c2 = (enclose_x2 - enclose_x1) ** 2 + (enclose_y2 - enclose_y1) ** 2 + eps
    
    # Center distance
    pred_cx = (pred[:, 0] + pred[:, 2]) / 2
    pred_cy = (pred[:, 1] + pred[:, 3]) / 2
    target_cx = (target[:, 0] + target[:, 2]) / 2
    target_cy = (target[:, 1] + target[:, 3]) / 2
    rho2 = (pred_cx - target_cx) ** 2 + (pred_cy - target_cy) ** 2
    
    # Aspect ratio consistency
    pred_w = pred[:, 2] - pred[:, 0]
    pred_h = pred[:, 3] - pred[:, 1]
    target_w = target[:, 2] - target[:, 0]
    target_h = target[:, 3] - target[:, 1]
    
    v = (4 / (math.pi ** 2)) * ((torch.atan(target_w / (target_h + eps)) - 
                                   torch.atan(pred_w / (pred_h + eps))) ** 2)
    
    with torch.no_grad():
        alpha = v / (1 - iou + v + eps)
    
    ciou = iou - rho2 / c2 - alpha * v
    loss = 1 - ciou
    
    return loss


class CategoryAwareFocalLoss(nn.Module):
    """Category-Aware Focal Loss with dynamic class weights.
    
    Extends Focal Loss with class-specific weights computed from:
      w_k = (N_total / (K * N_k))^beta * exp(-eta * AP_k^{t-1})
    
    Higher weights for both rare classes and classes with low AP.
    
    Reference: Eq.(24)-(25) in the paper.
    """
    
    def __init__(self, num_classes, gamma=2.0, beta=0.5, eta=0.3):
        """
        Args:
            num_classes: Number of object categories
            gamma: Focal loss focusing parameter
            beta: Frequency weight exponent
            eta: Difficulty modulation factor
        """
        super().__init__()
        self.num_classes = num_classes
        self.gamma = gamma
        self.beta = beta
        self.eta = eta
        
        # Initialize class counts and AP values
        self.register_buffer('class_counts', torch.ones(num_classes))
        self.register_buffer('class_ap', torch.zeros(num_classes))
    
    def update_class_info(self, class_counts, class_ap=None):
        """Update class statistics after each epoch.
        
        Args:
            class_counts: Number of samples per class (K,)
            class_ap: Average Precision per class from previous epoch (K,)
        """
        self.class_counts.copy_(class_counts.float())
        if class_ap is not None:
            self.class_ap.copy_(class_ap.float())
    
    def compute_weights(self):
        """Compute dynamic class weights (Eq.25).
        
        Returns:
            Class weights tensor (K,)
        """
        N_total = self.class_counts.sum()
        K = self.num_classes
        
        # Frequency-based weight: (N_total / (K * N_k))^beta
        freq_weight = (N_total / (K * self.class_counts + 1e-6)) ** self.beta
        
        # Difficulty-based weight: exp(-eta * AP_k)
        diff_weight = torch.exp(-self.eta * self.class_ap)
        
        # Combined weight
        weights = freq_weight * diff_weight
        
        # Normalize weights to have mean 1
        weights = weights / (weights.mean() + 1e-6)
        
        return weights
    
    def forward(self, pred, target):
        """
        Args:
            pred: Predicted class probabilities (N, K)
            target: Ground truth class indices (N,)
        
        Returns:
            Weighted focal loss value
        """
        weights = self.compute_weights()  # (K,)
        
        # One-hot encoding
        target_oh = F.one_hot(target, self.num_classes).float()
        
        # Focal loss computation (Eq.24)
        pred = pred.clamp(1e-6, 1 - 1e-6)
        focal_weight = (1 - pred) ** self.gamma * target_oh + \
                       pred ** self.gamma * (1 - target_oh)
        
        bce = -target_oh * torch.log(pred) - (1 - target_oh) * torch.log(1 - pred)
        
        # Apply class weights
        class_weights = weights[target].unsqueeze(1)
        
        loss = (focal_weight * bce * class_weights).sum(dim=1).mean()
        
        return loss


class DistributionFocalLoss(nn.Module):
    """Distribution Focal Loss for refined localization.
    
    Optimizes the distribution of bounding box boundary predictions
    rather than just the regression target, improving localization 
    accuracy for ambiguous boundaries.
    
    Reference: Eq.(26) in the paper.
    """
    
    def __init__(self, reg_max=16):
        super().__init__()
        self.reg_max = reg_max
    
    def forward(self, pred, target):
        """
        Args:
            pred: Predicted distribution logits (N, reg_max+1)
            target: Target regression values (N,)
        
        Returns:
            DFL loss value
        """
        target = target.clamp(0, self.reg_max - 1 - 0.01)
        tl = target.long()  # Floor
        tr = tl + 1         # Ceil
        wl = tr.float() - target  # Weight for floor
        wr = target - tl.float()  # Weight for ceil
        
        loss = (F.cross_entropy(pred, tl, reduction='none') * wl +
                F.cross_entropy(pred, tr, reduction='none') * wr)
        
        return loss.mean()


class CAWLoss(nn.Module):
    """Category-Aware Weighted Loss (CAWL).
    
    Combined loss function:
        L_total = lambda_1 * L_box + lambda_2 * L_cls + lambda_3 * L_dfl
    
    Reference: Eq.(20) and Algorithm 1 in the paper.
    """
    
    def __init__(self, num_classes, lambda_box=7.5, lambda_cls=0.5, lambda_dfl=1.5,
                 gamma=2.0, beta=0.5, eta=0.3, reg_max=16):
        """
        Args:
            num_classes: Number of object categories
            lambda_box: Weight for box regression loss
            lambda_cls: Weight for classification loss
            lambda_dfl: Weight for distribution focal loss
            gamma: Focal loss focusing parameter
            beta: CAWL frequency weight exponent
            eta: CAWL difficulty modulation factor
            reg_max: Maximum regression range for DFL
        """
        super().__init__()
        self.lambda_box = lambda_box
        self.lambda_cls = lambda_cls
        self.lambda_dfl = lambda_dfl
        
        self.cls_loss = CategoryAwareFocalLoss(num_classes, gamma, beta, eta)
        self.dfl_loss = DistributionFocalLoss(reg_max)
    
    def forward(self, pred_boxes, pred_cls, pred_dist, 
                target_boxes, target_cls, target_dist=None):
        """
        Args:
            pred_boxes: Predicted boxes (N, 4)
            pred_cls: Predicted class probabilities (N, K)
            pred_dist: Predicted distribution logits (N, reg_max+1) or None
            target_boxes: Target boxes (N, 4)
            target_cls: Target class indices (N,)
            target_dist: Target distribution values (N,) or None
        
        Returns:
            dict: Loss components and total loss
        """
        # Box regression loss (CIoU, Eq.23)
        loss_box = bbox_ciou(pred_boxes, target_boxes).mean()
        
        # Classification loss (Category-Aware Focal, Eq.24-25)
        loss_cls = self.cls_loss(pred_cls, target_cls)
        
        # Distribution focal loss (Eq.26)
        loss_dfl = torch.tensor(0.0, device=pred_boxes.device)
        if pred_dist is not None and target_dist is not None:
            loss_dfl = self.dfl_loss(pred_dist, target_dist)
        
        # Total loss (Eq.20)
        loss_total = (self.lambda_box * loss_box + 
                      self.lambda_cls * loss_cls + 
                      self.lambda_dfl * loss_dfl)
        
        return {
            'loss': loss_total,
            'loss_box': loss_box.detach(),
            'loss_cls': loss_cls.detach(),
            'loss_dfl': loss_dfl.detach(),
        }
    
    def update_class_info(self, class_counts, class_ap=None):
        """Update class statistics for CAWL after each epoch."""
        self.cls_loss.update_class_info(class_counts, class_ap)

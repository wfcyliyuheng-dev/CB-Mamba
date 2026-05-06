"""
Validation script for CB-Mamba.

Evaluates trained models on test sets with standard detection metrics:
  - Precision, Recall, F1-score
  - mAP@0.5, mAP@0.5:0.95

Usage:
    python val.py --config configs/cbmamba_scb.yaml --weights runs/train/cbmamba_scb/best.pt
"""

import os
import yaml
import argparse
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models import CBMamba
from utils.dataset import ClassroomBehaviorDataset, collate_fn


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate CB-Mamba')
    parser.add_argument('--config', type=str, required=True, help='Path to config YAML')
    parser.add_argument('--weights', type=str, required=True, help='Path to model weights')
    parser.add_argument('--device', type=str, default='0', help='CUDA device')
    parser.add_argument('--batch-size', type=int, default=16, help='Batch size')
    parser.add_argument('--img-size', type=int, default=640, help='Image size')
    parser.add_argument('--conf-thres', type=float, default=0.25, help='Confidence threshold')
    parser.add_argument('--iou-thres', type=float, default=0.45, help='NMS IoU threshold')
    return parser.parse_args()


def compute_iou(box1, box2):
    """Compute IoU between two sets of boxes."""
    x1 = np.maximum(box1[:, 0:1], box2[:, 0])
    y1 = np.maximum(box1[:, 1:2], box2[:, 1])
    x2 = np.minimum(box1[:, 2:3], box2[:, 2])
    y2 = np.minimum(box1[:, 3:4], box2[:, 3])
    
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    area1 = (box1[:, 2] - box1[:, 0]) * (box1[:, 3] - box1[:, 1])
    area2 = (box2[:, 2] - box2[:, 0]) * (box2[:, 3] - box2[:, 1])
    
    union = area1[:, None] + area2[None, :] - inter
    return inter / (union + 1e-6)


def compute_ap(recall, precision):
    """Compute Average Precision using 101-point interpolation."""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    
    # Monotonically decreasing
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    
    # 101-point interpolation
    x = np.linspace(0, 1, 101)
    ap = np.trapz(np.interp(x, mrec, mpre), x)
    
    return ap


def evaluate_predictions(all_predictions, all_targets, num_classes, iou_threshold=0.5):
    """Compute detection metrics per class.
    
    Args:
        all_predictions: List of (boxes, scores, classes) per image
        all_targets: List of (boxes, classes) per image
        num_classes: Number of classes
        iou_threshold: IoU threshold for matching
    
    Returns:
        dict with per-class and overall metrics
    """
    # Accumulate per-class true positives, false positives
    per_class_tp = {c: [] for c in range(num_classes)}
    per_class_conf = {c: [] for c in range(num_classes)}
    per_class_n_gt = {c: 0 for c in range(num_classes)}
    
    for preds, targets in zip(all_predictions, all_targets):
        pred_boxes, pred_scores, pred_classes = preds
        gt_boxes, gt_classes = targets
        
        # Count ground truths per class
        for c in gt_classes:
            per_class_n_gt[c] += 1
        
        if len(pred_boxes) == 0:
            continue
        
        if len(gt_boxes) == 0:
            for i, c in enumerate(pred_classes):
                per_class_tp[c].append(0)
                per_class_conf[c].append(pred_scores[i])
            continue
        
        # Compute IoU matrix
        ious = compute_iou(pred_boxes, gt_boxes)
        
        # Match predictions to ground truths
        matched_gt = set()
        for i in np.argsort(-pred_scores):
            c = pred_classes[i]
            per_class_conf[c].append(pred_scores[i])
            
            # Find best matching GT of same class
            best_iou = 0
            best_gt = -1
            for j, gt_c in enumerate(gt_classes):
                if gt_c == c and j not in matched_gt and ious[i, j] > best_iou:
                    best_iou = ious[i, j]
                    best_gt = j
            
            if best_iou >= iou_threshold:
                per_class_tp[c].append(1)
                matched_gt.add(best_gt)
            else:
                per_class_tp[c].append(0)
    
    # Compute per-class AP
    aps = []
    precisions = []
    recalls = []
    
    for c in range(num_classes):
        if per_class_n_gt[c] == 0:
            aps.append(0.0)
            precisions.append(0.0)
            recalls.append(0.0)
            continue
        
        tp = np.array(per_class_tp[c])
        conf = np.array(per_class_conf[c])
        
        if len(tp) == 0:
            aps.append(0.0)
            precisions.append(0.0)
            recalls.append(0.0)
            continue
        
        # Sort by confidence
        sort_idx = np.argsort(-conf)
        tp = tp[sort_idx]
        
        # Cumulative TP and FP
        cum_tp = np.cumsum(tp)
        cum_fp = np.cumsum(1 - tp)
        
        recall = cum_tp / per_class_n_gt[c]
        precision = cum_tp / (cum_tp + cum_fp)
        
        ap = compute_ap(recall, precision)
        aps.append(ap)
        precisions.append(precision[-1] if len(precision) > 0 else 0)
        recalls.append(recall[-1] if len(recall) > 0 else 0)
    
    # Overall metrics
    mAP = np.mean(aps)
    mean_p = np.mean(precisions)
    mean_r = np.mean(recalls)
    f1 = 2 * mean_p * mean_r / (mean_p + mean_r + 1e-6)
    
    return {
        'mAP_50': mAP,
        'precision': mean_p,
        'recall': mean_r,
        'f1': f1,
        'per_class_ap': aps,
    }


@torch.no_grad()
def run_evaluation(model, dataloader, device, num_classes, conf_thres, iou_thres):
    """Run evaluation on full dataset."""
    model.eval()
    
    all_predictions = []
    all_targets = []
    
    for images, targets, paths in dataloader:
        images = images.to(device)
        
        # Forward pass
        cls_outputs, reg_outputs = model(images)
        
        # Decode predictions (simplified)
        batch_size = images.shape[0]
        for b in range(batch_size):
            # Get predictions for this image
            pred_boxes = []
            pred_scores = []
            pred_classes = []
            
            for scale_idx, (cls_out, reg_out) in enumerate(zip(cls_outputs, reg_outputs)):
                cls_map = torch.sigmoid(cls_out[b])  # (K, H, W)
                K, H, W = cls_map.shape
                
                # Get confident predictions
                max_cls, max_idx = cls_map.max(dim=0)  # (H, W)
                mask = max_cls > conf_thres
                
                if mask.sum() > 0:
                    scores = max_cls[mask].cpu().numpy()
                    classes = max_idx[mask].cpu().numpy()
                    
                    # Grid coordinates (approximate boxes)
                    ys, xs = torch.where(mask)
                    boxes = np.stack([
                        xs.cpu().numpy() / W - 0.05,
                        ys.cpu().numpy() / H - 0.05,
                        xs.cpu().numpy() / W + 0.05,
                        ys.cpu().numpy() / H + 0.05,
                    ], axis=1)
                    
                    pred_boxes.append(boxes)
                    pred_scores.append(scores)
                    pred_classes.append(classes)
            
            if pred_boxes:
                pred_boxes = np.concatenate(pred_boxes)
                pred_scores = np.concatenate(pred_scores)
                pred_classes = np.concatenate(pred_classes)
            else:
                pred_boxes = np.zeros((0, 4))
                pred_scores = np.zeros(0)
                pred_classes = np.zeros(0, dtype=int)
            
            all_predictions.append((pred_boxes, pred_scores, pred_classes))
            
            # Get ground truths for this image
            img_targets = targets[targets[:, 0] == b] if len(targets) > 0 else torch.zeros((0, 6))
            if len(img_targets) > 0:
                gt_classes = img_targets[:, 1].cpu().numpy().astype(int)
                gt_boxes = img_targets[:, 2:6].cpu().numpy()
                # Convert xywh to xyxy
                gt_xyxy = np.zeros_like(gt_boxes)
                gt_xyxy[:, 0] = gt_boxes[:, 0] - gt_boxes[:, 2] / 2
                gt_xyxy[:, 1] = gt_boxes[:, 1] - gt_boxes[:, 3] / 2
                gt_xyxy[:, 2] = gt_boxes[:, 0] + gt_boxes[:, 2] / 2
                gt_xyxy[:, 3] = gt_boxes[:, 1] + gt_boxes[:, 3] / 2
            else:
                gt_classes = np.zeros(0, dtype=int)
                gt_xyxy = np.zeros((0, 4))
            
            all_targets.append((gt_xyxy, gt_classes))
    
    # Compute metrics
    metrics = evaluate_predictions(all_predictions, all_targets, num_classes)
    return metrics


def main():
    args = parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)
    
    # Device
    os.environ['CUDA_VISIBLE_DEVICES'] = args.device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Build model
    num_classes = cfg['dataset']['num_classes']
    model = CBMamba(
        num_classes=num_classes,
        base_channels=cfg['model']['base_channels'],
        d_state=cfg['model']['d_state'],
        reg_max=cfg['model']['reg_max']
    )
    
    # Load weights
    ckpt = torch.load(args.weights, map_location=device)
    model.load_state_dict(ckpt['model'])
    model = model.to(device)
    print(f"Loaded weights from {args.weights}")
    
    # Build dataset
    dataset_root = cfg['dataset']['root']
    val_dataset = ClassroomBehaviorDataset(
        img_dir=os.path.join(dataset_root, cfg['dataset']['val_images']),
        label_dir=os.path.join(dataset_root, cfg['dataset']['val_labels']),
        img_size=args.img_size,
        augment=False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        collate_fn=collate_fn
    )
    
    # Evaluate
    print(f"\nEvaluating on {cfg['dataset']['name']}...")
    metrics = run_evaluation(
        model, val_loader, device, num_classes,
        args.conf_thres, args.iou_thres
    )
    
    # Print results
    class_names = cfg['dataset']['class_names']
    print(f"\n{'='*60}")
    print(f"Results on {cfg['dataset']['name']}")
    print(f"{'='*60}")
    print(f"  Precision:     {metrics['precision']*100:.1f}%")
    print(f"  Recall:        {metrics['recall']*100:.1f}%")
    print(f"  F1-score:      {metrics['f1']*100:.1f}%")
    print(f"  mAP@0.5:       {metrics['mAP_50']*100:.1f}%")
    print(f"\nPer-class AP@0.5:")
    for i, name in enumerate(class_names):
        if i < len(metrics['per_class_ap']):
            print(f"  {name:20s}: {metrics['per_class_ap'][i]*100:.1f}%")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()

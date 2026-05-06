"""
Inference script for CB-Mamba.

Runs detection on images/video and saves visualization results.

Usage:
    python detect.py --weights runs/train/cbmamba_scb/best.pt --source path/to/images --img-size 640
"""

import os
import cv2
import yaml
import argparse
import numpy as np
from pathlib import Path

import torch
import torch.nn.functional as F

from models import CBMamba


# Color palette for visualization
COLORS = [
    (255, 56, 56),    # Red
    (255, 157, 151),  # Pink
    (255, 178, 29),   # Orange
    (207, 210, 49),   # Yellow
    (72, 249, 10),    # Green
    (146, 204, 23),   # Light green
    (26, 147, 52),    # Dark green
    (0, 212, 187),    # Cyan
    (44, 153, 168),   # Teal
    (0, 194, 255),    # Light blue
    (52, 69, 147),    # Blue
    (100, 115, 255),  # Purple
    (0, 24, 236),     # Dark blue
    (132, 56, 255),   # Violet
    (82, 0, 133),     # Dark purple
]


def parse_args():
    parser = argparse.ArgumentParser(description='CB-Mamba Detection')
    parser.add_argument('--weights', type=str, required=True, help='Model weights path')
    parser.add_argument('--source', type=str, required=True, help='Image source (file/dir)')
    parser.add_argument('--img-size', type=int, default=640, help='Input image size')
    parser.add_argument('--conf-thres', type=float, default=0.25, help='Confidence threshold')
    parser.add_argument('--iou-thres', type=float, default=0.45, help='NMS IoU threshold')
    parser.add_argument('--output', type=str, default='runs/detect', help='Output directory')
    parser.add_argument('--device', type=str, default='0', help='CUDA device')
    return parser.parse_args()


def letterbox(img, new_shape=640):
    """Resize image with letterboxing."""
    h, w = img.shape[:2]
    scale = min(new_shape / h, new_shape / w)
    new_h, new_w = int(h * scale), int(w * scale)
    
    img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    
    pad_h = new_shape - new_h
    pad_w = new_shape - new_w
    top, left = pad_h // 2, pad_w // 2
    
    img = cv2.copyMakeBorder(
        img, top, pad_h - top, left, pad_w - left,
        cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    
    return img, scale, (top, left)


def nms(boxes, scores, iou_threshold):
    """Non-Maximum Suppression."""
    if len(boxes) == 0:
        return []
    
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    
    order = scores.argsort()[::-1]
    keep = []
    
    while len(order) > 0:
        i = order[0]
        keep.append(i)
        
        if len(order) == 1:
            break
        
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        
        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]
    
    return keep


def draw_detections(img, boxes, scores, classes, class_names):
    """Draw bounding boxes and labels on image."""
    for box, score, cls in zip(boxes, scores, classes):
        x1, y1, x2, y2 = box.astype(int)
        color = COLORS[cls % len(COLORS)]
        
        # Draw box
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        
        # Draw label
        label = f'{class_names[cls]} {score:.2f}'
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw, y1), color, -1)
        cv2.putText(img, label, (x1, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    return img


@torch.no_grad()
def detect(model, img_path, img_size, conf_thres, iou_thres, device, class_names):
    """Run detection on a single image."""
    # Load image
    img0 = cv2.imread(img_path)
    if img0 is None:
        print(f"Error loading {img_path}")
        return None, []
    
    # Preprocess
    img, scale, (pad_top, pad_left) = letterbox(img0, img_size)
    img_tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
    img_tensor = img_tensor.unsqueeze(0).to(device)
    
    # Forward pass
    cls_outputs, reg_outputs = model(img_tensor)
    
    # Decode predictions
    all_boxes = []
    all_scores = []
    all_classes = []
    
    for cls_out, reg_out in zip(cls_outputs, reg_outputs):
        cls_map = torch.sigmoid(cls_out[0])  # (K, H, W)
        K, H, W = cls_map.shape
        
        max_cls, max_idx = cls_map.max(dim=0)
        mask = max_cls > conf_thres
        
        if mask.sum() > 0:
            scores = max_cls[mask].cpu().numpy()
            classes = max_idx[mask].cpu().numpy()
            
            ys, xs = torch.where(mask)
            
            # Convert grid coordinates to pixel coordinates
            stride_h = img_size / H
            stride_w = img_size / W
            
            boxes = np.stack([
                (xs.cpu().numpy() - 0.5) * stride_w,
                (ys.cpu().numpy() - 0.5) * stride_h,
                (xs.cpu().numpy() + 0.5) * stride_w,
                (ys.cpu().numpy() + 0.5) * stride_h,
            ], axis=1)
            
            all_boxes.append(boxes)
            all_scores.append(scores)
            all_classes.append(classes)
    
    if not all_boxes:
        return img0, []
    
    boxes = np.concatenate(all_boxes)
    scores = np.concatenate(all_scores)
    classes = np.concatenate(all_classes)
    
    # NMS
    keep = nms(boxes, scores, iou_thres)
    boxes = boxes[keep]
    scores = scores[keep]
    classes = classes[keep]
    
    # Rescale boxes to original image
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_left) / scale
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_top) / scale
    
    # Clip to image bounds
    h0, w0 = img0.shape[:2]
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w0)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h0)
    
    # Draw detections
    result_img = draw_detections(img0.copy(), boxes, scores, classes, class_names)
    
    detections = list(zip(boxes, scores, classes))
    return result_img, detections


def main():
    args = parse_args()
    
    # Device
    os.environ['CUDA_VISIBLE_DEVICES'] = args.device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model
    ckpt = torch.load(args.weights, map_location=device)
    cfg = ckpt.get('config', {})
    
    num_classes = cfg.get('dataset', {}).get('num_classes', 6)
    class_names = cfg.get('dataset', {}).get('class_names', [f'class_{i}' for i in range(num_classes)])
    
    model = CBMamba(
        num_classes=num_classes,
        base_channels=cfg.get('model', {}).get('base_channels', 48),
        d_state=cfg.get('model', {}).get('d_state', 16),
        reg_max=cfg.get('model', {}).get('reg_max', 16)
    )
    model.load_state_dict(ckpt['model'])
    model = model.to(device)
    model.eval()
    print(f"Loaded CB-Mamba ({model.get_param_count():.1f}M params)")
    
    # Output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get image files
    source = Path(args.source)
    if source.is_file():
        img_files = [str(source)]
    else:
        img_files = sorted([
            str(p) for p in source.iterdir()
            if p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp')
        ])
    
    print(f"Processing {len(img_files)} images...")
    
    for img_path in img_files:
        result_img, detections = detect(
            model, img_path, args.img_size,
            args.conf_thres, args.iou_thres, device, class_names
        )
        
        if result_img is not None:
            out_path = output_dir / Path(img_path).name
            cv2.imwrite(str(out_path), result_img)
            print(f"  {Path(img_path).name}: {len(detections)} detections -> {out_path}")
    
    print(f"\nResults saved to {output_dir}")


if __name__ == '__main__':
    main()

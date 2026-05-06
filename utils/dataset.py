"""
Dataset utilities for classroom behavior detection.

Supports YOLO-format annotations (class x_center y_center width height)
with data augmentation including Mosaic, MixUp, and standard transforms.
"""

import os
import cv2
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path


class ClassroomBehaviorDataset(Dataset):
    """Dataset for student classroom behavior detection.
    
    Expects YOLO-format directory structure:
        images/train/*.jpg
        labels/train/*.txt  (class x_center y_center width height)
    """
    
    def __init__(self, img_dir, label_dir, img_size=640, augment=True, aug_cfg=None):
        """
        Args:
            img_dir: Path to image directory
            label_dir: Path to label directory
            img_size: Target image size
            augment: Whether to apply augmentation
            aug_cfg: Augmentation configuration dict
        """
        self.img_size = img_size
        self.augment = augment
        self.aug_cfg = aug_cfg or {}
        
        # Collect image files
        self.img_files = sorted([
            os.path.join(img_dir, f) for f in os.listdir(img_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
        ])
        
        # Corresponding label files
        self.label_files = [
            os.path.join(label_dir, Path(f).stem + '.txt')
            for f in [os.path.basename(p) for p in self.img_files]
        ]
        
        print(f"Loaded {len(self.img_files)} images from {img_dir}")
    
    def __len__(self):
        return len(self.img_files)
    
    def __getitem__(self, idx):
        # Load image
        img = cv2.imread(self.img_files[idx])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h0, w0 = img.shape[:2]
        
        # Load labels
        labels = self._load_labels(self.label_files[idx])
        
        # Apply augmentation
        if self.augment:
            img, labels = self._augment(img, labels)
        
        # Resize to target size
        img, labels = self._resize(img, labels, self.img_size)
        
        # Normalize and convert to tensor
        img = img.astype(np.float32) / 255.0
        img = torch.from_numpy(img).permute(2, 0, 1)  # (3, H, W)
        
        # Labels: (N, 5) -> [class, x_center, y_center, width, height]
        if len(labels) > 0:
            labels = torch.from_numpy(labels).float()
        else:
            labels = torch.zeros((0, 5), dtype=torch.float32)
        
        return img, labels, self.img_files[idx]
    
    def _load_labels(self, label_path):
        """Load YOLO-format labels from text file."""
        if not os.path.exists(label_path):
            return np.zeros((0, 5), dtype=np.float32)
        
        with open(label_path, 'r') as f:
            lines = f.readlines()
        
        labels = []
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 5:
                cls = int(parts[0])
                xc, yc, w, h = [float(x) for x in parts[1:5]]
                labels.append([cls, xc, yc, w, h])
        
        return np.array(labels, dtype=np.float32) if labels else np.zeros((0, 5), dtype=np.float32)
    
    def _resize(self, img, labels, target_size):
        """Resize image with letterboxing."""
        h, w = img.shape[:2]
        scale = min(target_size / h, target_size / w)
        new_h, new_w = int(h * scale), int(w * scale)
        
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        # Pad to target size
        pad_h = target_size - new_h
        pad_w = target_size - new_w
        top = pad_h // 2
        left = pad_w // 2
        
        img = cv2.copyMakeBorder(
            img, top, pad_h - top, left, pad_w - left,
            cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        
        # Adjust labels for padding
        if len(labels) > 0:
            labels[:, 1] = (labels[:, 1] * new_w + left) / target_size  # x_center
            labels[:, 2] = (labels[:, 2] * new_h + top) / target_size   # y_center
            labels[:, 3] = labels[:, 3] * new_w / target_size            # width
            labels[:, 4] = labels[:, 4] * new_h / target_size            # height
        
        return img, labels
    
    def _augment(self, img, labels):
        """Apply data augmentation."""
        h, w = img.shape[:2]
        
        # Random horizontal flip
        if random.random() < self.aug_cfg.get('random_flip', 0.5):
            img = np.fliplr(img).copy()
            if len(labels) > 0:
                labels[:, 1] = 1.0 - labels[:, 1]
        
        # HSV augmentation
        hsv_h = self.aug_cfg.get('hsv_h', 0.015)
        hsv_s = self.aug_cfg.get('hsv_s', 0.7)
        hsv_v = self.aug_cfg.get('hsv_v', 0.4)
        
        if hsv_h or hsv_s or hsv_v:
            r = np.random.uniform(-1, 1, 3) * [hsv_h, hsv_s, hsv_v] + 1
            hue, sat, val = cv2.split(cv2.cvtColor(img, cv2.COLOR_RGB2HSV))
            
            x = np.arange(0, 256, dtype=np.float32)
            lut_hue = ((x * r[0]) % 180).astype(np.uint8)
            lut_sat = np.clip(x * r[1], 0, 255).astype(np.uint8)
            lut_val = np.clip(x * r[2], 0, 255).astype(np.uint8)
            
            img_hsv = cv2.merge([
                cv2.LUT(hue, lut_hue),
                cv2.LUT(sat, lut_sat),
                cv2.LUT(val, lut_val)
            ])
            img = cv2.cvtColor(img_hsv, cv2.COLOR_HSV2RGB)
        
        return img, labels
    
    def get_class_counts(self):
        """Count instances per class for CAWL loss initialization."""
        counts = {}
        for label_file in self.label_files:
            labels = self._load_labels(label_file)
            for label in labels:
                cls = int(label[0])
                counts[cls] = counts.get(cls, 0) + 1
        return counts


def collate_fn(batch):
    """Custom collate function for variable-size labels."""
    imgs, labels, paths = zip(*batch)
    
    imgs = torch.stack(imgs, 0)
    
    # Add batch index to labels
    for i, label in enumerate(labels):
        if len(label) > 0:
            batch_idx = torch.full((label.shape[0], 1), i, dtype=torch.float32)
            labels_list = list(labels)
            labels_list[i] = torch.cat([batch_idx, label], dim=1)
            labels = tuple(labels_list)
    
    labels = torch.cat([l for l in labels if len(l) > 0], dim=0) if any(len(l) > 0 for l in labels) else torch.zeros((0, 6))
    
    return imgs, labels, paths

"""
Real-Time People Counting System
Project 1 - Object Tracking

Combines techniques from lec07_code:
- Kalman Filter for trajectory prediction
- KLT for feature tracking
- Person Detector (HOG or YOLO)
- Virtual counting line
"""

import cv2
import numpy as np
import argparse
from pathlib import Path
from collections import defaultdict, deque
from scipy.optimize import linear_sum_assignment
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict
from enum import Enum

# Optional PyTorch imports for MDNet
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision import transforms
    from PIL import Image
    PYTORCH_AVAILABLE = True
except ImportError:
    PYTORCH_AVAILABLE = False
    print("PyTorch not available. MDNet tracking will be disabled.")

import time


class KLTFeatureTracker:
    """
    KLT Feature Tracker adapted from lec07_code/ClassicalFeatures/klt_demo.py
    For precise feature tracking within each bounding box
    """
    def __init__(self, max_corners=20, quality_level=0.3, min_distance=7):
        self.feature_params = dict(
            maxCorners=max_corners,
            qualityLevel=quality_level,
            minDistance=min_distance,
            blockSize=7
        )
        
        self.lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )
        
        self.prev_gray = None
        self.prev_points = None
        self.track_len = 10
        self.tracks = []
        
    def init_tracking(self, frame, bbox):
        """Initialize KLT tracking within bounding box"""
        x, y, w, h = bbox
        roi = frame[y:y+h, x:x+w]
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi
        
        # Detect features in ROI
        points = cv2.goodFeaturesToTrack(gray_roi, mask=None, **self.feature_params)
        if points is not None:
            # Convert to global coordinates
            points[:, :, 0] += x
            points[:, :, 1] += y
            self.prev_points = points
            self.prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
            self.tracks = [[(p[0][0], p[0][1])] for p in points]
            return True
        return False
    
    def update(self, frame):
        """Update KLT tracking"""
        if self.prev_points is None or len(self.prev_points) == 0:
            return None, []
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
        
        # Calculate optical flow
        next_points, status, error = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray, self.prev_points, None, **self.lk_params
        )
        
        # Filter good points
        good_new = next_points[status == 1]
        good_old = self.prev_points[status == 1]
        
        # Update tracks
        new_tracks = []
        for i, (new_point, old_point) in enumerate(zip(good_new, good_old)):
            track_idx = np.where(status == 1)[0][i]
            if track_idx < len(self.tracks):
                track = self.tracks[track_idx]
                track.append((new_point[0], new_point[1]))
                if len(track) > self.track_len:
                    track.pop(0)
                new_tracks.append(track)
        
        self.tracks = new_tracks
        self.prev_points = good_new.reshape(-1, 1, 2) if len(good_new) > 0 else None
        self.prev_gray = gray.copy()
        
        # Return center of mass of tracked points
        if len(good_new) > 0:
            center_x = np.mean(good_new[:, 0])
            center_y = np.mean(good_new[:, 1])
            return (int(center_x), int(center_y)), self.tracks
        
        return None, []


class MeanShiftRecovery:
    """
    MeanShift Recovery System adapted from lec07_code/ClassicalFeatures/meanshift_demo.py
    To recover lost tracks using color histograms
    """
    def __init__(self, hist_bins=16):
        self.hist_bins = hist_bins
        self.term_crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 1)
        self.roi_hist = None
        self.initialized = False
        
    def init_histogram(self, frame, bbox):
        """Initialize color histogram from bounding box"""
        x, y, w, h = bbox
        roi = frame[y:y+h, x:x+w]
        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        # Create mask to ignore very dark/light regions
        mask = cv2.inRange(hsv_roi, np.array((0., 60., 32.)), np.array((180., 255., 255.)))
        
        # Compute histogram in HSV space (Hue channel)
        self.roi_hist = cv2.calcHist([hsv_roi], [0], mask, [self.hist_bins], [0, 180])
        cv2.normalize(self.roi_hist, self.roi_hist, 0, 255, cv2.NORM_MINMAX)
        self.initialized = True
        
    def search_object(self, frame, search_window):
        """Search for object using MeanShift in given window"""
        if not self.initialized:
            return None
            
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Back-project histogram
        dst = cv2.calcBackProject([hsv], [0], self.roi_hist, [0, 180], 1)
        
        # Apply MeanShift
        ret, track_window = cv2.meanShift(dst, search_window, self.term_crit)
        
        return track_window if ret > 0 else None


class KalmanTracker2D:
    """
    Simplified Kalman Filter for 2D person tracking
    Based on lec07_code/ClassicalBayes/kalman_demo.py
    """
    def __init__(self, dt=1.0, process_noise=1e-2, measurement_noise=1e-1):
        self.dt = dt
        self.kf = cv2.KalmanFilter(4, 2, 0)
        
        # State transition matrix (Constant Velocity model)
        self.kf.transitionMatrix = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=np.float32)
        
        # Measurement matrix (observe only position)
        self.kf.measurementMatrix = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=np.float32)
        
        # Noise covariances
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * process_noise
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * measurement_noise
        self.kf.errorCovPost = np.eye(4, dtype=np.float32) * 1.0
        
        self.initialized = False
        
    def init(self, x, y):
        """Initialize with first measurement"""
        self.kf.statePre = np.array([[x], [y], [0], [0]], dtype=np.float32)
        self.kf.statePost = np.array([[x], [y], [0], [0]], dtype=np.float32)
        self.initialized = True
        
    def predict(self):
        """Predict next state"""
        if not self.initialized:
            return None
        predicted = self.kf.predict()
        return np.array([predicted[0, 0], predicted[1, 0]])
        
    def correct(self, x, y):
        """Update with measurement"""
        measurement = np.array([[x], [y]], dtype=np.float32)
        corrected = self.kf.correct(measurement)
        return np.array([corrected[0, 0], corrected[1, 0]])


class MDNet(nn.Module):
    """MDNet architecture with shared conv layers and domain-specific FC layers"""
    
    def __init__(self, num_domains=1):
        if not PYTORCH_AVAILABLE:
            raise ImportError("PyTorch is required for MDNet")
            
        super(MDNet, self).__init__()
        self.num_domains = num_domains
        
        # Set device (GPU if available)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"MDNet using device: {self.device}")
        
        # Shared convolutional layers
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 96, kernel_size=7, stride=2),
            nn.ReLU(inplace=True),
            nn.LocalResponseNorm(size=2, alpha=1e-4, beta=0.75),
            nn.MaxPool2d(kernel_size=3, stride=2)
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(96, 256, kernel_size=5, stride=2),
            nn.ReLU(inplace=True),
            nn.LocalResponseNorm(size=2, alpha=1e-4, beta=0.75),
            nn.MaxPool2d(kernel_size=3, stride=2)
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, stride=1),
            nn.ReLU(inplace=True)
        )
        
        # Domain-specific FC layers
        self.fc4 = nn.ModuleList([nn.Linear(512 * 3 * 3, 512) for _ in range(num_domains)])
        self.fc5 = nn.ModuleList([nn.Linear(512, 512) for _ in range(num_domains)])
        
        # Classification layer
        self.fc6 = nn.Linear(512, 2)
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x, domain_idx=0):
        # Shared conv layers
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # Domain-specific FC layers
        x = F.relu(self.fc4[domain_idx](x))
        x = F.dropout(x, p=0.5, training=self.training)
        
        x = F.relu(self.fc5[domain_idx](x))
        x = F.dropout(x, p=0.5, training=self.training)
        
        # Classification
        x = self.fc6(x)
        return x


class MDNetTracker:
    """MDNet-based single object tracker"""
    
    def __init__(self):
        if not PYTORCH_AVAILABLE:
            print("MDNet disabled: PyTorch not available")
            self.initialized = False
            return
            
        try:
            self.model = MDNet(num_domains=1)
            self.device = self.model.device  # Get device from MDNet
            self.model = self.model.to(self.device)  # Move model to GPU
            self.model.eval()
            
            # Tracking parameters
            self.sample_size = 32  # Reduced for real-time performance
            self.trans_f = 0.6
            self.scale_f = 1.05
            self.update_interval = 15
            self.lr = 0.0001
            
            # Image preprocessing
            self.img_size = 107
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((self.img_size, self.img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                   std=[0.229, 0.224, 0.225])
            ])
            
            self.initialized = False
            self.frame_idx = 0
            
        except Exception as e:
            print(f"MDNet initialization failed: {e}")
            self.initialized = False
    
    def init(self, frame, bbox):
        """Initialize tracker with first detection"""
        if not PYTORCH_AVAILABLE or not hasattr(self, 'model'):
            return False
            
        try:
            self.target_bbox = bbox
            self.image_size = frame.shape[:2]
            
            # Sample positive and negative examples
            pos_samples = self._sample_patches(frame, bbox, n_samples=15, trans_f=0.1, scale_f=1.0)
            neg_samples = self._sample_patches(frame, bbox, n_samples=30, trans_f=1.5, scale_f=1.0)
            
            if pos_samples and neg_samples:
                self._train_initial(pos_samples, neg_samples)
                self.initialized = True
                self.frame_idx = 0
                return True
            
        except Exception as e:
            print(f"MDNet init error: {e}")
            
        self.initialized = False
        return False
    
    def update(self, frame, predicted_bbox):
        """Update tracker with new frame"""
        if not self.initialized:
            return predicted_bbox
        
        try:
            self.frame_idx += 1
            
            # Sample candidates around predicted location
            candidates = self._sample_patches(frame, predicted_bbox, 
                                            n_samples=self.sample_size,
                                            trans_f=self.trans_f, 
                                            scale_f=self.scale_f)
            
            if not candidates:
                return predicted_bbox
            
            # Evaluate candidates
            with torch.no_grad():
                candidate_tensor = torch.stack([self.transform(c) for c in candidates])
                candidate_tensor = candidate_tensor.to(self.device)  # Move to GPU
                scores = F.softmax(self.model(candidate_tensor), dim=1)[:, 1]
            
            # Select best candidate
            best_idx = torch.argmax(scores)
            best_score = scores[best_idx].item()
            
            # Update if confidence is high enough
            if best_score > 0.3:
                self.target_bbox = self._get_bbox_from_sample_idx(best_idx, predicted_bbox)
                
                # Online update occasionally
                if self.frame_idx % self.update_interval == 0 and best_score > 0.5:
                    self._update_online(frame, self.target_bbox)
                
                return self.target_bbox
            
        except Exception as e:
            print(f"MDNet update error: {e}")
        
        return predicted_bbox
    
    def _sample_patches(self, image, bbox, n_samples, trans_f, scale_f):
        """Sample patches around bounding box"""
        x, y, w, h = bbox
        patches = []
        
        for _ in range(n_samples):
            try:
                # Sample translation and scale
                dx = np.random.uniform(-trans_f * w, trans_f * w)
                dy = np.random.uniform(-trans_f * h, trans_f * h)
                scale = np.random.uniform(1.0 / scale_f, scale_f)
                
                # Compute new bbox
                new_w = max(10, w * scale)
                new_h = max(10, h * scale)
                new_x = x + dx
                new_y = y + dy
                
                # Extract patch
                patch = self._crop_patch(image, [new_x, new_y, new_w, new_h])
                if patch is not None and patch.size > 0:
                    patches.append(patch)
                    
            except Exception:
                continue
        
        return patches
    
    def _crop_patch(self, image, bbox):
        """Crop patch from image given bbox"""
        x, y, w, h = [int(v) for v in bbox]
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(image.shape[1], x + w)
        y2 = min(image.shape[0], y + h)
        
        if x2 <= x1 or y2 <= y1:
            return None
        
        patch = image[y1:y2, x1:x2]
        if patch.size == 0:
            return None
        
        return patch
    
    def _train_initial(self, pos_samples, neg_samples):
        """Initial training with positive and negative samples"""
        try:
            pos_tensor = torch.stack([self.transform(p) for p in pos_samples])
            neg_tensor = torch.stack([self.transform(n) for n in neg_samples])
            
            X = torch.cat([pos_tensor, neg_tensor]).to(self.device)  # Move to GPU
            y = torch.cat([torch.ones(len(pos_samples)), 
                          torch.zeros(len(neg_samples))]).long().to(self.device)  # Move to GPU
            
            self.model.train()
            optimizer = torch.optim.SGD(self.model.parameters(), lr=self.lr, 
                                       momentum=0.9, weight_decay=0.0005)
            criterion = nn.CrossEntropyLoss()
            
            # Quick training (5 epochs for real-time performance)
            for epoch in range(5):
                optimizer.zero_grad()
                outputs = self.model(X)
                loss = criterion(outputs, y)
                loss.backward()
                optimizer.step()
            
            self.model.eval()
            
        except Exception as e:
            print(f"MDNet training error: {e}")
    
    def _update_online(self, image, bbox):
        """Online adaptation during tracking"""
        try:
            pos_samples = self._sample_patches(image, bbox, n_samples=8,
                                              trans_f=0.1, scale_f=1.0)
            
            if not pos_samples:
                return
            
            pos_tensor = torch.stack([self.transform(p) for p in pos_samples])
            pos_tensor = pos_tensor.to(self.device)  # Move to GPU
            
            self.model.train()
            optimizer = torch.optim.SGD(self.model.fc6.parameters(), 
                                       lr=self.lr * 0.1, momentum=0.9)
            criterion = nn.CrossEntropyLoss()
            
            # Quick update (2 iterations)
            for _ in range(2):
                optimizer.zero_grad()
                outputs = self.model(pos_tensor)
                labels = torch.ones(len(pos_samples)).long().to(self.device)  # Move labels to GPU
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
            
            self.model.eval()
            
        except Exception as e:
            print(f"MDNet online update error: {e}")
    
    def _get_bbox_from_sample_idx(self, idx, center_bbox):
        """Get bbox corresponding to sample index (simplified)"""
        # In a full implementation, you'd store all sampled bboxes
        # For now, return the center bbox with small random perturbation
        x, y, w, h = center_bbox
        dx = np.random.uniform(-0.1 * w, 0.1 * w)
        dy = np.random.uniform(-0.1 * h, 0.1 * h)
        return [x + dx, y + dy, w, h]


class PersonTrack:
    """
    Class to maintain information about a person being tracked
    """
    def __init__(self, track_id, bbox, frame_id, use_klt=False, use_meanshift_recovery=False, use_mdnet=False):
        self.id = track_id
        self.bbox = bbox  # (x, y, w, h)
        self.center = self._get_center(bbox)
        self.kalman = KalmanTracker2D(dt=1.0, process_noise=5e-2, measurement_noise=1e-1)
        self.kalman.init(self.center[0], self.center[1])
        
        # Trajectory history
        self.trajectory = deque(maxlen=30)
        self.trajectory.append(self.center)
        
        # Track state
        self.frames_since_update = 0
        self.total_frames = 1
        self.first_frame = frame_id
        self.last_frame = frame_id
        
        # Counting state
        self.counted = False
        self.direction = None  # 'up' or 'down'
        
        # New tracking methods
        self.use_klt = use_klt
        self.use_meanshift_recovery = use_meanshift_recovery
        
        # KLT Feature Tracker (for precise tracking within bbox)
        self.klt_tracker = KLTFeatureTracker() if use_klt else None
        self.klt_initialized = False
        self.klt_tracks = []
        
        # MeanShift Recovery (for lost track recovery)
        self.meanshift_recovery = MeanShiftRecovery() if use_meanshift_recovery else None
        self.meanshift_initialized = False
        
        # MDNet Tracker (deep learning tracker)
        self.use_mdnet = use_mdnet and PYTORCH_AVAILABLE
        self.mdnet_tracker = MDNetTracker() if self.use_mdnet else None
        
    def _get_center(self, bbox):
        """Get center point of bounding box"""
        x, y, w, h = bbox
        return (int(x + w/2), int(y + h/2))
    
    def predict(self):
        """Predict next position using Kalman filter"""
        pred = self.kalman.predict()
        if pred is not None:
            return tuple(pred.astype(int))
        return self.center
    
    def update(self, bbox, frame_id, frame=None):
        """Update track with new detection"""
        self.bbox = bbox
        self.center = self._get_center(bbox)
        
        # Update Kalman filter
        corrected = self.kalman.correct(self.center[0], self.center[1])
        self.center = tuple(corrected.astype(int))
        
        # Initialize KLT if enabled and frame is provided
        if self.use_klt and frame is not None and not self.klt_initialized:
            if self.klt_tracker.init_tracking(frame, bbox):
                self.klt_initialized = True
        
        # Initialize MeanShift histogram for recovery if enabled
        if self.use_meanshift_recovery and frame is not None and not self.meanshift_initialized:
            self.meanshift_recovery.init_histogram(frame, bbox)
            self.meanshift_initialized = True
        
        # Update trajectory
        self.trajectory.append(self.center)
        
        # Update state
        self.frames_since_update = 0
        self.total_frames += 1
        self.last_frame = frame_id
        
    def mark_missed(self, frame=None):
        """Mark that this track was not matched in current frame"""
        self.frames_since_update += 1
        
        # Try KLT tracking if available and frame provided
        klt_center = None
        if self.use_klt and self.klt_initialized and frame is not None:
            klt_center, self.klt_tracks = self.klt_tracker.update(frame)
            if klt_center is not None:
                # Update center with KLT result
                self.center = klt_center
                # Also update Kalman with KLT measurement
                corrected = self.kalman.correct(klt_center[0], klt_center[1])
                self.center = tuple(corrected.astype(int))
        
        # If KLT failed, use Kalman prediction
        if klt_center is None:
            pred = self.predict()
            if pred is not None:
                self.center = pred
        
        # MDNet refinement (if enabled)
        if self.use_mdnet and self.mdnet_tracker:
            # Convert center to bbox for MDNet
            w, h = 60, 120  # Typical person dimensions
            mdnet_bbox = [self.center[0] - w//2, self.center[1] - h//2, w, h]
            
            if not self.mdnet_tracker.initialized:
                self.mdnet_tracker.init(frame, mdnet_bbox)
            else:
                refined_bbox = self.mdnet_tracker.update(frame, mdnet_bbox)
                # Update center from refined bbox
                refined_center = (int(refined_bbox[0] + refined_bbox[2]//2),
                                int(refined_bbox[1] + refined_bbox[3]//2))
                self.center = refined_center
        
        # Add position to trajectory
        self.trajectory.append(self.center)
    
    def attempt_recovery(self, frame):
        """Attempt to recover lost track using MeanShift"""
        if not self.use_meanshift_recovery or not self.meanshift_initialized:
            return None
        
        # Create search window around last known position
        x, y, w, h = self.bbox
        search_margin = 50  # pixels
        search_x = max(0, x - search_margin)
        search_y = max(0, y - search_margin) 
        search_w = w + 2 * search_margin
        search_h = h + 2 * search_margin
        
        # Ensure search window is within frame bounds
        frame_h, frame_w = frame.shape[:2]
        search_w = min(search_w, frame_w - search_x)
        search_h = min(search_h, frame_h - search_y)
        
        search_window = (search_x, search_y, search_w, search_h)
        
        # Try MeanShift recovery
        recovered_bbox = self.meanshift_recovery.search_object(frame, search_window)
        
        return recovered_bbox


class PeopleCounter:
    """
    Main people counting system
    """
    def __init__(self, 
                 counting_line_y=None,
                 min_track_length=10,
                 max_frames_skip=15,
                 iou_threshold=0.3,
                 detector_type='hog',
                 use_hungarian=False,
                 use_klt=False,
                 use_meanshift_recovery=False,
                 use_mdnet=False):
        """
        Args:
            counting_line_y: Y position of the counting line (None = center)
            min_track_length: Minimum frames to count
            max_frames_skip: Maximum frames without detection before deleting track
            iou_threshold: IoU threshold to associate detections
            detector_type: 'hog' or 'yolo' (yolo requires: pip install ultralytics)
            use_hungarian: If True, use Hungarian algorithm for matching (requires scipy)
            use_klt: If True, use KLT for internal feature tracking
            use_meanshift_recovery: If True, use MeanShift to recover lost tracks
            use_mdnet: If True, use MDNet for deep learning tracking
        """
        self.counting_line_y = counting_line_y
        self.min_track_length = min_track_length
        self.max_frames_skip = max_frames_skip
        self.iou_threshold = iou_threshold
        self.use_hungarian = use_hungarian
        self.use_klt = use_klt
        self.use_meanshift_recovery = use_meanshift_recovery
        self.use_mdnet = use_mdnet
        
        # Initialize detector
        self.detector_type = detector_type
        if detector_type == 'hog':
            self.detector = cv2.HOGDescriptor()
            self.detector.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        elif detector_type == 'yolo':
            try:
                from ultralytics import YOLO
                self.detector = YOLO('yolov8n.pt')  # nano model (fastest)
                print("YOLO v8 detector loaded successfully")
            except ImportError:
                raise ImportError(
                    "YOLO detector requires 'ultralytics' package.\n"
                    "Install with: pip install ultralytics"
                )
        else:
            raise ValueError(f"Detector type '{detector_type}' not supported")
        
        # Tracking state
        self.tracks = {}  # track_id -> PersonTrack
        self.next_track_id = 1
        self.frame_id = 0
        
        # Counting statistics
        self.count_up = 0
        self.count_down = 0
        
        # Colors for visualization
        self.colors = {}
        
    def _detect_people(self, frame):
        """
        Detect people in frame
        
        Returns:
            List of bounding boxes [(x, y, w, h), ...]
        """
        if self.detector_type == 'hog':
            # HOG detector
            boxes, weights = self.detector.detectMultiScale(
                frame, 
                winStride=(8, 8),
                padding=(4, 4),
                scale=1.05,
                hitThreshold=0.5
            )
            
            # Apply Non-Maximum Suppression
            boxes = self._non_max_suppression(boxes, weights)
            
        elif self.detector_type == 'yolo':
            # YOLO v8 detector
            results = self.detector(frame, classes=[0], verbose=False)  # class 0 = person
            boxes = []
            
            for r in results:
                for box in r.boxes:
                    # Get coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = box.conf[0].cpu().numpy()
                    
                    # Filter by confidence
                    if confidence > 0.5:  # Confidence threshold
                        # Convert to (x, y, w, h) format
                        x, y = int(x1), int(y1)
                        w, h = int(x2 - x1), int(y2 - y1)
                        boxes.append([x, y, w, h])
            
            return boxes
        
        return boxes.tolist() if len(boxes) > 0 else []
    
    def _non_max_suppression(self, boxes, weights, overlap_thresh=0.3):
        """Apply NMS to remove overlapping boxes"""
        if len(boxes) == 0:
            return np.array([])
        
        # Convert to float
        boxes = boxes.astype(np.float32)
        
        # Get coordinates
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 0] + boxes[:, 2]
        y2 = boxes[:, 1] + boxes[:, 3]
        
        # Compute area
        area = (x2 - x1 + 1) * (y2 - y1 + 1)
        
        # Sort by confidence (weights)
        idxs = np.argsort(weights.flatten())
        
        pick = []
        
        while len(idxs) > 0:
            last = len(idxs) - 1
            i = idxs[last]
            pick.append(i)
            
            # Compute IoU
            xx1 = np.maximum(x1[i], x1[idxs[:last]])
            yy1 = np.maximum(y1[i], y1[idxs[:last]])
            xx2 = np.minimum(x2[i], x2[idxs[:last]])
            yy2 = np.minimum(y2[i], y2[idxs[:last]])
            
            w = np.maximum(0, xx2 - xx1 + 1)
            h = np.maximum(0, yy2 - yy1 + 1)
            
            overlap = (w * h) / area[idxs[:last]]
            
            # Delete overlapping boxes
            idxs = np.delete(idxs, np.concatenate(([last], np.where(overlap > overlap_thresh)[0])))
        
        return boxes[pick].astype(int)
    
    def _compute_iou(self, box1, box2):
        """Compute Intersection over Union between two boxes"""
        x1, y1, w1, h1 = box1
        x2, y2, w2, h2 = box2
        
        # Get intersection
        xi1 = max(x1, x2)
        yi1 = max(y1, y2)
        xi2 = min(x1 + w1, x2 + w2)
        yi2 = min(y1 + h1, y2 + h2)
        
        inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        
        # Get union
        box1_area = w1 * h1
        box2_area = w2 * h2
        union_area = box1_area + box2_area - inter_area
        
        # Compute IoU
        iou = inter_area / union_area if union_area > 0 else 0
        return iou
    
    def _associate_detections(self, detections):
        """
        Associate detections with existing tracks using IoU + Distance
        
        Returns:
            matched: [(track_id, detection_idx), ...]
            unmatched_tracks: [track_id, ...]
            unmatched_detections: [detection_idx, ...]
        """
        if len(self.tracks) == 0:
            return [], [], list(range(len(detections)))
        
        if len(detections) == 0:
            return [], list(self.tracks.keys()), []
        
        # Compute cost matrix (IoU + distance)
        iou_matrix = np.zeros((len(self.tracks), len(detections)))
        dist_matrix = np.zeros((len(self.tracks), len(detections)))
        
        track_ids = list(self.tracks.keys())
        for i, track_id in enumerate(track_ids):
            track = self.tracks[track_id]
            pred_center = track.predict()
            
            # Create predicted bbox (assume same size as last bbox)
            x, y, w, h = track.bbox
            pred_bbox = (pred_center[0] - w//2, pred_center[1] - h//2, w, h)
            
            for j, det_bbox in enumerate(detections):
                # IoU score
                iou_matrix[i, j] = self._compute_iou(pred_bbox, det_bbox)
                
                # Euclidean distance between predicted and detected centers
                det_center_x = det_bbox[0] + det_bbox[2] / 2
                det_center_y = det_bbox[1] + det_bbox[3] / 2
                distance = np.sqrt((pred_center[0] - det_center_x)**2 + 
                                 (pred_center[1] - det_center_y)**2)
                dist_matrix[i, j] = distance
        
        # Normalize distance matrix to [0, 1]
        max_dist = np.max(dist_matrix) if np.max(dist_matrix) > 0 else 1
        dist_matrix_norm = dist_matrix / max_dist
        
        # Combined cost: IoU + weighted distance
        # Higher IoU = lower cost, lower distance = lower cost
        cost_matrix = (1 - iou_matrix) + 0.5 * dist_matrix_norm
        
        # Choose matching algorithm
        if self.use_hungarian:
            matched, unmatched_track_ids, unmatched_detections = self._hungarian_matching(
                cost_matrix, iou_matrix, track_ids
            )
        else:
            matched, unmatched_track_ids, unmatched_detections = self._greedy_matching(
                cost_matrix, iou_matrix, track_ids
            )
        
        return matched, unmatched_track_ids, unmatched_detections
    
    def _greedy_matching(self, cost_matrix, iou_matrix, track_ids):
        """Greedy matching based on lowest cost"""
        matched = []
        unmatched_tracks = list(range(len(track_ids)))
        unmatched_detections = list(range(cost_matrix.shape[1]))
        
        # Match lowest cost first
        while True:
            if len(unmatched_tracks) == 0 or len(unmatched_detections) == 0:
                break
            
            # Find min cost
            i, j = np.unravel_index(
                cost_matrix[np.ix_(unmatched_tracks, unmatched_detections)].argmin(),
                (len(unmatched_tracks), len(unmatched_detections))
            )
            
            track_idx = unmatched_tracks[i]
            det_idx = unmatched_detections[j]
            
            # Check if IoU is above threshold (cost includes more than just IoU)
            if iou_matrix[track_idx, det_idx] >= self.iou_threshold:
                matched.append((track_ids[track_idx], det_idx))
                unmatched_tracks.remove(track_idx)
                unmatched_detections.remove(det_idx)
            else:
                break
        
        # Convert track indices to track IDs
        unmatched_track_ids = [track_ids[i] for i in unmatched_tracks]
        
        return matched, unmatched_track_ids, unmatched_detections
    
    def _hungarian_matching(self, cost_matrix, iou_matrix, track_ids):
        """Hungarian algorithm for optimal matching"""
        try:
            from scipy.optimize import linear_sum_assignment
        except ImportError:
            print("Warning: scipy not installed, falling back to greedy matching")
            print("Install with: pip install scipy")
            return self._greedy_matching(cost_matrix, iou_matrix, track_ids)
        
        # Hungarian algorithm on cost matrix
        row_indices, col_indices = linear_sum_assignment(cost_matrix)
        
        matched = []
        unmatched_tracks = list(range(len(track_ids)))
        unmatched_detections = list(range(cost_matrix.shape[1]))
        
        # Process matches - verify IoU threshold
        for row, col in zip(row_indices, col_indices):
            if iou_matrix[row, col] >= self.iou_threshold:
                matched.append((track_ids[row], col))
                unmatched_tracks.remove(row)
                unmatched_detections.remove(col)
        
        # Convert track indices to track IDs
        unmatched_track_ids = [track_ids[i] for i in unmatched_tracks]
        
        return matched, unmatched_track_ids, unmatched_detections
    
    def _check_line_crossing(self, track):
        """
        Check if track crossed the counting line and update counters
        
        Args:
            track: PersonTrack object
        """
        if track.counted or len(track.trajectory) < 2:
            return
        
        # Get last two positions
        prev_y = track.trajectory[-2][1]
        curr_y = track.trajectory[-1][1]
        
        # Verify that the track has enough history before counting
        # This prevents counting people who appear right at the line
        if track.total_frames < self.min_track_length:
            return
        
        # Calculate how many frames were before the line depending on crossing direction
        frames_before_line = 0
        frames_after_line = 0
        trajectory_list = list(track.trajectory)  # Convert deque to list for slicing
        
        # Determine crossing direction
        crossing_down = prev_y < self.counting_line_y <= curr_y
        crossing_up = prev_y > self.counting_line_y >= curr_y
        
        if not (crossing_down or crossing_up):
            return  # No crossing, exit early
        
        # Count frames before and after the line
        for point in trajectory_list[:-1]:  # Exclude current point
            if crossing_down:  # Crossing downward
                if point[1] < self.counting_line_y:
                    frames_before_line += 1
                else:
                    frames_after_line += 1
            else:  # Crossing upward
                if point[1] > self.counting_line_y:
                    frames_before_line += 1
                else:
                    frames_after_line += 1
        
        # Require at least 2 frames of consistent trajectory (much more permissive)
        # This allows counting even if the person enters the frame near the line
        min_frames_required = 2
        if frames_before_line < min_frames_required:
            return
        
        # Register the crossing
        if crossing_down:
            # Crossed downward
            track.counted = True
            track.direction = 'down'
            self.count_down += 1
            print(f"[DOWN] Person {track.id} counted (total frames: {track.total_frames}, before line: {frames_before_line}, after line: {frames_after_line})")
                
        elif crossing_up:
            # Crossed upward
            track.counted = True
            track.direction = 'up'
            self.count_up += 1
            print(f"[UP] Person {track.id} counted (total frames: {track.total_frames}, before line: {frames_before_line}, after line: {frames_after_line})")
    
    def process_frame(self, frame):
        """
        Process a single frame
        
        Args:
            frame: BGR image
            
        Returns:
            annotated_frame: Frame with tracking visualization
        """
        self.frame_id += 1
        
        # Set counting line if not set
        if self.counting_line_y is None:
            self.counting_line_y = int(frame.shape[0] * 0.4)  # 40% of height
        
        # Detect people
        detections = self._detect_people(frame)
        
        # Associate detections with tracks
        matched, unmatched_tracks, unmatched_detections = self._associate_detections(detections)
        
        # Update matched tracks
        for track_id, det_idx in matched:
            self.tracks[track_id].update(detections[det_idx], self.frame_id, frame)
            self._check_line_crossing(self.tracks[track_id])
        
        # Mark unmatched tracks as missed and try recovery
        recovered_tracks = []
        for track_id in unmatched_tracks:
            track = self.tracks[track_id]
            track.mark_missed(frame)
            
            # Try MeanShift recovery for tracks that have been missing for a few frames
            if (self.use_meanshift_recovery and 
                track.frames_since_update >= 3 and 
                track.frames_since_update <= 8):
                recovered_bbox = track.attempt_recovery(frame)
                if recovered_bbox is not None:
                    # Recovery successful! Update track
                    track.update(recovered_bbox, self.frame_id, frame)
                    track.frames_since_update = 0  # Reset missed frames
                    recovered_tracks.append(track_id)
                    print(f"[RECOVERY] Track {track_id} recovered using MeanShift")
        
        # Remove recovered tracks from unmatched list (conceptually)
        
        # Create new tracks for unmatched detections
        for det_idx in unmatched_detections:
            track_id = self.next_track_id
            self.tracks[track_id] = PersonTrack(
                track_id, 
                detections[det_idx], 
                self.frame_id,
                use_klt=self.use_klt,
                use_meanshift_recovery=self.use_meanshift_recovery,
                use_mdnet=self.use_mdnet
            )
            self.colors[track_id] = tuple(np.random.randint(0, 255, 3).tolist())
            self.next_track_id += 1
        
        # Remove dead tracks
        dead_tracks = []
        for track_id, track in self.tracks.items():
            if track.frames_since_update > self.max_frames_skip:
                dead_tracks.append(track_id)
        
        for track_id in dead_tracks:
            del self.tracks[track_id]
            if track_id in self.colors:
                del self.colors[track_id]
        
        # Visualize
        annotated_frame = self._visualize(frame)
        
        return annotated_frame
    
    def _visualize(self, frame):
        """Draw tracking visualization on frame"""
        vis = frame.copy()
        h, w = vis.shape[:2]
        
        # Draw counting line
        cv2.line(vis, (0, self.counting_line_y), (w, self.counting_line_y), 
                (0, 255, 255), 2)
        cv2.putText(vis, "COUNTING LINE", (10, self.counting_line_y - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # Draw tracks
        for track_id, track in self.tracks.items():
            color = self.colors.get(track_id, (0, 255, 0))
            
            # Draw bounding box
            x, y, w, h = track.bbox
            cv2.rectangle(vis, (x, y), (x + w, y + h), color, 2)
            
            # Draw ID
            label = f"ID: {track_id}"
            if track.counted:
                label += f" [{track.direction.upper()}]"
            cv2.putText(vis, label, (x, y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # Draw trajectory
            if len(track.trajectory) > 1:
                points = np.array(track.trajectory, dtype=np.int32)
                cv2.polylines(vis, [points], False, color, 2)
                
                # Draw center point
                cv2.circle(vis, track.center, 5, color, -1)
            
            # Draw KLT features if available
            if track.use_klt and track.klt_tracks:
                for klt_track in track.klt_tracks:
                    if len(klt_track) > 1:
                        klt_points = np.array(klt_track, dtype=np.int32)
                        cv2.polylines(vis, [klt_points], False, color, 1)
                    # Draw current KLT point
                    if len(klt_track) > 0:
                        pt = klt_track[-1]
                        cv2.circle(vis, (int(pt[0]), int(pt[1])), 2, color, -1)
        
        # Draw statistics
        cv2.rectangle(vis, (10, 10), (300, 120), (0, 0, 0), -1)
        cv2.rectangle(vis, (10, 10), (300, 120), (255, 255, 255), 2)
        
        cv2.putText(vis, f"UP: {self.count_up}", (20, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(vis, f"DOWN: {self.count_down}", (20, 75),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.putText(vis, f"TOTAL: {self.count_up + self.count_down}", (20, 110),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Draw active tracks count
        cv2.putText(vis, f"Active Tracks: {len(self.tracks)}", (w - 250, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return vis


def main():
    parser = argparse.ArgumentParser(description='People Counter System')
    parser.add_argument('--input', type=str, required=True,
                       help='Input video file path (e.g., video.mp4, video.avi)')
    parser.add_argument('--output', type=str, default=None,
                       help='Output video file (optional)')
    parser.add_argument('--line_y', type=int, default=None,
                       help='Y position of counting line (default: center)')
    parser.add_argument('--detector', type=str, default='hog',
                       choices=['hog', 'yolo'],
                       help='Detector type: hog or yolo (default: hog)')
    parser.add_argument('--min_track_length', type=int, default=5,
                       help='Minimum track length to count (default: 5)')
    parser.add_argument('--max_skip', type=int, default=15,
                       help='Max frames to skip before deleting track (default: 15)')
    parser.add_argument('--iou_threshold', type=float, default=0.3,
                       help='IoU threshold for matching (default: 0.3)')
    parser.add_argument('--hungarian', action='store_true',
                       help='Use Hungarian algorithm for matching (better for crowded scenes)')
    parser.add_argument('--klt', action='store_true',
                       help='Enable KLT feature tracking for more precise tracking')
    parser.add_argument('--meanshift-recovery', action='store_true',
                       help='Enable MeanShift recovery for lost tracks')
    parser.add_argument('--mdnet', action='store_true',
                       help='Enable MDNet deep learning tracker for refined tracking')
    parser.add_argument('--fps', type=int, default=None,
                       help='FPS for output video (default: same as input)')
    
    args = parser.parse_args()
    
    # Open video file
    cap = cv2.VideoCapture(args.input)
    
    if not cap.isOpened():
        print(f"Error: Cannot open video file '{args.input}'")
        return
    
    # Get video properties
    fps = args.fps if args.fps else int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"Video: {width}x{height} @ {fps} FPS")
    
    # Initialize counter
    counter = PeopleCounter(
        counting_line_y=args.line_y,
        min_track_length=args.min_track_length,
        max_frames_skip=args.max_skip,
        iou_threshold=args.iou_threshold,
        detector_type=args.detector,
        use_hungarian=args.hungarian,
        use_klt=args.klt,
        use_meanshift_recovery=args.meanshift_recovery,
        use_mdnet=args.mdnet
    )
    
    # Setup video writer
    writer = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(args.output, fourcc, fps, (width, height))
        print(f"Output will be saved to: {args.output}")
    
    print("\nProcessing video...")
    print("Press 'q' to quit, 'p' to pause, 'r' to reset counters\n")
    
    frame_count = 0
    paused = False
    start_time = time.time()
    
    while True:
        if not paused:
            ret, frame = cap.read()
            
            if not ret:
                print("\nEnd of video or cannot read frame")
                break
            
            frame_count += 1
            
            # Process frame
            annotated = counter.process_frame(frame)
            
            # Write to output
            if writer:
                writer.write(annotated)
            
            # Calculate FPS
            elapsed = time.time() - start_time
            processing_fps = frame_count / elapsed if elapsed > 0 else 0
            
            # Display FPS
            cv2.putText(annotated, f"FPS: {processing_fps:.1f}", 
                       (width - 250, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Show frame
            cv2.imshow('People Counter', annotated)
        else:
            cv2.imshow('People Counter', annotated)
        
        # Handle keyboard
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('p'):
            paused = not paused
            print(f"{'Paused' if paused else 'Resumed'}")
        elif key == ord('r'):
            counter.count_up = 0
            counter.count_down = 0
            print("Counters reset")
    
    # Cleanup
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    
    # Print final statistics
    print("\n" + "="*50)
    print("FINAL STATISTICS")
    print("="*50)
    print(f"Total frames processed: {frame_count}")
    print(f"People counted UP: {counter.count_up}")
    print(f"People counted DOWN: {counter.count_down}")
    print(f"Total people counted: {counter.count_up + counter.count_down}")
    print(f"Average processing FPS: {processing_fps:.2f}")
    print("="*50)


if __name__ == '__main__':
    main()
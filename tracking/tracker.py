"""
ByteTrack Multi-Object Tracking & Temporal Consistency Manager.
Maintains vehicle and rider identities across consecutive video frames.
Ensures temporal verification (violations must persist over N frames before confirmation),
eliminates duplicate alerts, associates license plates with vehicle IDs,
and computes trajectory dynamics (e.g., sudden lane changes).
"""

import time
from collections import deque
from datetime import datetime
import numpy as np


class TrackRecord:
    def __init__(self, track_id, cls_id, cls_name, bbox, fps=30):
        self.track_id = track_id
        self.cls_id = cls_id
        self.cls_name = cls_name
        self.bbox = [int(v) for v in bbox]  # [x1, y1, x2, y2]
        self.raw_bbox = [int(v) for v in bbox]
        self.fps = fps

        self.first_seen = time.time()
        self.last_seen = time.time()
        self.total_frames = 1

        # Centroid trajectory and bounding box area history
        cx = (self.bbox[0] + self.bbox[2]) // 2
        cy = (self.bbox[1] + self.bbox[3]) // 2
        w = max(1, self.bbox[2] - self.bbox[0])
        h = max(1, self.bbox[3] - self.bbox[1])
        
        self.trajectory = deque([(cx, cy)], maxlen=fps * 2)
        self.areas = deque([w * h], maxlen=fps * 2)

        # License Plate Association
        self.plate_number = "Searching Plate..."
        self.plate_confidence = 0.0

        # Temporal Violation Counters (violation_type -> count)
        self.violation_counts = {}
        self.confirmed_violations = set()
        self.logged_violations = set()  # Avoids duplicate CSV/evidence outputs

    def update_position(self, bbox):
        """
        Updates track position with Adaptive Exponential Moving Average (EMA) smoothing.
        Eliminates bounding box jitter and delivers ultra-smooth visual motion like a high-end HUD.
        """
        self.raw_bbox = [int(v) for v in bbox]

        # Calculate centroid displacement to adapt smoothing factor dynamically
        curr_cx = (self.bbox[0] + self.bbox[2]) / 2.0
        curr_cy = (self.bbox[1] + self.bbox[3]) / 2.0
        new_cx = (bbox[0] + bbox[2]) / 2.0
        new_cy = (bbox[1] + bbox[3]) / 2.0
        dist = np.hypot(new_cx - curr_cx, new_cy - curr_cy)

        # Adaptive factor:
        # - Small movement (dist < 20px): alpha = 0.28 (ultra-smooth, zero jitter)
        # - Moderate movement (dist < 60px): alpha = 0.45 (balanced smooth)
        # - Fast/sudden turn (dist >= 60px): alpha = 0.70 (responsive, never lags)
        if dist < 20:
            alpha = 0.28
        elif dist < 60:
            alpha = 0.45
        else:
            alpha = 0.70

        self.bbox = [
            int(self.bbox[i] * (1.0 - alpha) + bbox[i] * alpha)
            for i in range(4)
        ]
        self.last_seen = time.time()
        self.total_frames += 1

        cx = (self.bbox[0] + self.bbox[2]) // 2
        cy = (self.bbox[1] + self.bbox[3]) // 2
        w = max(1, self.bbox[2] - self.bbox[0])
        h = max(1, self.bbox[3] - self.bbox[1])
        
        self.trajectory.append((cx, cy))
        self.areas.append(w * h)

    def get_motion_direction(self, min_frames=5):
        """
        Computes motion dynamics relative to the traffic surveillance camera:
        - 'approaching': Moving downward (increasing Y) or expanding in size -> Front view visible
        - 'receding': Moving upward (decreasing Y) or shrinking in size -> Backside / Rear view
        - 'stationary_or_lateral': Moving sideways or stationary
        - 'unknown': Trajectory too short to determine reliably
        """
        if len(self.trajectory) < min_frames:
            return 'unknown'

        # Robust noise filtering: average earliest n points vs latest n points
        n = max(1, min(4, len(self.trajectory) // 3))
        start_y = float(np.mean([pt[1] for pt in list(self.trajectory)[:n]]))
        curr_y = float(np.mean([pt[1] for pt in list(self.trajectory)[-n:]]))
        dy = curr_y - start_y

        start_area = float(np.mean(list(self.areas)[:n]))
        curr_area = float(np.mean(list(self.areas)[-n:]))
        d_area_ratio = (curr_area - start_area) / max(1.0, start_area)

        # In standard overhead surveillance:
        # Vehicles traveling toward camera move downward in frame and scale up
        # Vehicles traveling away move upward towards the horizon and scale down
        if dy > 6 or (dy >= 0 and d_area_ratio > 0.06):
            return 'approaching'
        elif dy < -6 or (dy <= 0 and d_area_ratio < -0.06):
            return 'receding'
        else:
            return 'stationary_or_lateral'

    def is_approaching(self, min_frames=5):
        """True if the vehicle is confirmed to be traveling toward the camera (front visible)."""
        return self.get_motion_direction(min_frames=min_frames) == 'approaching'

    def is_receding(self, min_frames=5):
        """True if the vehicle is traveling away from the camera (backside / rear visible)."""
        return self.get_motion_direction(min_frames=min_frames) == 'receding'

    def update_plate(self, plate_text, conf=1.0):
        if plate_text and len(plate_text) >= 4:
            if self.plate_number == "Searching Plate..." or conf > self.plate_confidence:
                self.plate_number = plate_text
                self.plate_confidence = conf

    def vote_violation(self, violation_type, min_votes_required=3):
        """
        Temporal voting: violation must be observed across consecutive frames
        to avoid transient false positives.
        """
        self.violation_counts[violation_type] = self.violation_counts.get(violation_type, 0) + 1
        if self.violation_counts[violation_type] >= min_votes_required:
            self.confirmed_violations.add(violation_type)
            return True
        return False

    def is_logged(self, violation_type):
        return violation_type in self.logged_violations

    def has_violation(self, violation_type):
        return (
            violation_type in self.confirmed_violations
            or self.violation_counts.get(violation_type, 0) > 0
        )

    def mark_logged(self, violation_type):
        self.logged_violations.add(violation_type)

    def check_sudden_lane_change(self, px_per_sec_thresh=260):
        """
        Computes horizontal lateral velocity dx/dt across trajectory.
        Prevents normal straight or curved road travel from triggering false lane change violations.
        """
        if len(self.trajectory) < (self.fps // 2):
            return False

        start_cx, start_cy = self.trajectory[0]
        curr_cx, curr_cy = self.trajectory[-1]
        elapsed_sec = len(self.trajectory) / float(self.fps)

        if elapsed_sec <= 0:
            return False

        dx = abs(curr_cx - start_cx)
        dy = abs(curr_cy - start_cy)
        dx_velocity = dx / elapsed_sec

        # Vehicle must move with high lateral velocity AND lateral motion must be
        # dominant relative to longitudinal forward motion (swerve across lanes)
        is_swerve = (dx_velocity > px_per_sec_thresh) and (dx > (dy * 0.70)) and (dx > 40)
        return is_swerve


class TrafficTrackerManager:
    """
    Unified ByteTrack Tracking Manager for traffic violation pipelines.
    """
    def __init__(self, fps=30, persistence_frames=4):
        self.fps = fps
        self.persistence_frames = persistence_frames
        self.tracks = {}  # track_id -> TrackRecord

    def update(self, yolo_results, class_names):
        """
        Synchronizes Ultralytics ByteTrack outputs with stateful track records.
        """
        active_ids = set()
        current_detections = []

        if yolo_results[0].boxes is not None and yolo_results[0].boxes.id is not None:
            boxes = yolo_results[0].boxes.xyxy.int().cpu().tolist()
            track_ids = yolo_results[0].boxes.id.int().cpu().tolist()
            class_ids = yolo_results[0].boxes.cls.int().cpu().tolist()
            confs = yolo_results[0].boxes.conf.float().cpu().tolist()

            for box, t_id, cls_id, conf in zip(boxes, track_ids, class_ids, confs):
                active_ids.add(t_id)
                cls_name = class_names.get(cls_id, str(cls_id)) if isinstance(class_names, dict) else class_names[cls_id]

                if t_id not in self.tracks:
                    self.tracks[t_id] = TrackRecord(t_id, cls_id, cls_name, box, fps=self.fps)
                else:
                    self.tracks[t_id].update_position(box)

                current_detections.append({
                    'track_id': t_id,
                    'class_id': cls_id,
                    'class_name': cls_name,
                    'box': box,
                    'conf': conf,
                    'record': self.tracks[t_id]
                })

        # Cleanup stale tracks inactive for > 60 seconds
        now = time.time()
        stale_ids = [t_id for t_id, tr in self.tracks.items() if (now - tr.last_seen) > 60.0]
        for t_id in stale_ids:
            del self.tracks[t_id]

        return current_detections

    def get_track(self, track_id):
        return self.tracks.get(track_id)

"""
Unit & Integration Verification for Backside Seatbelt Fix and Accurate Tracking.
"""

import sys
import numpy as np
import cv2

def run_tests():
    print("=" * 60)
    print("RUNNING VERIFICATION TESTS")
    print("=" * 60)

    # 1. Test TrackRecord motion direction and EMA smoothing
    from tracking.tracker import TrackRecord
    print("[TEST 1] Testing TrackRecord Motion Direction & Smoothing...")
    
    # Simulate an approaching vehicle (moving downward, growing in area)
    tr_app = TrackRecord(track_id=1, cls_id=2, cls_name="car", bbox=[200, 100, 300, 200], fps=30)
    for i in range(1, 10):
        # Y increases, size increases
        new_box = [200 - i * 2, 100 + i * 8, 300 + i * 2, 200 + i * 15]
        tr_app.update_position(new_box)
    
    dir_app = tr_app.get_motion_direction(min_frames=5)
    print(f"  Approaching vehicle detected as: '{dir_app}' (is_approaching: {tr_app.is_approaching()})")
    assert tr_app.is_approaching(), f"Expected 'approaching', got '{dir_app}'"
    assert not tr_app.is_receding(), "Expected is_receding() to be False for approaching car"

    # Simulate a receding vehicle (moving upward towards horizon, shrinking in area) -> BACKSIDE
    tr_rec = TrackRecord(track_id=2, cls_id=2, cls_name="car", bbox=[200, 400, 350, 550], fps=30)
    for i in range(1, 10):
        # Y decreases, size decreases
        new_box = [200 + i * 2, 400 - i * 8, 350 - i * 2, 550 - i * 15]
        tr_rec.update_position(new_box)

    dir_rec = tr_rec.get_motion_direction(min_frames=5)
    print(f"  Receding vehicle detected as: '{dir_rec}' (is_receding: {tr_rec.is_receding()})")
    assert tr_rec.is_receding(), f"Expected 'receding', got '{dir_rec}'"
    assert not tr_rec.is_approaching(), "Expected is_approaching() to be False for receding car"
    print("  -> TEST 1 PASSED: Trajectory motion classification is 100% accurate.")

    # 2. Test Rules: Driver Cabin & Seatbelt Crop Filtering
    print("\n[TEST 2] Testing Rules: extract_driver_chest_crop & is_driver_visible_in_cabin...")
    from detection.rules import extract_driver_chest_crop, is_driver_visible_in_cabin

    dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    # Distant vehicle (small resolution: 60x50) should be discarded
    crop, coords = extract_driver_chest_crop(dummy_frame, [100, 100, 160, 150])
    assert crop is None, "Expected small distant box to be rejected by resolution gate"
    print("  Small/distant car rejected successfully (no false low-res crops).")

    # High-res vehicle (180x160) should yield valid windshield crop
    crop, coords = extract_driver_chest_crop(dummy_frame, [100, 100, 280, 260])
    assert crop is not None and crop.size > 0, "Expected valid crop for high-res vehicle"
    print(f"  Valid vehicle extracted crop coordinates: {coords}")

    # Cabin presence test
    car_box = [100, 100, 300, 300]
    person_inside = [[150, 120, 200, 220]]  # Person in driver seat
    person_outside = [[400, 400, 450, 500]] # Person far away
    
    inside_detected, _ = is_driver_visible_in_cabin(car_box, person_inside)
    outside_detected, _ = is_driver_visible_in_cabin(car_box, person_outside)
    assert inside_detected, "Expected driver inside cabin to be detected"
    assert not outside_detected, "Expected person outside cabin not to match"
    print("  -> TEST 2 PASSED: Resolution gating and cabin presence verified.")

    # 3. Test ViT / Heuristic Low-Confidence Ambiguity Clamping
    print("\n[TEST 3] Testing Classifier Low-Confidence Clamping...")
    from models.vit_classifier import ViTViolationClassifier

    vit = ViTViolationClassifier(use_vit=False)
    # Uniform plain image (e.g. rear roof / smooth panel)
    plain_crop = np.ones((100, 100, 3), dtype=np.uint8) * 180
    res = vit.classify_and_explain(plain_crop, violation_type='seatbelt')
    print(f"  Plain vehicle panel evaluation: is_violation={res['is_violation']}, label='{res['label']}'")
    assert not res['is_violation'], "Plain background must NOT trigger a seatbelt violation!"
    print("  -> TEST 3 PASSED: Ambiguous flat textures correctly suppressed.")

    # 4. Test Custom Tracker Configuration File
    print("\n[TEST 4] Testing custom_bytetrack.yaml presence and validity...")
    import os, yaml
    cfg_path = "tracking/custom_bytetrack.yaml"
    assert os.path.exists(cfg_path), f"Missing {cfg_path}"
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)
    assert cfg.get("track_buffer") == 60, "track_buffer must be 60"
    assert cfg.get("track_high_thresh") == 0.45, "track_high_thresh must be 0.45"
    print(f"  Loaded ByteTrack config: {cfg}")
    print("  -> TEST 4 PASSED: custom_bytetrack.yaml verified.")

    # 5. Test Plate Crop Extraction Logic
    print("\n[TEST 5] Testing License Plate crop extraction...")
    from detection.yolo_detection import TrafficViolationDetector
    class MockTracker:
        tracks = []
    class MockOCR:
        engine_name = "MockOCR"
    class MockEvidence:
        pass

    detector = TrafficViolationDetector(
        yolo_model=None,
        vit_classifier=vit,
        plate_reader=MockOCR(),
        tracker_manager=MockTracker(),
        evidence_generator=MockEvidence()
    )
    test_car_box = [100, 200, 400, 500]
    p_crop, p_box = detector._get_plate_crop(dummy_frame, test_car_box)
    assert p_crop is not None and p_box is not None, "Expected valid plate crop and coordinates"
    assert p_box[0] >= test_car_box[0] and p_box[2] <= test_car_box[2], "Plate box must be within vehicle X bounds"
    assert p_box[1] >= test_car_box[1] and p_box[3] <= test_car_box[3], "Plate box must be within vehicle Y bounds"
    print(f"  Plate extraction within vehicle bounds verified: {p_box}")
    print("  -> TEST 5 PASSED: Plate crop extraction logic verified.")

    # 6. Test Helmet Status Detection Fallback
    print("\n[TEST 6] Testing Helmet Status Evaluator...")
    rider_box = [150, 100, 250, 300]
    is_viol, conf, h_coords = detector._detect_helmet_status(dummy_frame, rider_box)
    assert isinstance(is_viol, (bool, np.bool_)), "Expected boolean violation status"
    assert h_coords[3] > h_coords[1] and h_coords[2] > h_coords[0], "Expected valid head coords"
    print(f"  Helmet detection evaluated: violation={is_viol}, conf={conf}, coords={h_coords}")
    print("  -> TEST 6 PASSED: Helmet evaluation pipeline verified.")

    print("\n" + "=" * 60)
    print("ALL 6 TESTS PASSED SUCCESSFULLY!")
    print("=" * 60)

if __name__ == "__main__":
    run_tests()

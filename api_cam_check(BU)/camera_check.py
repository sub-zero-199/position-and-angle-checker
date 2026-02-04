# camera_check.py
import cv2
import pickle
import numpy as np
from datetime import datetime
import os
import sys
from config_loader import load_config


class CameraPositionChecker:
    def __init__(self, rtsp_url, threshold_percent=10, rotation_threshold_deg=10):
        self.rtsp_url = rtsp_url
        self.threshold = threshold_percent / 100.0
        self.rotation_threshold = rotation_threshold_deg
        self.ref_dir = "camera_reference"
        self.result_dir = "check_result"
        
        # Create result directory
        os.makedirs(self.result_dir, exist_ok=True)
        
        # Display settings
        self.max_display_height = 900
        self.max_display_width = 1600
        
        # Feature detector with optimized parameters
        self.detector = cv2.ORB_create(
            nfeatures=5000,
            scaleFactor=1.2,
            nlevels=8,
            edgeThreshold=31,
            firstLevel=0,
            WTA_K=2,
            scoreType=cv2.ORB_HARRIS_SCORE,
            patchSize=31,
            fastThreshold=20
        )
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        
        # Load reference
        self.ref_image = None
        self.ref_gray = None
        self.ref_anchor_points = None
        self.load_reference()
        
    def load_reference(self):
        """Load saved reference image and manual anchor points"""
        ref_data_path = os.path.join(self.ref_dir, 'reference_data.pkl')
        ref_image_path = os.path.join(self.ref_dir, 'reference_image.jpg')
        
        if not os.path.exists(ref_data_path):
            raise FileNotFoundError(
                "❌ Reference data not found! Run 'camera_reference.py' first."
            )
        
        if not os.path.exists(ref_image_path):
            raise FileNotFoundError(
                "❌ Reference image not found! Run 'camera_reference.py' first."
            )
        
        try:
            with open(ref_data_path, 'rb') as f:
                data = pickle.load(f)
            
            self.ref_anchor_points = data['anchor_points']
            self.ref_image = cv2.imread(ref_image_path)
            
            if self.ref_image is None:
                raise ValueError("Failed to load reference image")
            
            self.ref_gray = cv2.cvtColor(self.ref_image, cv2.COLOR_BGR2GRAY)
            
            print(f"✓ Loaded reference with {len(self.ref_anchor_points)} anchor points")
            print(f"✓ Reference from: {data.get('timestamp', 'Unknown')}\n")
            
        except Exception as e:
            raise RuntimeError(f"❌ Error loading reference: {str(e)}")
    
    def clear_old_results(self):
        """Delete all old result files"""
        if not os.path.exists(self.result_dir):
            return
        
        deleted_count = 0
        for file in os.listdir(self.result_dir):
            if file.startswith('check_result_') and file.endswith('.jpg'):
                file_path = os.path.join(self.result_dir, file)
                try:
                    os.remove(file_path)
                    deleted_count += 1
                except Exception as e:
                    print(f"⚠️ Error deleting {file}: {e}")
        
        if deleted_count > 0:
            print(f"🗑️  Cleared {deleted_count} old result(s)\n")
    
    def capture_current_snapshot(self):
        """Capture single snapshot from camera with improved error handling"""
        print("📸 Connecting to camera...")
        
        # Use FFMPEG backend with options for better RTSP handling
        cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
        
        # Set buffer size to reduce latency
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        if not cap.isOpened():
            raise ConnectionError("Failed to connect to camera. Check RTSP URL and credentials.")
        
        # Flush buffer to get most recent frame
        print("📸 Capturing snapshot...")
        for _ in range(5):
            ret = cap.grab()
            if not ret:
                cap.release()
                raise RuntimeError("Failed to grab frames from camera")
        
        ret, frame = cap.retrieve()
        cap.release()
        
        if not ret or frame is None:
            raise RuntimeError("Failed to capture snapshot")
        
        print("✓ Snapshot captured")
        return frame
    
    def fit_image_to_screen(self, image):
        """Resize image to fit screen"""
        h, w = image.shape[:2]
        
        scale_h = self.max_display_height / h if h > self.max_display_height else 1.0
        scale_w = self.max_display_width / w if w > self.max_display_width else 1.0
        scale = min(scale_h, scale_w)
        
        if scale < 1.0:
            new_w = int(w * scale)
            new_h = int(h * scale)
            resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
            return resized, scale
        
        return image, 1.0
    
    def check_position(self):
        """Capture and compare with reference"""
        try:
            current_frame = self.capture_current_snapshot()
        except Exception as e:
            return None, None, f"❌ Capture failed: {str(e)}"
        
        print("🔍 Analyzing position...")
        
        curr_gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
        
        # Detect features
        try:
            curr_keypoints, curr_descriptors = self.detector.detectAndCompute(curr_gray, None)
            ref_keypoints, ref_descriptors = self.detector.detectAndCompute(self.ref_gray, None)
        except Exception as e:
            return None, None, f"❌ Feature detection error: {str(e)}"
        
        if curr_descriptors is None or len(curr_keypoints) == 0:
            return None, None, "❌ No features detected in current image"
        
        if ref_descriptors is None or len(ref_keypoints) == 0:
            return None, None, "❌ No features detected in reference image"
        
        print(f"✓ Found {len(curr_keypoints)} features in current")
        print(f"✓ Found {len(ref_keypoints)} features in reference")
        
        # Match features with error handling
        try:
            matches = self.matcher.knnMatch(ref_descriptors, curr_descriptors, k=2)
        except Exception as e:
            return None, None, f"❌ Feature matching error: {str(e)}"
        
        # Filter good matches using Lowe's ratio test
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)
        
        print(f"✓ Matched {len(good_matches)} features")
        
        if len(good_matches) < 10:
            return None, None, f"❌ Too few matches: {len(good_matches)}/10 required"
        
        # Calculate homography
        ref_pts = np.float32([ref_keypoints[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        curr_pts = np.float32([curr_keypoints[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        
        try:
            H, mask = cv2.findHomography(ref_pts, curr_pts, cv2.RANSAC, 5.0)
        except Exception as e:
            return None, None, f"❌ Homography calculation error: {str(e)}"
        
        if H is None:
            return None, None, "❌ Homography estimation failed - insufficient matches"
        
        # Check for degenerate homography
        if np.abs(np.linalg.det(H)) < 1e-6:
            return None, None, "❌ Degenerate homography detected"
        
        # Analyze movement
        try:
            metrics = self.analyze_homography(H, current_frame.shape)
        except Exception as e:
            return None, None, f"❌ Analysis error: {str(e)}"
        
        # Create result image
        try:
            result_img = self.create_result_image(current_frame, H, metrics)
        except Exception as e:
            return None, None, f"❌ Image creation error: {str(e)}"
        
        return metrics, result_img, "✓ Success"
    
    def analyze_homography(self, H, frame_shape):
        """Calculate movement metrics with improved accuracy"""
        h, w = frame_shape[:2]
        
        # Transform corners
        corners_ref = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        corners_curr = cv2.perspectiveTransform(corners_ref, H)
        
        # Calculate center shift
        ref_center = np.array([w/2, h/2])
        curr_center = np.mean(corners_curr.reshape(4, 2), axis=0)
        
        shift_x = curr_center[0] - ref_center[0]
        shift_y = curr_center[1] - ref_center[1]
        
        shift_x_percent = (shift_x / w) * 100
        shift_y_percent = (shift_y / h) * 100
        total_shift_percent = np.sqrt(shift_x_percent**2 + shift_y_percent**2)
        
        # Calculate rotation - improved method
        rotation_angle = np.degrees(np.arctan2(H[1, 0], H[0, 0]))
        
        # Calculate scale change
        scale_x = np.sqrt(H[0, 0]**2 + H[1, 0]**2)
        scale_y = np.sqrt(H[0, 1]**2 + H[1, 1]**2)
        scale_change = ((scale_x + scale_y) / 2 - 1) * 100
        
        # Determine POSITION status category
        threshold_percent = self.threshold * 100
        
        if total_shift_percent < 0.5 and abs(rotation_angle) < 0.5:
            position_status_category = 1  # Perfectly stable
            is_position_changed = False
        elif total_shift_percent <= threshold_percent:
            position_status_category = 2  # Under threshold
            is_position_changed = False
        else:
            position_status_category = 3  # Over threshold
            is_position_changed = True
        
        # Determine ROTATION status category
        abs_rotation = abs(rotation_angle)
        
        if abs_rotation < 0.5:
            rotation_status_category = 1  # No rotation
            is_rotation_changed = False
        elif abs_rotation <= self.rotation_threshold:
            rotation_status_category = 2  # Under threshold
            is_rotation_changed = False
        else:
            rotation_status_category = 3  # Over threshold
            is_rotation_changed = True
        
        return {
            'shift_x_pixels': float(shift_x),
            'shift_y_pixels': float(shift_y),
            'shift_x_percent': float(shift_x_percent),
            'shift_y_percent': float(shift_y_percent),
            'total_shift_percent': float(total_shift_percent),
            'rotation_degrees': float(rotation_angle),
            'scale_change_percent': float(scale_change),
            'position_status_category': int(position_status_category),
            'is_position_changed': bool(is_position_changed),
            'rotation_status_category': int(rotation_status_category),
            'is_rotation_changed': bool(is_rotation_changed)
        }
    
    def create_result_image(self, current_frame, H, metrics):
        """Create overlapped comparison image"""
        h, w = self.ref_image.shape[:2]
        
        # Warp current to align with reference
        try:
            H_inv = np.linalg.inv(H)
            warped_current = cv2.warpPerspective(current_frame, H_inv, (w, h))
        except np.linalg.LinAlgError:
            raise ValueError("Cannot invert homography matrix")
        
        # Create color overlay (red=reference, cyan=current)
        ref_colored = np.zeros_like(self.ref_image, dtype=np.uint8)
        curr_colored = np.zeros_like(warped_current, dtype=np.uint8)
        
        ref_gray_img = cv2.cvtColor(self.ref_image, cv2.COLOR_BGR2GRAY)
        ref_colored[:, :, 2] = ref_gray_img  # Red channel
        
        curr_gray = cv2.cvtColor(warped_current, cv2.COLOR_BGR2GRAY)
        curr_colored[:, :, 0] = curr_gray  # Blue channel
        curr_colored[:, :, 1] = curr_gray  # Green channel
        
        overlapped = cv2.addWeighted(ref_colored, 0.5, curr_colored, 0.5, 0)
        
        # Draw anchor points
        overlapped = self.draw_anchor_points(overlapped)
        
        # Add info panel
        result = self.add_info_panel(overlapped, metrics)
        
        # Add title bar
        result = self.add_title_bar(result)
        
        return result
    
    def draw_anchor_points(self, image, size=25, thickness=4):
        """Draw '+' marks at anchor points"""
        img = image.copy()
        h, w = img.shape[:2]
        
        font_scale = max(1.2, min(w, h) / 800)
        text_thickness = max(3, int(font_scale * 2.5))
        color = (0, 255, 0)
        
        for idx, (x, y) in enumerate(self.ref_anchor_points):
            x, y = int(round(x)), int(round(y))
            
            # Draw crosshair
            cv2.line(img, (x - size, y), (x + size, y), color, thickness, cv2.LINE_AA)
            cv2.line(img, (x, y - size), (x, y + size), color, thickness, cv2.LINE_AA)
            
            # Draw label
            label = str(idx + 1)
            cv2.putText(img, label, (x + size + 10, y + 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, text_thickness, cv2.LINE_AA)
        
        return img
    
    def add_info_panel(self, overlapped_image, metrics):
        """Add information panel with status"""
        h, w = overlapped_image.shape[:2]
        
        panel_width = int(w * 0.45)
        panel = np.zeros((h, panel_width, 3), dtype=np.uint8)
        panel[:] = (40, 40, 40)
        
        # Adjust font scales based on panel dimensions
        base_scale = max(0.7, min(panel_width, h) / 1200)
        title_scale = base_scale * 1.5
        heading_scale = base_scale * 1.1
        text_scale = base_scale * 0.9
        small_scale = base_scale * 0.8
        thickness = max(2, int(base_scale * 2.5))
        line_h = int(55 * base_scale)
        
        y = 60
        margin = 30
        
        # Title
        cv2.putText(panel, "CAMERA CHECK", (margin, y), 
                   cv2.FONT_HERSHEY_SIMPLEX, title_scale, (0, 255, 255), thickness, cv2.LINE_AA)
        y += int(line_h * 1.3)
        
        # Legend
        cv2.putText(panel, "Color Legend:", (margin, y), 
                   cv2.FONT_HERSHEY_SIMPLEX, heading_scale, (220, 220, 220), thickness - 1, cv2.LINE_AA)
        y += int(line_h * 0.9)
        
        box_size = 40
        cv2.rectangle(panel, (margin, y - 25), (margin + box_size, y), (0, 0, 255), -1)
        cv2.putText(panel, "= Reference", (margin + box_size + 10, y - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, text_scale, (220, 220, 220), thickness - 1, cv2.LINE_AA)
        y += int(line_h * 0.75)
        
        cv2.rectangle(panel, (margin, y - 25), (margin + box_size, y), (255, 255, 0), -1)
        cv2.putText(panel, "= Current", (margin + box_size + 10, y - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, text_scale, (220, 220, 220), thickness - 1, cv2.LINE_AA)
        y += int(line_h * 0.75)
        
        cv2.rectangle(panel, (margin, y - 25), (margin + box_size, y), (255, 255, 255), -1)
        cv2.putText(panel, "= Matched", (margin + box_size + 10, y - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, text_scale, (220, 220, 220), thickness - 1, cv2.LINE_AA)
        y += int(line_h * 1.5)
        
        # Separator
        cv2.line(panel, (margin, y), (panel_width - margin, y), (100, 100, 100), 2)
        y += int(line_h * 0.9)
        
        # POSITION Status box
        pos_status_cat = metrics['position_status_category']
        
        if pos_status_cat == 1:
            pos_status_text = "POSITION: STABLE"
            pos_status_color = (0, 255, 0)
            pos_status_bg = (0, 100, 0)
        elif pos_status_cat == 2:
            pos_status_text = "POSITION: MINOR MOVE"
            pos_status_color = (0, 255, 255)
            pos_status_bg = (0, 100, 100)
        else:
            pos_status_text = "POSITION: RE-ALIGN"
            pos_status_color = (0, 0, 255)
            pos_status_bg = (0, 0, 100)
        
        box_h = int(line_h * 1.8)
        box_margin = 20
        cv2.rectangle(panel, (box_margin, y), (panel_width - box_margin, y + box_h), pos_status_bg, -1)
        cv2.rectangle(panel, (box_margin, y), (panel_width - box_margin, y + box_h), pos_status_color, 3)
        
        # Fit text inside box
        pos_font_scale = heading_scale * 0.9
        text_size = cv2.getTextSize(pos_status_text, cv2.FONT_HERSHEY_SIMPLEX, 
                                    pos_font_scale, thickness)[0]
        
        # Scale down if text too wide
        if text_size[0] > (panel_width - box_margin * 2 - 20):
            pos_font_scale = pos_font_scale * (panel_width - box_margin * 2 - 20) / text_size[0]
            text_size = cv2.getTextSize(pos_status_text, cv2.FONT_HERSHEY_SIMPLEX, 
                                       pos_font_scale, thickness)[0]
        
        text_x = (panel_width - text_size[0]) // 2
        text_y = y + (box_h + text_size[1]) // 2
        
        cv2.putText(panel, pos_status_text, (text_x, text_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, pos_font_scale, pos_status_color, thickness, cv2.LINE_AA)
        
        y += box_h + int(line_h * 0.7)
        
        # ROTATION Status box
        rot_status_cat = metrics['rotation_status_category']
        
        if rot_status_cat == 1:
            rot_status_text = "ROTATION: PERFECT"
            rot_status_color = (0, 255, 0)
            rot_status_bg = (0, 100, 0)
        elif rot_status_cat == 2:
            rot_status_text = "ROTATION: MINOR TILT"
            rot_status_color = (0, 255, 255)
            rot_status_bg = (0, 100, 100)
        else:
            rot_status_text = "ROTATION: CORRECT ANGLE"
            rot_status_color = (0, 0, 255)
            rot_status_bg = (0, 0, 100)
        
        cv2.rectangle(panel, (box_margin, y), (panel_width - box_margin, y + box_h), rot_status_bg, -1)
        cv2.rectangle(panel, (box_margin, y), (panel_width - box_margin, y + box_h), rot_status_color, 3)
        
        rot_font_scale = heading_scale * 0.9
        text_size = cv2.getTextSize(rot_status_text, cv2.FONT_HERSHEY_SIMPLEX, 
                                    rot_font_scale, thickness)[0]
        
        if text_size[0] > (panel_width - box_margin * 2 - 20):
            rot_font_scale = rot_font_scale * (panel_width - box_margin * 2 - 20) / text_size[0]
            text_size = cv2.getTextSize(rot_status_text, cv2.FONT_HERSHEY_SIMPLEX, 
                                       rot_font_scale, thickness)[0]
        
        text_x = (panel_width - text_size[0]) // 2
        text_y = y + (box_h + text_size[1]) // 2
        
        cv2.putText(panel, rot_status_text, (text_x, text_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, rot_font_scale, rot_status_color, thickness, cv2.LINE_AA)
        
        y += box_h + int(line_h * 1.0)
        
        # Movement details
        cv2.putText(panel, "Movement:", (margin, y), 
                   cv2.FONT_HERSHEY_SIMPLEX, heading_scale, (255, 255, 255), thickness - 1, cv2.LINE_AA)
        y += int(line_h * 0.9)
        
        indent = margin + 20
        
        cv2.putText(panel, f"Total: {metrics['total_shift_percent']:.2f}%", (indent, y), 
                   cv2.FONT_HERSHEY_SIMPLEX, text_scale, (255, 255, 255), thickness - 1, cv2.LINE_AA)
        y += int(line_h * 0.8)
        
        h_dir = "RIGHT" if metrics['shift_x_percent'] > 0 else "LEFT"
        cv2.putText(panel, f"X: {abs(metrics['shift_x_percent']):.2f}% {h_dir}", (indent, y), 
                   cv2.FONT_HERSHEY_SIMPLEX, text_scale, (255, 255, 255), thickness - 1, cv2.LINE_AA)
        y += int(line_h * 0.8)
        
        v_dir = "DOWN" if metrics['shift_y_percent'] > 0 else "UP"
        cv2.putText(panel, f"Y: {abs(metrics['shift_y_percent']):.2f}% {v_dir}", (indent, y), 
                   cv2.FONT_HERSHEY_SIMPLEX, text_scale, (255, 255, 255), thickness - 1, cv2.LINE_AA)
        y += int(line_h * 0.8)
        
        rot_dir = "CW" if metrics['rotation_degrees'] > 0 else "CCW"
        rot_text = f"Rot: {abs(metrics['rotation_degrees']):.2f}deg {rot_dir}"
        cv2.putText(panel, rot_text, (indent, y), 
                   cv2.FONT_HERSHEY_SIMPLEX, text_scale, (255, 255, 255), thickness - 1, cv2.LINE_AA)
        y += int(line_h * 1.2)
        
        # Separator
        cv2.line(panel, (margin, y), (panel_width - margin, y), (100, 100, 100), 2)
        y += int(line_h * 0.9)
        
        cv2.putText(panel, f"Position Threshold: {self.threshold * 100:.0f}%", (margin, y), 
                   cv2.FONT_HERSHEY_SIMPLEX, small_scale, (200, 200, 200), thickness - 1, cv2.LINE_AA)
        y += int(line_h * 0.8)
        
        cv2.putText(panel, f"Rotation Threshold: {self.rotation_threshold:.0f}deg", (margin, y), 
                   cv2.FONT_HERSHEY_SIMPLEX, small_scale, (200, 200, 200), thickness - 1, cv2.LINE_AA)
        y += int(line_h * 0.8)
        
        cv2.putText(panel, f"Anchor Points: {len(self.ref_anchor_points)}", (margin, y), 
                   cv2.FONT_HERSHEY_SIMPLEX, small_scale, (200, 200, 200), thickness - 1, cv2.LINE_AA)
        
        # Action message at bottom
        if pos_status_cat == 3 or rot_status_cat == 3:
            action_y = h - int(line_h * 3.5)
            cv2.putText(panel, "ACTION REQUIRED:", (margin, action_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, heading_scale, (0, 0, 255), thickness, cv2.LINE_AA)
            action_y += int(line_h * 0.9)
            
            if pos_status_cat == 3:
                cv2.putText(panel, "- Re-align camera", (margin, action_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, text_scale, (255, 255, 255), thickness - 1, cv2.LINE_AA)
                action_y += int(line_h * 0.8)
            
            if rot_status_cat == 3:
                cv2.putText(panel, "- Correct rotation angle", (margin, action_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, text_scale, (255, 255, 255), thickness - 1, cv2.LINE_AA)
        
        return np.hstack([overlapped_image, panel])
    
    def add_title_bar(self, image):
        """Add title bar"""
        h, w = image.shape[:2]
        bar = np.zeros((100, w, 3), dtype=np.uint8)
        bar[:] = (60, 60, 60)
        
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        title_scale = max(1.4, w / 1400)
        date_scale = max(1.0, w / 1800)
        thickness = max(3, int(title_scale * 2))
        
        cv2.putText(bar, "CAMERA POSITION CHECK RESULT", (30, 65), 
                   cv2.FONT_HERSHEY_SIMPLEX, title_scale, (0, 255, 255), thickness, cv2.LINE_AA)
        
        date_text_size = cv2.getTextSize(timestamp, cv2.FONT_HERSHEY_SIMPLEX, date_scale, thickness - 1)[0]
        date_x = w - date_text_size[0] - 30
        
        cv2.putText(bar, timestamp, (date_x, 65), 
                   cv2.FONT_HERSHEY_SIMPLEX, date_scale, (220, 220, 220), thickness - 1, cv2.LINE_AA)
        
        return np.vstack([bar, image])
    
    def print_report(self, metrics):
        """Print console report"""
        print("\n" + "="*60)
        print("📊 CAMERA POSITION CHECK RESULT")
        print("="*60)
        
        pos_cat = metrics['position_status_category']
        rot_cat = metrics['rotation_status_category']
        
        # Position Status
        print("\n🔹 POSITION STATUS:")
        if pos_cat == 1:
            print("   ✅ PERFECTLY STABLE")
            print("   Camera position has not changed.")
        elif pos_cat == 2:
            print("   ✓ MOVEMENT UNDER THRESHOLD")
            print("   Minor movement detected but within limits.")
        else:
            print("   ⚠️  NEED TO RE-ALIGN CAMERA")
            print("   Camera position changed beyond threshold.")
        
        # Rotation Status
        print("\n🔹 ROTATION STATUS:")
        if rot_cat == 1:
            print("   ✅ NO ROTATION - PERFECTLY FINE")
            print("   Camera angle is perfect.")
        elif rot_cat == 2:
            print("   ✓ ROTATED UNDER THRESHOLD")
            print("   Minor rotation detected but within limits.")
        else:
            print("   ⚠️  NEED TO CORRECT ROTATION ANGLE")
            print("   Camera rotation exceeded threshold.")
        
        print("\n" + "-"*60)
        print("MOVEMENT DETAILS:")
        print("-"*60)
        print(f"\n• Total Movement: {metrics['total_shift_percent']:.2f}%")
        
        if abs(metrics['shift_x_percent']) > 0.1:
            h_dir = "RIGHT" if metrics['shift_x_percent'] > 0 else "LEFT"
            print(f"• Horizontal: {abs(metrics['shift_x_percent']):.2f}% {h_dir}")
        else:
            print(f"• Horizontal: No movement")
        
        if abs(metrics['shift_y_percent']) > 0.1:
            v_dir = "DOWN" if metrics['shift_y_percent'] > 0 else "UP"
            print(f"• Vertical: {abs(metrics['shift_y_percent']):.2f}% {v_dir}")
        else:
            print(f"• Vertical: No movement")
        
        if abs(metrics['rotation_degrees']) > 0.1:
            rot_dir = "Clockwise" if metrics['rotation_degrees'] > 0 else "Counter-CW"
            print(f"• Rotation: {abs(metrics['rotation_degrees']):.2f}° {rot_dir}")
        else:
            print(f"• Rotation: No rotation")
        
        print(f"\n• Position Threshold: {self.threshold * 100:.0f}%")
        print(f"• Rotation Threshold: {self.rotation_threshold:.0f}°")
        
        # Action Required Summary
        if pos_cat == 3 or rot_cat == 3:
            print("\n" + "="*60)
            print("⚠️  ACTION REQUIRED:")
            print("="*60)
            if pos_cat == 3:
                print("  • Re-align camera position")
            if rot_cat == 3:
                print("  • Correct camera rotation angle")
        
        print("="*60)


def main():
    # Camera credentials
    username = "admin"
    password = "L!NK$2@25"
    camera_ip = "192.168.125.113"
    rtsp_port = 554
    channel = 1
    subtype = 0
    
    rtsp_url = f"rtsp://{username}:{password}@{camera_ip}:{rtsp_port}/rtsp/streaming?channel={channel}&subtype={subtype}"
    
    print("="*60)
    print("🎥 CAMERA POSITION CHECK")
    print("="*60)
    print()
    
    try:
        # Initialize with both thresholds
        checker = CameraPositionChecker(
            rtsp_url, 
            threshold_percent=10,      # Position threshold
            rotation_threshold_deg=10   # Rotation threshold
        )
        
        # Clear old results
        checker.clear_old_results()
        
        # Check position
        metrics, result_img, status = checker.check_position()
        
        if metrics is not None:
            print(status)
            checker.print_report(metrics)
            
            # Save result
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = os.path.join(checker.result_dir, f"check_result_{timestamp}.jpg")
            
            success = cv2.imwrite(filename, result_img)
            if success:
                print(f"\n💾 Result saved: {filename}")
            else:
                print(f"\n⚠️  Warning: Failed to save result image")
            
            # Display
            print("\n👁️  Displaying result (press any key to close)...")
            display_img, _ = checker.fit_image_to_screen(result_img)
            cv2.namedWindow("Camera Check Result", cv2.WINDOW_NORMAL)
            cv2.imshow("Camera Check Result", display_img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            
            print("\n✅ Check complete!")
            return 0
        else:
            print(f"\n{status}")
            print("❌ Check failed")
            return 1
    
    except FileNotFoundError as e:
        print(f"\n{str(e)}")
        return 1
    except ConnectionError as e:
        print(f"\n❌ Connection Error: {str(e)}")
        return 1
    except Exception as e:
        print(f"❌ Unexpected Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    # Load config
    config = load_config()
    rtsp_url = config.get_rtsp_url()
    thresholds = config.get_thresholds()
    
    print("="*60)
    print("🎥 CAMERA POSITION CHECK")
    print("="*60)
    print(f"Camera IP: {config.get_camera_config()['ip']}")
    print(f"Position Threshold: {thresholds['position_percent']}%")
    print(f"Rotation Threshold: {thresholds['rotation_degrees']}°")
    print("="*60)
    print()
    
    try:
        # Initialize with thresholds from config
        checker = CameraPositionChecker(
            rtsp_url,
            threshold_percent=thresholds['position_percent'],
            rotation_threshold_deg=thresholds['rotation_degrees']
        )
        
        # Clear old results
        checker.clear_old_results()
        
        # Check position
        metrics, result_img, status = checker.check_position()
        
        if metrics is not None:
            print(status)
            checker.print_report(metrics)
            
            # Save result
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = os.path.join(checker.result_dir, f"check_result_{timestamp}.jpg")
            success = cv2.imwrite(filename, result_img)
            
            if success:
                print(f"\n💾 Result saved: {filename}")
            else:
                print(f"\n⚠️  Warning: Failed to save result image")
            
            # Display
            print("\n👁️  Displaying result (press any key to close)...")
            display_img, _ = checker.fit_image_to_screen(result_img)
            cv2.namedWindow("Camera Check Result", cv2.WINDOW_NORMAL)
            cv2.imshow("Camera Check Result", display_img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            
            print("\n✅ Check complete!")
            sys.exit(0)
        else:
            print(f"\n{status}")
            print("❌ Check failed")
            sys.exit(1)
            
    except FileNotFoundError as e:
        print(f"\n{str(e)}")
        sys.exit(1)
    except ConnectionError as e:
        print(f"\n❌ Connection Error: {str(e)}")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Unexpected Error: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

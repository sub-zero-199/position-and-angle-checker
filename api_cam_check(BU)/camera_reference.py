# camera_reference.py

import cv2
import pickle
import numpy as np
from datetime import datetime
import os
import shutil
from config_loader import load_config

class CameraReference:
    def __init__(self, rtsp_url):
        self.rtsp_url = rtsp_url
        # Create reference directory
        self.ref_dir = "camera_reference"
        if not os.path.exists(self.ref_dir):
            os.makedirs(self.ref_dir)
            print(f"✓ Created reference directory: {self.ref_dir}")
        
        # Manual anchor points
        self.anchor_points = []
        self.current_frame = None
        self.display_frame = None
        
        # Zoom and pan controls
        self.zoom_level = 1.0
        self.offset_x = 0
        self.offset_y = 0
        self.max_display_height = 900  # Maximum window height
        self.max_display_width = 1600   # Maximum window width
    
    def clear_old_reference(self):
        """Delete all old reference files"""
        if os.path.exists(self.ref_dir):
            print("🗑️  Deleting old reference files...")
            for file in os.listdir(self.ref_dir):
                file_path = os.path.join(self.ref_dir, file)
                try:
                    if os.path.isfile(file_path):
                        os.remove(file_path)
                        print(f"  ✓ Deleted: {file}")
                except Exception as e:
                    print(f"  ⚠️  Error deleting {file}: {e}")
            print("✓ Old references cleared")
        else:
            print("ℹ️  No existing reference (first time setup)")
    
    def fit_image_to_screen(self, image):
        """Resize image to fit screen while maintaining aspect ratio"""
        h, w = image.shape[:2]
        
        # Calculate scale to fit screen
        scale_h = self.max_display_height / h if h > self.max_display_height else 1.0
        scale_w = self.max_display_width / w if w > self.max_display_width else 1.0
        scale = min(scale_h, scale_w)
        
        if scale < 1.0:
            new_w = int(w * scale)
            new_h = int(h * scale)
            resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
            return resized, scale
        
        return image, 1.0
    
    def screen_to_image_coords(self, screen_x, screen_y):
        """Convert screen coordinates to original image coordinates"""
        # Account for display scaling
        original_x = int(screen_x / self.display_scale)
        original_y = int(screen_y / self.display_scale)
        return original_x, original_y
    
    def image_to_screen_coords(self, img_x, img_y):
        """Convert original image coordinates to screen coordinates"""
        screen_x = int(img_x * self.display_scale)
        screen_y = int(img_y * self.display_scale)
        return screen_x, screen_y
    
    def mouse_callback(self, event, x, y, flags, param):
        """Mouse callback for manual anchor point selection"""
        if event == cv2.EVENT_LBUTTONDOWN:  # Left click to add point
            # Convert screen coords to original image coords
            img_x, img_y = self.screen_to_image_coords(x, y)
            self.anchor_points.append((img_x, img_y))
            print(f"  ✓ Added anchor point #{len(self.anchor_points)}: ({img_x}, {img_y})")
            
            # Update display
            self.update_display()
            
        elif event == cv2.EVENT_RBUTTONDOWN:  # Right click to remove last point
            if self.anchor_points:
                removed = self.anchor_points.pop()
                print(f"  ✗ Removed anchor point: {removed}")
                
                # Update display
                self.update_display()
    
    def update_display(self):
        """Update the display with current anchor points"""
        # Draw on original image
        display_img = self.current_frame.copy()
        display_img = self.draw_anchor_points_on_original(display_img)
        
        # Resize for display
        self.display_frame, _ = self.fit_image_to_screen(display_img)
        cv2.imshow("Select Anchor Points", self.display_frame)
    
    def draw_anchor_points_on_original(self, image, color=(0, 255, 0), size=20, thickness=3):
        """Draw '+' marks at anchor point locations on original-sized image"""
        img_with_markers = image.copy()
        
        for idx, (x, y) in enumerate(self.anchor_points):
            # Draw horizontal line of '+'
            cv2.line(img_with_markers, 
                    (x - size, y), 
                    (x + size, y), 
                    color, thickness)
            
            # Draw vertical line of '+'
            cv2.line(img_with_markers, 
                    (x, y - size), 
                    (x, y + size), 
                    color, thickness)
            
            # Draw point number
            cv2.putText(img_with_markers, str(idx + 1), 
                       (x + size + 5, y + 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)
        
        # Draw instruction text (scale-appropriate)
        h, w = img_with_markers.shape[:2]
        font_scale = max(0.7, min(w, h) / 1000)
        text_thickness = max(2, int(font_scale * 2))
        
        instruction = f"Points: {len(self.anchor_points)} | Left: Add | Right: Remove | SPACE: Done | ESC: Cancel"
        cv2.putText(img_with_markers, instruction,
                   (20, 60), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 255), text_thickness)
        
        # Show image info
        info_text = f"Image: {w}x{h} | Display Scale: {self.display_scale:.2f}x"
        cv2.putText(img_with_markers, info_text,
                   (20, 110), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 0), text_thickness)
        
        return img_with_markers
    
    def select_anchor_points_manually(self, frame):
        """Interactive manual anchor point selection with auto-resize"""
        self.current_frame = frame.copy()
        self.anchor_points = []
        
        # Calculate display scale
        _, self.display_scale = self.fit_image_to_screen(frame)
        
        h, w = frame.shape[:2]
        print("\n" + "="*60)
        print("🖱️  MANUAL ANCHOR POINT SELECTION")
        print("="*60)
        print(f"Original Image Size: {w}x{h}")
        print(f"Display Scale: {self.display_scale:.2f}x (auto-fitted to screen)")
        print("\nInstructions:")
        print("  • Left Click  : Add anchor point")
        print("  • Right Click : Remove last anchor point")
        print("  • SPACE       : Finish and save")
        print("  • ESC         : Cancel")
        print("="*60)
        print("\nSelect anchor points on stable features (corners, edges, text)...")
        print("Recommended: 10-30 points for accurate tracking\n")
        
        # Create window and set mouse callback
        window_name = "Select Anchor Points"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        
        # Initial display
        self.update_display()
        
        # Set mouse callback
        cv2.setMouseCallback(window_name, self.mouse_callback)
        
        # Wait for user to finish selection
        while True:
            key = cv2.waitKey(1) & 0xFF
            
            if key == 32:  # SPACE - finish
                if len(self.anchor_points) >= 4:
                    print(f"\n✓ Anchor point selection complete: {len(self.anchor_points)} points")
                    cv2.destroyWindow(window_name)
                    return True
                else:
                    print(f"\n⚠️  Need at least 4 anchor points (currently: {len(self.anchor_points)})")
                    
            elif key == 27:  # ESC - cancel
                print("\n✗ Selection cancelled")
                cv2.destroyWindow(window_name)
                return False
        
        cv2.destroyWindow(window_name)
        return False
    
    def create_manual_keypoints(self):
        """Convert manual points to OpenCV KeyPoint objects"""
        keypoints = []
        for x, y in self.anchor_points:
            kp = cv2.KeyPoint(x=float(x), y=float(y), size=20,
                            angle=-1, response=0, octave=0, class_id=-1)
            keypoints.append(kp)
        return keypoints
    
    def capture_reference(self):
        """Capture single reference snapshot with manual anchor points"""
        # Clear old reference first
        self.clear_old_reference()
        
        print("\n📸 Connecting to camera...")
        cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
        
        if not cap.isOpened():
            raise ValueError("Failed to connect to camera")
        
        # Flush buffer by reading a few frames
        for _ in range(5):
            cap.read()
        
        print("📸 Capturing reference snapshot...")
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            raise ValueError("Failed to capture frame")
        
        print(f"✓ Captured image: {frame.shape[1]}x{frame.shape[0]} pixels")
        
        # Manual anchor point selection
        success = self.select_anchor_points_manually(frame)
        
        if not success:
            print("❌ Reference capture cancelled")
            return
        
        # Convert manual points to keypoints
        keypoints = self.create_manual_keypoints()
        
        # Draw '+' marks on FULL RESOLUTION reference image
        ref_img_with_keypoints = self.draw_anchor_points_on_original(frame)
        
        # Save reference data with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save all files in dedicated folder
        ref_image_path = os.path.join(self.ref_dir, "reference_image.jpg")
        ref_anchors_path = os.path.join(self.ref_dir, f"reference_with_anchors_{timestamp}.jpg")
        ref_data_path = os.path.join(self.ref_dir, "reference_data.pkl")
        
        cv2.imwrite(ref_image_path, frame)
        cv2.imwrite(ref_anchors_path, ref_img_with_keypoints)
        
        # Save manual anchor points
        reference_data = {
            'anchor_points': self.anchor_points,
            'keypoints': [(kp.pt, kp.size, kp.angle, kp.response, kp.octave, kp.class_id) 
                         for kp in keypoints],
            'manual_mode': True,
            'shape': frame.shape,
            'timestamp': timestamp
        }
        
        with open(ref_data_path, 'wb') as f:
            pickle.dump(reference_data, f)
        
        print(f"\n✅ NEW REFERENCE SAVED in '{self.ref_dir}/':")
        print(f"  • reference_image.jpg")
        print(f"  • reference_with_anchors_{timestamp}.jpg")
        print(f"  • reference_data.pkl")
        print(f"  • Total anchor points: {len(self.anchor_points)}")
        
        # Display final result (auto-resized)
        display_result, _ = self.fit_image_to_screen(ref_img_with_keypoints)
        cv2.imshow("Reference Image with Manual Anchor Points", display_result)
        cv2.waitKey(3000)
        cv2.destroyAllWindows()
    
    def setup_reference(self):
        """Main setup method"""
        self.capture_reference()


if __name__ == '__main__':
    # Load config
    config = load_config()
    rtsp_url = config.get_rtsp_url()
    
    print("="*60)
    print("🎥 CAMERA REFERENCE SETUP (MANUAL MODE)")
    print("="*60)
    print(f"Camera IP: {config.get_camera_config()['ip']}")
    print("Image will be AUTO-RESIZED to fit your screen")
    print("Anchor points are saved in FULL RESOLUTION")
    print("="*60)
    
    ref = CameraReference(rtsp_url)
    ref.setup_reference()
    
    print("\n" + "="*60)
    print("✅ SETUP COMPLETE!")
    print("="*60)
    print("\nNext steps:")
    print("  • Run 'camera_check.py' to check camera position")
    print("  • Run this script again to capture new reference")

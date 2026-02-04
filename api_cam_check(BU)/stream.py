import cv2
import os

# Set FFmpeg options for better RTSP handling
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|timeout;10000000"

# Camera credentials 
username = "admin"
# password = "L!NK$2@25"
# camera_ip = "192.168.125.105" 
password = "Admin123"
camera_ip = "192.168.1.168" 
rtsp_port = 554
channel = 1
subtype = 0

# Construct RTSP URL
rtsp_url = f"rtsp://{username}:{password}@{camera_ip}:{rtsp_port}/rtsp/streaming?channel={channel}&subtype={subtype}"

print(f"Connecting to: rtsp://{username}:***@{camera_ip}:{rtsp_port}/rtsp/streaming?channel={channel}&subtype={subtype}")
print("Please wait...")

# Create VideoCapture with FFmpeg backend
cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 3)

if not cap.isOpened():
    print("❌ Failed to connect to camera")
    exit(1)

print("✅ Connected successfully!")
print("\nControls:")
print("  'q' - Quit")
print("  's' - Save snapshot")
print("  'f' - Toggle fullscreen")
print("-" * 50)

frame_count = 0
fullscreen = False
window_name = f'Camera Live Stream - {camera_ip}'

cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

while True:
    ret, frame = cap.read()
    
    if not ret:
        print("⚠️ Failed to read frame. Reconnecting...")
        cap.release()
        cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 3)
        continue
    
    frame_count += 1
    
    # Add frame counter and info
    h, w = frame.shape[:2]
    cv2.putText(frame, f"Frame: {frame_count}", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"Camera: {camera_ip}", (10, 70), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(frame, f"Resolution: {w}x{h}", (10, 110), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    
    # Display
    cv2.imshow(window_name, frame)
    
    # Handle keyboard input
    key = cv2.waitKey(1) & 0xFF
    
    if key == ord('q'):
        print("\nExiting...")
        break
    elif key == ord('s'):
        filename = f"snapshot_{camera_ip}_{frame_count}.jpg"
        cv2.imwrite(filename, frame)
        print(f"📸 Snapshot saved: {filename}")
    elif key == ord('f'):
        fullscreen = not fullscreen
        if fullscreen:
            cv2.setWindowProperty(window_name, cv2.PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            print("Fullscreen: ON")
        else:
            cv2.setWindowProperty(window_name, cv2.PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
            print("Fullscreen: OFF")

cap.release()
cv2.destroyAllWindows()
print("✅ Stream closed")

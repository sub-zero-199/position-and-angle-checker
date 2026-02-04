"""
Camera Position Check API - Config File Version
"""
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
import os
from typing import Optional
from datetime import datetime
import cv2

from camera_check import CameraPositionChecker
from config_loader import load_config

app = FastAPI(title="Camera Position Check API")

# Load configuration at startup
config = load_config()


class CheckResultResponse(BaseModel):
    position_status: str
    rotation_status: str
    is_position_changed: bool
    is_rotation_changed: bool
    shift_x_percent: float
    shift_y_percent: float
    total_shift_percent: float
    rotation_degrees: float
    result_image_path: str
    timestamp: str


@app.get("/")
def root():
    camera_config = config.get_camera_config()
    return {
        "api": "Camera Position Check API",
        "version": "2.0",
        "camera_ip": camera_config['ip'],
        "endpoints": {
            "/check": "POST - Check camera position",
            "/check/image": "GET - Get latest result image",
            "/reference/exists": "GET - Check if reference exists",
            "/config": "GET - View current configuration (safe)",
            "/health": "GET - Health check"
        }
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "camera_ip": config.get_camera_config()['ip']
    }


@app.get("/config")
def get_config():
    """Get current configuration (without sensitive data)"""
    camera = config.get_camera_config()
    return {
        "camera": {
            "ip": camera['ip'],
            "port": camera['rtsp_port'],
            "channel": camera['channel']
        },
        "thresholds": config.get_thresholds(),
        "directories": config.get_directories(),
        "display": config.get_display_settings()
    }


@app.get("/reference/exists")
def check_reference():
    dirs = config.get_directories()
    ref_dir = dirs['reference']
    ref_data = os.path.join(ref_dir, "reference_data.pkl")
    ref_image = os.path.join(ref_dir, "reference_image.jpg")
    
    exists = os.path.exists(ref_data) and os.path.exists(ref_image)
    
    return {
        "exists": exists,
        "reference_dir": ref_dir,
        "data_file": os.path.exists(ref_data),
        "image_file": os.path.exists(ref_image)
    }


@app.post("/check")
def check_camera_position(
    threshold_percent: Optional[float] = None,
    rotation_threshold_deg: Optional[float] = None
):
    """
    Check camera position against reference
    Uses config.json defaults if thresholds not provided
    """
    try:
        # Get values from config if not provided
        thresholds = config.get_thresholds()
        pos_threshold = threshold_percent or thresholds['position_percent']
        rot_threshold = rotation_threshold_deg or thresholds['rotation_degrees']
        
        rtsp_url = config.get_rtsp_url()
        checker = CameraPositionChecker(
            rtsp_url,
            threshold_percent=pos_threshold,
            rotation_threshold_deg=rot_threshold
        )
        
        checker.clear_old_results()
        metrics, result_img, status = checker.check_position()
        
        if metrics is None:
            raise HTTPException(status_code=500, detail=status)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        result_dir = config.get_directories()['results']
        filename = os.path.join(result_dir, f"check_result_{timestamp}.jpg")
        cv2.imwrite(filename, result_img)
        
        pos_cat = metrics['position_status_category']
        pos_status = ["STABLE", "MINOR_MOVE", "RE-ALIGN_NEEDED"][pos_cat - 1]
        
        rot_cat = metrics['rotation_status_category']
        rot_status = ["PERFECT", "MINOR_TILT", "CORRECTION_NEEDED"][rot_cat - 1]
        
        return CheckResultResponse(
            position_status=pos_status,
            rotation_status=rot_status,
            is_position_changed=metrics['is_position_changed'],
            is_rotation_changed=metrics['is_rotation_changed'],
            shift_x_percent=round(metrics['shift_x_percent'], 2),
            shift_y_percent=round(metrics['shift_y_percent'], 2),
            total_shift_percent=round(metrics['total_shift_percent'], 2),
            rotation_degrees=round(metrics['rotation_degrees'], 2),
            result_image_path=filename,
            timestamp=timestamp
        )
        
    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail="Reference not found. Run camera_reference.py first"
        )
    except ConnectionError as e:
        raise HTTPException(
            status_code=503,
            detail=f"Camera connection failed: {e}"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Check failed: {e}")


@app.get("/check/image")
def get_result_image():
    """Get latest result image file"""
    result_dir = config.get_directories()['results']
    
    if not os.path.exists(result_dir):
        raise HTTPException(status_code=404, detail="No results found")
    
    files = [
        f for f in os.listdir(result_dir)
        if f.startswith("check_result_") and f.endswith(".jpg")
    ]
    
    if not files:
        raise HTTPException(status_code=404, detail="No results found")
    
    latest = max(files)
    return FileResponse(
        os.path.join(result_dir, latest),
        media_type="image/jpeg"
    )


if __name__ == "__main__":
    import uvicorn
    print("📹 Starting Camera Position Check API")
    print(f"Camera IP: {config.get_camera_config()['ip']}")
    print("-" * 50)
    uvicorn.run(app, host="0.0.0.0", port=8000)

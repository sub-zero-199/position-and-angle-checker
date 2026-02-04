```markdown
## 🎯 Features

- **Manual Anchor Point Selection**: Interactive GUI for selecting stable reference points on camera view
- **Real-time Position Monitoring**: Detects horizontal, vertical, and rotational camera movement
- **Visual Comparison**: Generates overlaid images showing reference vs current position
- **Configurable Thresholds**: Set custom sensitivity for position and rotation changes
- **REST API**: HTTP endpoints for remote monitoring and integration
- **Status Categories**: Clear status indicators (STABLE, MINOR_MOVE, RE-ALIGN_NEEDED)
- **Result Visualization**: Color-coded result images with detailed metrics panel

## 📋 Requirements

### Hardware
- RTSP-enabled IP camera (tested with Indinatus camera)
- Computer with Python 3.8+ (Windows, Linux, macOS)

### Software Dependencies
```
opencv-python==4.8.1.78
numpy==1.26.2
fastapi==0.104.1
uvicorn[standard]==0.24.0
pydantic==2.5.0
```

## 🚀 Installation

### Step 1: Clone or Download Files

Create a project directory and add all 5 files:
```
mkdir camera-position-check
cd camera-position-check
```

### Step 2: Install Dependencies

```
pip install opencv-python numpy fastapi uvicorn pydantic
```

Or use requirements.txt:
```
pip install -r requirements.txt
```

## 📁 File Structure

```
camera-position-check/
├── config.json              # Camera credentials and settings
├── config_loader.py         # Configuration utility module
├── camera_reference.py      # Create reference baseline
├── camera_check.py          # Check camera position
├── api.py                   # REST API server
├── camera_reference/        # Generated: Reference data
│   ├── reference_image.jpg
│   ├── reference_data.pkl
│   └── reference_with_anchors_*.jpg
└── check_result/            # Generated: Check results
    └── check_result_*.jpg
```

## ⚙️ Configuration

### Edit config.json

Update camera credentials and settings:

```
{
  "camera": {
    "username": "admin",
    "password": "your_password",
    "ip": "192.168.1.100",
    "rtsp_port": 554,
    "channel": 1,
    "subtype": 0
  },
  "thresholds": {
    "position_percent": 10.0,
    "rotation_degrees": 10.0
  },
  "directories": {
    "reference": "camera_reference",
    "results": "check_result"
  },
  "display": {
    "max_height": 900,
    "max_width": 1600
  }
}
```

### Configuration Parameters

- **position_percent**: Maximum allowed position shift (default: 10%)
- **rotation_degrees**: Maximum allowed rotation (default: 10°)
- **max_height/max_width**: Display window size limits

## 📖 Usage

### 1. Create Reference Baseline (First Time Setup)

```
python camera_reference.py
```

**Interactive Steps:**
1. Script captures current camera view
2. Click on 10-30 stable features (corners, edges, text)
3. **Left Click**: Add anchor point
4. **Right Click**: Remove last point
5. **SPACE**: Save and finish
6. **ESC**: Cancel

**Best Practices:**
- Select points on stable, high-contrast features
- Distribute points across the entire image
- Avoid areas with moving objects or changing lighting
- Minimum 4 points required, 10-30 recommended

### 2. Check Camera Position

```
python camera_check.py
```

**Output:**
- Console report with detailed metrics
- Visual result image saved to `check_result/`
- Display window showing overlay comparison

**Status Indicators:**
- ✅ **STABLE**: No significant movement detected
- ⚠️ **MINOR_MOVE**: Movement within threshold
- 🔴 **RE-ALIGN_NEEDED**: Exceeds position threshold

### 3. Start REST API Server

```
# Development mode
uvicorn api:app --reload

# Production mode
python api.py
```

Server runs at: `http://localhost:8000`

## 🌐 API Documentation

### Interactive Docs
Visit `http://localhost:8000/docs` for Swagger UI

### Endpoints

#### GET `/`
Root endpoint with API information
```
curl http://localhost:8000/
```

#### GET `/health`
Health check
```
curl http://localhost:8000/health
```

#### GET `/reference/exists`
Check if reference data exists
```
curl http://localhost:8000/reference/exists
```

#### POST `/check`
Check camera position
```
# Default thresholds
curl -X POST http://localhost:8000/check

# Custom thresholds
curl -X POST "http://localhost:8000/check?threshold_percent=15&rotation_threshold_deg=5"
```

**Response Example:**
```
{
  "position_status": "STABLE",
  "rotation_status": "PERFECT",
  "is_position_changed": false,
  "is_rotation_changed": false,
  "shift_x_percent": 0.52,
  "shift_y_percent": -0.31,
  "total_shift_percent": 0.60,
  "rotation_degrees": 0.15,
  "result_image_path": "check_result/check_result_20251111_183045.jpg",
  "timestamp": "20251111_183045"
}
```

#### GET `/check/image`
Download latest result image
```
curl http://localhost:8000/check/image -o result.jpg
```

#### GET `/config`
View current configuration (credentials hidden)
```
curl http://localhost:8000/config
```

## 🔧 How It Works

### Technical Overview

1. **Feature Detection**: Uses ORB (Oriented FAST and Rotated BRIEF) detector
2. **Feature Matching**: BFMatcher with Hamming distance
3. **Homography Calculation**: RANSAC-based estimation
4. **Movement Analysis**: Calculates translation, rotation, and scale changes
5. **Visualization**: Color-coded overlay (Red=Reference, Cyan=Current, White=Matched)

### Metrics Calculated

- **Shift X/Y**: Horizontal and vertical movement in pixels and percentage
- **Total Shift**: Euclidean distance of center point movement
- **Rotation**: Angular change in degrees (CW/CCW)
- **Scale Change**: Zoom in/out detection (percentage)

## 🐛 Troubleshooting

### Camera Connection Failed
```
❌ Connection Error: Failed to connect to camera
```
**Solutions:**
- Verify camera IP address in config.json
- Check username/password
- Ensure camera is on same network
- Test RTSP URL in VLC: `rtsp://username:password@ip:554/...`

### Reference Not Found
```
❌ Reference data not found! Run 'camera_reference.py' first.
```
**Solution:** Create reference first with `python camera_reference.py`

### Too Few Matches
```
❌ Too few matches: 5/10 required
```
**Solutions:**
- Lighting changed significantly
- Camera view completely different
- Re-create reference with more anchor points
- Check if lens is dirty or obstructed

### Module Not Found
```
ModuleNotFoundError: No module named 'fastapi'
```
**Solution:** Install dependencies: `pip install -r requirements.txt`

## 💡 Use Cases

- **Security Monitoring**: Alert when surveillance cameras are moved
- **Quality Control**: Verify camera alignment in production lines
- **Installation Validation**: Confirm proper camera mounting
- **Maintenance Checks**: Regular verification of camera positioning
- **Remote Monitoring**: API integration with monitoring systems

## 🔐 Security Considerations

### Protect Credentials
Add to `.gitignore`:
```
config.json
*.pkl
camera_reference/
check_result/
```

Create `config.example.json` for sharing:
```
{
  "camera": {
    "username": "your_username",
    "password": "your_password",
    "ip": "192.168.x.x",
    ...
  }
}
```

### API Security
For production deployment:
- Add authentication (API keys, OAuth2)
- Use HTTPS
- Implement rate limiting
- Restrict network access

## 📊 Performance Tips

- **Fewer Anchor Points**: Faster processing but less accurate
- **More Anchor Points**: Better accuracy but slower
- **Threshold Adjustment**: Higher = fewer false alarms, lower = more sensitive
- **Image Resolution**: Lower resolution = faster processing

## 🤝 Integration Examples

### Python Client
```
import requests

# Check camera
response = requests.post('http://localhost:8000/check')
result = response.json()

if result['is_position_changed']:
    print(f"⚠️ Camera moved: {result['total_shift_percent']}%")
    # Send alert, log event, etc.
```

### Scheduled Monitoring (Linux cron)
```
# Check every hour
0 * * * * cd /path/to/project && python camera_check.py
```

### Webhook Integration
```
import requests

def camera_check_webhook():
    result = requests.post('http://localhost:8000/check').json()
    
    if result['is_position_changed']:
        # Send to Slack, Discord, email, etc.
        webhook_url = "https://hooks.slack.com/..."
        requests.post(webhook_url, json={
            "text": f"Camera misaligned! Movement: {result['total_shift_percent']}%"
        })
```

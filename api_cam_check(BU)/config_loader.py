"""
Configuration Loader Utility
Shared across all scripts: camera_reference.py, camera_check.py, and api.py
"""
import json
import os

class ConfigLoader:
    """Load and manage configuration from config.json"""
    
    def __init__(self, config_file='config.json'):
        self.config_file = config_file
        self.config = self._load_config()
    
    def _load_config(self):
        """Load configuration from JSON file"""
        if not os.path.exists(self.config_file):
            raise FileNotFoundError(
                f"Configuration file '{self.config_file}' not found. "
                f"Please create it with camera credentials."
            )
        
        with open(self.config_file, 'r') as f:
            return json.load(f)
    
    def get_rtsp_url(self):
        """Generate RTSP URL from camera configuration"""
        cam = self.config['camera']
        return (
            f"rtsp://{cam['username']}:{cam['password']}@{cam['ip']}:"
            f"{cam['rtsp_port']}/rtsp/streaming?"
            f"channel={cam['channel']}&subtype={cam['subtype']}"
        )
    
    def get_camera_config(self):
        """Get camera configuration dictionary"""
        return self.config['camera']
    
    def get_thresholds(self):
        """Get threshold configuration"""
        return self.config['thresholds']
    
    def get_directories(self):
        """Get directory configuration"""
        return self.config['directories']
    
    def get_display_settings(self):
        """Get display configuration"""
        return self.config['display']
    
    def get(self, key, default=None):
        """Get any configuration value by key"""
        return self.config.get(key, default)


def load_config(config_file='config.json'):
    """Convenience function for quick access"""
    return ConfigLoader(config_file)

"""
Configuration module for Face Recognition System
Handles environment variables and system settings
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class Config:
    """Configuration class for the face recognition system"""
    
    def __init__(self):
        # Create necessary directories
        self.setup_directories()
        
    # Paths
    BASE_DIR = Path(__file__).parent
    DATA_DIR = BASE_DIR / "data"
    DATASET_DIR = BASE_DIR / "dataset"
    MODELS_DIR = BASE_DIR / "models"
    ALERTS_DIR = BASE_DIR / "alerts"
    
    # Camera settings
    CAMERA_INDEX = int(os.getenv('CAMERA_INDEX', '0'))
    
    # Face recognition settings
    CASCADE_PATH = DATA_DIR / "haarcascade_frontalface_default.xml"
    MODEL_PATH = MODELS_DIR / "face_model.yml"
    PEOPLE_DB_PATH = MODELS_DIR / "people.json"
    
    # Detection parameters
    CONFIDENCE_THRESHOLD = float(os.getenv('CONFIDENCE_THRESHOLD', '70'))
    SAMPLES_COUNT = int(os.getenv('SAMPLES_COUNT', '30'))
    DETECTION_COOLDOWN = int(os.getenv('DETECTION_COOLDOWN', '300'))  # seconds
    
    # Performance settings
    FRAME_SKIP_COUNT = int(os.getenv('FRAME_SKIP_COUNT', '2'))  # Process every nth frame
    
    # Email settings
    SMTP_SERVER = os.getenv('SMTP_SERVER', 'smtp.gmail.com')
    SMTP_PORT = int(os.getenv('SMTP_PORT', '587'))
    SENDER_EMAIL = os.getenv('SENDER_EMAIL')
    SENDER_PASSWORD = os.getenv('SENDER_PASSWORD')
    RECEIVER_EMAIL = os.getenv('RECEIVER_EMAIL')
    
    # Email content
    ALERT_SUBJECT = os.getenv('ALERT_SUBJECT', 'Security Alert - Unknown Person Detected')
    ALERT_MESSAGE = os.getenv('ALERT_MESSAGE', 'An unknown person has been detected by the security camera.')
    
    def setup_directories(self):
        """Create necessary directories if they don't exist"""
        directories = [self.DATA_DIR, self.DATASET_DIR, self.MODELS_DIR, self.ALERTS_DIR]
        for directory in directories:
            directory.mkdir(exist_ok=True)
    
    def validate_email_config(self) -> bool:
        """Check if email configuration is properly set"""
        required_fields = [self.SENDER_EMAIL, self.SENDER_PASSWORD, self.RECEIVER_EMAIL]
        return all(field is not None for field in required_fields)
    
    def get_cascade_path(self) -> str:
        """Get the path to the Haar cascade file"""
        # Check if custom cascade exists, otherwise use OpenCV's default
        if self.CASCADE_PATH.exists():
            return str(self.CASCADE_PATH)
        else:
            # Try to use OpenCV's built-in cascade
            import cv2
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            if os.path.exists(cascade_path):
                return cascade_path
            else:
                raise FileNotFoundError("Haar cascade file not found. Please ensure OpenCV is properly installed.")
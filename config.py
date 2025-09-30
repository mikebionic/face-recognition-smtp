import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class Config:    
    def __init__(self):
        # Create necessary directories
        self.setup_directories()
        
        # Paths
        self.BASE_DIR = Path(__file__).parent
        self.DATA_DIR = self.BASE_DIR / "data"
        self.DATASET_DIR = self.BASE_DIR / "dataset"
        self.MODELS_DIR = self.BASE_DIR / "models"
        self.ALERTS_DIR = self.BASE_DIR / "alerts"
        
        # Camera settings
        self.CAMERA_INDEX = int(os.getenv('CAMERA_INDEX', '0'))
        
        # Face recognition settings
        self.CASCADE_PATH = self.DATA_DIR / "haarcascade_frontalface_default.xml"
        self.MODEL_PATH = self.MODELS_DIR / "face_model.yml"
        self.PEOPLE_DB_PATH = self.MODELS_DIR / "people.json"
        
        # Detection parameters - ADJUSTED FOR BETTER RECOGNITION
        self.CONFIDENCE_THRESHOLD = float(os.getenv('CONFIDENCE_THRESHOLD', '80'))  # Lowered from 70
        self.SAMPLES_COUNT = int(os.getenv('SAMPLES_COUNT', '50'))  # Increased from 30
        self.DETECTION_COOLDOWN = int(os.getenv('DETECTION_COOLDOWN', '300'))  # seconds
        
        # Performance settings
        self.FRAME_SKIP_COUNT = int(os.getenv('FRAME_SKIP_COUNT', '3'))  # Process every 3rd frame
        
        # Email settings
        self.SMTP_SERVER = os.getenv('SMTP_SERVER', 'smtp.gmail.com')
        self.SMTP_PORT = int(os.getenv('SMTP_PORT', '587'))
        self.SENDER_EMAIL = os.getenv('SENDER_EMAIL')
        self.SENDER_PASSWORD = os.getenv('SENDER_PASSWORD')
        self.RECEIVER_EMAIL = os.getenv('RECEIVER_EMAIL')
        
        # Email content
        self.ALERT_SUBJECT = os.getenv('ALERT_SUBJECT', 'Security Alert - Unknown Person Detected')
        self.ALERT_MESSAGE = os.getenv('ALERT_MESSAGE', 'An unknown person has been detected by the security camera.')
        
        # Print current configuration
        self._print_config()
    
    def _print_config(self):
        print("=== Current Configuration ===")
        print(f"Camera Index: {self.CAMERA_INDEX}")
        print(f"Confidence Threshold: {self.CONFIDENCE_THRESHOLD}%")
        print(f"Samples per Person: {self.SAMPLES_COUNT}")
        print(f"Frame Skip Count: {self.FRAME_SKIP_COUNT}")
        print(f"Detection Cooldown: {self.DETECTION_COOLDOWN}s")
        print(f"Model Path: {self.MODEL_PATH}")
        print("=" * 30)
    
    def setup_directories(self):
        directories = [
            Path(__file__).parent / "data",
            Path(__file__).parent / "dataset", 
            Path(__file__).parent / "models",
            Path(__file__).parent / "alerts"
        ]
        for directory in directories:
            directory.mkdir(exist_ok=True)
            
        self.DATA_DIR = Path(__file__).parent / "data"
        self.DATASET_DIR = Path(__file__).parent / "dataset"
        self.MODELS_DIR = Path(__file__).parent / "models"
        self.ALERTS_DIR = Path(__file__).parent / "alerts"
    
    def validate_email_config(self) -> bool:
        required_fields = [self.SENDER_EMAIL, self.SENDER_PASSWORD, self.RECEIVER_EMAIL]
        return all(field is not None for field in required_fields)
    
    def get_cascade_path(self) -> str:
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
    
    def update_confidence_threshold(self, new_threshold: float):
        self.CONFIDENCE_THRESHOLD = new_threshold
        print(f"Updated confidence threshold to: {new_threshold}%")
    
    def get_recognition_params(self) -> dict:
        return {
            'scaleFactor': 1.1,
            'minNeighbors': 5,
            'minSize': (50, 50),
            'maxSize': (300, 300)
        }
"""
Face Manager Module
Handles face detection, recognition, and training
"""

import cv2
import numpy as np
import json
import shutil
from pathlib import Path
from typing import List, Tuple, Optional
from PIL import Image

from config import Config


class FaceManager:
    """Manages face detection, recognition, and training"""
    
    def __init__(self):
        self.config = Config()
        self.face_cascade = cv2.CascadeClassifier(self.config.get_cascade_path())
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        
        # Load existing model if available
        self.load_model()
    
    def load_model(self):
        """Load the trained model and people database"""
        if self.config.MODEL_PATH.exists() and self.config.PEOPLE_DB_PATH.exists():
            try:
                self.recognizer.read(str(self.config.MODEL_PATH))
                print("Loaded existing face recognition model")
            except Exception as e:
                print(f"Warning: Could not load existing model: {e}")
    
    def get_registered_people(self) -> List[str]:
        """Get list of all registered people"""
        if not self.config.PEOPLE_DB_PATH.exists():
            return []
        
        try:
            with open(self.config.PEOPLE_DB_PATH, 'r') as f:
                data = json.load(f)
                return list(data.keys())
        except Exception:
            return []
    
    def get_person_id(self, name: str) -> int:
        """Get or create a person ID for the given name"""
        people = self.get_people_database()
        
        if name not in people:
            # Assign new ID
            existing_ids = list(people.values()) if people else []
            new_id = max(existing_ids, default=0) + 1
            people[name] = new_id
            self.save_people_database(people)
        
        return people[name]
    
    def get_people_database(self) -> dict:
        """Load the people database"""
        if not self.config.PEOPLE_DB_PATH.exists():
            return {}
        
        try:
            with open(self.config.PEOPLE_DB_PATH, 'r') as f:
                return json.load(f)
        except Exception:
            return {}
    
    def save_people_database(self, people: dict):
        """Save the people database"""
        with open(self.config.PEOPLE_DB_PATH, 'w') as f:
            json.dump(people, f, indent=2)
    
    def capture_face_sample(self, frame: np.ndarray, name: str, sample_index: int) -> bool:
        """Capture a face sample from the frame"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(100, 100)
        )
        
        if len(faces) == 0:
            return False
        
        # Use the largest face
        (x, y, w, h) = max(faces, key=lambda face: face[2] * face[3])
        
        # Extract face region
        face_roi = gray[y:y+h, x:x+w]
        
        # Create person directory
        person_dir = self.config.DATASET_DIR / name
        person_dir.mkdir(exist_ok=True)
        
        # Save face sample
        filename = person_dir / f"{name}_{sample_index:03d}.jpg"
        cv2.imwrite(str(filename), face_roi)
        
        return True
    
    def train_model(self):
        """Train the face recognition model with all available data"""
        faces = []
        labels = []
        
        people_db = self.get_people_database()
        
        # Collect all face samples
        for person_dir in self.config.DATASET_DIR.iterdir():
            if not person_dir.is_dir():
                continue
                
            person_name = person_dir.name
            person_id = self.get_person_id(person_name)
            
            for image_path in person_dir.glob("*.jpg"):
                try:
                    # Load image
                    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        faces.append(img)
                        labels.append(person_id)
                except Exception as e:
                    print(f"Warning: Could not load {image_path}: {e}")
        
        if len(faces) == 0:
            print("No face samples found for training")
            return False
        
        # Train the recognizer
        print(f"Training model with {len(faces)} samples...")
        self.recognizer.train(faces, np.array(labels))
        
        # Save the model
        self.recognizer.save(str(self.config.MODEL_PATH))
        print(f"Model saved to {self.config.MODEL_PATH}")
        
        return True
    
    def recognize_faces(self, frame: np.ndarray) -> List[Tuple[int, int, int, int, str, float]]:
        """
        Recognize faces in the frame
        Returns: List of (x, y, w, h, name, confidence) tuples
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(50, 50)
        )
        
        results = []
        people_db = self.get_people_database()
        
        # Create reverse lookup for IDs to names
        id_to_name = {v: k for k, v in people_db.items()}
        
        for (x, y, w, h) in faces:
            face_roi = gray[y:y+h, x:x+w]
            
            # Skip if model is not trained
            if not self.config.MODEL_PATH.exists():
                results.append((x, y, w, h, "Unknown", 0.0))
                continue
            
            try:
                # Predict
                person_id, confidence = self.recognizer.predict(face_roi)
                
                # Convert confidence to percentage (lower is better for LBPH)
                confidence_percent = 100 - confidence
                
                if confidence < (100 - self.config.CONFIDENCE_THRESHOLD):
                    name = id_to_name.get(person_id, "Unknown")
                else:
                    name = "Unknown"
                    confidence_percent = 0.0
                
                results.append((x, y, w, h, name, confidence_percent))
                
            except Exception as e:
                print(f"Recognition error: {e}")
                results.append((x, y, w, h, "Unknown", 0.0))
        
        return results
    
    def remove_person(self, name: str) -> bool:
        """Remove a person from the system"""
        people_db = self.get_people_database()
        
        if name not in people_db:
            print(f"Person '{name}' not found in database")
            return False
        
        # Remove from database
        del people_db[name]
        self.save_people_database(people_db)
        
        # Remove dataset directory
        person_dir = self.config.DATASET_DIR / name
        if person_dir.exists():
            shutil.rmtree(person_dir)
        
        # Retrain model if there are still people left
        if people_db:
            self.train_model()
            self.load_model()
        else:
            # Remove model files if no people left
            if self.config.MODEL_PATH.exists():
                self.config.MODEL_PATH.unlink()
        
        print(f"Removed '{name}' from the system")
        return True
#!/usr/bin/env python3
"""
Professional Face Recognition System
A clean, maintainable solution for face detection and recognition
"""

import cv2
import os
import json
import time
import argparse
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from config import Config
from face_manager import FaceManager
from email_notifier import EmailNotifier


class FaceRecognitionSystem:
    def __init__(self):
        self.config = Config()
        self.face_manager = FaceManager()
        self.email_notifier = EmailNotifier()
        
        # Detection state management
        self.last_unknown_detection = None
        self.current_unknown_person = None
        self.detection_cooldown = timedelta(seconds=self.config.DETECTION_COOLDOWN)
        
        # Performance optimization
        self.frame_skip = self.config.FRAME_SKIP_COUNT
        self.frame_counter = 0
        
    def add_person(self, name: str) -> bool:
        """Add a new person to the recognition system"""
        print(f"Adding person: {name}")
        print("Position yourself in front of the camera and press 's' to start capturing")
        print("Press 'q' to quit without saving")
        
        cap = cv2.VideoCapture(self.config.CAMERA_INDEX)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        if not cap.isOpened():
            print("Error: Could not open camera")
            return False
            
        samples_collected = 0
        collecting = False
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Display frame with instructions
            display_frame = frame.copy()
            status_text = f"Samples: {samples_collected}/{self.config.SAMPLES_COUNT}"
            if collecting:
                status_text += " - COLLECTING"
            else:
                status_text += " - Press 's' to start"
                
            cv2.putText(display_frame, status_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(display_frame, f"Adding: {name}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            
            cv2.imshow('Add Person', display_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                collecting = True
                
            if collecting and samples_collected < self.config.SAMPLES_COUNT:
                success = self.face_manager.capture_face_sample(frame, name, samples_collected)
                if success:
                    samples_collected += 1
                    print(f"Sample {samples_collected} captured")
                    time.sleep(0.1)  # Small delay between captures
                    
                if samples_collected >= self.config.SAMPLES_COUNT:
                    print(f"Collected {samples_collected} samples for {name}")
                    break
                    
        cap.release()
        cv2.destroyAllWindows()
        
        if samples_collected > 0:
            print("Training model...")
            self.face_manager.train_model()
            print(f"Successfully added {name} to the system!")
            return True
        else:
            print("No samples collected. Person not added.")
            return False
    
    def list_people(self):
        """List all registered people"""
        people = self.face_manager.get_registered_people()
        if people:
            print("Registered people:")
            for i, person in enumerate(people, 1):
                print(f"{i}. {person}")
        else:
            print("No people registered yet.")
    
    def remove_person(self, name: str) -> bool:
        """Remove a person from the system"""
        return self.face_manager.remove_person(name)
    
    def should_send_alert(self, person_id: str) -> bool:
        """Check if we should send an alert for this unknown person"""
        now = datetime.now()
        
        # If this is a new unknown person or enough time has passed
        if (self.current_unknown_person != person_id or 
            self.last_unknown_detection is None or
            now - self.last_unknown_detection > self.detection_cooldown):
            
            self.current_unknown_person = person_id
            self.last_unknown_detection = now
            return True
        
        return False
    
    def start_detection(self):
        """Start the face detection and recognition"""
        print("Starting face detection...")
        print("Press 'q' to quit, 'r' to reset unknown person tracking")
        
        cap = cv2.VideoCapture(self.config.CAMERA_INDEX)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)  # Set FPS for better performance
        
        if not cap.isOpened():
            print("Error: Could not open camera")
            return
            
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Skip frames for better performance
            self.frame_counter += 1
            if self.frame_counter % self.frame_skip != 0:
                cv2.imshow('Face Recognition', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue
            
            # Process frame
            results = self.face_manager.recognize_faces(frame)
            
            # Draw results on frame
            display_frame = frame.copy()
            unknown_detected = False
            
            for (x, y, w, h, name, confidence) in results:
                color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                cv2.rectangle(display_frame, (x, y), (x + w, y + h), color, 2)
                
                label = f"{name}"
                if name != "Unknown":
                    label += f" ({confidence:.1f}%)"
                    
                cv2.putText(display_frame, label, (x, y - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                
                # Handle unknown person detection
                if name == "Unknown":
                    unknown_detected = True
                    person_id = f"unknown_{x}_{y}"  # Simple ID based on position
                    
                    if self.should_send_alert(person_id):
                        print("Unknown person detected! Sending alert...")
                        
                        # Save image
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        filename = f"unknown_person_{timestamp}.jpg"
                        filepath = self.config.ALERTS_DIR / filename
                        cv2.imwrite(str(filepath), frame)
                        
                        # Send email alert
                        try:
                            self.email_notifier.send_alert(str(filepath))
                            print("Alert sent successfully!")
                        except Exception as e:
                            print(f"Failed to send alert: {e}")
            
            # Reset unknown person tracking if no unknown faces detected
            if not unknown_detected:
                self.current_unknown_person = None
            
            # Add timestamp to display
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            cv2.putText(display_frame, timestamp, (10, display_frame.shape[0] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow('Face Recognition', display_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                print("Reset unknown person tracking")
                self.current_unknown_person = None
                self.last_unknown_detection = None
        
        cap.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description='Face Recognition System')
    parser.add_argument('action', choices=['add', 'detect', 'list', 'remove'],
                       help='Action to perform')
    parser.add_argument('--name', type=str, help='Person name (for add/remove actions)')
    
    args = parser.parse_args()
    
    system = FaceRecognitionSystem()
    
    if args.action == 'add':
        if not args.name:
            name = input("Enter person name: ").strip()
        else:
            name = args.name
            
        if not name:
            print("Error: Name cannot be empty")
            return
            
        system.add_person(name)
        
    elif args.action == 'detect':
        system.start_detection()
        
    elif args.action == 'list':
        system.list_people()
        
    elif args.action == 'remove':
        if not args.name:
            name = input("Enter person name to remove: ").strip()
        else:
            name = args.name
            
        if system.remove_person(name):
            print(f"Successfully removed {name}")
        else:
            print(f"Failed to remove {name}")


if __name__ == "__main__":
    main()
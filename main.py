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
        
        # Debugging flags
        self.debug_mode = False
        
        # Check system status
        self._check_system_status()
        
    def _check_system_status(self):
        print("=== System Status Check ===")
        
        # Check if model exists
        if self.config.MODEL_PATH.exists():
            print(f"✓ Model found: {self.config.MODEL_PATH}")
        else:
            print(f"✗ Model not found: {self.config.MODEL_PATH}")
            print("  Run 'python main.py add --name <person>' first to train the model")
        
        # Check people database
        people = self.face_manager.get_registered_people()
        if people:
            print(f"✓ Registered people ({len(people)}): {', '.join(people)}")
        else:
            print("✗ No people registered")
        
        # Check cascade file
        try:
            cascade_path = self.config.get_cascade_path()
            print(f"✓ Cascade file: {cascade_path}")
        except Exception as e:
            print(f"✗ Cascade file error: {e}")
        
        print("=" * 30)
    
    def add_person(self, name: str) -> bool:
        print(f"Adding person: {name}")
        print("Position yourself in front of the camera and press 's' to start capturing")
        print("Press 'q' to quit without saving")
        print("Press 'd' to toggle debug mode")
        
        cap = cv2.VideoCapture(self.config.CAMERA_INDEX)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer for real-time
        
        if not cap.isOpened():
            print("Error: Could not open camera")
            return False
            
        samples_collected = 0
        collecting = False
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Test face detection during training
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_manager.face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100)
            )
            
            # Display frame with instructions
            display_frame = frame.copy()
            
            # Draw detected faces
            for (x, y, w, h) in faces:
                cv2.rectangle(display_frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
                cv2.putText(display_frame, "Face Detected", (x, y - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
            
            status_text = f"Samples: {samples_collected}/{self.config.SAMPLES_COUNT}"
            if collecting:
                status_text += " - COLLECTING"
            else:
                status_text += " - Press 's' to start"
                
            face_status = f"Faces detected: {len(faces)}"
            
            cv2.putText(display_frame, status_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(display_frame, f"Adding: {name}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            cv2.putText(display_frame, face_status, (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            
            cv2.imshow('Add Person', display_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                collecting = True
            elif key == ord('d'):
                self.debug_mode = not self.debug_mode
                print(f"Debug mode: {'ON' if self.debug_mode else 'OFF'}")
                
            if collecting and samples_collected < self.config.SAMPLES_COUNT:
                if len(faces) > 0:  # Only capture if face is detected
                    success = self.face_manager.capture_face_sample(frame, name, samples_collected)
                    if success:
                        samples_collected += 1
                        print(f"Sample {samples_collected}/{self.config.SAMPLES_COUNT} captured")
                        time.sleep(0.2)  # Delay between captures
                else:
                    print("No face detected, position yourself properly...")
                    
                if samples_collected >= self.config.SAMPLES_COUNT:
                    print(f"Collected {samples_collected} samples for {name}")
                    break
                    
        cap.release()
        cv2.destroyAllWindows()
        
        if samples_collected > 0:
            print("Training model...")
            success = self.face_manager.train_model()
            if success:
                # Reload the model
                self.face_manager.load_model()
                print(f"Successfully added {name} to the system!")
                return True
            else:
                print("Failed to train model")
                return False
        else:
            print("No samples collected. Person not added.")
            return False
    
    def list_people(self):
        people = self.face_manager.get_registered_people()
        if people:
            print("Registered people:")
            for i, person in enumerate(people, 1):
                print(f"{i}. {person}")
                
            # Show sample counts
            print("\nSample counts:")
            for person in people:
                person_dir = self.config.DATASET_DIR / person
                if person_dir.exists():
                    sample_count = len(list(person_dir.glob("*.jpg")))
                    print(f"  {person}: {sample_count} samples")
        else:
            print("No people registered yet.")
    
    def remove_person(self, name: str) -> bool:
        return self.face_manager.remove_person(name)
    
    def should_send_alert(self, person_id: str) -> bool:
        now = datetime.now()
        
        # If this is a new unknown person or enough time has passed
        if (self.current_unknown_person != person_id or 
            self.last_unknown_detection is None or
            now - self.last_unknown_detection > self.detection_cooldown):
            
            self.current_unknown_person = person_id
            self.last_unknown_detection = now
            return True
        
        return False
    
    def test_recognition(self):
        print("Testing face recognition...")
        print("Press 'q' to quit, 'd' to toggle debug mode")
        
        cap = cv2.VideoCapture(self.config.CAMERA_INDEX)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce lag
        
        if not cap.isOpened():
            print("Error: Could not open camera")
            return
        
        fps_counter = 0
        fps_start_time = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process every frame for testing
            results = self.face_manager.recognize_faces(frame)
            
            # Draw results
            display_frame = frame.copy()
            
            for (x, y, w, h, name, confidence) in results:
                color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                cv2.rectangle(display_frame, (x, y), (x + w, y + h), color, 2)
                
                label = f"{name}"
                if name != "Unknown":
                    label += f" ({confidence:.1f}%)"
                else:
                    label += " (Unknown)"
                    
                cv2.putText(display_frame, label, (x, y - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                
                if self.debug_mode:
                    # Show raw confidence for debugging
                    debug_label = f"Raw conf: {confidence:.2f}"
                    cv2.putText(display_frame, debug_label, (x, y + h + 20),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            
            # Calculate and display FPS
            fps_counter += 1
            if fps_counter % 30 == 0:
                fps_end_time = time.time()
                fps = 30 / (fps_end_time - fps_start_time)
                fps_start_time = fps_end_time
                print(f"FPS: {fps:.1f}, Faces detected: {len(results)}")
            
            # Add info overlay
            info_text = f"Faces: {len(results)}"
            if self.debug_mode:
                info_text += " | DEBUG ON"
                
            cv2.putText(display_frame, info_text, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            cv2.imshow('Face Recognition Test', display_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('d'):
                self.debug_mode = not self.debug_mode
                print(f"Debug mode: {'ON' if self.debug_mode else 'OFF'}")
        
        cap.release()
        cv2.destroyAllWindows()
    
    def start_detection(self):
        print("Starting face detection...")
        print("Press 'q' to quit, 'r' to reset unknown person tracking")
        print("Press 'd' to toggle debug mode, 't' to test recognition only")
        
        cap = cv2.VideoCapture(self.config.CAMERA_INDEX)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce lag
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        if not cap.isOpened():
            print("Error: Could not open camera")
            return
        
        # Performance tracking
        frame_times = []
        last_fps_print = time.time()
        
        while True:
            frame_start_time = time.time()
            
            ret, frame = cap.read()
            if not ret:
                break
            
            # Skip frames for better performance
            self.frame_counter += 1
            process_frame = (self.frame_counter % self.frame_skip == 0)
            
            display_frame = frame.copy()
            
            if process_frame:
                # Process frame
                results = self.face_manager.recognize_faces(frame)
                
                # Draw results on frame
                unknown_detected = False
                
                for (x, y, w, h, name, confidence) in results:
                    color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                    cv2.rectangle(display_frame, (x, y), (x + w, y + h), color, 2)
                    
                    label = f"{name}"
                    if name != "Unknown":
                        label += f" ({confidence:.1f}%)"
                    else:
                        unknown_detected = True
                        
                    cv2.putText(display_frame, label, (x, y - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    
                    if self.debug_mode:
                        # Show additional debug info
                        debug_info = f"Pos:({x},{y}) Size:{w}x{h}"
                        cv2.putText(display_frame, debug_info, (x, y + h + 15),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)
                    
                    # Handle unknown person detection with reduced frequency
                    if name == "Unknown":
                        person_id = f"unknown_{x//50}_{y//50}"  # Group nearby detections
                        
                        if self.should_send_alert(person_id):
                            print("Unknown person detected! Sending alert...")
                            
                            # Save image
                            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                            filename = f"unknown_person_{timestamp}.jpg"
                            filepath = self.config.ALERTS_DIR / filename
                            cv2.imwrite(str(filepath), frame)
                            print(f"Alert image saved: {filepath}")
                            
                            # Send email alert (if configured)
                            if self.email_notifier.validate_config():
                                try:
                                    success = self.email_notifier.send_alert(str(filepath))
                                    if success:
                                        print("Alert email sent successfully!")
                                    else:
                                        print("Failed to send alert email")
                                except Exception as e:
                                    print(f"Email error: {e}")
                            else:
                                print("Email not configured - alert saved locally only")
                
                # Reset unknown person tracking if no unknown faces detected
                if not unknown_detected:
                    if self.current_unknown_person is not None:
                        print("Unknown person left the area")
                    self.current_unknown_person = None
            
            # Add status overlay
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            cv2.putText(display_frame, timestamp, (10, display_frame.shape[0] - 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            status = f"Frame: {self.frame_counter} | Skip: {self.frame_skip}"
            if self.debug_mode:
                status += " | DEBUG"
            cv2.putText(display_frame, status, (10, display_frame.shape[0] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            
            cv2.imshow('Face Recognition', display_frame)
            
            # Performance monitoring
            frame_time = time.time() - frame_start_time
            frame_times.append(frame_time)
            
            # Print FPS periodically
            if time.time() - last_fps_print > 5.0:  # Every 5 seconds
                if frame_times:
                    avg_frame_time = sum(frame_times[-30:]) / min(len(frame_times), 30)
                    fps = 1.0 / avg_frame_time if avg_frame_time > 0 else 0
                    print(f"Average FPS: {fps:.1f}")
                last_fps_print = time.time()
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                print("Reset unknown person tracking")
                self.current_unknown_person = None
                self.last_unknown_detection = None
            elif key == ord('d'):
                self.debug_mode = not self.debug_mode
                print(f"Debug mode: {'ON' if self.debug_mode else 'OFF'}")
            elif key == ord('t'):
                print("Switching to test mode...")
                cap.release()
                cv2.destroyAllWindows()
                self.test_recognition()
                return
        
        cap.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description='Face Recognition System')
    parser.add_argument('action', choices=['add', 'detect', 'list', 'remove', 'test'],
                       help='Action to perform')
    parser.add_argument('--name', type=str, help='Person name (for add/remove actions)')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    
    args = parser.parse_args()
    
    system = FaceRecognitionSystem()
    
    if args.debug:
        system.debug_mode = True
        print("Debug mode enabled")
    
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
        
    elif args.action == 'test':
        system.test_recognition()
        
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
# Face Recognition SMTP app

Setting up dev environment:

```bash
python3 -m venv venv
source venv/bin/activate
pip3 install -r requirements.txt
```

Test camera:
```bash
python3 cam_test.py
```


A clean, maintainable Python-based face recognition system for security monitoring with email alerts.

## Features

✅ Unlimited users - No hardcoded user limits  
✅ Environment-based configuration - Secure credential storage  
✅ Smart alert system - Prevents spam with cooldown periods  
✅ CLI interface - Easy-to-use commands  
✅ Performance optimized - Frame skipping and efficient processing  
✅ Professional email alerts - With image attachments  
✅ Modular design - Clean, maintainable code structure  

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Set up configuration**:
```bash
cp .env.template .env
# Edit .env with your email credentials and settings
```

4. **Download Haar Cascade file** (if not using OpenCV's built-in):
   - Place `haarcascade_frontalface_default.xml` in the `data/` directory
   - Or the system will use



This is a professional face recognition system that can detect and recognize faces, sending email alerts when unknown persons are detected. Here's how to use it:

## Setup

1. **Install Dependencies**
```bash
pip install opencv-python opencv-contrib-python pillow python-dotenv numpy
```

2. **Configure Environment**
   - Copy the `.env.example` to `.env`
   - Fill in your email settings (use Gmail App Password, not regular password)
   - Adjust detection parameters as needed

3. **File Structure**
```
face_recognition_system/
├── main.py
├── config.py
├── face_manager.py
├── email_notifier.py
├── .env
├── data/
├── dataset/
├── models/
└── alerts/
```

## Usage CommandsThe system works in a simple workflow:

1. **Setup Phase**: Configure your environment and install dependencies
2. **Training Phase**: Add known people using `python main.py add`
3. **Detection Phase**: Run `python main.py detect` to start monitoring
4. **Alert Phase**: System automatically sends emails when unknown faces are detected

The system is designed to be robust and professional, with features like:
- Confidence-based recognition
- Alert cooldown to prevent spam
- Performance optimization through frame skipping
- Modular design for easy customization
- Comprehensive error handling

Would you like me to explain any specific part in more detail or help you with the setup process?




--



# Face Recognition System Usage Guide

## Basic Commands

### 1. Add a New Person
```bash
python main.py add --name "John Doe"
# or
python main.py add
# (will prompt for name)
```
- Position yourself in front of the camera
- Press 's' to start collecting face samples
- System will collect 30 samples by default
- Press 'q' to quit without saving

### 2. Start Detection Mode
```bash
python main.py detect
```
- Starts real-time face detection and recognition
- Shows live camera feed with face rectangles and names
- Sends email alerts when unknown persons are detected
- Press 'q' to quit
- Press 'r' to reset unknown person tracking

### 3. List Registered People
```bash
python main.py list
```
Shows all people currently registered in the system.

### 4. Remove a Person
```bash
python main.py remove --name "John Doe"
# or
python main.py remove
# (will prompt for name)
```
Removes the person from the database and retrains the model.

## Configuration Options

### Detection Settings
- **CONFIDENCE_THRESHOLD**: Recognition confidence (0-100, higher = stricter)
- **SAMPLES_COUNT**: Number of face samples per person during training
- **DETECTION_COOLDOWN**: Seconds between alerts for the same unknown person
- **FRAME_SKIP_COUNT**: Process every nth frame (higher = better performance)

### Email Settings
- **SMTP_SERVER**: Email server (default: Gmail)
- **SMTP_PORT**: Server port (587 for Gmail)
- **SENDER_EMAIL**: Your email address
- **SENDER_PASSWORD**: App password (not regular password for Gmail)
- **RECEIVER_EMAIL**: Where to send alerts

## Tips for Best Results

### Training Phase
1. **Good Lighting**: Train in well-lit conditions
2. **Multiple Angles**: Move your head slightly during sample collection
3. **Consistent Distance**: Stay at a consistent distance from camera
4. **Clear View**: Ensure face is clearly visible and unobstructed

### Detection Phase
1. **Camera Position**: Mount camera at eye level if possible
2. **Lighting**: Ensure adequate lighting in detection area
3. **Background**: Avoid cluttered backgrounds when possible
4. **Multiple People**: System can detect multiple faces simultaneously

## Troubleshooting

### Common Issues

**Camera not detected:**
- Check camera index in `.env` file
- Try different CAMERA_INDEX values (0, 1, 2, etc.)

**Email alerts not working:**
- Verify email configuration in `.env`
- Use App Password for Gmail (not regular password)
- Test email config with a simple test script

**Poor recognition accuracy:**
- Increase SAMPLES_COUNT for more training data
- Adjust CONFIDENCE_THRESHOLD
- Retrain with better quality samples
- Ensure consistent lighting conditions

**Performance issues:**
- Increase FRAME_SKIP_COUNT to process fewer frames
- Reduce camera resolution in code if needed
- Close other applications using camera/CPU

## Security Features

### Alert System
- Automatically detects unknown faces
- Saves images of unknown persons
- Sends email notifications with attached images
- Cooldown period prevents spam alerts

### Privacy Protection
- All data stored locally
- No cloud dependencies for face recognition
- Email alerts only sent when configured

## File Locations

- **Face samples**: `dataset/[person_name]/`
- **Trained model**: `models/face_model.yml`
- **People database**: `models/people.json`
- **Alert images**: `alerts/unknown_person_[timestamp].jpg`

## Advanced Usage

### Batch Operations
You can modify the system for batch operations by directly calling class methods:

```python
from main import FaceRecognitionSystem

system = FaceRecognitionSystem()

# Add multiple people programmatically
people = ["Alice", "Bob", "Charlie"]
for person in people:
    system.add_person(person)

# Check registered people
system.list_people()
```

### Custom Integration
The modular design allows integration with other systems:
- Use `FaceManager` for just recognition without alerts
- Use `EmailNotifier` for custom alert systems
- Extend `Config` class for additional settings
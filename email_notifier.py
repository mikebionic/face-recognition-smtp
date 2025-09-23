"""
Email Notifier Module
Handles sending email alerts with attachments
"""

import smtplib
import os
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email import encoders
from pathlib import Path
from datetime import datetime

from config import Config


class EmailNotifier:
    """Handles email notifications for security alerts"""
    
    def __init__(self):
        self.config = Config()
    
    def validate_config(self) -> bool:
        """Validate email configuration"""
        if not self.config.validate_email_config():
            print("Warning: Email configuration incomplete. Alerts will not be sent.")
            print("Please check your .env file for email settings.")
            return False
        return True
    
    def send_alert(self, image_path: str) -> bool:
        """
        Send security alert email with image attachment
        
        Args:
            image_path: Path to the image file to attach
            
        Returns:
            bool: True if email sent successfully, False otherwise
        """
        if not self.validate_config():
            return False
        
        try:
            # Create message
            msg = MIMEMultipart()
            msg['From'] = self.config.SENDER_EMAIL
            msg['To'] = self.config.RECEIVER_EMAIL
            msg['Subject'] = self.config.ALERT_SUBJECT
            
            # Create email body
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            body = f"""
{self.config.ALERT_MESSAGE}

Detection Details:
- Time: {timestamp}
- Image: {os.path.basename(image_path)}

This is an automated security alert from your face recognition system.
            """.strip()
            
            msg.attach(MIMEText(body, 'plain'))
            
            # Attach image if it exists
            if os.path.exists(image_path):
                self._attach_image(msg, image_path)
            else:
                print(f"Warning: Image file not found: {image_path}")
            
            # Send email
            server = smtplib.SMTP(self.config.SMTP_SERVER, self.config.SMTP_PORT)
            server.starttls()
            server.login(self.config.SENDER_EMAIL, self.config.SENDER_PASSWORD)
            
            text = msg.as_string()
            server.sendmail(self.config.SENDER_EMAIL, self.config.RECEIVER_EMAIL, text)
            server.quit()
            
            print(f"Alert email sent successfully to {self.config.RECEIVER_EMAIL}")
            return True
            
        except Exception as e:
            print(f"Failed to send email alert: {e}")
            return False
    
    def _attach_image(self, msg: MIMEMultipart, image_path: str):
        """Attach image file to email message"""
        try:
            with open(image_path, "rb") as attachment:
                part = MIMEBase('application', 'octet-stream')
                part.set_payload(attachment.read())
            
            encoders.encode_base64(part)
            
            filename = os.path.basename(image_path)
            part.add_header(
                'Content-Disposition',
                f'attachment; filename= {filename}'
            )
            
            msg.attach(part)
            
        except Exception as e:
            print(f"Warning: Could not attach image {image_path}: {e}")
    
    def test_email_config(self) -> bool:
        """Test email configuration by sending a test message"""
        if not self.validate_config():
            return False
        
        try:
            msg = MIMEMultipart()
            msg['From'] = self.config.SENDER_EMAIL
            msg['To'] = self.config.RECEIVER_EMAIL
            msg['Subject'] = "Face Recognition System - Test Email"
            
            body = f"""
This is a test email from your Face Recognition System.

If you receive this message, your email configuration is working correctly.

Test sent at: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
            """.strip()
            
            msg.attach(MIMEText(body, 'plain'))
            
            server = smtplib.SMTP(self.config.SMTP_SERVER, self.config.SMTP_PORT)
            server.starttls()
            server.login(self.config.SENDER_EMAIL, self.config.SENDER_PASSWORD)
            
            text = msg.as_string()
            server.sendmail(self.config.SENDER_EMAIL, self.config.RECEIVER_EMAIL, text)
            server.quit()
            
            print("Test email sent successfully!")
            return True
            
        except Exception as e:
            print(f"Test email failed: {e}")
            return False
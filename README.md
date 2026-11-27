

# IoT-Based Smart Surveillance System

## Description

An IoT-based surveillance system using Raspberry Pi and Python. It detects humans and animals using YOLOv8 and provides alerts based on registered identities.

## Technologies Used

- Python
- Raspberry Pi Zero W
- YOLOv8
- OpenCV
- FastAPI
- RTSP

## Main Files

- `app.py` – Main application.
- `main_system_3.py` – Detection and alert system.
- `register.py` – Registration system.
- `requirements.txt` – Required Python libraries.

## Installation

1. Clone the repository:
   ```
   git clone YOUR_REPOSITORY_URL
   ```
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Run the application:
   ```
   python app.py
   ```

## Features

- Human and animal detection.
- Identity-based recognition.
- Real-time surveillance.
- Buzzer alerts for unknown entities.


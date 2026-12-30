# 3D Gesture-Controlled Robot Arm (PyBullet + MediaPipe + Flask)

A 3D robotic arm simulation and control project built with **PyBullet**, **MediaPipe Hands**, **OpenCV**, and **Flask-SocketIO**. It supports both a local desktop PyBullet GUI simulation with real-time hand-gesture/keyboard control and a web/mobile interface for remote control over Wi-Fi.

## Features

- **7-DOF Robotic Arm Simulation**: Uses the KUKA iiwa (`kuka_iiwa/model.urdf`) arm in PyBullet with a custom 2-finger prismatic gripper (`simple_gripper.urdf`) and inverse kinematics (IK) positioning.
- **Hand Gesture Control (MediaPipe + OpenCV)**:
  - Tracks 21 hand landmarks via webcam and maps palm position to the robot's 3D workspace (`x: 0.2–0.9`, `y: -0.5–0.5`, `z: 0.1–1.0`).
  - Open hand / fist detection for opening and closing the gripper with auto-grasp support.
- **Desktop GUI Mode (`roboticss.py`)**:
  - Interactive PyBullet 3D viewport with UI sliders for camera yaw/pitch/distance, camera target X/Y/Z, workspace zoom, speed multiplier, and quick-action buttons (Reset Arm, Open/Close Gripper).
  - Keyboard and gesture control modes with 3D hand landmark spheres rendered in the simulation.
- **Web & Mobile Control Interface (`web_app.py`)**:
  - Headless PyBullet backend with real-time WebSocket state synchronization via **Flask-SocketIO**.
  - Accessible from PC (`http://localhost:5000`) or mobile devices on the same Wi-Fi network (`http://<PC-IP>:5000`).
  - Directional movement controls, gripper open/close, home reset, and gesture-mode toggle.

## Project Structure

```text
project/
├── roboticss.py          # Standalone PyBullet GUI + MediaPipe gesture & keyboard control
├── web_app.py            # Flask + Socket.IO web server with headless PyBullet simulation
├── simple_gripper.urdf   # Custom 2-finger prismatic gripper URDF model
└── templates/
    └── index.html        # Web/mobile remote control UI
```

## Prerequisites

- **Python 3.9+**
- **Webcam** (optional, required for MediaPipe hand-gesture tracking)

## Installation

1. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS / Linux
   source venv/bin/activate
   ```

2. Install dependencies:
   ```bash
   pip install flask flask-socketio numpy pybullet scipy opencv-python mediapipe
   ```

## Usage

### Option 1: Desktop PyBullet GUI
Run the standalone 3D simulation with interactive PyBullet sliders and webcam gesture tracking:
```bash
python roboticss.py
```

### Option 2: Web & Mobile Remote Control
Start the Flask-SocketIO server:
```bash
python web_app.py
```
Then open `http://localhost:5000` on your PC or `http://<YOUR_PC_IP>:5000` on a mobile device connected to the same Wi-Fi network.

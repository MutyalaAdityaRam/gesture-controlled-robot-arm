"""
Flask Web App for Robot Arm Control
Access from PC: http://localhost:5000
Access from Mobile: http://YOUR_PC_IP:5000
"""

from flask import Flask, render_template, jsonify, request, Response
from flask_socketio import SocketIO, emit
import threading
import time
import numpy as np
import pybullet as p
import pybullet_data
from scipy.spatial.transform import Rotation as R
import cv2
import base64
import mediapipe as mp

app = Flask(__name__)
app.config['SECRET_KEY'] = 'robot_arm_secret_key'
socketio = SocketIO(app, cors_allowed_origins="*")

# Global state
robot_state = {
    'position': [0.5, 0.0, 0.5],
    'gripper_open': True,
    'object_grasped': False,
    'distance': 0.0,
    'mode': 'idle',
    'status': 'Ready'
}

# Camera objects
camera = None
camera_enabled = False

# MediaPipe Hands for gesture detection
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.66,
    min_tracking_confidence=0.6
)

# Gesture control state
gesture_enabled = False
last_hand_position = np.array([0.5, 0.0, 0.5])
smooth_alpha = 0.22

# PyBullet objects
arm_id = None
gripper_id = None
object_id = None
ee_link_index = None
num_joints = None
LEFT_FINGER = 0
RIGHT_FINGER = 1
grasp_constraint = None
auto_grasp_cooldown_counter = 120

# Parameters
AUTO_GRASP_DISTANCE = 1.5
AUTO_GRASP_COOLDOWN = 60
MOVEMENT_STEP = 0.02

def is_fist(lm):
    """Detect if hand is making a fist gesture."""
    tip_ids = [8, 12, 16, 20]
    mcp_ids = [5, 9, 13, 17]
    curled = sum(1 for tip, mcp in zip(tip_ids, mcp_ids)
                 if lm.landmark[tip].y > lm.landmark[mcp].y)
    thumb_folded = abs(lm.landmark[4].x - lm.landmark[3].x) < 0.05
    return curled >= 3 and thumb_folded

def is_open_hand(lm):
    """Detect if hand is open."""
    tip_ids = [8, 12, 16, 20]
    mcp_ids = [5, 9, 13, 17]
    return all(lm.landmark[t].y < lm.landmark[m].y
               for t, m in zip(tip_ids, mcp_ids))

def normalize_to_workspace(hand_x, hand_y, hand_z):
    """Map hand position to robot workspace."""
    x = 0.2 + hand_x * 0.7  # 0.2 to 0.9
    y = -0.5 + hand_y * 1.0  # -0.5 to 0.5
    z = 0.1 + hand_z * 0.9  # 0.1 to 1.0
    return [x, y, z]

def init_pybullet():
    """Initialize PyBullet simulation."""
    global arm_id, gripper_id, object_id, ee_link_index, num_joints, camera, camera_enabled
    
    p.connect(p.DIRECT)  # Headless mode for web app
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.resetSimulation()
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(1.0 / 240.0)
    
    p.loadURDF("plane.urdf")
    arm_id = p.loadURDF("kuka_iiwa/model.urdf", useFixedBase=True)
    num_joints = p.getNumJoints(arm_id)
    ee_link_index = num_joints - 1
    
    # Add object
    cube_size = 0.025
    object_visual = p.createVisualShape(p.GEOM_BOX, halfExtents=[cube_size, cube_size, cube_size], 
                                        rgbaColor=[0, 0.5, 1, 1])
    object_collision = p.createCollisionShape(p.GEOM_BOX, halfExtents=[cube_size, cube_size, cube_size])
    object_id = p.createMultiBody(baseMass=0.03,
                                  baseCollisionShapeIndex=object_collision,
                                  baseVisualShapeIndex=object_visual,
                                  basePosition=[0.8, 0.4, cube_size])
    p.changeDynamics(object_id, -1, lateralFriction=1.5, spinningFriction=0.1, rollingFriction=0.01)
    
    # Add gripper
    gripper_id = p.loadURDF("simple_gripper.urdf")
    p.createConstraint(arm_id, ee_link_index, gripper_id, -1, p.JOINT_FIXED, [0,0,0], [0,0,0.12], [0,0,0])
    p.changeDynamics(gripper_id, LEFT_FINGER, lateralFriction=3.0, spinningFriction=0.5, rollingFriction=0.1)
    p.changeDynamics(gripper_id, RIGHT_FINGER, lateralFriction=3.0, spinningFriction=0.5, rollingFriction=0.1)
    
    # Initialize webcam
    try:
        camera = cv2.VideoCapture(0)
        if camera.isOpened():
            camera_enabled = True
            print("[INFO] Webcam initialized")
        else:
            camera_enabled = False
            print("[WARNING] Webcam not available")
    except:
        camera_enabled = False
        print("[WARNING] Webcam initialization failed")
    
    print("[INFO] PyBullet initialized in headless mode")

def get_ee_position():
    """Get current end effector position."""
    if arm_id is None:
        return [0, 0, 0]
    link_state = p.getLinkState(arm_id, ee_link_index)
    return list(link_state[0])

def ik_move_to(target_position, steps=20):
    """Move robot using inverse kinematics."""
    orientation_quat = R.from_euler('xyz', [0, 3.14, 0]).as_quat()
    
    ik_solution = p.calculateInverseKinematics(
        arm_id, ee_link_index, 
        target_position,
        targetOrientation=orientation_quat.tolist(),
        maxNumIterations=100,
        residualThreshold=0.01
    )
    target_joints = np.array(ik_solution)[:num_joints]
    
    # Direct movement without interpolation for gesture mode
    for j in range(num_joints):
        info = p.getJointInfo(arm_id, j)
        if info[2] == p.JOINT_REVOLUTE:
            p.setJointMotorControl2(arm_id, j, p.POSITION_CONTROL,
                                   targetPosition=float(target_joints[j]),
                                   force=500, maxVelocity=3.0)
    
    for _ in range(steps):
        p.stepSimulation()
    
    return True

def set_gripper(target_pos, force=500):
    """Control gripper open/close."""
    current_left = p.getJointState(gripper_id, LEFT_FINGER)[0]
    current_right = p.getJointState(gripper_id, RIGHT_FINGER)[0]
    
    for step in range(1, 30 + 1):
        alpha = step / 30
        smooth_alpha = alpha * alpha * (3.0 - 2.0 * alpha)
        
        interpolated_left = current_left + smooth_alpha * (target_pos - current_left)
        interpolated_right = current_right + smooth_alpha * (target_pos - current_right)
        
        p.setJointMotorControl2(gripper_id, LEFT_FINGER, p.POSITION_CONTROL,
                               targetPosition=interpolated_left, force=force, maxVelocity=1.0)
        p.setJointMotorControl2(gripper_id, RIGHT_FINGER, p.POSITION_CONTROL,
                               targetPosition=interpolated_right, force=force, maxVelocity=1.0)
        p.stepSimulation()
        time.sleep(0.01)

def attach_object():
    """Attach object to gripper."""
    global grasp_constraint
    
    if grasp_constraint is not None:
        try:
            p.removeConstraint(grasp_constraint)
        except:
            pass
    
    gripper_state = p.getBasePositionAndOrientation(gripper_id)
    gripper_pos = list(gripper_state[0])
    
    grasp_pos = [gripper_pos[0], gripper_pos[1], gripper_pos[2]]
    p.resetBasePositionAndOrientation(object_id, grasp_pos, [0, 0, 0, 1])
    p.resetBaseVelocity(object_id, [0, 0, 0], [0, 0, 0])
    
    for _ in range(10):
        p.stepSimulation()
    
    grasp_constraint = p.createConstraint(gripper_id, -1, object_id, -1, p.JOINT_FIXED,
                                         [0, 0, 0], [0, 0, 0], [0, 0, 0])
    print("[GRASP] Object attached")

def detach_object():
    """Detach object from gripper."""
    global grasp_constraint
    
    if grasp_constraint is not None:
        try:
            p.removeConstraint(grasp_constraint)
            print("[RELEASE] Object released")
        except:
            pass
        grasp_constraint = None

def update_robot_state():
    """Update robot state continuously."""
    global robot_state, auto_grasp_cooldown_counter
    
    while True:
        if arm_id is not None:
            robot_state['position'] = get_ee_position()
            
            # Calculate distance to object
            ee_pos = np.array(robot_state['position'])
            obj_pos = np.array(p.getBasePositionAndOrientation(object_id)[0])
            distance = np.linalg.norm(ee_pos - obj_pos)
            robot_state['distance'] = float(distance)
            
            # Decrement cooldown
            if auto_grasp_cooldown_counter > 0:
                auto_grasp_cooldown_counter -= 1
            
            # Emit state to all connected clients
            socketio.emit('robot_state', robot_state)
        
        time.sleep(0.3)  # Update every 300ms for less network traffic

# Flask routes
@app.route('/')
def index():
    """Serve main page."""
    return render_template('index.html')

@app.route('/api/status')
def status():
    """Get robot status."""
    return jsonify(robot_state)

def generate_pybullet_frame():
    """Generate PyBullet workspace camera frames."""
    while True:
        if arm_id is not None:
            # Camera configuration - minimal resolution for best performance
            width, height = 240, 180
            fov = 60
            aspect = width / height
            near = 0.1
            far = 5.0
            
            # Camera position (viewing the workspace from an angle)
            camera_pos = [0.8, -0.8, 0.8]
            target_pos = [0.5, 0.0, 0.3]
            up_vector = [0, 0, 1]
            
            view_matrix = p.computeViewMatrix(camera_pos, target_pos, up_vector)
            projection_matrix = p.computeProjectionMatrixFOV(fov, aspect, near, far)
            
            # Capture image using software renderer (works in DIRECT mode)
            img_arr = p.getCameraImage(width, height, view_matrix, projection_matrix, 
                                      renderer=p.ER_TINY_RENDERER)
            
            # Extract RGB data (img_arr is a tuple: width, height, rgb, depth, seg)
            rgb_array = np.array(img_arr[2], dtype=np.uint8).reshape((height, width, 4))
            rgb = rgb_array[:, :, :3]  # Get RGB channels only (remove alpha)
            
            # Convert to JPEG with maximum compression
            _, buffer = cv2.imencode('.jpg', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 
                                    [cv2.IMWRITE_JPEG_QUALITY, 40])
            frame = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        
        time.sleep(0.15)  # ~6 FPS for minimum lag

def generate_webcam_frame():
    """Generate webcam frames with gesture detection."""
    global camera, camera_enabled, gesture_enabled, last_hand_position, robot_state
    
    while True:
        if camera_enabled and camera is not None:
            success, frame = camera.read()
            if success:
                # Flip frame horizontally to remove mirror effect
                frame = cv2.flip(frame, 1)
                
                # Process gestures if enabled
                if gesture_enabled:
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = hands.process(rgb_frame)
                    
                    if results.multi_hand_landmarks:
                        for hand_landmarks in results.multi_hand_landmarks:
                            # Draw hand landmarks
                            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                            
                            # Get hand position (using wrist)
                            wrist = hand_landmarks.landmark[0]
                            hand_x = 1.0 - wrist.x  # Flip X for natural control
                            hand_y = wrist.y
                            hand_z = 1.0 - wrist.z  # Flip Z
                            
                            # Smooth hand position
                            new_pos = np.array(normalize_to_workspace(hand_x, hand_y, hand_z))
                            last_hand_position = smooth_alpha * new_pos + (1 - smooth_alpha) * last_hand_position
                            
                            # Move robot to hand position
                            threading.Thread(target=ik_move_to, args=(last_hand_position.tolist(), 30), daemon=True).start()
                            
                            # Detect gestures
                            if is_fist(hand_landmarks):
                                cv2.putText(frame, 'FIST - Closing Gripper', (10, 30),
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                                if robot_state['gripper_open']:
                                    threading.Thread(target=close_gripper_gesture, daemon=True).start()
                            elif is_open_hand(hand_landmarks):
                                cv2.putText(frame, 'OPEN - Opening Gripper', (10, 30),
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                                if not robot_state['gripper_open']:
                                    threading.Thread(target=open_gripper_gesture, daemon=True).start()
                    
                    # Display gesture mode status
                    cv2.putText(frame, 'GESTURE MODE: ON', (10, frame.shape[0] - 10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                
                # Resize for web streaming - minimal resolution
                frame = cv2.resize(frame, (240, 180))
                
                # Maximum compression for reduced bandwidth
                _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 40])
                frame_bytes = buffer.tobytes()
                
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            else:
                # Camera error - show blank frame
                blank = np.zeros((180, 240, 3), dtype=np.uint8)
                cv2.putText(blank, 'Camera Error', (60, 90), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                _, buffer = cv2.imencode('.jpg', blank, [cv2.IMWRITE_JPEG_QUALITY, 40])
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        else:
            # No camera - show blank frame
            blank = np.zeros((180, 240, 3), dtype=np.uint8)
            cv2.putText(blank, 'No Camera', (60, 90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            _, buffer = cv2.imencode('.jpg', blank, [cv2.IMWRITE_JPEG_QUALITY, 40])
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        
        time.sleep(0.15)  # ~6 FPS for minimum lag

def close_gripper_gesture():
    """Close gripper from gesture."""
    global auto_grasp_cooldown_counter
    set_gripper(0.0, 500)
    robot_state['gripper_open'] = False
    
    if robot_state['distance'] < AUTO_GRASP_DISTANCE and auto_grasp_cooldown_counter == 0:
        attach_object()
        robot_state['object_grasped'] = True
        auto_grasp_cooldown_counter = AUTO_GRASP_COOLDOWN

def open_gripper_gesture():
    """Open gripper from gesture."""
    global auto_grasp_cooldown_counter
    set_gripper(0.04, 100)
    detach_object()
    robot_state['gripper_open'] = True
    robot_state['object_grasped'] = False
    auto_grasp_cooldown_counter = AUTO_GRASP_COOLDOWN

@app.route('/video/workspace')
def video_workspace():
    """Video streaming route for PyBullet workspace."""
    return Response(generate_pybullet_frame(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/video/webcam')
def video_webcam():
    """Video streaming route for webcam."""
    return Response(generate_webcam_frame(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')

# SocketIO events
@socketio.on('connect')
def handle_connect():
    """Handle client connection."""
    print('[INFO] Client connected')
    emit('robot_state', robot_state)

@socketio.on('move')
def handle_move(data):
    """Handle movement command."""
    direction = data.get('direction')
    distance = data.get('distance', MOVEMENT_STEP)
    
    robot_state['status'] = f'Moving {direction}'
    robot_state['mode'] = 'moving'
    
    current_pos = np.array(get_ee_position())
    target = current_pos.copy()
    
    direction_vectors = {
        'forward': [distance, 0, 0],
        'backward': [-distance, 0, 0],
        'left': [0, distance, 0],
        'right': [0, -distance, 0],
        'up': [0, 0, distance],
        'down': [0, 0, -distance]
    }
    
    if direction in direction_vectors:
        target += direction_vectors[direction]
    
    target[0] = np.clip(target[0], 0.2, 0.9)
    target[1] = np.clip(target[1], -0.5, 0.5)
    target[2] = np.clip(target[2], 0.1, 1.0)
    
    ik_move_to(target.tolist())
    
    robot_state['status'] = 'Ready'
    robot_state['mode'] = 'idle'
    emit('robot_state', robot_state, broadcast=True)

@socketio.on('gripper')
def handle_gripper(data):
    """Handle gripper control."""
    action = data.get('action')
    
    if action == 'open':
        robot_state['status'] = 'Opening gripper'
        set_gripper(0.04, 100)
        detach_object()
        robot_state['gripper_open'] = True
        robot_state['object_grasped'] = False
        global auto_grasp_cooldown_counter
        auto_grasp_cooldown_counter = AUTO_GRASP_COOLDOWN
        
    elif action == 'close':
        robot_state['status'] = 'Closing gripper'
        set_gripper(0.0, 500)
        robot_state['gripper_open'] = False
        
        # Check if we should grasp
        if robot_state['distance'] < AUTO_GRASP_DISTANCE and auto_grasp_cooldown_counter == 0:
            attach_object()
            robot_state['object_grasped'] = True
            robot_state['status'] = 'Object grasped!'
            auto_grasp_cooldown_counter = AUTO_GRASP_COOLDOWN
        else:
            robot_state['status'] = 'Gripper closed'
    
    robot_state['status'] = 'Ready'
    emit('robot_state', robot_state, broadcast=True)

@socketio.on('home')
def handle_home():
    """Move to home position."""
    robot_state['status'] = 'Moving home'
    robot_state['mode'] = 'moving'
    
    home_joints = [0, 0, 0, -1.57, 0, 1.0, 0]
    
    for i in range(min(num_joints, len(home_joints))):
        info = p.getJointInfo(arm_id, i)
        if info[2] in (p.JOINT_REVOLUTE, p.JOINT_PRISMATIC):
            p.setJointMotorControl2(arm_id, i, p.POSITION_CONTROL,
                                   targetPosition=home_joints[i], force=500, maxVelocity=2.0)
    
    for _ in range(100):
        p.stepSimulation()
        time.sleep(0.01)
    
    robot_state['status'] = 'Ready'
    robot_state['mode'] = 'idle'
    emit('robot_state', robot_state, broadcast=True)

@socketio.on('toggle_gesture')
def handle_toggle_gesture(data):
    """Toggle gesture control mode."""
    global gesture_enabled
    gesture_enabled = data.get('enabled', False)
    robot_state['status'] = f'Gesture mode: {"ON" if gesture_enabled else "OFF"}'
    print(f"[GESTURE] Mode: {gesture_enabled}")
    emit('gesture_state', {'enabled': gesture_enabled}, broadcast=True)

def get_local_ip():
    """Get local IP address."""
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except:
        return "localhost"

if __name__ == '__main__':
    # Initialize PyBullet
    init_pybullet()
    
    # Start state update thread
    state_thread = threading.Thread(target=update_robot_state, daemon=True)
    state_thread.start()
    
    local_ip = get_local_ip()
    
    print("\n" + "="*60)
    print("ROBOT ARM WEB INTERFACE".center(60))
    print("="*60)
    print(f"\n📱 Access from PC:      http://localhost:5000")
    print(f"📱 Access from Mobile:  http://{local_ip}:5000")
    print(f"\n💡 Make sure your mobile is on the same WiFi network!")
    print("="*60 + "\n")
    
    # Run Flask app
    socketio.run(app, host='0.0.0.0', port=5000, debug=False)

"""
Optimized Full 3D Robot Control (PyBullet + MediaPipe Hands)
NOW WITH:
- PyBullet UI Sliders:
  • Camera Yaw / Pitch / Distance
  • Camera Target X/Y/Z
  • Workspace Zoom (bring robot close/far)
  • Speed Multiplier
  • Reset Arm Button
  • Open Gripper Button
  • Close Gripper Button
- Hand spheres + 3D tracking
- Reliable fist detection
- NO SOUND
"""

import time
import cv2
import mediapipe as mp
import numpy as np
import pybullet as p
import pybullet_data
from scipy.spatial.transform import Rotation as R

# ---------------- PARAMETERS ----------------
CAM_FPS = 30
LOOP_SLEEP = 1.0 / 60.0
SPHERE_UPDATE_EVERY = 2
GESTURE_EVERY = 2
SMOOTH_POS_ALPHA = 0.22
SMOOTH_JOINT_ALPHA = 0.11
AUTO_GRASP_DISTANCE = 1.5  # Distance threshold for auto-grasp (1.5 meters = 150cm)
AUTO_GRASP_COOLDOWN = 60    # Frames to wait before next auto-grasp

# ---------------- RELIABLE GESTURE DETECTION ----------------
def is_fist(lm):
    tip_ids = [8, 12, 16, 20]
    mcp_ids = [5, 9, 13, 17]
    curled = sum(1 for tip, mcp in zip(tip_ids, mcp_ids)
                 if lm.landmark[tip].y > lm.landmark[mcp].y)

    thumb_folded = abs(lm.landmark[4].x - lm.landmark[3].x) < 0.05
    return curled >= 3 and thumb_folded

def is_open_hand(lm):
    tip_ids = [8,12,16,20]
    mcp_ids = [5,9,13,17]
    return all(lm.landmark[t].y < lm.landmark[m].y
               for t,m in zip(tip_ids,mcp_ids))

# ---------------- PyBullet initialization ----------------
p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.resetSimulation()
p.setGravity(0,0,-9.81)
p.loadURDF("plane.urdf")

arm_id = p.loadURDF("kuka_iiwa/model.urdf", useFixedBase=True)
num_joints = p.getNumJoints(arm_id)
ee_link_index = num_joints - 1

# Add a graspable object (small cube)
cube_size = 0.025
object_visual = p.createVisualShape(p.GEOM_BOX, halfExtents=[cube_size, cube_size, cube_size], 
                                    rgbaColor=[0, 0.5, 1, 1])
object_collision = p.createCollisionShape(p.GEOM_BOX, halfExtents=[cube_size, cube_size, cube_size])
object_id = p.createMultiBody(baseMass=0.03,
                              baseCollisionShapeIndex=object_collision,
                              baseVisualShapeIndex=object_visual,
                              basePosition=[0.8, 0.4, cube_size])  # On ground, away from robot
# Add friction to the object for better gripping
p.changeDynamics(object_id, -1, lateralFriction=1.5, spinningFriction=0.1, rollingFriction=0.01)
print("[INFO] Added graspable cube at position [0.8, 0.4, 0.025] on ground")

# Load 2-finger gripper
gripper_id = p.loadURDF("simple_gripper.urdf")
p.createConstraint(arm_id, ee_link_index,
                   gripper_id, -1,
                   p.JOINT_FIXED, [0,0,0],
                   [0,0,0.12], [0,0,0])
LEFT_FINGER = 0
RIGHT_FINGER = 1

# Add friction to gripper fingers for better gripping
p.changeDynamics(gripper_id, LEFT_FINGER, lateralFriction=3.0, spinningFriction=0.5, rollingFriction=0.1)
p.changeDynamics(gripper_id, RIGHT_FINGER, lateralFriction=3.0, spinningFriction=0.5, rollingFriction=0.1)

current_joint_positions = np.zeros(num_joints)

# ---------------- MediaPipe Hands ----------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Custom drawing specifications for better visibility
landmark_drawing_spec = mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3)
connection_drawing_spec = mp_draw.DrawingSpec(color=(0, 255, 255), thickness=2)

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.66,
    min_tracking_confidence=0.6
)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FPS, CAM_FPS)

smoothed_palm = np.array([0.5,0.5,0.0])
smoothed_quat = np.array([0,0,0,1])

# ---------------- Keyboard control state ----------------
keyboard_mode = False
keyboard_target = np.array([0.5, 0.0, 0.5])
keyboard_gripper_open = True
keyboard_step = 0.02  # Movement step size
keyboard_wrist_rotation = 0.0  # Wrist rotation angle

# ---------------- Hand spheres ----------------
def create_hand_model():
    ids=[]
    vis=p.createVisualShape(p.GEOM_SPHERE,radius=0.008,rgbaColor=[1,0,0,1])
    col=p.createCollisionShape(p.GEOM_SPHERE,radius=0.008)
    for _ in range(21):
        ids.append(p.createMultiBody(baseCollisionShapeIndex=col,
                                     baseVisualShapeIndex=vis))
    return ids

hand_ids = create_hand_model()

# ---------------- Helpers ----------------
def exp_smooth(prev,new,a):
    return prev + a*(new-prev)

def set_gripper_smooth(gripper_id, left_finger, right_finger, target_pos, force=500, steps=30):
    """Smoothly close or open gripper with simulation steps."""
    current_left = p.getJointState(gripper_id, left_finger)[0]
    current_right = p.getJointState(gripper_id, right_finger)[0]
    
    for step in range(1, steps + 1):
        alpha = step / steps
        # Smooth interpolation
        smooth_alpha = alpha * alpha * (3.0 - 2.0 * alpha)
        
        interpolated_left = current_left + smooth_alpha * (target_pos - current_left)
        interpolated_right = current_right + smooth_alpha * (target_pos - current_right)
        
        p.setJointMotorControl2(gripper_id, left_finger, p.POSITION_CONTROL,
                               targetPosition=interpolated_left, force=force, maxVelocity=1.0)
        p.setJointMotorControl2(gripper_id, right_finger, p.POSITION_CONTROL,
                               targetPosition=interpolated_right, force=force, maxVelocity=1.0)
        
        # Step simulation for physics
        p.stepSimulation()
        time.sleep(0.01)
    
    return True

def attach_object_to_gripper(object_id, gripper_id):
    """Create a fixed constraint to attach object to gripper."""
    global grasp_constraint
    
    # Remove old constraint if exists
    if grasp_constraint is not None:
        try:
            p.removeConstraint(grasp_constraint)
        except:
            pass
    
    # Get gripper center position
    gripper_state = p.getBasePositionAndOrientation(gripper_id)
    gripper_pos = list(gripper_state[0])
    gripper_orn = gripper_state[1]
    
    # Move object to gripper center (teleport for reliable grasp)
    # Position object slightly in front of gripper base
    grasp_pos = [gripper_pos[0], gripper_pos[1], gripper_pos[2]]
    
    # Reset object position and velocity to gripper position
    p.resetBasePositionAndOrientation(object_id, grasp_pos, [0, 0, 0, 1])
    p.resetBaseVelocity(object_id, [0, 0, 0], [0, 0, 0])
    
    # Small delay to let physics settle
    for _ in range(10):
        p.stepSimulation()
    
    # Now create fixed constraint at the new position
    grasp_constraint = p.createConstraint(
        gripper_id, -1,
        object_id, -1,
        p.JOINT_FIXED,
        [0, 0, 0],
        [0, 0, 0],  # Object is now at gripper center
        [0, 0, 0]
    )
    
    print(f"[GRASP] Object teleported to gripper and attached with constraint {grasp_constraint}")
    return grasp_constraint

def detach_object_from_gripper():
    """Remove constraint to release object."""
    global grasp_constraint, object_grasped
    
    if grasp_constraint is not None:
        try:
            p.removeConstraint(grasp_constraint)
            print("[RELEASE] Object detached from gripper")
        except:
            pass
        grasp_constraint = None
    object_grasped = False

def reset_grasp_state():
    """Reset grasp state and remove constraint - for opening gripper."""
    global grasp_constraint, object_grasped, auto_grasp_cooldown_counter
    
    # Remove constraint if exists
    if grasp_constraint is not None:
        try:
            p.removeConstraint(grasp_constraint)
            print("[RELEASE] Object released from gripper")
        except:
            pass
        grasp_constraint = None
    
    # Reset all grasp flags
    object_grasped = False
    # Reset cooldown so it doesn't immediately re-grasp
    auto_grasp_cooldown_counter = AUTO_GRASP_COOLDOWN

def normalize_to_workspace(px, py, pz, zoom):
    # Y-axis mapping
    y = -0.5 + px * 1.0
    y = y * zoom

    # Z-axis
    z = 1.0 - py * 0.8
    z = 0.4 + (z - 0.4) * zoom

    # Depth mapping to X
    pz = np.clip(pz, -0.3, 0.2)
    x_norm = (pz - (-0.3)) / 0.5
    x = 0.2 + x_norm * 0.6
    x = 0.45 + (x - 0.45) * zoom

    return np.array([x,y,z],dtype=float)

def get_hand_orientation(lm):
    wrist=np.array([lm.landmark[0].x,lm.landmark[0].y,lm.landmark[0].z])
    index=np.array([lm.landmark[5].x,lm.landmark[5].y,lm.landmark[5].z])
    pinky=np.array([lm.landmark[17].x,lm.landmark[17].y,lm.landmark[17].z])

    v1=index-wrist
    v2=pinky-wrist
    normal=np.cross(v1,v2); normal/=np.linalg.norm(normal)+1e-8

    x_axis=v1/ (np.linalg.norm(v1)+1e-8)
    y_axis=np.cross(normal,x_axis)
    y_axis/=np.linalg.norm(y_axis)+1e-8

    mat=np.column_stack((x_axis,y_axis,normal))
    return R.from_matrix(mat).as_quat()

def update_hand_model(hand_ids, lm, zoom):
    for i in range(21):
        px=lm.landmark[i].x
        py=lm.landmark[i].y
        pz=lm.landmark[i].z
        wp=normalize_to_workspace(px,py,pz,zoom)
        p.resetBasePositionAndOrientation(hand_ids[i],wp,[0,0,0,1])

# ---------------- PyBullet UI sliders ----------------
camYaw = p.addUserDebugParameter("Camera Yaw", -180, 180, 40)
camPitch = p.addUserDebugParameter("Camera Pitch", -89, 89, -30)
camDist = p.addUserDebugParameter("Camera Distance", 0.4, 2.0, 1.2)
camTX = p.addUserDebugParameter("Camera Target X", -1, 1, 0.5)
camTY = p.addUserDebugParameter("Camera Target Y", -1, 1, 0)
camTZ = p.addUserDebugParameter("Camera Target Z", 0, 2, 0.4)

zoomSlider = p.addUserDebugParameter("Workspace Zoom", 0.5, 2.0, 1.0)
speedSlider = p.addUserDebugParameter("Speed Multiplier", 0.1, 2.0, 1.0)

# Using buttons with proper range
resetBtnId = p.addUserDebugParameter("Reset Arm (Click)", 0, 1, 0)
openBtnId  = p.addUserDebugParameter("Open Gripper (Click)", 0, 1, 0)
closeBtnId = p.addUserDebugParameter("Close Gripper (Click)", 0, 1, 0)

last_reset = 0
last_open = 0
last_close = 0
auto_grasp_cooldown_counter = 120  # Start with cooldown to prevent immediate grasp at startup
object_grasped = False
grasp_constraint = None  # Store constraint ID when object is grasped

# ---------------- MAIN LOOP ----------------
frame_count = 0
print("[INFO] Running complete robot control with UI sliders...")

while True:
    ret,frame = cap.read()
    if not ret:
        continue

    frame=cv2.flip(frame,1)
    rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    res=hands.process(rgb)
    frame_count+=1

    # Read UI camera sliders
    yaw=p.readUserDebugParameter(camYaw)
    pitch=p.readUserDebugParameter(camPitch)
    dist=p.readUserDebugParameter(camDist)
    tx=p.readUserDebugParameter(camTX)
    ty=p.readUserDebugParameter(camTY)
    tz=p.readUserDebugParameter(camTZ)
    zoom=p.readUserDebugParameter(zoomSlider)
    manual_speed=p.readUserDebugParameter(speedSlider)
    base_speed = manual_speed  # Store base speed from slider

    # Update camera
    p.resetDebugVisualizerCamera(dist, yaw, pitch, [tx,ty,tz])

    # Handle UI button presses (detect rising edge - button press)
    r = p.readUserDebugParameter(resetBtnId)
    if r > 0.5 and last_reset <= 0.5:
        # Reset all joints to home position
        home_joints = [0, 0, 0, -1.57, 0, 1.0, 0]
        for j in range(min(num_joints, len(home_joints))):
            p.resetJointState(arm_id, j, home_joints[j])
            current_joint_positions[j] = home_joints[j]
            # Set motor control to hold position
            p.setJointMotorControl2(arm_id, j, p.POSITION_CONTROL,
                                   targetPosition=home_joints[j], force=500)
        # Reset keyboard target if in keyboard mode
        if keyboard_mode:
            ee_state = p.getLinkState(arm_id, ee_link_index)
            keyboard_target = np.array(ee_state[0])
        print("[UI] Arm Reset to Home Position")
    last_reset = r

    o = p.readUserDebugParameter(openBtnId)
    if o > 0.5 and last_open <= 0.5:
        set_gripper_smooth(gripper_id, LEFT_FINGER, RIGHT_FINGER, 0.04, 100)
        reset_grasp_state()  # Reset when opening via UI button
        print("[UI] Gripper Open")
    last_open = o

    c = p.readUserDebugParameter(closeBtnId)
    if c > 0.5 and last_close <= 0.5:
        set_gripper_smooth(gripper_id, LEFT_FINGER, RIGHT_FINGER, 0.0, 500)
        print("[UI] Gripper Close")
    last_close = c

    gesture_text=""
    movement_text=""
    quat = None  # Initialize quat variable
    
    # Keyboard controls handling
    key = cv2.waitKey(1) & 0xFF
    
    if key == ord('k') or key == ord('K'):  # Toggle keyboard mode
        keyboard_mode = not keyboard_mode
        if keyboard_mode:
            # Initialize keyboard target to current end effector position
            ee_state = p.getLinkState(arm_id, ee_link_index)
            keyboard_target = np.array(ee_state[0])
        print(f"[KEYBOARD] Mode: {'ON' if keyboard_mode else 'OFF'}")
    
    if keyboard_mode:
        movement_text = "KEYBOARD MODE"
        
        # WASD and arrow keys for movement
        if key == ord('w') or key == ord('W'):  # W key - forward (X+)
            keyboard_target[0] += keyboard_step
            movement_text = "KEYBOARD: Forward"
        elif key == ord('s') or key == ord('S'):  # S key - backward (X-)
            keyboard_target[0] -= keyboard_step
            movement_text = "KEYBOARD: Backward"
        elif key == ord('a') or key == ord('A'):  # A key - left (Y-)
            keyboard_target[1] -= keyboard_step
            movement_text = "KEYBOARD: Left"
        elif key == ord('d') or key == ord('D'):  # D key - right (Y+)
            keyboard_target[1] += keyboard_step
            movement_text = "KEYBOARD: Right"
        elif key == ord('q') or key == ord('Q'):  # Q key - up (Z+)
            keyboard_target[2] += keyboard_step
            movement_text = "KEYBOARD: Up"
        elif key == ord('e') or key == ord('E'):  # E key - down (Z-)
            keyboard_target[2] -= keyboard_step
            movement_text = "KEYBOARD: Down"
        elif key == ord('r') or key == ord('R'):  # R key - rotate wrist clockwise
            keyboard_wrist_rotation += 0.1
            movement_text = "KEYBOARD: Wrist CW"
        elif key == ord('f') or key == ord('F'):  # F key - rotate wrist counter-clockwise
            keyboard_wrist_rotation -= 0.1
            movement_text = "KEYBOARD: Wrist CCW"
        elif key == 32:  # Space bar - toggle gripper
            keyboard_gripper_open = not keyboard_gripper_open
            gripper_pos = 0.04 if keyboard_gripper_open else -0.01
            gripper_force = 100 if keyboard_gripper_open else 500
            p.setJointMotorControl2(gripper_id, LEFT_FINGER, p.POSITION_CONTROL, 
                                   targetPosition=gripper_pos, force=gripper_force)
            p.setJointMotorControl2(gripper_id, RIGHT_FINGER, p.POSITION_CONTROL, 
                                   targetPosition=gripper_pos, force=gripper_force)
            gesture_text = "Gripper Open" if keyboard_gripper_open else "Gripper Close"
            if keyboard_gripper_open:
                reset_grasp_state()  # Reset when opening - prevents immediate re-grasp
            print(f"[KEYBOARD] Gripper: {'Open' if keyboard_gripper_open else 'Close'}")
        
        # Clamp keyboard target to reasonable bounds
        keyboard_target[0] = np.clip(keyboard_target[0], 0.2, 0.9)
        keyboard_target[1] = np.clip(keyboard_target[1], -0.5, 0.5)
        keyboard_target[2] = np.clip(keyboard_target[2], 0.1, 1.0)
        
        # Set target and orientation for keyboard mode
        target_world = keyboard_target
        # Apply wrist rotation to orientation (pitch down + Z rotation)
        rot_pitch = R.from_euler('y', -np.pi/2)  # Point down
        rot_wrist = R.from_euler('z', keyboard_wrist_rotation)  # Wrist rotation
        combined_rot = rot_wrist * rot_pitch
        quat = combined_rot.as_quat()  # Orientation with wrist rotation
        
        # Set final target and quat for keyboard mode
        final_target = keyboard_target
        final_quat = quat
        speed = base_speed  # Use slider speed

    if res.multi_hand_landmarks and not keyboard_mode:
        lm=res.multi_hand_landmarks[0]
        # Draw hand landmarks with custom styling for better visibility
        mp_draw.draw_landmarks(
            frame, 
            lm, 
            mp_hands.HAND_CONNECTIONS,
            landmark_drawing_spec,
            connection_drawing_spec
        )

        # update virtual hand
        if frame_count % SPHERE_UPDATE_EVERY == 0:
            update_hand_model(hand_ids,lm,zoom)

        # palm smoothing
        palm_ids=[0,1,2,5,9,13,17]
        palm=np.mean([[lm.landmark[i].x,lm.landmark[i].y,lm.landmark[i].z] for i in palm_ids],axis=0)
        smoothed_palm=exp_smooth(smoothed_palm,palm,SMOOTH_POS_ALPHA)

        # Apply zoom from slider to workspace mapping
        target_world=normalize_to_workspace(smoothed_palm[0], smoothed_palm[1], smoothed_palm[2], zoom)

        # movement text
        if smoothed_palm[0] < 0.45: movement_text="Moving Left"
        elif smoothed_palm[0] > 0.55: movement_text="Moving Right"
        if smoothed_palm[1] < 0.40: movement_text="Moving Up"
        elif smoothed_palm[1] > 0.60: movement_text="Moving Down"
        if smoothed_palm[2] < -0.15: movement_text="Forward"
        elif smoothed_palm[2] > 0.10: movement_text="Backward"

        # orientation
        quat = get_hand_orientation(lm)
        smoothed_quat = exp_smooth(smoothed_quat, quat, 0.25)
        smoothed_quat /= np.linalg.norm(smoothed_quat)+1e-8
        
        # Set final target and quat for hand mode
        final_target = target_world
        final_quat = smoothed_quat
        speed = base_speed  # Use slider speed

    # If neither mode is active, set to None
    if not keyboard_mode and not res.multi_hand_landmarks:
        final_target = None
        final_quat = None
        speed = base_speed  # Use slider speed

    # Execute IK if we have a target
    if final_target is not None and final_quat is not None:
        # IK
        ik = p.calculateInverseKinematics(
            arm_id, ee_link_index,
            final_target.tolist() if hasattr(final_target, 'tolist') else final_target,
            final_quat.tolist() if hasattr(final_quat, 'tolist') else final_quat,
            maxNumIterations=150,
            residualThreshold=1e-4
        )
        desired=np.array(ik)[:num_joints]
        
        # Apply IK with smoothed, speed-adjusted joints
        alpha = SMOOTH_JOINT_ALPHA * speed
        for j in range(num_joints):
            current_joint_positions[j]=exp_smooth(
                current_joint_positions[j],desired[j],alpha)

            info=p.getJointInfo(arm_id,j)
            if info[2]==p.JOINT_REVOLUTE:
                p.setJointMotorControl2(
                    arm_id,j,p.POSITION_CONTROL,
                    targetPosition=current_joint_positions[j],force=500)

    # Gesture-based speed control (only in hand mode)
    if res.multi_hand_landmarks and not keyboard_mode:
        lm = res.multi_hand_landmarks[0]
        if frame_count % GESTURE_EVERY == 0:
            if is_fist(lm):
                gesture_text="Gripper Close"
                speed = 0.4 * base_speed  # Apply slider multiplier
                left=right=-0.01
            elif is_open_hand(lm):
                gesture_text="Gripper Open"
                speed = 1.0 * base_speed  # Apply slider multiplier
                left=right=0.04
                reset_grasp_state()  # Reset grasp state when opening
            else:
                speed = base_speed  # Use slider speed
                left=right=0.04

            force = 500 if left < 0 else 100
            p.setJointMotorControl2(gripper_id,LEFT_FINGER,
                    p.POSITION_CONTROL,targetPosition=left,force=force)
            p.setJointMotorControl2(gripper_id,RIGHT_FINGER,
                    p.POSITION_CONTROL,targetPosition=right,force=force)
        else:
            speed = base_speed  # Use slider speed
    else:
        speed = manual_speed

    # AUTO-GRASP: Check distance between gripper and object (works in both modes)
    if final_target is not None and final_quat is not None:
        gripper_state = p.getLinkState(arm_id, ee_link_index)
        gripper_pos = np.array(gripper_state[0])
        object_pos = np.array(p.getBasePositionAndOrientation(object_id)[0])
        distance = np.linalg.norm(gripper_pos - object_pos)
        
        # Display distance on screen with status
        status_color = (0, 255, 0) if distance < AUTO_GRASP_DISTANCE else (255, 255, 0)
        cv2.putText(frame, f"Distance: {distance:.3f}m", (10, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        cv2.putText(frame, f"Cooldown: {auto_grasp_cooldown_counter} | Grasped: {object_grasped}", (10, 140),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Decrement cooldown counter
        if auto_grasp_cooldown_counter > 0:
            auto_grasp_cooldown_counter -= 1
        
        # Auto-grasp logic for hand mode
        if not keyboard_mode and res.multi_hand_landmarks:
            lm = res.multi_hand_landmarks[0]
            is_fist_detected = is_fist(lm)
            cv2.putText(frame, f"Fist: {is_fist_detected}", (10, 170),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            if distance < AUTO_GRASP_DISTANCE and auto_grasp_cooldown_counter == 0 and not object_grasped:
                if is_fist_detected:
                    print(f"[AUTO-GRASP] Grasping object at distance {distance:.3f}m")
                    # Smooth close with physics simulation
                    set_gripper_smooth(gripper_id, LEFT_FINGER, RIGHT_FINGER, 0.0, force=500, steps=30)
                    # Attach object to gripper with constraint
                    attach_object_to_gripper(object_id, gripper_id)
                    gesture_text = "AUTO-GRASP!"
                    object_grasped = True
                    auto_grasp_cooldown_counter = AUTO_GRASP_COOLDOWN
        
        # Auto-grasp logic for keyboard mode
        if keyboard_mode:
            cv2.putText(frame, f"Gripper Closed: {not keyboard_gripper_open}", (10, 170),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            if distance < AUTO_GRASP_DISTANCE and auto_grasp_cooldown_counter == 0 and not object_grasped:
                if not keyboard_gripper_open:
                    print(f"[AUTO-GRASP] Grasping object at distance {distance:.3f}m")
                    # Smooth close with physics simulation
                    set_gripper_smooth(gripper_id, LEFT_FINGER, RIGHT_FINGER, 0.0, force=500, steps=30)
                    # Attach object to gripper with constraint
                    attach_object_to_gripper(object_id, gripper_id)
                    gesture_text = "AUTO-GRASP!"
                    object_grasped = True
                    auto_grasp_cooldown_counter = AUTO_GRASP_COOLDOWN

    # Draw UI text
    if movement_text:
        cv2.putText(frame,movement_text,(10,30),
                    cv2.FONT_HERSHEY_SIMPLEX,0.9,(0,255,255),2)
    if gesture_text:
        color = (255,0,255) if "AUTO-GRASP" in gesture_text else (0,255,0)
        cv2.putText(frame,gesture_text,(10,70),
                    cv2.FONT_HERSHEY_SIMPLEX,0.9,color,2)
    
    # Display keyboard controls help
    cv2.putText(frame, "Press 'K' to toggle Keyboard Mode", (10, frame.shape[0] - 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(frame, "W/S: Forward/Back | A/D: Left/Right | Q/E: Up/Down", (10, frame.shape[0] - 95),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(frame, "R/F: Rotate Wrist | Space: Toggle Gripper | ESC: Exit", (10, frame.shape[0] - 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    p.stepSimulation()
    cv2.imshow("Robot Control + UI",frame)

    if key == 27:  # ESC key
        break

cap.release()
p.disconnect()
cv2.destroyAllWindows()

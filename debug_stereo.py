#      ▄▀▄     ▄▀▄
#     ▄█░░▀▀▀▀▀░░█▄
# ▄▄  █░░░░░░░░░░░█  ▄▄
#█▄▄█ █░░▀░░┬░░▀░░█ █▄▄█

###################################
##### Rectification Debug Viewer ###
##### Shows all rectification   ###
##### stages to debug shifts    ###
###################################

# Package importation
import numpy as np
import cv2
import json
import os

#*******************************************
#***** Camera Configuration Parameters *****
#*******************************************
CAMERA_ID = 0
FRAME_RATE = 10  # FPS
CODEC = 'MJPG'

def load_camera_config(config_file='camera.json'):
    try:
        with open(config_file, 'r') as f:
            config = json.load(f)
        print(f"Successfully loaded camera configuration from {config_file}")
        return config
    except FileNotFoundError:
        print(f"Error: {config_file} not found. Please run calibration first.")
        exit()
    except json.JSONDecodeError:
        print(f"Error: Invalid JSON format in {config_file}")
        exit()

def draw_center_crosshairs(image, color=(0, 255, 0), thickness=2):
    """Draw crosshairs at the center of the image"""
    h, w = image.shape[:2]
    center_x, center_y = w // 2, h // 2
    
    # Draw crosshairs
    cv2.line(image, (center_x - 30, center_y), (center_x + 30, center_y), color, thickness)
    cv2.line(image, (center_x, center_y - 30), (center_x, center_y + 30), color, thickness)
    
    # Draw center coordinates
    cv2.putText(image, f"({center_x}, {center_y})", (center_x + 35, center_y + 5), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
    
    return center_x, center_y

def add_stage_label(image, label, color=(255, 255, 255)):
    """Add stage label to the top of the image"""
    cv2.putText(image, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

#*******************************************
#***** Load Calibration Parameters    *****
#*******************************************

# Load configuration
config = load_camera_config()

# Extract camera parameters from config
mtxL = np.array(config['left_camera']['camera_matrix'])
distL = np.array(config['left_camera']['distortion_coefficients'][0])
RL = np.array(config['left_camera']['rectification_rotation'])
PL = np.array(config['left_camera']['projection_matrix'])

mtxR = np.array(config['right_camera']['camera_matrix'])
distR = np.array(config['right_camera']['distortion_coefficients'][0])
RR = np.array(config['right_camera']['rectification_rotation'])
PR = np.array(config['right_camera']['projection_matrix'])

R = np.array(config['stereo_extrinsics']['rotation_matrix'])
T = np.array(config['stereo_extrinsics']['translation_vector'])
Q_matrix = np.array(config['rectification']['disparity_to_depth_matrix'])

# ROI parameters for cropping after rectification
left_roi = config['rectification']['left_roi']
right_roi = config['rectification']['right_roi']

# Get image dimensions from calibration config
single_cam_width, single_cam_height = config['calibration_info']['image_size']
INITIAL_RESOLUTION = (single_cam_width * 2, single_cam_height)  # Side-by-side resolution

print("="*60)
print("RECTIFICATION DEBUG VIEWER")
print("="*60)
print(f"Camera resolution: {single_cam_width} x {single_cam_height}")
print(f"Left ROI: {left_roi}")
print(f"Right ROI: {right_roi}")
print()
print("Rectification matrices:")
print("Left Rectification Rotation (RL):")
print(RL)
print("\nRight Rectification Rotation (RR):")
print(RR)
print("\nLeft Projection Matrix (PL):")
print(PL)
print("\nRight Projection Matrix (PR):")
print(PR)
print("="*60)

# Create undistortion maps (without rectification)
undistort_mapL = cv2.initUndistortRectifyMap(mtxL, distL, np.eye(3), mtxL,
                                            (single_cam_width, single_cam_height), cv2.CV_16SC2)
undistort_mapR = cv2.initUndistortRectifyMap(mtxR, distR, np.eye(3), mtxR,
                                            (single_cam_width, single_cam_height), cv2.CV_16SC2)

# Create full rectification maps (undistort + rectify)
Left_Stereo_Map = cv2.initUndistortRectifyMap(mtxL, distL, RL, PL,
                                             (single_cam_width, single_cam_height), cv2.CV_16SC2)
Right_Stereo_Map = cv2.initUndistortRectifyMap(mtxR, distR, RR, PR,
                                              (single_cam_width, single_cam_height), cv2.CV_16SC2)

#*************************************
#***** Starting the Debug Viewer *****
#*************************************

print("Starting rectification debug viewer...")
print("Press 'q' to quit, 's' to save current frames")
print("Watch for center coordinate changes between stages!")

# Initialize camera
StereoCamera = cv2.VideoCapture(CAMERA_ID)
StereoCamera.set(cv2.CAP_PROP_FRAME_WIDTH, INITIAL_RESOLUTION[0])
StereoCamera.set(cv2.CAP_PROP_FRAME_HEIGHT, INITIAL_RESOLUTION[1])
StereoCamera.set(cv2.CAP_PROP_FPS, FRAME_RATE)
StereoCamera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*CODEC))

frame_count = 0

while True:
    ret, frame = StereoCamera.read()
    
    if not ret:
        print("Failed to capture from camera")
        break
    
    # Split the side-by-side frame into left and right images
    height, width = frame.shape[:2]
    mid_point = width // 2
    
    frameL_raw = frame[:, :mid_point]      # Left half - RAW
    frameR_raw = frame[:, mid_point:]      # Right half - RAW
    
    # Stage 1: RAW images with center markers
    frameL_raw_marked = frameL_raw.copy()
    frameR_raw_marked = frameR_raw.copy()
    add_stage_label(frameL_raw_marked, "1. RAW LEFT")
    add_stage_label(frameR_raw_marked, "1. RAW RIGHT")
    centerL_raw_x, centerL_raw_y = draw_center_crosshairs(frameL_raw_marked, (0, 255, 0))
    centerR_raw_x, centerR_raw_y = draw_center_crosshairs(frameR_raw_marked, (0, 255, 0))
    
    # Stage 2: Undistorted only (no rectification)
    frameL_undist = cv2.remap(frameL_raw, undistort_mapL[0], undistort_mapL[1], 
                             interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT)
    frameR_undist = cv2.remap(frameR_raw, undistort_mapR[0], undistort_mapR[1], 
                             interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT)
    
    frameL_undist_marked = frameL_undist.copy()
    frameR_undist_marked = frameR_undist.copy()
    add_stage_label(frameL_undist_marked, "2. UNDISTORTED LEFT", (255, 255, 0))
    add_stage_label(frameR_undist_marked, "2. UNDISTORTED RIGHT", (255, 255, 0))
    centerL_undist_x, centerL_undist_y = draw_center_crosshairs(frameL_undist_marked, (255, 255, 0))
    centerR_undist_x, centerR_undist_y = draw_center_crosshairs(frameR_undist_marked, (255, 255, 0))
    
    # Stage 3: Fully rectified (undistorted + rectified)
    frameL_rect = cv2.remap(frameL_raw, Left_Stereo_Map[0], Left_Stereo_Map[1], 
                           interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT)
    frameR_rect = cv2.remap(frameR_raw, Right_Stereo_Map[0], Right_Stereo_Map[1], 
                           interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT)
    
    frameL_rect_marked = frameL_rect.copy()
    frameR_rect_marked = frameR_rect.copy()
    add_stage_label(frameL_rect_marked, "3. RECTIFIED LEFT", (0, 255, 255))
    add_stage_label(frameR_rect_marked, "3. RECTIFIED RIGHT", (0, 255, 255))
    centerL_rect_x, centerL_rect_y = draw_center_crosshairs(frameL_rect_marked, (0, 255, 255))
    centerR_rect_x, centerR_rect_y = draw_center_crosshairs(frameR_rect_marked, (0, 255, 255))
    
    # Stage 4: After ROI cropping
    x1, y1, w1, h1 = left_roi
    x2, y2, w2, h2 = right_roi
    
    # Ensure ROI coordinates are within bounds
    x1 = max(0, min(x1, single_cam_width - 1))
    y1 = max(0, min(y1, single_cam_height - 1))
    w1 = min(w1, single_cam_width - x1)
    h1 = min(h1, single_cam_height - y1)
    
    x2 = max(0, min(x2, single_cam_width - 1))
    y2 = max(0, min(y2, single_cam_height - 1))
    w2 = min(w2, single_cam_width - x2)
    h2 = min(h2, single_cam_height - y2)
    
    frameL_cropped = frameL_rect[y1:y1+h1, x1:x1+w1]
    frameR_cropped = frameR_rect[y2:y2+h2, x2:x2+w2]
    
    # Ensure both cropped images have the same dimensions
    min_height = min(frameL_cropped.shape[0], frameR_cropped.shape[0])
    min_width = min(frameL_cropped.shape[1], frameR_cropped.shape[1])
    
    frameL_cropped = frameL_cropped[:min_height, :min_width]
    frameR_cropped = frameR_cropped[:min_height, :min_width]
    
    frameL_cropped_marked = frameL_cropped.copy()
    frameR_cropped_marked = frameR_cropped.copy()
    add_stage_label(frameL_cropped_marked, "4. ROI CROPPED LEFT", (255, 0, 255))
    add_stage_label(frameR_cropped_marked, "4. ROI CROPPED RIGHT", (255, 0, 255))
    centerL_crop_x, centerL_crop_y = draw_center_crosshairs(frameL_cropped_marked, (255, 0, 255))
    centerR_crop_x, centerR_crop_y = draw_center_crosshairs(frameR_cropped_marked, (255, 0, 255))
    
    # Resize all images to same height for concatenation
    target_height = single_cam_height  # Use original height as reference
    
    # Resize cropped images to match rectified images height
    frameL_cropped_resized = cv2.resize(frameL_cropped_marked, 
                                       (int(frameL_cropped_marked.shape[1] * target_height / frameL_cropped_marked.shape[0]), target_height))
    frameR_cropped_resized = cv2.resize(frameR_cropped_marked, 
                                       (int(frameR_cropped_marked.shape[1] * target_height / frameR_cropped_marked.shape[0]), target_height))
    
    # Create comparison displays
    # Top row: Raw and Undistorted
    top_row = np.hstack([frameL_raw_marked, frameR_raw_marked, frameL_undist_marked, frameR_undist_marked])
    # Bottom row: Rectified and Cropped (resized)
    bottom_row = np.hstack([frameL_rect_marked, frameR_rect_marked, frameL_cropped_resized, frameR_cropped_resized])
    
    # Resize bottom row to match top row width
    if bottom_row.shape[1] != top_row.shape[1]:
        scale_factor = top_row.shape[1] / bottom_row.shape[1]
        new_height = int(bottom_row.shape[0] * scale_factor)
        bottom_row = cv2.resize(bottom_row, (top_row.shape[1], new_height))
    
    # Combine all stages
    combined = np.vstack([top_row, bottom_row])
    
    # Resize for display if too large
    display_height = 900
    if combined.shape[0] > display_height:
        scale = display_height / combined.shape[0]
        new_width = int(combined.shape[1] * scale)
        combined = cv2.resize(combined, (new_width, display_height))
    
    # Show the combined view
    cv2.imshow('Rectification Debug - All Stages', combined)
    
    # Print center coordinate analysis every 30 frames
    if frame_count % 30 == 0:
        print(f"\n--- CENTER COORDINATE TRACKING (Frame {frame_count}) ---")
        print(f"Stage 1 - RAW:        Left ({centerL_raw_x:4d}, {centerL_raw_y:4d})  Right ({centerR_raw_x:4d}, {centerR_raw_y:4d})")
        print(f"Stage 2 - UNDISTORT:  Left ({centerL_undist_x:4d}, {centerL_undist_y:4d})  Right ({centerR_undist_x:4d}, {centerR_undist_y:4d})")
        print(f"Stage 3 - RECTIFIED:  Left ({centerL_rect_x:4d}, {centerL_rect_y:4d})  Right ({centerR_rect_x:4d}, {centerR_rect_y:4d})")
        print(f"Stage 4 - CROPPED:    Left ({centerL_crop_x:4d}, {centerL_crop_y:4d})  Right ({centerR_crop_x:4d}, {centerR_crop_y:4d})")
        
        # Calculate shifts
        rectify_shift_L_x = centerL_rect_x - centerL_raw_x
        rectify_shift_L_y = centerL_rect_y - centerL_raw_y
        rectify_shift_R_x = centerR_rect_x - centerR_raw_x
        rectify_shift_R_y = centerR_rect_y - centerR_raw_y
        
        print(f"RECTIFICATION SHIFTS:")
        print(f"  Left camera:  X shift = {rectify_shift_L_x:+4d}, Y shift = {rectify_shift_L_y:+4d}")
        print(f"  Right camera: X shift = {rectify_shift_R_x:+4d}, Y shift = {rectify_shift_R_y:+4d}")
        print(f"  Difference:   X diff  = {rectify_shift_R_x - rectify_shift_L_x:+4d}, Y diff  = {rectify_shift_R_y - rectify_shift_L_y:+4d}")
        print("="*70)
    
    frame_count += 1
    
    # Handle key input
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        # Save current frames
        timestamp = frame_count
        cv2.imwrite(f'debug_stage1_raw_L_{timestamp}.png', frameL_raw_marked)
        cv2.imwrite(f'debug_stage1_raw_R_{timestamp}.png', frameR_raw_marked)
        cv2.imwrite(f'debug_stage2_undist_L_{timestamp}.png', frameL_undist_marked)
        cv2.imwrite(f'debug_stage2_undist_R_{timestamp}.png', frameR_undist_marked)
        cv2.imwrite(f'debug_stage3_rect_L_{timestamp}.png', frameL_rect_marked)
        cv2.imwrite(f'debug_stage3_rect_R_{timestamp}.png', frameR_rect_marked)
        cv2.imwrite(f'debug_stage4_crop_L_{timestamp}.png', frameL_cropped_marked)
        cv2.imwrite(f'debug_stage4_crop_R_{timestamp}.png', frameR_cropped_marked)
        cv2.imwrite(f'debug_combined_{timestamp}.png', combined)
        print(f"Saved debug frames {timestamp}")

print("Debug viewer stopped.")
StereoCamera.release()
cv2.destroyAllWindows() 
#      ▄▀▄     ▄▀▄
#     ▄█░░▀▀▀▀▀░░█▄
# ▄▄  █░░░░░░░░░░░█  ▄▄
#█▄▄█ █░░▀░░┬░░▀░░█ █▄▄█

###################################
##### Stereo Vision using      #####
##### Pre-calibrated Parameters#####
##### Loads from camera.json   #####
###################################

# Package importation
import numpy as np
import cv2
import json

#*******************************************
#***** Camera Configuration Parameters *****
#*******************************************
CAMERA_ID = 0
FRAME_RATE = 20  # FPS
CODEC = 'MJPG'

# --- Stereo Matching Parameters -------------------------------------------------------------------
# Tune these for your specific scene, lighting, and camera setup.
# --- General ---
# High values (e.g., 4-10) improve speed and robustness at the cost of detail and depth resolution.
DOWNSCALE_FACTOR = 8 # Factor by which to downscale images before stereo matching. Must be >= 1.
# --- SGBM Algorithm ---
# For more detail, use a smaller BLOCK_SIZE. For more robustness, use a larger BLOCK_SIZE.
BLOCK_SIZE = 3 # Must be an odd number > 1. A good range is 3-11.
# Note: min_disp > 0 will create a black bar on the left of the disparity map. Set to 0 to remove it.
MIN_DISPARITY_UNSCALED = 0
# NUM_DISPARITIES defines the maximum depth perception. It's scaled by DOWNSCALE_FACTOR.
# Must be > 0 and divisible by 16.
NUM_DISPARITIES_UNSCALED = 96
# --- SGBM Post-Filtering ---
UNIQUENESS_RATIO = 15     # 5-15 is a good range. Higher values filter out more unreliable matches.
SPECKLE_WINDOW_SIZE = 150 # 50-200. Set to 0 to disable. Removes noise speckles.
SPECKLE_RANGE = 32        # 1-32. Defines how much disparity variation is allowed in a speckle.
DISP_12_MAX_DIFF = 0      # 0-~. Set to 0 to disable. Stricter left-right consistency check.
# --- SGBM Mode ---
# For the highest quality, try mode=cv2.STEREO_SGBM_MODE_HH, but it is much slower.
SGBM_MODE = cv2.STEREO_SGBM_MODE_SGBM_3WAY
# --- WLS Filter ---
LMBDA = 80000.0 # Typically 80000.0. Affects smoothness of the filtered disparity map.
SIGMA_COLOR = 2 # Typically 1.2-2.0. Sensitivity to color changes for edge preservation.
# --------------------------------------------------------------------------------------------------

# Filtering kernel
kernel = np.ones((3,3), np.uint8)
# Load camera configuration from JSON file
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
Q = np.array(config['rectification']['disparity_to_depth_matrix'])

# ROI parameters for cropping after rectification
left_roi = config['rectification']['left_roi']
right_roi = config['rectification']['right_roi']

# Get image dimensions from calibration config
single_cam_width, single_cam_height = config['calibration_info']['image_size']
INITIAL_RESOLUTION = (single_cam_width * 2, single_cam_height)  # Side-by-side resolution


# Validate ROI dimensions make sense
x1, y1, w1, h1 = left_roi
x2, y2, w2, h2 = right_roi

if w1 > single_cam_width or h1 > single_cam_height:
    print(f"WARNING: Left ROI ({w1}x{h1}) is larger than camera resolution ({single_cam_width}x{single_cam_height})")
if w2 > single_cam_width or h2 > single_cam_height:
    print(f"WARNING: Right ROI ({w2}x{h2}) is larger than camera resolution ({single_cam_width}x{single_cam_height})")

# Create stereo rectification maps
Left_Stereo_Map = cv2.initUndistortRectifyMap(mtxL, distL, RL, PL,
                                             (single_cam_width, single_cam_height), cv2.CV_16SC2)
Right_Stereo_Map = cv2.initUndistortRectifyMap(mtxR, distR, RR, PR,
                                              (single_cam_width, single_cam_height), cv2.CV_16SC2)

#*******************************************
#***** Parameters for the StereoVision *****
#*******************************************

# Create StereoSGBM with updated parameters for newer OpenCV
# Scale disparity parameters for downscaled images
min_disp = MIN_DISPARITY_UNSCALED // DOWNSCALE_FACTOR
num_disp = NUM_DISPARITIES_UNSCALED // DOWNSCALE_FACTOR

# Ensure num_disp is divisible by 16 and > 0
num_disp = max(16, ((num_disp + 15) // 16) * 16)

# P1 and P2 control the smoothness of the disparity map.
# P2 must be > P1.
P1 = 8 * 3 * BLOCK_SIZE**2
P2 = 32 * 3 * BLOCK_SIZE**2

stereo = cv2.StereoSGBM_create(
    minDisparity=min_disp,
    numDisparities=num_disp,
    blockSize=BLOCK_SIZE,
    uniquenessRatio=UNIQUENESS_RATIO,
    speckleWindowSize=SPECKLE_WINDOW_SIZE,
    speckleRange=SPECKLE_RANGE,
    disp12MaxDiff=DISP_12_MAX_DIFF,
    P1=P1,
    P2=P2,
    mode=SGBM_MODE
)

# Create right matcher for WLS filtering
stereoR = cv2.ximgproc.createRightMatcher(stereo)

# WLS FILTER Parameters
wls_filter = cv2.ximgproc.createDisparityWLSFilter(matcher_left=stereo)
wls_filter.setLambda(LMBDA)
wls_filter.setSigmaColor(SIGMA_COLOR)

#*************************************
#***** Starting the StereoVision *****
#*************************************

print("Initializing camera with configuration-based parameters...")
print("Press SPACE to exit")

# Initialize camera with specified parameters
StereoCamera = cv2.VideoCapture(CAMERA_ID)

# Set camera properties based on loaded configuration
StereoCamera.set(cv2.CAP_PROP_FRAME_WIDTH, INITIAL_RESOLUTION[0])
StereoCamera.set(cv2.CAP_PROP_FRAME_HEIGHT, INITIAL_RESOLUTION[1])
StereoCamera.set(cv2.CAP_PROP_FPS, FRAME_RATE)
StereoCamera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*CODEC))

# Verify camera settings
actual_width = int(StereoCamera.get(cv2.CAP_PROP_FRAME_WIDTH))
actual_height = int(StereoCamera.get(cv2.CAP_PROP_FRAME_HEIGHT))
actual_fps = StereoCamera.get(cv2.CAP_PROP_FPS)

print(f"Camera initialized:")
print(f"  Requested: {INITIAL_RESOLUTION[0]}x{INITIAL_RESOLUTION[1]} @ {FRAME_RATE}fps")
print(f"  Actual: {actual_width}x{actual_height} @ {actual_fps}fps")

# Verify that actual camera resolution matches calibration
actual_single_width = actual_width // 2
if actual_single_width != single_cam_width or actual_height != single_cam_height:
    print(f"WARNING: Camera resolution ({actual_single_width}x{actual_height}) differs from calibration ({single_cam_width}x{single_cam_height})")
    print("This may affect stereo vision accuracy. Consider recalibrating at the actual camera resolution.")

first_frame = True
while True:
    # Capture frame
    ret, frame = StereoCamera.read()
    
    if not ret:
        print("Failed to capture from camera")
        break
    
    # Split the side-by-side frame into left and right images
    height, width = frame.shape[:2]
    mid_point = width // 2
    
    frameL = frame[:, :mid_point]      # Left half
    frameR = frame[:, mid_point:]      # Right half

    # Rectify the images using calibration parameters
    Left_nice = cv2.remap(frameL, Left_Stereo_Map[0], Left_Stereo_Map[1], 
                         interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT)
    Right_nice = cv2.remap(frameR, Right_Stereo_Map[0], Right_Stereo_Map[1], 
                          interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT)

    # --- Apply ROI cropping using the intersection of the two ROIs for consistency ---
    x_left, y_left, w_left, h_left = left_roi
    x_right, y_right, w_right, h_right = right_roi

    x_intersect = max(x_left, x_right)
    y_intersect = max(y_left, y_right)
    # Right edge of intersection is the minimum of the right edges of both ROIs
    w_intersect = min(x_left + w_left, x_right + w_right) - x_intersect
    # Bottom edge of intersection is the minimum of the bottom edges of both ROIs
    h_intersect = min(y_left + h_left, y_right + h_right) - y_intersect

    # Crop to the intersection ROI. Check if the ROI is valid.
    if w_intersect > 0 and h_intersect > 0:
        Left_cropped = Left_nice[y_intersect : y_intersect + h_intersect, x_intersect : x_intersect + w_intersect]
        Right_cropped = Right_nice[y_intersect : y_intersect + h_intersect, x_intersect : x_intersect + w_intersect]
    else:
        print("Warning: Invalid ROI intersection. Using uncropped rectified images.")
        Left_cropped = Left_nice
        Right_cropped = Right_nice

    # Get dimensions from the now-guaranteed-same-size cropped images
    min_height, min_width = Left_cropped.shape[:2]

    # --- Downscale images for faster processing ---
    if DOWNSCALE_FACTOR > 1:
        new_width = min_width // DOWNSCALE_FACTOR
        new_height = min_height // DOWNSCALE_FACTOR
        # Use INTER_AREA for downsampling
        Left_proc = cv2.resize(Left_cropped, (new_width, new_height), interpolation=cv2.INTER_AREA)
        Right_proc = cv2.resize(Right_cropped, (new_width, new_height), interpolation=cv2.INTER_AREA)
    else:
        Left_proc = Left_cropped
        Right_proc = Right_cropped

    # Convert to grayscale for stereo processing
    grayL = cv2.cvtColor(Left_proc, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(Right_proc, cv2.COLOR_BGR2GRAY)

    # Compute disparity maps
    dispL = stereo.compute(grayL, grayR)
    dispR = stereoR.compute(grayR, grayL)
    

    # Convert to proper format for WLS filter
    dispL = np.int16(dispL)
    dispR = np.int16(dispR)

    # Apply WLS filter for noise reduction
    filteredImg = wls_filter.filter(dispL, grayL, None, dispR)

    # Normalize the low-resolution filtered disparity map for distance calculation
    # The polynomial for distance calculation was likely fitted to this normalized range
    disp_for_calc = cv2.normalize(src=filteredImg, dst=None, beta=0, alpha=1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)

    # Normalize and convert for display
    filteredImg = cv2.normalize(src=filteredImg, dst=filteredImg, beta=0, alpha=255, norm_type=cv2.NORM_MINMAX)
    filteredImg = np.uint8(filteredImg)

    # --- Upscale for display ---
    if DOWNSCALE_FACTOR > 1:
        # Use a better interpolation for upscaling the visual output
        display_filtered = cv2.resize(filteredImg, (min_width, min_height), interpolation=cv2.INTER_CUBIC)
    else:
        display_filtered = filteredImg
    
    # Normalize disparity for display
    disp = ((dispL.astype(np.float32) / 16) - min_disp) / num_disp

    # Apply morphological closing to reduce noise on the low-res map
    closing = cv2.morphologyEx(disp, cv2.MORPH_CLOSE, kernel)

    # Create color maps for visualization
    dispc = (closing - closing.min()) * 255
    dispC = dispc.astype(np.uint8)
    disp_Color = cv2.applyColorMap(dispC, cv2.COLORMAP_OCEAN)
    filt_Color = cv2.applyColorMap(display_filtered, cv2.COLORMAP_OCEAN)

    # --- Crop invalid region on the left for cleaner display ---
    # This artifact is caused by the SGBM search range (numDisparities)
    crop_width_high_res = num_disp * DOWNSCALE_FACTOR

    # Crop the final images for display
    final_filt_Color = filt_Color[:, crop_width_high_res:]
    final_Left = Left_cropped[:, crop_width_high_res:]
    final_Right = Right_cropped[:, crop_width_high_res:]

    # Display results, checking if the cropped images are empty
    if final_filt_Color.size > 0:
        cv2.imshow('Filtered Color Depth', final_filt_Color)
        cv2.imshow('Rectified Stereo Pair', np.hstack([final_Left, final_Right]))
    else:
        # Fallback for very large num_disp that crops everything
        cv2.imshow('Filtered Color Depth', filt_Color)
        cv2.imshow('Rectified Stereo Pair', np.hstack([Left_cropped, Right_cropped]))
    
    # Exit on space key
    if cv2.waitKey(1) & 0xFF == ord(' '):
        break

# Cleanup
StereoCamera.release()
cv2.destroyAllWindows() 
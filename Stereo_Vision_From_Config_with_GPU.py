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
DEVICE = 'MPS'
CAMERA_ID = 0
FRAME_RATE = 20  # FPS
CODEC = 'MJPG'

# GPU Acceleration Settings
USE_GPU = True  # Set to False to disable GPU acceleration
GPU_DEVICE_ID = 0  # GPU device ID (usually 0)

# Filtering kernel
kernel = np.ones((3,3), np.uint8)

def initialize_gpu_acceleration():
    """Initialize GPU acceleration if available and requested"""
    global USE_GPU
    
    if not USE_GPU:
        print("GPU acceleration disabled by user setting")
        return False
    
    try:
        # Check if OpenCV has OpenCL support
        if cv2.ocl.haveOpenCL():
            cv2.ocl.setUseOpenCL(True)
            print(f"GPU acceleration enabled: {cv2.ocl.Device.getDefault().name()}")
            return True
        else:
            print("OpenCL not available, falling back to CPU")
            USE_GPU = False
            return False
    except Exception as e:
        print(f"Failed to initialize GPU acceleration: {e}")
        USE_GPU = False
        return False

def to_gpu_mat(img):
    """Convert numpy array to UMat for GPU processing"""
    if USE_GPU:
        return cv2.UMat(img)
    return img

def from_gpu_mat(umat):
    """Convert UMat back to numpy array"""
    if USE_GPU and isinstance(umat, cv2.UMat):
        return umat.get()
    return umat

def coords_mouse_disp(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDBLCLK:
        average = 0
        for u in range(-1, 2):
            for v in range(-1, 2):
                average += disp[y+u, x+v]
        average = average / 9
        Distance = -593.97*average**(3) + 1506.8*average**(2) - 1373.1*average + 522.06
        Distance = np.around(Distance*0.01, decimals=2)
        print('Distance: '+ str(Distance)+' m')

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

# Initialize GPU acceleration
gpu_available = initialize_gpu_acceleration()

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

# Print loaded configuration info
print("\n" + "="*60)
print("LOADED CAMERA CONFIGURATION")
print("="*60)
print(f"Camera ID: {CAMERA_ID}")
print(f"Individual camera resolution: {single_cam_width} x {single_cam_height}")
print(f"Side-by-side resolution: {INITIAL_RESOLUTION}")
print(f"Target frame rate: {FRAME_RATE} FPS")
print(f"Codec: {CODEC}")
print(f"Number of calibration images used: {config['calibration_info']['num_calibration_images']}")
print(f"Chessboard size: {config['calibration_info']['chessboard_size']}")
print(f"Baseline (horizontal): {config['calibration_info']['baseline_horizontal']:.4f} units")
print(f"Baseline (euclidean): {config['calibration_info']['baseline_euclidean']:.4f} units")
print(f"Left camera reprojection error: {config['calibration_info']['reprojection_error_left']:.4f}")
print(f"Right camera reprojection error: {config['calibration_info']['reprojection_error_right']:.4f}")
print(f"Stereo reprojection error: {config['calibration_info']['stereo_reprojection_error']:.4f}")
print(f"Left ROI after rectification: {left_roi}")
print(f"Right ROI after rectification: {right_roi}")
print("="*60 + "\n")

# Validate ROI dimensions make sense
x1, y1, w1, h1 = left_roi
x2, y2, w2, h2 = right_roi

if w1 > single_cam_width or h1 > single_cam_height:
    print(f"WARNING: Left ROI ({w1}x{h1}) is larger than camera resolution ({single_cam_width}x{single_cam_height})")
if w2 > single_cam_width or h2 > single_cam_height:
    print(f"WARNING: Right ROI ({w2}x{h2}) is larger than camera resolution ({single_cam_width}x{single_cam_height})")

# Create stereo rectification maps (can benefit from GPU)
if USE_GPU:
    print("Creating rectification maps with GPU acceleration...")
    
Left_Stereo_Map = cv2.initUndistortRectifyMap(mtxL, distL, RL, PL,
                                             (single_cam_width, single_cam_height), cv2.CV_16SC2)
Right_Stereo_Map = cv2.initUndistortRectifyMap(mtxR, distR, RR, PR,
                                              (single_cam_width, single_cam_height), cv2.CV_16SC2)

#*******************************************
#***** Parameters for the StereoVision *****
#*******************************************

# Create StereoSGBM with updated parameters for newer OpenCV
window_size = 3
min_disp = 2
num_disp = 130 - min_disp

# Ensure num_disp is divisible by 16 (requirement for StereoSGBM)
num_disp = ((num_disp + 15) // 16) * 16

stereo = cv2.StereoSGBM_create(
    minDisparity=min_disp,
    numDisparities=num_disp,
    blockSize=window_size,
    uniquenessRatio=10,
    speckleWindowSize=100,
    speckleRange=32,
    disp12MaxDiff=5,
    P1=8*3*window_size**2,
    P2=32*3*window_size**2,
    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY  # Updated mode for newer OpenCV
)

# Create right matcher for WLS filtering
stereoR = cv2.ximgproc.createRightMatcher(stereo)

# WLS FILTER Parameters
lmbda = 80000
sigma = 1.8

wls_filter = cv2.ximgproc.createDisparityWLSFilter(matcher_left=stereo)
wls_filter.setLambda(lmbda)
wls_filter.setSigmaColor(sigma)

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

    # Convert to GPU format for acceleration
    frameL_gpu = to_gpu_mat(frameL)
    frameR_gpu = to_gpu_mat(frameR)

    # Rectify the images using calibration parameters (GPU accelerated)
    Left_nice = cv2.remap(frameL_gpu, Left_Stereo_Map[0], Left_Stereo_Map[1], 
                         interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT)
    Right_nice = cv2.remap(frameR_gpu, Right_Stereo_Map[0], Right_Stereo_Map[1], 
                          interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT)

    # Convert back to numpy for ROI operations
    Left_nice = from_gpu_mat(Left_nice)
    Right_nice = from_gpu_mat(Right_nice)

    # Apply ROI cropping after rectification (removes black borders and invalid regions)
    # The ROI coordinates are [x, y, width, height]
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
    
    Left_cropped = Left_nice[y1:y1+h1, x1:x1+w1]
    Right_cropped = Right_nice[y2:y2+h2, x2:x2+w2]

    # Ensure both cropped images have the same dimensions for stereo processing
    min_height = min(Left_cropped.shape[0], Right_cropped.shape[0])
    min_width = min(Left_cropped.shape[1], Right_cropped.shape[1])
    
    Left_cropped = Left_cropped[:min_height, :min_width]
    Right_cropped = Right_cropped[:min_height, :min_width]

    # Convert to grayscale for stereo processing (GPU accelerated)
    grayL_gpu = to_gpu_mat(Left_cropped)
    grayR_gpu = to_gpu_mat(Right_cropped)
    
    grayL = cv2.cvtColor(grayL_gpu, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(grayR_gpu, cv2.COLOR_BGR2GRAY)
    
    # Convert back for stereo processing
    grayL = from_gpu_mat(grayL)
    grayR = from_gpu_mat(grayR)

    # Compute disparity maps
    dispL = stereo.compute(grayL, grayR)
    dispR = stereoR.compute(grayR, grayL)
    
    # Convert to proper format for WLS filter
    dispL = np.int16(dispL)
    dispR = np.int16(dispR)

    # Apply WLS filter for noise reduction
    filteredImg = wls_filter.filter(dispL, grayL, None, dispR)
    filteredImg = cv2.normalize(src=filteredImg, dst=filteredImg, beta=0, alpha=255, norm_type=cv2.NORM_MINMAX)
    filteredImg = np.uint8(filteredImg)
    
    # Normalize disparity for display
    disp = ((dispL.astype(np.float32) / 16) - min_disp) / num_disp

    # Apply morphological closing to reduce noise (GPU accelerated)
    closing_gpu = to_gpu_mat(disp)
    closing = cv2.morphologyEx(closing_gpu, cv2.MORPH_CLOSE, kernel)
    closing = from_gpu_mat(closing)

    # Create color maps for visualization (GPU accelerated)
    dispc = (closing - closing.min()) * 255
    dispC = dispc.astype(np.uint8)
    
    dispC_gpu = to_gpu_mat(dispC)
    filteredImg_gpu = to_gpu_mat(filteredImg)
    
    disp_Color = cv2.applyColorMap(dispC_gpu, cv2.COLORMAP_OCEAN)
    filt_Color = cv2.applyColorMap(filteredImg_gpu, cv2.COLORMAP_OCEAN)
    
    # Convert back for display
    disp_Color = from_gpu_mat(disp_Color)
    filt_Color = from_gpu_mat(filt_Color)

    # Display results
    cv2.imshow('Filtered Color Depth', filt_Color)
    cv2.imshow('Rectified Stereo Pair', np.hstack([Left_cropped, Right_cropped]))

    # Set mouse callback for distance measurement
    cv2.setMouseCallback("Filtered Color Depth", coords_mouse_disp, filt_Color)
    
    # Exit on space key
    if cv2.waitKey(1) & 0xFF == ord(' '):
        break

# Cleanup
StereoCamera.release()
cv2.destroyAllWindows() 
#      ▄▀▄     ▄▀▄
#     ▄█░░▀▀▀▀▀░░█▄
# ▄▄  █░░░░░░░░░░░█  ▄▄
#█▄▄█ █░░▀░░┬░░▀░░█ █▄▄█

###################################
##### Authors:                #####
##### Stephane Vujasinovic    #####
##### Frederic Uhrweiller     ##### 
#####                         #####
##### Creation: 2017          #####
##### Modified for 3200x1200  #####
###################################


#***********************
#**** Main Programm ****
#***********************


# Package importation
import numpy as np
import cv2
import json
import os
from openpyxl import Workbook # Used for writing data into an Excel file
from sklearn.preprocessing import normalize

#*******************************************
#***** Camera Configuration Parameters *****
#*******************************************

CAMERA_ID = 0
INITIAL_RESOLUTION = (3200, 1200)  # Side-by-side stereo video
FRAME_RATE = 20  # FPS
CODEC = 'MJPG'

# Calculate individual camera dimensions
SINGLE_CAM_WIDTH = INITIAL_RESOLUTION[0] // 2  # 1600 pixels each
SINGLE_CAM_HEIGHT = INITIAL_RESOLUTION[1]      # 1200 pixels

# Chessboard configuration
CHESSBOARD_SIZE = (5, 7)  # Number of internal corners (width, height)
SQUARE_SIZE = 30.0  # Size of each square in millimeters (30x30mm)

# Filtering
kernel= np.ones((3,3),np.uint8)

def coords_mouse_disp(event,x,y,flags,param):
    if event == cv2.EVENT_LBUTTONDBLCLK:
        #print x,y,disp[y,x],filteredImg[y,x]
        average=0
        for u in range (-1,2):
            for v in range (-1,2):
                average += disp[y+u,x+v]
        average=average/9
        Distance= -593.97*average**(3) + 1506.8*average**(2) - 1373.1*average + 522.06
        Distance= np.around(Distance*0.01,decimals=2)
        print('Distance: '+ str(Distance)+' m')
        
# This section has to be uncommented if you want to take mesurements and store them in the excel
##        ws.append([counterdist, average])
##        print('Measure at '+str(counterdist)+' cm, the dispasrity is ' + str(average))
##        if (counterdist <= 85):
##            counterdist += 3
##        elif(counterdist <= 120):
##            counterdist += 5
##        else:
##            counterdist += 10
##        print('Next distance to measure: '+str(counterdist)+'cm')

# Mouseclick callback
wb=Workbook()
ws=wb.active  

#*************************************************
#***** Parameters for Distortion Calibration *****
#*************************************************

# Termination criteria
criteria =(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
criteria_stereo= (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

# Prepare object points with real-world coordinates
objp = np.zeros((CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1], 3), np.float32)
objp[:,:2] = np.mgrid[0:CHESSBOARD_SIZE[0], 0:CHESSBOARD_SIZE[1]].T.reshape(-1,2)
objp *= SQUARE_SIZE  # Scale by actual square size in mm

# Arrays to store object points and image points from all images
objpoints= []   # 3d points in real world space
imgpointsR= []   # 2d points in image plane
imgpointsL= []

# Calibration pictures directory
CALIBRATION_DIR = 'calibration_pictures'

# Start calibration from the camera
print('Starting calibration for the 2 cameras at 3200x1200 resolution...')
print(f'Individual camera resolution: {SINGLE_CAM_WIDTH}x{SINGLE_CAM_HEIGHT}')
print(f'Loading calibration images from: {CALIBRATION_DIR}/')

# Check if calibration directory exists
if not os.path.exists(CALIBRATION_DIR):
    print(f'Error: Calibration directory "{CALIBRATION_DIR}" not found!')
    print('Please run Take_images_for_calibration.py first to capture calibration images.')
    exit()

# Call all saved images
for i in range(0,28):   # Updated to match the number of images actually captured (0-27)
    t= str(i)
    ChessImaR= cv2.imread(os.path.join(CALIBRATION_DIR, 'chessboard-R'+t+'.png'), 0)    # Right side
    ChessImaL= cv2.imread(os.path.join(CALIBRATION_DIR, 'chessboard-L'+t+'.png'), 0)    # Left side
    
    # Check if images were loaded successfully
    if ChessImaR is None or ChessImaL is None:
        print(f'Warning: Could not load chessboard images {i} from {CALIBRATION_DIR}/. Skipping...')
        continue
    
    # Verify image dimensions match expected resolution
    if ChessImaR.shape[1] != SINGLE_CAM_WIDTH or ChessImaR.shape[0] != SINGLE_CAM_HEIGHT:
        print(f'Warning: Image {i} has unexpected dimensions: {ChessImaR.shape[1]}x{ChessImaR.shape[0]}')
        print(f'Expected: {SINGLE_CAM_WIDTH}x{SINGLE_CAM_HEIGHT}')
        
    retR, cornersR = cv2.findChessboardCorners(ChessImaR, CHESSBOARD_SIZE, None)  # Use CHESSBOARD_SIZE
    retL, cornersL = cv2.findChessboardCorners(ChessImaL, CHESSBOARD_SIZE, None)  # Use CHESSBOARD_SIZE
    if (True == retR) & (True == retL):
        objpoints.append(objp)
        cv2.cornerSubPix(ChessImaR,cornersR,(11,11),(-1,-1),criteria)
        cv2.cornerSubPix(ChessImaL,cornersL,(11,11),(-1,-1),criteria)
        imgpointsR.append(cornersR)
        imgpointsL.append(cornersL)
        print(f'Processed calibration image {i} - Resolution: {ChessImaR.shape[1]}x{ChessImaR.shape[0]}')
    else:
        print(f'Could not find chessboard corners in image {i}')

# Check if we have enough calibration images
if len(objpoints) < 10:
    print(f'Error: Not enough calibration images found. Need at least 10, but only found {len(objpoints)}')
    print('Please capture more calibration images using Take_images_for_calibration.py')
    exit()

print(f'Found {len(objpoints)} valid calibration image pairs at resolution {SINGLE_CAM_WIDTH}x{SINGLE_CAM_HEIGHT}')

# Determine the new values for different parameters
#   Right Side
retR, mtxR, distR, rvecsR, tvecsR = cv2.calibrateCamera(objpoints,
                                                        imgpointsR,
                                                        (SINGLE_CAM_WIDTH, SINGLE_CAM_HEIGHT),None,None)
hR,wR = SINGLE_CAM_HEIGHT, SINGLE_CAM_WIDTH
OmtxR, roiR= cv2.getOptimalNewCameraMatrix(mtxR,distR,
                                                   (wR,hR),1,(wR,hR))

#   Left Side
retL, mtxL, distL, rvecsL, tvecsL = cv2.calibrateCamera(objpoints,
                                                        imgpointsL,
                                                        (SINGLE_CAM_WIDTH, SINGLE_CAM_HEIGHT),None,None)
hL,wL = SINGLE_CAM_HEIGHT, SINGLE_CAM_WIDTH
OmtxL, roiL= cv2.getOptimalNewCameraMatrix(mtxL,distL,(wL,hL),1,(wL,hL))

print('Cameras Ready to use')

#********************************************
#***** Calibrate the Cameras for Stereo *****
#********************************************

# StereoCalibrate function
retS, MLS, dLS, MRS, dRS, R, T, E, F= cv2.stereoCalibrate(objpoints,
                                                          imgpointsL,
                                                          imgpointsR,
                                                          mtxL,
                                                          distL,
                                                          mtxR,
                                                          distR,
                                                          (SINGLE_CAM_WIDTH, SINGLE_CAM_HEIGHT),
                                                          criteria = criteria_stereo,
                                                          flags = cv2.CALIB_FIX_INTRINSIC)

# StereoRectify function
rectify_scale= 0 # if 0 image croped, if 1 image nor croped
RL, RR, PL, PR, Q, roiL, roiR= cv2.stereoRectify(MLS, dLS, MRS, dRS,
                                                 (SINGLE_CAM_WIDTH, SINGLE_CAM_HEIGHT), R, T,
                                                 rectify_scale,(0,0))  # last paramater is alpha, if 0= croped, if 1= not croped

# Calculate baseline (distance between camera centers)
baseline_horizontal = abs(T[0][0])  # For horizontally aligned cameras
baseline_euclidean = np.linalg.norm(T)  # General Euclidean distance

# Prepare camera configuration data
camera_config = {
    "calibration_info": {
        "num_calibration_images": len(objpoints),
        "chessboard_size": list(CHESSBOARD_SIZE),
        "square_size_mm": SQUARE_SIZE,
        "baseline_horizontal": float(baseline_horizontal),
        "baseline_euclidean": float(baseline_euclidean),
        "image_size": [SINGLE_CAM_WIDTH, SINGLE_CAM_HEIGHT],
        "reprojection_error_left": float(retL),
        "reprojection_error_right": float(retR),
        "stereo_reprojection_error": float(retS)
    },
    "left_camera": {
        "camera_matrix": mtxL.tolist(),
        "distortion_coefficients": distL.tolist(),
        "rectification_rotation": RL.tolist(),
        "projection_matrix": PL.tolist()
    },
    "right_camera": {
        "camera_matrix": mtxR.tolist(),
        "distortion_coefficients": distR.tolist(),
        "rectification_rotation": RR.tolist(),
        "projection_matrix": PR.tolist()
    },
    "stereo_extrinsics": {
        "rotation_matrix": R.tolist(),
        "translation_vector": T.tolist(),
        "essential_matrix": E.tolist(),
        "fundamental_matrix": F.tolist()
    },
    "rectification": {
        "disparity_to_depth_matrix": Q.tolist(),
        "left_roi": roiL,
        "right_roi": roiR
    }
}

# Save configuration to JSON file
with open('camera.json', 'w') as f:
    json.dump(camera_config, f, indent=4)

print(f"Camera configuration saved to camera.json")
print(f"Resolution used: {SINGLE_CAM_WIDTH}x{SINGLE_CAM_HEIGHT} per camera")
print(f"Square size: {SQUARE_SIZE}mm x {SQUARE_SIZE}mm")
print(f"Baseline (horizontal): {baseline_horizontal:.4f} mm")
print(f"Baseline (euclidean): {baseline_euclidean:.4f} mm")
print(f"Used {len(objpoints)} calibration image pairs")

# Print Camera Intrinsics and Extrinsics
print("\n" + "="*50)
print("CAMERA CALIBRATION RESULTS")
print("="*50)

print(f"\nCALIBRATION SETTINGS:")
print(f"Resolution per camera: {SINGLE_CAM_WIDTH} x {SINGLE_CAM_HEIGHT}")
print(f"Side-by-side resolution: {INITIAL_RESOLUTION[0]} x {INITIAL_RESOLUTION[1]}")

print("\nLEFT CAMERA INTRINSICS:")
print("Camera Matrix (mtxL):")
print(mtxL)
print("Distortion Coefficients (distL):")
print(distL)

print("\nRIGHT CAMERA INTRINSICS:")
print("Camera Matrix (mtxR):")
print(mtxR)
print("Distortion Coefficients (distR):")
print(distR)

print("\nSTEREO EXTRINSICS:")
print("Rotation Matrix (R) - Right camera relative to Left:")
print(R)
print("Translation Vector (T) - Right camera relative to Left:")
print(T)
print("Essential Matrix (E):")
print(E)
print("Fundamental Matrix (F):")
print(F)

print("\nRECTIFICATION MATRICES:")
print("Left Rectification Rotation (RL):")
print(RL)
print("Right Rectification Rotation (RR):")
print(RR)
print("Left Projection Matrix (PL):")
print(PL)
print("Right Projection Matrix (PR):")
print(PR)
print("Disparity-to-Depth Mapping Matrix (Q):")
print(Q)

print(f"\nROI AFTER RECTIFICATION:")
print(f"Left ROI: {roiL}")
print(f"Right ROI: {roiR}")
print("="*50 + "\n")

# initUndistortRectifyMap function
Left_Stereo_Map= cv2.initUndistortRectifyMap(MLS, dLS, RL, PL,
                                             (SINGLE_CAM_WIDTH, SINGLE_CAM_HEIGHT), cv2.CV_16SC2)
Right_Stereo_Map= cv2.initUndistortRectifyMap(MRS, dRS, RR, PR,
                                              (SINGLE_CAM_WIDTH, SINGLE_CAM_HEIGHT), cv2.CV_16SC2)
#*******************************************
#***** Parameters for the StereoVision *****
#*******************************************

# Create StereoSGBM and prepare all parameters
window_size = 3
min_disp = 2
num_disp = 130-min_disp

# Ensure num_disp is divisible by 16 (requirement for newer OpenCV)
num_disp = ((num_disp + 15) // 16) * 16

stereo = cv2.StereoSGBM_create(minDisparity = min_disp,
    numDisparities = num_disp,
    blockSize = window_size,
    uniquenessRatio = 10,
    speckleWindowSize = 100,
    speckleRange = 32,
    disp12MaxDiff = 5,
    P1 = 8*3*window_size**2,
    P2 = 32*3*window_size**2,
    mode = cv2.STEREO_SGBM_MODE_SGBM_3WAY)

# Used for the filtered image
stereoR=cv2.ximgproc.createRightMatcher(stereo) # Create another stereo for right this time

# WLS FILTER Parameters
lmbda = 80000
sigma = 1.8
visual_multiplier = 1.0
 
wls_filter = cv2.ximgproc.createDisparityWLSFilter(matcher_left=stereo)
wls_filter.setLambda(lmbda)
wls_filter.setSigmaColor(sigma)

#*************************************
#***** Starting the StereoVision *****
#*************************************

print("Initializing stereo camera for live preview...")
print(f"Camera settings: {INITIAL_RESOLUTION[0]}x{INITIAL_RESOLUTION[1]} @ {FRAME_RATE}fps")
print("Press SPACE to exit")

# Call the stereo camera (side-by-side on ID 0)
StereoCamera = cv2.VideoCapture(CAMERA_ID)

# Set camera properties to match calibration resolution
StereoCamera.set(cv2.CAP_PROP_FRAME_WIDTH, INITIAL_RESOLUTION[0])
StereoCamera.set(cv2.CAP_PROP_FRAME_HEIGHT, INITIAL_RESOLUTION[1])
StereoCamera.set(cv2.CAP_PROP_FPS, FRAME_RATE)
StereoCamera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*CODEC))

# Verify camera settings
actual_width = int(StereoCamera.get(cv2.CAP_PROP_FRAME_WIDTH))
actual_height = int(StereoCamera.get(cv2.CAP_PROP_FRAME_HEIGHT))
actual_fps = StereoCamera.get(cv2.CAP_PROP_FPS)

print(f"Camera initialized: {actual_width}x{actual_height} @ {actual_fps}fps")

while True:
    # Start Reading Camera images
    ret, frame = StereoCamera.read()
    
    if not ret:
        print("Failed to capture from camera")
        break
    
    # Split the side-by-side frame into left and right images
    height, width = frame.shape[:2]
    mid_point = width // 2
    
    frameL = frame[:, :mid_point]      # Left half
    frameR = frame[:, mid_point:]      # Right half

    # Rectify the images on rotation and alignement
    Left_nice= cv2.remap(frameL,Left_Stereo_Map[0],Left_Stereo_Map[1], interpolation = cv2.INTER_LANCZOS4, borderMode = cv2.BORDER_CONSTANT)
    Right_nice= cv2.remap(frameR,Right_Stereo_Map[0],Right_Stereo_Map[1], interpolation = cv2.INTER_LANCZOS4, borderMode = cv2.BORDER_CONSTANT)

##    # Draw Red lines
##    for line in range(0, int(Right_nice.shape[0]/20)): # Draw the Lines on the images Then numer of line is defines by the image Size/20
##        Left_nice[line*20,:]= (0,0,255)
##        Right_nice[line*20,:]= (0,0,255)
##
##    for line in range(0, int(frameR.shape[0]/20)): # Draw the Lines on the images Then numer of line is defines by the image Size/20
##        frameL[line*20,:]= (0,255,0)
##        frameR[line*20,:]= (0,255,0)    
        
    # Show the Undistorted images
    #cv2.imshow('Both Images', np.hstack([Left_nice, Right_nice]))
    #cv2.imshow('Normal', np.hstack([frameL, frameR]))

    # Convert from color(BGR) to gray
    grayR= cv2.cvtColor(Right_nice,cv2.COLOR_BGR2GRAY)
    grayL= cv2.cvtColor(Left_nice,cv2.COLOR_BGR2GRAY)

    # Compute the 2 images for the Depth_image
    disp= stereo.compute(grayL,grayR)
    dispL= disp
    dispR= stereoR.compute(grayR,grayL)
    dispL= np.int16(dispL)
    dispR= np.int16(dispR)

    # Using the WLS filter
    filteredImg= wls_filter.filter(dispL,grayL,None,dispR)
    filteredImg = cv2.normalize(src=filteredImg, dst=filteredImg, beta=0, alpha=255, norm_type=cv2.NORM_MINMAX);
    filteredImg = np.uint8(filteredImg)
    #cv2.imshow('Disparity Map', filteredImg)
    disp= ((disp.astype(np.float32)/ 16)-min_disp)/num_disp # Calculation allowing us to have 0 for the most distant object able to detect

##    # Resize the image for faster executions
##    dispR= cv2.resize(disp,None,fx=0.7, fy=0.7, interpolation = cv2.INTER_AREA)

    # Filtering the Results with a closing filter
    closing= cv2.morphologyEx(disp,cv2.MORPH_CLOSE, kernel) # Apply an morphological filter for closing little "black" holes in the picture(Remove noise) 

    # Colors map
    dispc= (closing-closing.min())*255
    dispC= dispc.astype(np.uint8)                                   # Convert the type of the matrix from float32 to uint8, this way you can show the results with the function cv2.imshow()
    disp_Color= cv2.applyColorMap(dispC,cv2.COLORMAP_OCEAN)         # Change the Color of the Picture into an Ocean Color_Map
    filt_Color= cv2.applyColorMap(filteredImg,cv2.COLORMAP_OCEAN) 

    # Show the result for the Depth_image
    #cv2.imshow('Disparity', disp)
    #cv2.imshow('Closing',closing)
    #cv2.imshow('Color Depth',disp_Color)
    cv2.imshow('Filtered Color Depth',filt_Color)

    # Mouse click
    cv2.setMouseCallback("Filtered Color Depth",coords_mouse_disp,filt_Color)
    
    # End the Programme
    if cv2.waitKey(1) & 0xFF == ord(' '):
        break
    
# Save excel
##wb.save("data4.xlsx")

# Release the Camera
StereoCamera.release()
cv2.destroyAllWindows()

###################################
##### Authors:                #####
##### Stephane Vujasinovic    #####
##### Frederic Uhrweiller     ##### 
#####                         #####
##### Creation: 2017          #####
##### Modified for 3200x1200  #####
###################################

import numpy as np
import cv2
import os

#*******************************************
#***** Camera Configuration Parameters *****
#*******************************************

CAMERA_ID = 0
INITIAL_RESOLUTION = (3200, 1200)  # Side-by-side stereo video
FRAME_RATE = 20  # FPS
CODEC = 'MJPG'

# Chessboard configuration
CHESSBOARD_SIZE = (5, 7)  # Number of internal corners (width, height)
SQUARE_SIZE = 30.0  # Size of each square in millimeters (30x30mm)

# Create calibration pictures directory if it doesn't exist
CALIBRATION_DIR = 'calibration_pictures'
if not os.path.exists(CALIBRATION_DIR):
    os.makedirs(CALIBRATION_DIR)
    print(f"Created directory: {CALIBRATION_DIR}")

print('Starting the Calibration with 3200x1200 resolution')
print(f'Chessboard: {CHESSBOARD_SIZE[0]}x{CHESSBOARD_SIZE[1]} internal corners')
print(f'Square size: {SQUARE_SIZE}mm x {SQUARE_SIZE}mm')
print('Press and maintain the space bar to exit the script\n')
print('Push (s) to save the image you want and push (c) to see next frame without saving the image')
print(f'Images will be saved to: {CALIBRATION_DIR}/')

id_image = 0

# termination criteria
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

# Initialize stereo camera with specified parameters
StereoCamera = cv2.VideoCapture(CAMERA_ID)

# Set camera properties
StereoCamera.set(cv2.CAP_PROP_FRAME_WIDTH, INITIAL_RESOLUTION[0])
StereoCamera.set(cv2.CAP_PROP_FRAME_HEIGHT, INITIAL_RESOLUTION[1])
StereoCamera.set(cv2.CAP_PROP_FPS, FRAME_RATE)
StereoCamera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*CODEC))

# Verify camera settings
actual_width = int(StereoCamera.get(cv2.CAP_PROP_FRAME_WIDTH))
actual_height = int(StereoCamera.get(cv2.CAP_PROP_FRAME_HEIGHT))
actual_fps = StereoCamera.get(cv2.CAP_PROP_FPS)

print(f"\nCamera Settings:")
print(f"  Requested: {INITIAL_RESOLUTION[0]}x{INITIAL_RESOLUTION[1]} @ {FRAME_RATE}fps")
print(f"  Actual: {actual_width}x{actual_height} @ {actual_fps}fps")
print(f"  Individual camera resolution: {actual_width//2}x{actual_height}")
print(f"  Codec: {CODEC}")

# Calculate individual camera dimensions
single_cam_width = actual_width // 2
single_cam_height = actual_height

print(f"\nEach camera will be: {single_cam_width} x {single_cam_height} pixels")
print("Position chessboard clearly in both camera views and press 's' to save calibration images\n")

def calculate_distance_from_disparity(disparity, Q_matrix):
    """Calculate real-world distance using disparity and Q matrix"""
    if disparity > 0:
        # Use Q matrix for proper triangulation
        point_3d = cv2.reprojectImageTo3D(disparity, Q_matrix)
        distance = np.sqrt(point_3d[2]**2)  # Z-coordinate is depth
        return distance / 1000.0  # Convert mm to meters
    return 0

while True:
    ret, frame = StereoCamera.read()
    
    if not ret:
        print("Failed to capture from camera")
        break
    
    # Verify frame dimensions
    height, width = frame.shape[:2]
    if width != actual_width or height != actual_height:
        print(f"Warning: Frame size ({width}x{height}) differs from expected ({actual_width}x{actual_height})")
    
    # Split the side-by-side frame into left and right images
    mid_point = width // 2
    
    frameL = frame[:, :mid_point]      # Left half
    frameR = frame[:, mid_point:]      # Right half
    
    # Convert to grayscale for chessboard detection
    grayR = cv2.cvtColor(frameR, cv2.COLOR_BGR2GRAY)
    grayL = cv2.cvtColor(frameL, cv2.COLOR_BGR2GRAY)

    # Find the chess board corners
    retR, cornersR = cv2.findChessboardCorners(grayR, CHESSBOARD_SIZE, None)
    retL, cornersL = cv2.findChessboardCorners(grayL, CHESSBOARD_SIZE, None)
    
    # Display the original color images
    cv2.imshow('Right Camera', frameR)
    cv2.imshow('Left Camera', frameL)

    # If chessboard found in both images
    if retR == True and retL == True:
        # Refine corner positions
        corners2R = cv2.cornerSubPix(grayR, cornersR, (11, 11), (-1, -1), criteria)
        corners2L = cv2.cornerSubPix(grayL, cornersL, (11, 11), (-1, -1), criteria)

        # Draw and display the corners
        cv2.drawChessboardCorners(grayR, CHESSBOARD_SIZE, corners2R, retR)
        cv2.drawChessboardCorners(grayL, CHESSBOARD_SIZE, corners2L, retL)
        cv2.imshow('Right Corners', grayR)
        cv2.imshow('Left Corners', grayL)

        # Add text to show chessboard is detected
        cv2.putText(frameR, "Chessboard DETECTED - Press 's' to save", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frameL, "Chessboard DETECTED - Press 's' to save", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('s'):   # Save images
            str_id_image = str(id_image)
            print(f'Calibration images {str_id_image} saved for right and left cameras')
            print(f'  Resolution: {frameR.shape[1]}x{frameR.shape[0]} each camera')
            cv2.imwrite(os.path.join(CALIBRATION_DIR, 'chessboard-R' + str_id_image + '.png'), frameR)
            cv2.imwrite(os.path.join(CALIBRATION_DIR, 'chessboard-L' + str_id_image + '.png'), frameL)
            id_image = id_image + 1
            print(f'Total images captured: {id_image}')
        elif key == ord('c'):
            print('Images not saved - continuing...')
    else:
        # Show message when chessboard is not detected
        cv2.putText(frameR, "Chessboard NOT detected", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.putText(frameL, "Chessboard NOT detected", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        
        # Close corner detection windows if they exist
        cv2.destroyWindow('Right Corners')
        cv2.destroyWindow('Left Corners')

    # Exit on space bar
    if cv2.waitKey(1) & 0xFF == ord(' '):
        break

print(f'\nCalibration image capture completed!')
print(f'Total images saved: {id_image}')
print(f'Images saved at resolution: {single_cam_width}x{single_cam_height} per camera')
print(f'Images saved to: {CALIBRATION_DIR}/')
print('You can now run the main calibration program to process these images.')

# Release the Camera
StereoCamera.release()
cv2.destroyAllWindows()
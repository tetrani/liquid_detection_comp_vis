# Automated Bottle Fill-Level Measurement and Inspection

## Computer Vision Project | Python | OpenCV | Luxonis OAK-D

Automated bottle inspection system developed using computer vision techniques to detect bottle boundaries, identify horizontal liquid candidates, and estimate liquid height.
The system uses a Luxonis OAK-D camera to capture images and processes them using Python and OpenCV. It applies edge detection, gradient analysis, Hough Line Transforms, and geometric measurement to calculate the estimated liquid heigh and produce a PASS or FAIL result, or an INSPECTION ERROR if out of scope.

## Project Overview

The aim of this project is to develop a computer-vision based bottle inspection system capable of measuring liquid fill levels.
Rather than simply classifying a bottle as full or empty, the system attempts to extract a measurable liquid height from the camera image and convert it into a quantitative measurement.

The inspection system is designed to:
- Capture images using a Luxonis OAK-D camera.
- Detect the left and right boundaries of a bottle.
- Identify horizontal liquid-surface candidates.
- Estimate liquid height in millimetres.
- Calculate the fill percentage.
- Determine whether the bottle passes or fails configured acceptance limits.
- Display inspection information in a live camera interface.

## Hardware and Software
Camera: Luxonis OAK-D
Programming Language: Python 3.11
Image Processing: OpenCV
Camera Communication: DepthAI
Numerical Calculations: NumPy
Development Environment: VSCode, Colab, Terminal, Jupyter Notebook

## Computer Vision Techniques
### 1. Image Pre-processing

The input image is converted from BGR to grayscale and processed using Gaussian Blur to reduce noise before edge detection.

### 2. Canny Edge Detection

Canny edge detection is used to identify boundaries and horizontal structures within the bottle.

### 3. Sobel Gradient Analysis

The horizontal Sobel gradient is used to identify vertical bottle boundaries.

The algorithm calculates edge strength across image columns to estimate the left and right sides of the bottle.

### 4. Hough Line Transform

The Probabilistic Hough Line Transform (HoughLinesP) is used to identify potential horizontal liquid-surface boundaries.

Candidate lines are filtered according to:
- Line angle.
- Minimum line length.
- Local greyscale contrast above and below the candidate line.

The remaining candidates are ranked using a score based on line length and contrast.

### 5. Geometric Measurement

Once the bottle boundaries and a selected liquid-surface candidate have been identified, the system estimates liquid height using the vertical pixel measurements.

The pixel-to-millimetre conversion is:

Millimetres per pixel = Reference bottle height / Detected bottle height in pixels

The liquid height is calculated as:

Liquid height = (Bottle bottom Y - Waterline Y) × Millimetres per pixel

The estimated fill percentage is:

Fill percentage = (Liquid height / Target height) × 100

### 6. PASS/FAIL Inspection

The estimated fill percentage is compared against configurable minimum and maximum acceptance limits.
The system produces three possible inspection outcomes:

- *PASS*: Measurement falls within the configured acceptance range.
- *FAIL*: Measurement is above or below the configured range.
- *INSPECTION ERROR*: Bottle boundaries or a reliable horizontal liquid surface candidate cannot be identified.

## System Workflow

1. Capture an image from the OAK-D camera.
2. Pre-process the image using greyscale conversion and Gaussian Blur.
3. Apply Canny edge detection.
4. Use Sobel gradients to estimate bottle boundaries.
5. Calculate the bottle's measurement region.
6. Apply Hough Line Transform to find horizontal line candidates.
7. Rank candidate lines using length and local contrast.
8. Estimate liquid height in millimetres.
9. Calculate fill percentage.
10. Generate an inspection result every five seconds.

## Project Configuration

The main inspection parameters can be adjusted in the Python script using parameters:
- FULL_HEIGHT_MM
- TARGET_HEIGHT_MM
- MINIMUM_FILL
- MAXIMUM_FILL
- FRAME_SIZE
- INSPECTION_INTERVAL_SECONDS
- SHOW_DEBUG

These values are configurable and can be adjusted to match the physical bottle dimensions and the intended inspection requirements.

## Installation
### Requirements

- Python 3.11
- Luxonic OAK-D camera
- Windows computer
- USB connection to the camera

### Install Dependencies

pip install opencv-python depthai numpy

### Keyboard Controls

- *S*: Save current inspection image
- *Q* : Quit the inspection system

Saved inspection images are stored in the bottle_images folder.






#

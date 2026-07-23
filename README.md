# Object Tracking using OpenCV

## Overview
This project implements real-time object tracking using OpenCV. It supports two tracking modes:

1. Manual Tracking
   - Select an object by drawing a bounding box.
   - Track the object using one of the supported trackers:
     - CSRT
     - KCF
     - MOSSE

2. Color Tracking
   - Click on an object to select its color.
   - The program tracks the largest region with the selected color automatically.

---

## Features

- Manual object tracking.
- Color-based object tracking.
- Bounding box around the object.
- Center point displayed on the tracked object.
- Motion trail showing the object's movement.
- FPS (Frames Per Second) display.
- Save the output video as an MP4 file.
- Works with both webcam and video files.

---

## Requirements

Install the required packages:
pip install opencv-contrib-python numpy

---

## Usage

### Webcam (Manual Tracking)
python object_tracking.py

### Webcam (Color Tracking)
python object_tracking.py --mode color

### Video File
python object_tracking.py --source video.mp4

### Choose Tracker
python object_tracking.py --tracker csrt

or
python object_tracking.py --tracker kcf

or
python object_tracking.py --tracker mosse

### Save Output
python object_tracking.py --save

or
python object_tracking.py --mode color --save

Specify a custom output filename:
python object_tracking.py --save --output result.mp4

---

## Controls

### Manual Mode
- Draw a rectangle around the object.
- Press ENTER or SPACE to start tracking.
- Press R to select another object.
- Press Q to quit.

### Color Mode
- Left-click on the object to select its color.
- Press R to select a new color.
- Press Q to quit.

---

## Technologies Used

- Python 3
- OpenCV
- NumPy

---

## Output

The application displays:
- Green bounding box
- Red center point
- Blue movement trail
- FPS counter
- Tracking mode information

If the --save option is enabled, the processed video is saved as an MP4 file.

---

## Author

Wafaa Aluhaidan

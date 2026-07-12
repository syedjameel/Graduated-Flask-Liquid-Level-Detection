# Computer Vision and Deep Learning Enabled Real-Time Liquid Level Detection and Measurement in Transparent Containers

[![Paper](https://img.shields.io/badge/IEEE-10.1109%2FICIEAM60818.2024.10553793-blue)](https://ieeexplore.ieee.org/document/10553793)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Real-time liquid level detection and volume measurement in transparent graduated flasks, using YOLOv8 instance segmentation plus a geometric perspective correction that keeps the measurement accurate at any viewing angle.

![Demo](/yolov8_segmentation/gifs/demo_liquid_level.gif)

## 📄 Publication

This work was published at **ICIEAM 2024**:

> J. A. Syed, A. A. Takriti and R. R. Damindarov, "Computer Vision and Deep Learning Enabled Real-Time Liquid Level Detection and Measurement in Transparent Containers," *2024 International Conference on Industrial Engineering, Applications and Manufacturing (ICIEAM)*, Sochi, Russian Federation, 2024, pp. 711-716, doi: [10.1109/ICIEAM60818.2024.10553793](https://doi.org/10.1109/ICIEAM60818.2024.10553793).

If you use this work, please cite:

```bibtex
@inproceedings{syed2024liquidlevel,
  author    = {Syed, J. A. and Takriti, A. A. and Damindarov, R. R.},
  booktitle = {2024 International Conference on Industrial Engineering, Applications and Manufacturing (ICIEAM)},
  title     = {Computer Vision and Deep Learning Enabled Real-Time Liquid Level Detection and Measurement in Transparent Containers},
  year      = {2024},
  pages     = {711-716},
  doi       = {10.1109/ICIEAM60818.2024.10553793}
}
```

## Installation

```bash
git clone https://github.com/syedjameel/Graduated-Flask-Liquid-Level-Detection.git
cd Graduated-Flask-Liquid-Level-Detection/yolov8_segmentation
pip install -r requirements.txt
```

Notes:
- `ultralytics` is pinned to `8.0.28` — the code uses the `masks.segments` API that later versions renamed.
- `pyrealsense2` is only required for the live RealSense D435 stream; video/image modes work without it.
- The trained YOLOv8-L segmentation weights (`best.pt`) are included in the repo.

## Usage

All commands run from the `yolov8_segmentation/` directory.

```bash
# Live measurement from a RealSense D435
python measure_liquid_level.py --source realsense

# Run on a recorded video
python measure_liquid_level.py --source path/to/video.mp4

# Run on a single image
python measure_liquid_level.py --source graduated-flask/raw-photos1/IMG20230224211106.jpg
```

Flask geometry is configurable for other containers:

```bash
python measure_liquid_level.py --source video.mp4 \
    --flask-height 291 --inner-diameter 38.2 --volume-offset 22
```

Press `ESC` to quit. On first run the camera calibration is computed from the
checkerboard photos in `camera_calibration/realsense-imgs/` and cached to
`calibration.npz`; pass a different `--calib-dir` for another camera.

## Repository Structure

```
yolov8_segmentation/
├── measure_liquid_level.py    # Main script: detection + perspective correction + volume
├── yolo_segmentation.py       # YOLOv8 instance-segmentation wrapper
├── realsense_depth.py         # Intel RealSense D435 camera wrapper
├── camera_calibration/
│   ├── CameraCalibration.py   # Checkerboard calibration (Zhang's method), cached to .npz
│   └── realsense-imgs/        # Calibration photos
├── best.pt                    # Trained YOLOv8-L segmentation weights
├── graduated-flask/           # Dataset photos (214 annotated on Roboflow)
├── Liquid_train_yolov8_instance_segmentation.ipynb   # Training notebook
└── tube_liquid_measurement_CV_Classical.ipynb        # Classical CV experiments
```

## A. Problem Statement

Laboratories, particularly those in large oil companies, require a fast and reliable system for detecting and measuring liquid levels in containers. Current manual methods and some pure vision-based methods are time-consuming, tedious, and prone to errors, leading to delays in product development and increased risk of errors. There is a critical need for a fast and reliable system that can detect and measure liquid levels in real time, improving efficiency and reducing human error in laboratory testing procedures.

Moreover, with the rise of Industry 4.0, the capability to detect and measure liquid levels in transparent flasks/test tubes is a crucial part of the perception system of an autonomous robot, and computer vision with deep learning can solve this problem. The developed system can be used across industries including pharmaceutical, manufacturing, and chemical processing, making it a crucial component in the perception system of an autonomous robot in Industry 4.0.

## B. Proposed Solution

To solve the problem of manual and slow pure vision-based liquid level measurement in laboratories [1], we developed a fast and accurate automated system that uses state-of-the-art deep learning [2] to provide real-time feedback on liquid levels in containers from various viewing angles. The system consists of a RealSense D435 camera that collects data [4], which is analyzed by a deep learning model, followed by a novel angle-correction algorithm that corrects the errors introduced by any viewing angle to determine the liquid level in real time. The system is robot-friendly, with a simple interface that can pass real-time measurement data to a microprocessor to control a robotic arm that picks up the container with the appropriate liquid level. It can be extended to handle different types of containers and liquids [3].

**1. Classical CV based solution**

*Advantages:*
1. Fast, low computational cost
2. Easy to implement

*Disadvantages:*
1. Not adaptive
2. Extensive tuning of thresholds
3. Less effective across different environments
4. Very difficult to detect transparent liquid

- Binary thresholding:
![Screenshot](/yolov8_segmentation/images/gray-binary.png)

- Adaptive mean and Gaussian thresholding:
![Screenshot](/yolov8_segmentation/images/thresholding.png)

- Sobel Edge Detection
![Screenshot](/yolov8_segmentation/images/sobel.png)

- Laplacian
![Screenshot](/yolov8_segmentation/images/laplacian.png)

- Canny Edge Detection
![Screenshot](/yolov8_segmentation/images/canny-edges.png)

- Final detection of liquid
![Screenshot](/yolov8_segmentation/images/classical-output.png)

**2. Deep Learning based solution**

*Advantages:*
1. State-of-the-art performance
2. Learns features and representations directly from data
3. More flexible and adaptable to variations in the objects

*Disadvantages:*
1. Requires a large amount of labeled data to train effectively
2. Computationally expensive
3. Prone to over-fitting with noisy data
4. Harder to interpret how the system makes decisions

Below is our methodology for the deep learning model + classical computer vision combination — a robust solution.

## C. Methodology

This section is divided into 4 main subsections:

### I. Dataset Creation on Roboflow

For dataset creation we chose the Roboflow platform, as its tools make the image annotation process seamless. We took 214 images of the graduated flask with different liquid levels at various orientations and annotated them on Roboflow [3].

### II. Training YOLOv8 on our dataset

After creating the dataset, we trained a large YOLOv8 segmentation model (`yolov8l-seg.pt`) for 100 epochs with an input image size of 640x640 pixels (see `Liquid_train_yolov8_instance_segmentation.ipynb`).

![Screenshot](/yolov8_segmentation/images/confusion-matrix.png)
![Screenshot](/yolov8_segmentation/images/losses.png)
![Screenshot](/yolov8_segmentation/images/Epoch-end.png)
![Screenshot](/yolov8_segmentation/images/Train-end.png)
![Screenshot](/yolov8_segmentation/images/validation.png)
![Screenshot](/yolov8_segmentation/images/instance-seg-merged.jpeg)

### III. Camera Calibration

To ensure robust measurements, we calibrate the camera's intrinsic parameters and distortion coefficients. Calibration uses a printed checkerboard pattern: we take several photos of the checkerboard from different angles and feed them to the calibration routine. The checkerboard is used because its sharp corners are easy for the algorithm to localize precisely [8].

![Screenshot](/yolov8_segmentation/camera_calibration/pattern.png)
![Screenshot](/yolov8_segmentation/images/calibration-params.png)

After calibration, the camera parameters are used to undistort each frame, reducing the camera to the simple pinhole model. This simplifies the geometry and improves overall measurement accuracy.

### IV. Modules/Components

The project is a synthesis of units, each responsible for a different task. The target containers hold the liquids to be monitored through the sensory unit (the camera). The sensory unit monitors the liquid and produces a digital image that is handed to the detection unit, which is based on a deep learning model.

#### 1. Liquid Containers
The model is trained for transparent liquid containers only; the proposed solution will not work for opaque containers. Any container type works as long as it is transparent.

#### 2. Sensory System
Given the variety of camera parameters and the complexity of interfacing with the computer, choosing the sensory unit is a crucial step that influences overall accuracy. We chose the Intel RealSense D435 camera for its strong 3D scanning capability and its Python API for quick interfacing [9].

#### 3. Deep Learning Model
We chose YOLOv8 because it was the state-of-the-art model at the time, and it is fast at instance segmentation and object detection. The model detects three classes: the flask body, the elliptical projection of the flask mouth, and the liquid.

#### 4. Our Algorithm
One of the main goals of this work is to measure the liquid level even when the camera views the container from an angle — the reading should not depend on the viewing angle. The distortion in an object's apparent dimensions when observed from an angle is known as foreshortening (perspective distortion), caused by the varying viewing angle that affects the projection of the object onto the 2D image plane.

We developed a perspective-correction algorithm based on simple geometry (implemented in `measure_liquid_level.py`):

1. Measure the flask height in pixels: **flask_height_px** = y2 − y1 of the flask bounding box
2. **px_per_mm** = flask_height_px / ACTUAL_FLASK_HEIGHT
3. Measure the **width** and **height** of the flask-mouth ellipse bounding box
4. The mouth is a circle seen at an angle, so the camera elevation angle is **theta** = arcsin(height / width)
5. Measure the liquid height in pixels from the liquid bounding box
6. The model marks the liquid surface at the center of its elliptical projection, so correct: **liquid_height_px** −= height / 2
7. **liquid_height_mm** = (liquid_height_px / px_per_mm) / cos(theta)
8. **volume_ml** = π · (inner_diameter / 2)² · liquid_height_mm / 1000 + offset

The offset accounts for the liquid held below the flask's graduated region.

## D. Flow Chart

![Screenshot](/yolov8_segmentation/images/FlowChart.png)

## E. Experiment

Since it is difficult to test the prototype directly on actual chemical tanks, we designed an experiment that simulates the real process.

### I. Apparatus

Our hardware setup is shown below:

![Screenshot](/yolov8_segmentation/images/hardware_setup.jpg)

1. Transparent graduated flask: total volume of approximately 1000 ml
2. Intel RealSense camera: advanced camera for 3D scanning and recognition
3. Tripod: for fixing the camera position at various orientations and distances from the liquid containers
4. Software: deep learning model and our algorithm

### II. Procedure

The flask is filled with a known amount of water; this value is measured by the system and compared with the ground truth to obtain accuracy. The flask is placed at a given distance and angle from the camera, since the algorithm accounts for the effects of changing projection with angle and distance. Finally, we monitor the flask through the real-time stream and read the estimated water level.

## F. Results

![Screenshot](/yolov8_segmentation/images/result1.png)
![](/yolov8_segmentation/gifs/clear_clipped.gif)

## G. Conclusion

We first attempted to detect and measure the liquid level using classical computer vision approaches, then combined classical computer vision with a deep learning based approach, which makes the detection and measurement of the liquid level in the flask seamless and robust to viewing angle.

## Technologies

1. Deep learning model (YOLOv8 instance segmentation)
2. Computer vision (OpenCV)
3. RealSense D435 camera
4. Roboflow
5. A sprinkle of geometry and logic ;)

## References

1. Ma, H. and Peng, L., 2019, December. [Vision based liquid level detection and bubble area segmentation in liquor distillation](https://ieeexplore.ieee.org/abstract/document/9010097). In 2019 IEEE International Conference on Imaging Systems and Techniques (IST) (pp.1-6). IEEE.
2. State-of-the-art deep learning platform [YOLOv8](https://github.com/ultralytics/ultralytics)
3. Tool to create datasets and annotations [Roboflow](https://app.roboflow.com)
4. [RealSense depth camera D435](https://www.intelrealsense.com/depth-camera-d435/)
5. Bobovnik, G., Mušič, T. and Kutin, J., 2021. [Liquid level detection in standard capacity measures with machine vision](https://www.mdpi.com/1424-8220/21/8/2676). Sensors, 21(8), p.2676.
6. Qiao, G., Yang, M. and Wang, H., 2022. [A Water Level Measurement Approach Based on YOLOv5s](https://www.mdpi.com/1424-8220/22/10/3714). Sensors, 22(10), p.3714.
7. Pithadiya, K.J., Modi, C.K. and Chauhan, J.D., 2010, February. [Machine vision based liquid level inspection system using ISEF edge detection technique](https://dl.acm.org/doi/abs/10.1145/1741906.1742044). In Proceedings of the International Conference and Workshop on Emerging Trends in Technology (pp. 601-605).
8. Zhang, Z., 2000. [A flexible new technique for camera calibration](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/tr98-71.pdf). IEEE Transactions on Pattern Analysis and Machine Intelligence, 22(11), pp.1330-1334.
9. [pyrealsense2 2.53.1.4623](https://pypi.org/project/pyrealsense2/)
10. [opencv-python 4.7.0.72](https://pypi.org/project/opencv-python/)

## License

This project is licensed under the [MIT License](LICENSE).

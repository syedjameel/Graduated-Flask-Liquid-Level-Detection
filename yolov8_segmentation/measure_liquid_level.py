"""Real-time liquid level detection and measurement in a graduated flask.

Runs YOLOv8 instance segmentation on frames from a RealSense camera, a video
file, or a single image, then applies a geometric perspective correction to
estimate the liquid level (mm) and volume (ml) regardless of viewing angle.

Method published as:
    J. A. Syed, A. A. Takriti and R. R. Damindarov, "Computer Vision and Deep
    Learning Enabled Real-Time Liquid Level Detection and Measurement in
    Transparent Containers," ICIEAM 2024, pp. 711-716,
    doi: 10.1109/ICIEAM60818.2024.10553793.

Usage:
    python measure_liquid_level.py --source realsense
    python measure_liquid_level.py --source video.mp4
    python measure_liquid_level.py --source graduated-flask/raw-photos1/IMG20230224211106.jpg
"""

import argparse
import math

import cv2
import numpy as np

from camera_calibration.CameraCalibration import get_calibration_params
from yolo_segmentation import YOLOSegmentation

# Model class ids (see dataset annotations on Roboflow)
CLASS_FLASK = 0   # full flask body
CLASS_MOUTH = 1   # elliptical projection of the flask mouth (top opening)
CLASS_LIQUID = 2  # liquid inside the flask

BOX_COLORS = {CLASS_FLASK: (0, 0, 255), CLASS_MOUTH: (255, 0, 0), CLASS_LIQUID: (0, 255, 0)}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="realsense",
                   help="'realsense' for a live D435 stream, or a path to a video/image file")
    p.add_argument("--model", default="best.pt", help="path to the trained YOLOv8 segmentation weights")
    p.add_argument("--calib-dir", default="camera_calibration/realsense-imgs",
                   help="directory of checkerboard photos used for camera calibration")
    p.add_argument("--flask-height", type=float, default=291.0, help="actual flask height in mm")
    p.add_argument("--inner-diameter", type=float, default=38.2, help="inner diameter of the flask in mm")
    p.add_argument("--volume-offset", type=float, default=22.0,
                   help="volume offset in ml (liquid held below the flask's graduated region)")
    p.add_argument("--scale", type=int, default=100, help="resize percentage applied to each frame")
    p.add_argument("--conf", type=float, default=0.8, help="detection confidence threshold")
    return p.parse_args()


def best_detection_per_class(bboxes, classes, segmentations, scores):
    """Keep only the highest-confidence detection for each class."""
    best = {}
    for bbox, class_id, seg, score in zip(bboxes, classes, segmentations, scores):
        if class_id not in best or score > best[class_id][2]:
            best[class_id] = (bbox, seg, score)
    return best


def measure(detections, flask_height_mm, inner_diameter_mm, volume_offset_ml):
    """Apply the perspective-correction algorithm to one frame's detections.

    Returns a dict of measurements, or None if the frame lacks the flask,
    mouth, or liquid detection needed for a valid measurement.
    """
    if not all(c in detections for c in (CLASS_FLASK, CLASS_MOUTH, CLASS_LIQUID)):
        return None

    fx1, fy1, fx2, fy2 = detections[CLASS_FLASK][0]
    mx1, my1, mx2, my2 = detections[CLASS_MOUTH][0]
    lx1, ly1, lx2, ly2 = detections[CLASS_LIQUID][0]

    flask_height_px = fy2 - fy1
    mouth_width_px = mx2 - mx1
    mouth_height_px = my2 - my1
    if flask_height_px <= 0 or mouth_width_px <= 0:
        return None

    px_per_mm = flask_height_px / flask_height_mm

    # The mouth is a circle seen at an angle: its bbox aspect ratio gives the
    # camera elevation angle theta (0 when viewed head-on).
    theta = math.asin(min(mouth_height_px / mouth_width_px, 1.0))
    if math.cos(theta) < 0.17:  # viewing angle > ~80 deg; correction unreliable
        return None

    # The model marks the liquid surface at the center of its elliptical
    # projection, so subtract half the mouth ellipse height.
    liquid_height_px = (ly2 - ly1) - mouth_height_px / 2
    liquid_height_mm = (liquid_height_px / px_per_mm) / math.cos(theta)

    volume_ml = (math.pi * (inner_diameter_mm / 2) ** 2 * liquid_height_mm) / 1000 + volume_offset_ml

    return {
        "theta_deg": math.degrees(theta),
        "liquid_height_mm": liquid_height_mm,
        "volume_ml": volume_ml,
        "liquid_bbox": (lx1, ly1, lx2, ly2),
    }


def annotate(frame, detections, result):
    for class_id, (bbox, seg, score) in detections.items():
        x1, y1, x2, y2 = bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLORS.get(class_id, (255, 255, 255)), 1)
        if class_id == CLASS_MOUTH:
            cv2.polylines(frame, [seg], True, BOX_COLORS[class_id], 2)

    if result is None:
        cv2.putText(frame, "Waiting for flask + mouth + liquid detections...",
                    (10, 30), cv2.FONT_HERSHEY_PLAIN, 1.2, (0, 200, 255), 2)
        return frame

    lx1, ly1, _, _ = result["liquid_bbox"]
    cv2.putText(frame, "Volume : {:.1f} ml".format(result["volume_ml"]),
                (lx1 + 50, ly1 + 100), cv2.FONT_HERSHEY_PLAIN, 1.2, (100, 255, 0), 2)
    cv2.putText(frame, "Level : {:.1f} mm   Angle : {:.1f} deg".format(
        result["liquid_height_mm"], result["theta_deg"]),
        (lx1 + 50, ly1 + 120), cv2.FONT_HERSHEY_PLAIN, 1.2, (100, 255, 0), 2)
    return frame


def open_source(source):
    """Return (grab_frame, release, is_single_image) for the requested source."""
    if source == "realsense":
        from realsense_depth import DepthCamera
        dc = DepthCamera()

        def grab():
            ok, _depth, color = dc.get_frame()
            return ok, color

        return grab, dc.release, False

    if source.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
        img = cv2.imread(source)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {source}")
        return (lambda: (True, img.copy())), (lambda: None), True

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video source: {source}")
    return cap.read, cap.release, False


def main():
    args = parse_args()
    model = YOLOSegmentation(args.model, conf=args.conf)

    _rms, camera_matrix, dist_coefs, _rvecs, _tvecs = get_calibration_params(images_path=args.calib_dir)

    grab_frame, release, is_single_image = open_source(args.source)
    try:
        while True:
            ok, img = grab_frame()
            if not ok or img is None:
                print("End of stream.")
                break

            img = cv2.undistort(img, camera_matrix, dist_coefs)
            if args.scale != 100:
                dim = (img.shape[1] * args.scale // 100, img.shape[0] * args.scale // 100)
                img = cv2.resize(img, dim, interpolation=cv2.INTER_AREA)

            bboxes, classes, segmentations, scores = model.detect(img)
            detections = {}
            if classes is not None:
                detections = best_detection_per_class(bboxes, classes, segmentations, scores)

            result = measure(detections, args.flask_height, args.inner_diameter, args.volume_offset)
            if result is not None:
                print("Angle = {theta_deg:.1f} deg | Liquid level = {liquid_height_mm:.1f} mm "
                      "| Volume = {volume_ml:.1f} ml".format(**result))

            cv2.imshow("Liquid level measurement", annotate(img, detections, result))
            if is_single_image:
                cv2.waitKey(0)
                break
            if cv2.waitKey(1) == 27:  # ESC
                break
    finally:
        release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

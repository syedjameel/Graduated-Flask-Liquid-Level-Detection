"""Camera calibration from checkerboard photos (Zhang's method).

Computes the camera matrix and distortion coefficients from a directory of
checkerboard images, and caches the result to calibration.npz in that
directory so subsequent runs load instantly.
"""

import os
from glob import glob

import cv2
import numpy as np

CACHE_FILENAME = "calibration.npz"


def get_calibration_params(images_path, plot_figs=False, recalibrate=False,
                           square_size=16, pattern_size=(9, 6)):
    """Return (rms, camera_matrix, dist_coefs, rvecs, tvecs).

    square_size is the checkerboard square edge in mm; pattern_size is the
    number of inner corners per row and column.
    """
    cache_path = os.path.join(images_path, CACHE_FILENAME)
    if not recalibrate and os.path.exists(cache_path):
        cached = np.load(cache_path)
        print(f"Loaded cached calibration from {cache_path}")
        return (float(cached["rms"]), cached["camera_matrix"], cached["dist_coefs"],
                cached["rvecs"], cached["tvecs"])

    img_names = sorted(glob(f"{images_path}/photo*.jpg"))
    if not img_names:
        raise FileNotFoundError(
            f"No calibration images found matching {images_path}/photo*.jpg")

    pattern_points = np.zeros((np.prod(pattern_size), 3), np.float32)
    pattern_points[:, :2] = np.indices(pattern_size).T.reshape(-1, 2)
    pattern_points *= square_size

    obj_points = []
    img_points = []
    h, w = cv2.imread(img_names[0]).shape[:2]
    print(f"Calibrating from {len(img_names)} images of size {w}x{h}...")

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    for fn in img_names:
        imgBGR = cv2.imread(fn)
        if imgBGR is None:
            print(f"  {fn}: failed to load, skipping")
            continue

        gray = cv2.cvtColor(imgBGR, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, pattern_size)
        if not found:
            print(f"  {fn}: checkerboard not found, skipping")
            continue

        corners2 = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)
        img_points.append(corners2)
        obj_points.append(pattern_points)
        print(f"  {fn}: OK")

        if plot_figs:
            import matplotlib.pyplot as plt
            imgRGB = cv2.cvtColor(imgBGR, cv2.COLOR_BGR2RGB)
            plt.imshow(cv2.drawChessboardCorners(imgRGB, pattern_size, corners2, found))
            plt.show()

    if not obj_points:
        raise RuntimeError(f"Checkerboard {pattern_size} not detected in any image in {images_path}")

    rms, camera_matrix, dist_coefs, rvecs, tvecs = cv2.calibrateCamera(
        obj_points, img_points, (w, h), None, None)

    print("RMS:", rms)
    print("Camera matrix:\n", camera_matrix)
    print("Distortion coefficients:", dist_coefs.ravel())

    mean_error = 0
    for i in range(len(obj_points)):
        imgpoints2 = cv2.projectPoints(obj_points[i], rvecs[i], tvecs[i],
                                       camera_matrix, dist_coefs)[0]
        mean_error += cv2.norm(img_points[i].reshape(-1, 1, 2), imgpoints2,
                               cv2.NORM_L2) / len(imgpoints2)
    print("Mean reprojection error:", mean_error / len(obj_points))

    np.savez(cache_path, rms=rms, camera_matrix=camera_matrix,
             dist_coefs=dist_coefs, rvecs=np.array(rvecs), tvecs=np.array(tvecs))
    print(f"Saved calibration to {cache_path}")

    if plot_figs:
        import matplotlib.pyplot as plt
        for i, fn in enumerate(img_names[:12]):
            imgRGB = cv2.cvtColor(cv2.imread(fn), cv2.COLOR_BGR2RGB)
            plt.subplot(4, 3, i + 1)
            plt.imshow(cv2.undistort(imgRGB, camera_matrix, dist_coefs))
        plt.show()

    return rms, camera_matrix, dist_coefs, rvecs, tvecs


if __name__ == "__main__":
    get_calibration_params(images_path="realsense-imgs", plot_figs=True, recalibrate=True)

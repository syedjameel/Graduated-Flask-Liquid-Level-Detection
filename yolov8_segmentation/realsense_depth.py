"""Thin wrapper around the Intel RealSense pipeline.

Provides aligned color + depth frames as numpy arrays. Requires the
`pyrealsense2` package and a connected RealSense camera (tested with D435).
"""

import numpy as np
import pyrealsense2 as rs


class DepthCamera:
    def __init__(self, width=1280, height=720, fps=30):
        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, fps)
        config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        self.pipeline.start(config)

    def get_frame(self):
        """Return (ok, depth_image, color_image); images are numpy arrays."""
        frames = self.pipeline.wait_for_frames()
        depth_frame = frames.get_depth_frame()
        color_frame = frames.get_color_frame()
        if not depth_frame or not color_frame:
            return False, None, None
        depth_image = np.asanyarray(depth_frame.get_data())
        color_image = np.asanyarray(color_frame.get_data())
        return True, depth_image, color_image

    def release(self):
        self.pipeline.stop()

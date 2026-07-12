# Based on https://pysource.com/2023/02/21/yolo-v8-segmentation
# Note: uses the ultralytics 8.0.28 API (result.masks.segments); newer
# ultralytics versions renamed it to result.masks.xyn.
from ultralytics import YOLO
import numpy as np


class YOLOSegmentation:
    def __init__(self, model_path, conf=0.8):
        self.model = YOLO(model_path)
        self.conf = conf

    def detect(self, img):
        height, width = img.shape[:2]

        results = self.model.predict(source=img.copy(), conf=self.conf,
                                     save=False, save_txt=False, verbose=False)
        result = results[0]
        if result.masks is None:
            return None, None, None, None

        segmentation_contours_idx = []
        for seg in result.masks.segments:
            # segments are normalized [0, 1] polygon points; scale to pixels
            seg[:, 0] *= width
            seg[:, 1] *= height
            segmentation_contours_idx.append(np.array(seg, dtype=np.int32))

        bboxes = np.array(result.boxes.xyxy.cpu(), dtype="int")
        class_ids = np.array(result.boxes.cls.cpu(), dtype="int")
        scores = np.array(result.boxes.conf.cpu(), dtype="float").round(2)
        return bboxes, class_ids, segmentation_contours_idx, scores

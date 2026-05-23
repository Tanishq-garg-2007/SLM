from ultralytics import YOLO
import numpy as np
import cv2

def get_yolo_detections(image_path, model_path="Models/yolo26s-seg.pt", conf_threshold=0.3):
    """
    Runs YOLO26s-seg instance segmentation and returns detections
    with pixel-perfect masks instead of just bounding boxes.

    Each detection includes:
      - class:      str   e.g. "car", "truck"
      - confidence: float e.g. 0.87
      - bbox:       list  [x1, y1, x2, y2] integer pixel coords
      - mask:       np.ndarray  binary mask (H_img x W_img), dtype bool
                    True = this object's pixels, False = background

    The mask is the key improvement over plain detection:
    it isolates ONLY the object's pixels, so downstream
    color extraction sees zero road/sky/shadow contamination.
    """
    detector = YOLO(model_path)
    results = detector(image_path, conf=conf_threshold, verbose=False, save=True)[0]

    # Read original image dimensions for mask resizing
    orig_h, orig_w = results.orig_shape

    raw_detections = []

    # results.masks is None when no objects are detected
    if results.masks is None:
        return raw_detections

    for i, box in enumerate(results.boxes):
        cls_name   = results.names[int(box.cls[0])]
        coords     = [int(x) for x in box.xyxy[0].tolist()]
        confidence = round(float(box.conf[0]), 2)

        # Create a pixel-perfect mask using the polygon coordinates
        # which are already scaled back to the original image dimensions
        mask_resized = np.zeros((orig_h, orig_w), dtype=np.uint8)
        polygon = np.array(results.masks.xy[i], dtype=np.int32)
        if len(polygon) > 0:
            cv2.fillPoly(mask_resized, [polygon], 1)
        mask_resized = mask_resized.astype(bool)

        raw_detections.append({
            "class":      cls_name,
            "confidence": confidence,
            "bbox":       coords,
            "mask":       mask_resized,               # bool array (H, W)
        })

    return raw_detections
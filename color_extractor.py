import cv2
import numpy as np


def get_color_name(rgb_tuple):
    """Maps an RGB value to a human-readable color name using HSV hue ranges."""
    r, g, b = int(rgb_tuple[0]), int(rgb_tuple[1]), int(rgb_tuple[2])

    rgb_arr = np.array([[[r, g, b]]], dtype=np.uint8)
    hsv = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2HSV)[0, 0]
    h, s, v = int(hsv[0]), int(hsv[1]), int(hsv[2])

    # Achromatic colors — decided purely by V and S, no hue bias
    if v < 40:
        return "Black"
    if s < 50:
        if v > 200:
            return "White"
        if v > 120:
            return "Light Gray"
        return "Dark Gray"

    # Dark desaturated tones
    if s < 90 and v < 100:
        return "Dark Gray"

    # Brown — low saturation, low-to-mid value, red-orange hue range
    if s < 100 and v < 150 and (h < 25 or h > 160):
        return "Brown"

    # Chromatic colors — OpenCV hue is 0–179 (half of 0°–360°)
    if h < 7 or h >= 172:
        return "Red"
    if h < 22:
        return "Orange"
    if h < 37:
        return "Yellow"
    if h < 52:
        return "Chartreuse"
    if h < 82:
        return "Green"
    if h < 97:
        return "Cyan"
    if h < 127:
        return "Blue"
    if h < 142:
        return "Violet"
    if h < 157:
        return "Magenta"
    return "Red"


def extract_dominant_color(img_rgb, mask, k=3):
    """
    Runs K-Means directly on pixels selected by the segmentation mask.

    Args:
        img_rgb : np.ndarray  Full image in RGB format (H, W, 3)
        mask    : np.ndarray  Boolean mask (H, W) — True = object pixel
        k       : int         Number of K-Means clusters (default 2 for optimal body/shadow split)

    Returns:
        color_name   : str   Dominant color name e.g. "Red"
        dominant_rgb : list  [R, G, B] of the dominant cluster
        all_colors   : list  All clusters sorted by dominance
                             [{"name": str, "rgb": list, "ratio": float}, ...]
    """
    # Extract only the object pixels using the mask — zero background contamination
    pixels = img_rgb[mask]  # shape: (N, 3)

    if len(pixels) == 0:
        return "Unknown", [0, 0, 0], []

    pixels = np.float32(pixels)

    # Clamp k to available pixels
    k = min(k, len(pixels))
    if k < 1:
        return "Unknown", [0, 0, 0], []

    # Fine-tuned criteria: max 100 iterations, 0.2 epsilon accuracy
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    _, labels, centers = cv2.kmeans(
        pixels, k, None, criteria,
        attempts=5,
        flags=cv2.KMEANS_PP_CENTERS
    )

    # Rank clusters by pixel count
    labels_flat   = labels.flatten()
    cluster_sizes = np.bincount(labels_flat, minlength=k)
    total_pixels  = len(labels_flat)

    ranked = sorted(range(k), key=lambda i: cluster_sizes[i], reverse=True)

    all_colors = []
    for idx in ranked:
        rgb   = [int(c) for c in centers[idx]]
        name  = get_color_name(tuple(rgb))
        ratio = round(cluster_sizes[idx] / total_pixels, 3)
        all_colors.append({"name": name, "rgb": rgb, "ratio": ratio})

    # For general objects, the absolute largest cluster by pixel count is the dominant color.
    dominant = all_colors[0]
    return dominant["name"], dominant["rgb"], all_colors
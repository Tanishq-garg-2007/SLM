import argparse
import sys
import cv2
from collections import Counter

from bounding_box import get_yolo_detections
from color_extractor import extract_dominant_color
from gemma import load_model, generate_reasoning 

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True, help="Image path")
    parser.add_argument("--query", type=str, required=True, help="User query")
    args = parser.parse_args()

    # ── Configuration ────────────────────────────────────
    YOLO_MODEL  = "Models/yolo26s-seg.pt"
    DEEPSEEK_MODEL = "Models/gemma-4-E4B-it-Q4_K_M.gguf"

    try:
        print("\n[0/4] Loading DeepSeek-R1-Distill-Qwen-14B...")
        llm = load_model(DEEPSEEK_MODEL)

        print("[1/4] Running YOLO26s-seg Instance Segmentation...")
        raw_detections = get_yolo_detections(args.image, YOLO_MODEL)

        if not raw_detections:
            print("      -> No objects detected. Exiting.")
            sys.exit(0)

        print("[2/4] Extracting Colors via Mask + K-Means...")
        cv2_img = cv2.imread(args.image)
        img_rgb = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB)

        final_detections = []
        class_list       = []

        for item in raw_detections:
            coords     = item["bbox"]
            mask       = item.get("mask", None)  # segmentation mask (bool array)
            color_name, rgb_val, _ = extract_dominant_color(img_rgb, mask)
            print("The RGB Value is this: ", rgb_val)
            
            final_detections.append({
                "class":         item["class"],
                "confidence":    item["confidence"],
                "dominant_color": color_name,
                "rgb_approx":    rgb_val,
                "bbox":          coords,
            })
            class_list.append(item["class"])

        total_items  = len(final_detections)
        class_counts = dict(Counter(class_list))
        print(f"      -> Found {total_items} objects: {class_counts}")

        print("[3/4] Building Detection Payload...")
        print("[4/4] Generating Gemma Reasoning...\n")

        answer = generate_reasoning(
            llm          = llm,
            detections   = final_detections,
            class_counts = class_counts,
            query        = args.query,
        )

        print("=" * 50)
        print("FINAL ANSWER")
        print("=" * 50)
        print(answer)
        print("=" * 50)

    except FileNotFoundError as e:
        print(f"\n[!] File not found: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n[!] Pipeline Error: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
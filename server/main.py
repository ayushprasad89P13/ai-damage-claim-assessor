"""
FastAPI backend for Car Damage Claim Pipeline.
Hybrid Detection Architecture:
  1. YOLOv8 (best.pt) → Detects specific car parts (Bonnet, Bumper, Door, etc.)
  2. PyTorch Mask R-CNN → Generates pixel-level segmentation masks for the vehicle
  3. Overlap analysis → Combines into labels like "Damaged Bumper", "Damaged Door"
  4. Random Forest → Fraud / approval probability based on damaged parts & severity
"""

import os
import shutil
import base64

import numpy as np
import pandas as pd
import joblib
import cv2
import torch
from ultralytics import YOLO
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2, MaskRCNN_ResNet50_FPN_V2_Weights
from PIL import Image
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import database

# ── Constants ────────────────────────────────────────────────────
# Severity tiers based on which parts are damaged
CRITICAL_PARTS = {"Bonnet", "Windshield"}
HIGH_PARTS = {"Bumper", "Fender", "Door"}
MODERATE_PARTS = {"Light", "Dickey"}

# Colors for each YOLO part class (BGR for OpenCV)
PART_COLORS = {
    "Bonnet":     (0, 200, 255),   # orange
    "Bumper":     (0, 100, 255),   # red-orange
    "Dickey":     (200, 100, 50),  # teal
    "Door":       (255, 50, 50),   # blue
    "Fender":     (50, 200, 50),   # green
    "Light":      (0, 255, 255),   # yellow
    "Windshield": (200, 50, 200),  # purple
}

DAMAGE_LABEL_MAP = {
    "Bonnet":     "Damaged Bonnet",
    "Bumper":     "Damaged Bumper",
    "Dickey":     "Damaged Dickey (Trunk)",
    "Door":       "Damaged Door",
    "Fender":     "Damaged Fender",
    "Light":      "Broken Headlight",
    "Windshield": "Cracked Windshield",
}

app = FastAPI(title="Car Damage Claim Pipeline – Hybrid Detection")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

database.init_db()

# ── Load Models ──────────────────────────────────────────────────
print("[1/3] Loading YOLOv8 car-part detector...")
yolo_model = YOLO(os.path.join(os.path.dirname(__file__), '..', 'models', 'yolo_parts.pt'))
print(f"      Classes: {list(yolo_model.names.values())}")

print("[2/3] Loading Mask R-CNN (COCO V2) for pixel-level masks...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
weights = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
mrcnn_model = maskrcnn_resnet50_fpn_v2(weights=weights)
mrcnn_model.to(device)
mrcnn_model.eval()
mrcnn_transform = weights.transforms()
print(f"      Loaded on {device}")

print("[3/3] Loading tabular fraud-detection model...")
rf_model = joblib.load('model_artifacts/rf_model.pkl')
features = joblib.load('model_artifacts/features.pkl')
encoders = joblib.load('model_artifacts/encoders.pkl')
reference_row = joblib.load('model_artifacts/reference_row.pkl')
num_cols = joblib.load('model_artifacts/num_cols.pkl')
cat_cols = joblib.load('model_artifacts/cat_cols.pkl')
print("      All models loaded ✓")


# ── Helpers ──────────────────────────────────────────────────────

def compute_iou(box1, box2):
    """Compute IoU between two boxes [x1,y1,x2,y2]."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def compute_mask_overlap(mask, box):
    """Fraction of mask pixels that fall inside a bounding box."""
    x1, y1, x2, y2 = [int(v) for v in box]
    mask_region = mask[y1:y2, x1:x2]
    total = mask.sum()
    if total == 0:
        return 0.0
    return float(mask_region.sum()) / float(total)


def determine_severity(damaged_parts):
    """Map damaged parts to an incident_severity string."""
    part_names = {dp["part_name"] for dp in damaged_parts}
    if part_names & CRITICAL_PARTS:
        return "Major Damage"
    elif part_names & HIGH_PARTS:
        return "Minor Damage"
    elif part_names & MODERATE_PARTS:
        return "Trivial Damage"
    elif len(damaged_parts) > 0:
        return "Minor Damage"
    else:
        return "Trivial Damage"


def draw_hybrid_annotations(image_np, yolo_results, mrcnn_result, score_threshold=0.15):
    """
    Draw YOLOv8 part boxes + Mask R-CNN damage masks.
    Where a COCO mask overlaps a YOLO part box → label it as damaged.
    Returns the annotated image and a list of damaged-part dicts.
    """
    overlay = image_np.copy()
    h, w = overlay.shape[:2]

    # ── 1. Gather YOLO part detections (keep best per class) ─────
    part_detections = {}
    for box in yolo_results[0].boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        part_name = yolo_model.names[cls_id]
        xyxy = box.xyxy[0].cpu().numpy().tolist()
        if part_name not in part_detections or conf > part_detections[part_name]["conf"]:
            part_detections[part_name] = {"conf": conf, "box": xyxy}

    # ── 2. Gather Mask R-CNN masks (car-class = 3 in COCO) ───────
    mrcnn_masks_binary = []
    mrcnn_boxes = []
    scores = mrcnn_result["scores"].cpu().numpy()
    labels = mrcnn_result["labels"].cpu().numpy()
    masks = mrcnn_result["masks"].cpu().numpy()
    boxes = mrcnn_result["boxes"].cpu().numpy()

    # Use ALL detections for damage overlay (cars, trucks, etc give us the shape)
    for i in range(len(scores)):
        if scores[i] < 0.3:
            continue
        mask = masks[i, 0] > 0.5
        mrcnn_masks_binary.append(mask)
        mrcnn_boxes.append(boxes[i].tolist())

    # Merge all masks into a single damage-area mask
    combined_mask = np.zeros((h, w), dtype=bool)
    for m in mrcnn_masks_binary:
        combined_mask |= m

    # ── 3. Draw semi-transparent damage mask over entire car ─────
    damage_overlay = overlay.copy()
    damage_overlay[combined_mask] = (
        damage_overlay[combined_mask] * 0.55 +
        np.array([0, 0, 180], dtype=np.uint8) * 0.45
    ).astype(np.uint8)
    overlay = damage_overlay

    # ── 4. For each YOLO part, check overlap with damage mask ────
    damaged_parts = []
    for part_name, det in part_detections.items():
        bx = det["box"]
        conf = det["conf"]
        color = PART_COLORS.get(part_name, (200, 200, 200))
        ix1, iy1, ix2, iy2 = [int(v) for v in bx]

        # Compute overlap between combined mask and this part box
        overlap = compute_mask_overlap(combined_mask, bx)
        is_damaged = overlap > 0.05  # even small overlap means damage touches this part

        label = DAMAGE_LABEL_MAP.get(part_name, f"Damaged {part_name}") if is_damaged else part_name
        status = "DAMAGED" if is_damaged else "OK"

        damaged_parts.append({
            "part_name": part_name,
            "label": label,
            "confidence": round(conf, 3),
            "is_damaged": is_damaged,
            "overlap": round(overlap, 3),
        })

        # Draw bounding box
        box_color = (0, 0, 255) if is_damaged else (0, 255, 0)
        thickness = 3 if is_damaged else 2
        cv2.rectangle(overlay, (ix1, iy1), (ix2, iy2), box_color, thickness)

        # Draw label background + text
        display_label = f"{label} ({conf:.0%})"
        (tw, th), baseline = cv2.getTextSize(display_label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(overlay, (ix1, iy1 - th - 10), (ix1 + tw + 6, iy1), box_color, -1)
        cv2.putText(overlay, display_label, (ix1 + 3, iy1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

        # If damaged, draw cross-hatch pattern inside the part box
        if is_damaged:
            for yy in range(iy1, iy2, 12):
                cv2.line(overlay, (ix1, yy), (min(ix1 + 12, ix2), min(yy + 12, iy2)),
                         (0, 0, 200), 1, cv2.LINE_AA)

    return overlay, damaged_parts


# ── API Endpoint ─────────────────────────────────────────────────
@app.post("/process-claim")
async def process_claim(file: UploadFile = File(...), claim_amount: float = Form(...)):
    temp_path = f"temp_{file.filename}"
    with open(temp_path, "wb") as buf:
        shutil.copyfileobj(file.file, buf)

    try:
        # Load image
        pil_image = Image.open(temp_path).convert("RGB")
        image_np = np.array(pil_image)

        # ── YOLOv8: Car Part Detection ───────────────────────────
        yolo_results = yolo_model(temp_path, verbose=False, conf=0.15)

        # ── Mask R-CNN: Pixel-level Segmentation ─────────────────
        input_tensor = mrcnn_transform(pil_image).unsqueeze(0).to(device)
        with torch.no_grad():
            mrcnn_preds = mrcnn_model(input_tensor)
        mrcnn_result = mrcnn_preds[0]

        # ── Hybrid Annotation ────────────────────────────────────
        annotated, damaged_parts = draw_hybrid_annotations(
            image_np, yolo_results, mrcnn_result
        )

        # Build response labels
        damaged_labels = [
            dp["label"] for dp in damaged_parts if dp["is_damaged"]
        ]
        all_labels = [
            f"{'🔴' if dp['is_damaged'] else '🟢'} {dp['label']} ({dp['confidence']:.0%})"
            for dp in damaged_parts
        ]

        # Encode annotated image → base64
        annotated_bgr = cv2.cvtColor(annotated.astype(np.uint8), cv2.COLOR_RGB2BGR)
        _, buffer = cv2.imencode('.jpg', annotated_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        img_base64 = base64.b64encode(buffer).decode('utf-8')

        # ── Tabular Model: Fraud Probability ─────────────────────
        row = reference_row.copy()
        row['total_claim_amount'] = claim_amount
        row['incident_severity'] = determine_severity(damaged_parts)

        df_inf = pd.DataFrame([row])
        for col in cat_cols:
            val = str(df_inf.loc[0, col])
            if val not in encoders[col].classes_:
                val = str(reference_row[col])
            df_inf[col] = df_inf[col].astype(object)
            df_inf.loc[0, col] = int(encoders[col].transform([val])[0])

        X_inf = df_inf[features]
        prob = rf_model.predict_proba(X_inf)[0]
        fraud_prob = prob[1] if len(prob) > 1 else 0.0
        approval_prob = round(1.0 - fraud_prob, 4)

        # ── Log & Return ─────────────────────────────────────────
        database.log_claim(claim_amount, damaged_labels, approval_prob)

        return {
            "claim_amount": claim_amount,
            "detected_parts": all_labels,
            "damaged_parts": damaged_labels,
            "severity": determine_severity(damaged_parts),
            "approval_probability": approval_prob,
            "masked_image": f"data:image/jpeg;base64,{img_base64}",
        }

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

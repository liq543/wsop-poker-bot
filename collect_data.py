"""
DATA COLLECTION TOOL
====================
Captures rank and suit images from your game for neural network training.

Instructions:
1. Run this script
2. Position your poker game on screen
3. Press keys to label what you see:
   
   RANKS: A, 2-9, T (for 10), J, Q, K
   SUITS: s (spades), h (hearts), d (diamonds), c (clubs)
   
4. Press SPACE to skip
5. Press ESC to quit

The script will cycle through all your configured ROIs and save labeled images.
"""

import cv2
import numpy as np
import mss
import os
import json
from datetime import datetime

CONFIG_FILE = "config.json"
DATA_DIR = "training_data"

# Create directories
os.makedirs(f"{DATA_DIR}/ranks", exist_ok=True)
os.makedirs(f"{DATA_DIR}/suits", exist_ok=True)

for rank in list("A23456789TJQK"):
    os.makedirs(f"{DATA_DIR}/ranks/{rank}", exist_ok=True)
for suit in ["s", "h", "d", "c"]:
    os.makedirs(f"{DATA_DIR}/suits/{suit}", exist_ok=True)

def load_config():
    with open(CONFIG_FILE, "r") as f:
        return json.load(f)

SCT = mss.mss()

def get_primary_monitor():
    for i, mon in enumerate(SCT.monitors[1:], 1):
        if mon["left"] == 0 and mon["top"] == 0:
            return i
    return 1

PRIMARY_MONITOR = get_primary_monitor()

def grab_screen():
    return cv2.cvtColor(np.array(SCT.grab(SCT.monitors[PRIMARY_MONITOR])), cv2.COLOR_BGRA2BGR)

def auto_orient(img):
    """Make image upright: portrait orientation, content at top."""
    if img is None or img.size == 0:
        return img
    
    h, w = img.shape[:2]
    
    # Step 1: Make portrait (taller than wide)
    if w > h:
        img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        h, w = img.shape[:2]
    
    # Step 2: Check if upside down using center of mass
    # Card symbols have more "ink" in upper portion when right-side-up
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Calculate center of mass
    moments = cv2.moments(binary)
    if moments["m00"] > 0:
        cy = moments["m01"] / moments["m00"]
        # If center of mass is in bottom half, image is likely upside down
        if cy > h * 0.55:
            img = cv2.rotate(img, cv2.ROTATE_180)
    
    return img

def extract_roi(img, roi):
    # Direct screen coordinates - no conversion needed
    cx, cy, w, h, angle = roi
    
    x1, y1 = int(cx - w/2), int(cy - h/2)
    x2, y2 = int(cx + w/2), int(cy + h/2)
    ih, iw = img.shape[:2]
    
    # Clamp to image bounds
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(iw, x2), min(ih, y2)
    
    if x2 <= x1 or y2 <= y1:
        return np.zeros((10, 10, 3), dtype=np.uint8)
    
    cropped = img[y1:y2, x1:x2]
    return auto_orient(cropped)

def main():
    config = load_config()
    
    # Collect all ROIs
    rank_rois = (
        [(r, f"B{i+1}") for i, r in enumerate(config["BOARD_RANK_ROIS"])] +
        [(r, f"L{i+1}") for i, r in enumerate(config["LEFT_RANK_ROIS"])] +
        [(r, f"R{i+1}") for i, r in enumerate(config["RIGHT_RANK_ROIS"])]
    )
    suit_rois = (
        [(r, f"B{i+1}") for i, r in enumerate(config["BOARD_SUIT_ROIS"])] +
        [(r, f"L{i+1}") for i, r in enumerate(config["LEFT_SUIT_ROIS"])] +
        [(r, f"R{i+1}") for i, r in enumerate(config["RIGHT_SUIT_ROIS"])]
    )
    
    print("="*60)
    print("DATA COLLECTION FOR NEURAL NETWORK TRAINING")
    print("="*60)
    print("\nRANK keys: A, 2, 3, 4, 5, 6, 7, 8, 9, T (10), J, Q, K")
    print("SUIT keys: s (spades), h (hearts), d (diamonds), c (clubs)")
    print("SPACE = skip, ESC = quit")
    print("="*60)
    
    rank_keys = {ord(k): k for k in "A23456789TJQK"}
    rank_keys[ord('a')] = 'A'
    rank_keys[ord('t')] = 'T'
    rank_keys[ord('j')] = 'J'
    rank_keys[ord('q')] = 'Q'
    rank_keys[ord('k')] = 'K'
    
    suit_keys = {ord('s'): 's', ord('h'): 'h', ord('d'): 'd', ord('c'): 'c'}
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Collect ranks
    print("\n--- COLLECTING RANK IMAGES ---")
    for roi, slot in rank_rois:
        while True:
            frame = grab_screen()
            img = extract_roi(frame, roi)
            # Rotation is handled by configurator angle - no extra rotation needed
            
            # Display
            display = cv2.resize(img, (200, 250))
            cv2.putText(display, f"RANK: {slot}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
            cv2.putText(display, "Press rank key or SPACE to skip", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1)
            cv2.imshow("Label This", display)
            
            key = cv2.waitKey(100) & 0xFF
            
            if key == 27:  # ESC
                cv2.destroyAllWindows()
                print("Collection ended.")
                return
            elif key == 32:  # SPACE - skip
                print(f"  Skipped {slot}")
                break
            elif key in rank_keys:
                label = rank_keys[key]
                filename = f"{DATA_DIR}/ranks/{label}/{timestamp}_{slot}_{np.random.randint(10000)}.png"
                cv2.imwrite(filename, img)
                print(f"  Saved {slot} as '{label}' -> {filename}")
                break
    
    # Collect suits
    print("\n--- COLLECTING SUIT IMAGES ---")
    for roi, slot in suit_rois:
        while True:
            frame = grab_screen()
            img = extract_roi(frame, roi)
            # Rotation is handled by configurator angle - no extra rotation needed
            
            # Display
            display = cv2.resize(img, (200, 200))
            cv2.putText(display, f"SUIT: {slot}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
            cv2.putText(display, "s/h/d/c or SPACE to skip", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1)
            cv2.imshow("Label This", display)
            
            key = cv2.waitKey(100) & 0xFF
            
            if key == 27:  # ESC
                cv2.destroyAllWindows()
                print("Collection ended.")
                return
            elif key == 32:  # SPACE - skip
                print(f"  Skipped {slot}")
                break
            elif key in suit_keys:
                label = suit_keys[key]
                filename = f"{DATA_DIR}/suits/{label}/{timestamp}_{slot}_{np.random.randint(10000)}.png"
                cv2.imwrite(filename, img)
                print(f"  Saved {slot} as '{label}' -> {filename}")
                break
    
    cv2.destroyAllWindows()
    print("\n" + "="*60)
    print("Collection complete! Run again to collect more samples.")
    print("When you have enough samples (10+ per class), run train_model.py")
    print("="*60)

if __name__ == "__main__":
    main()


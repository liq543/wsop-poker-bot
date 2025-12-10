"""
POKER BOT WITH NEURAL NETWORK
=============================
Uses trained CNN models for card recognition.

Requirements:
    1. Train models first: python train_model.py
    2. Then run this: python main_nn.py
"""

import cv2
import numpy as np
import mss
import pyautogui
import keyboard
import os
import json
import ctypes

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from treys import Card, Evaluator

# Windows always-on-top flag
HWND_TOPMOST = -1
SWP_NOMOVE = 0x0002
SWP_NOSIZE = 0x0001

CONFIG_FILE = "config.json"
RANK_MODEL_PATH = "rank_model.keras"
SUIT_MODEL_PATH = "suit_model.keras"

RANK_CLASSES = list("A23456789TJQK")
SUIT_CLASSES = ["c", "d", "h", "s"]

IMG_SIZE_RANK = (64, 80)
IMG_SIZE_SUIT = (64, 64)

# Load models
print("Loading neural network models...")
try:
    RANK_MODEL = tf.keras.models.load_model(RANK_MODEL_PATH)
    SUIT_MODEL = tf.keras.models.load_model(SUIT_MODEL_PATH)
    print("Models loaded successfully!")
except Exception as e:
    print(f"ERROR loading models: {e}")
    print("Run train_model.py first!")
    exit(1)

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
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    moments = cv2.moments(binary)
    if moments["m00"] > 0:
        cy = moments["m01"] / moments["m00"]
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


def predict_ranks_batch(images):
    """Batch predict ranks for speed."""
    if not images:
        return [(None, 0)] * len(images)
    
    # Preprocess all
    batch = []
    valid_indices = []
    for i, img in enumerate(images):
        if img is not None and img.size >= 50:
            img_resized = cv2.resize(img, IMG_SIZE_RANK)
            img_norm = img_resized.astype(np.float32) / 255.0
            batch.append(img_norm)
            valid_indices.append(i)
    
    results = [(None, 0)] * len(images)
    if batch:
        predictions = RANK_MODEL.predict(np.array(batch), verbose=0)
        for i, pred in zip(valid_indices, predictions):
            class_idx = np.argmax(pred)
            results[i] = (RANK_CLASSES[class_idx], pred[class_idx])
    
    return results


def predict_suits_batch(images):
    """Batch predict suits for speed."""
    if not images:
        return [("s", 0, "black")] * len(images)
    
    batch = []
    valid_indices = []
    colors = []
    
    for i, img in enumerate(images):
        if img is not None and img.size >= 50:
            img_resized = cv2.resize(img, IMG_SIZE_SUIT)
            img_norm = img_resized.astype(np.float32) / 255.0
            batch.append(img_norm)
            valid_indices.append(i)
            
            # Detect color
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            mask1 = cv2.inRange(hsv, np.array([0, 60, 60]), np.array([15, 255, 255]))
            mask2 = cv2.inRange(hsv, np.array([155, 60, 60]), np.array([180, 255, 255]))
            red_ratio = (cv2.countNonZero(mask1) + cv2.countNonZero(mask2)) / (img.shape[0] * img.shape[1])
            colors.append("red" if red_ratio > 0.05 else "black")
    
    results = [("s", 0, "black")] * len(images)
    if batch:
        predictions = SUIT_MODEL.predict(np.array(batch), verbose=0)
        for idx, (i, pred) in enumerate(zip(valid_indices, predictions)):
            class_idx = np.argmax(pred)
            results[i] = (SUIT_CLASSES[class_idx], pred[class_idx], colors[idx])
    
    return results


def predict_rank(img, rotate=False):
    """Use neural network to predict rank."""
    if img is None or img.size < 50:
        return None, 0
    
    img_resized = cv2.resize(img, IMG_SIZE_RANK)
    img_norm = img_resized.astype(np.float32) / 255.0
    img_batch = np.expand_dims(img_norm, axis=0)
    
    predictions = RANK_MODEL.predict(img_batch, verbose=0)[0]
    class_idx = np.argmax(predictions)
    confidence = predictions[class_idx]
    
    return RANK_CLASSES[class_idx], confidence


def predict_suit(img, rotate=False):
    """Use neural network to predict suit."""
    if img is None or img.size < 50:
        return "s", 0
    
    img_resized = cv2.resize(img, IMG_SIZE_SUIT)
    img_norm = img_resized.astype(np.float32) / 255.0
    img_batch = np.expand_dims(img_norm, axis=0)
    
    # Predict
    predictions = SUIT_MODEL.predict(img_batch, verbose=0)[0]
    class_idx = np.argmax(predictions)
    confidence = predictions[class_idx]
    
    # Also get color for display
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask1 = cv2.inRange(hsv, np.array([0, 60, 60]), np.array([15, 255, 255]))
    mask2 = cv2.inRange(hsv, np.array([155, 60, 60]), np.array([180, 255, 255]))
    red_ratio = (cv2.countNonZero(mask1) + cv2.countNonZero(mask2)) / (img.shape[0] * img.shape[1])
    color = "red" if red_ratio > 0.05 else "black"
    
    return SUIT_CLASSES[class_idx], confidence, color


DEBUG_DATA = []

def read_cards_batch(frame, rank_rois, suit_rois, prefix):
    """Read all cards using batch prediction for speed."""
    # Extract all ROIs
    rank_imgs = [extract_roi(frame, r) for r in rank_rois]
    suit_imgs = [extract_roi(frame, s) for s in suit_rois]
    
    # Batch predict
    rank_results = predict_ranks_batch(rank_imgs)
    suit_results = predict_suits_batch(suit_imgs)
    
    cards = []
    for i, ((rank, rank_conf), (suit, suit_conf, color)) in enumerate(zip(rank_results, suit_results)):
        slot = f"{prefix}{i+1}"
        
        DEBUG_DATA.append({
            "slot": slot, 
            "rank_img": rank_imgs[i], 
            "suit_img": suit_imgs[i],
            "rank": rank, "suit": suit, "color": color,
            "rank_conf": rank_conf, "suit_conf": suit_conf
        })
        
        if rank and rank_conf > 0.5 and suit_conf > 0.5:
            cards.append(f"{rank}{suit}")
        else:
            cards.append("??")
    
    return cards


def read_cards(frame, rank_rois, suit_rois, prefix):
    """Wrapper for compatibility."""
    return read_cards_batch(frame, rank_rois, suit_rois, prefix)


def to_treys(card):
    if card == "??": return None
    try:
        return Card.new(card[:-1].upper() + card[-1].lower())
    except:
        return None

def evaluate_hands(board, left, right):
    all_cards = [c for c in board + left + right if c != "??"]
    if len(all_cards) != len(set(all_cards)):
        return "error", "Duplicate cards!"
    
    bc = [to_treys(c) for c in board]
    lc = [to_treys(c) for c in left]
    rc = [to_treys(c) for c in right]
    
    if None in bc or None in lc or None in rc or len(bc) < 3:
        return "error", "Missing cards"
    
    try:
        ev = Evaluator()
        ls, rs = ev.evaluate(bc, lc), ev.evaluate(bc, rc)
        lh = ev.class_to_string(ev.get_rank_class(ls))
        rh = ev.class_to_string(ev.get_rank_class(rs))
        if ls < rs: return "left", f"L:{lh} beats R:{rh}"
        elif rs < ls: return "right", f"R:{rh} beats L:{lh}"
        return "tie", f"Both: {lh}"
    except:
        return "error", "Eval failed"


def build_display():
    rows = []
    for d in DEBUG_DATA:
        ri = d["rank_img"]
        ri = cv2.resize(ri, (50, 60)) if ri is not None and ri.size > 0 else np.zeros((60,50,3), np.uint8)
        
        si = d["suit_img"]
        if si is not None and si.size > 0:
            si = cv2.resize(si, (50, 50))
            si = cv2.copyMakeBorder(si, 5, 5, 0, 0, cv2.BORDER_CONSTANT)
        else:
            si = np.zeros((60, 50, 3), np.uint8)
        
        info = np.zeros((60, 120, 3), np.uint8)
        cv2.putText(info, d["slot"], (3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)
        card = f"{d['rank'] or '?'}{d['suit'] or '?'}"
        cv2.putText(info, card, (3, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        cv2.putText(info, f"R:{d['rank_conf']:.0%} S:{d['suit_conf']:.0%}", (3, 55), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (200,200,200), 1)
        
        rows.append(np.hstack([ri, si, info]))
    return np.vstack(rows) if rows else np.zeros((60, 220, 3), np.uint8)


def set_window_topmost(window_name):
    """Make OpenCV window always on top."""
    try:
        import win32gui
        import win32con
        hwnd = win32gui.FindWindow(None, window_name)
        if hwnd:
            win32gui.SetWindowPos(hwnd, win32con.HWND_TOPMOST, 0, 0, 0, 0,
                                  win32con.SWP_NOMOVE | win32con.SWP_NOSIZE)
    except:
        pass  # pywin32 not installed, skip


def main():
    config = load_config()
    print("="*60)
    print("POKER BOT (Neural Network)")
    print("="*60)
    print("P = Click winner (global hotkey, works unfocused)")
    print("Esc = Exit")
    print("="*60)
    
    # Track state
    current_winner = "error"
    running = True
    
    def do_click():
        nonlocal current_winner
        if current_winner in ["left", "right", "tie"]:
            pos = config["LEFT_HAND_CLICK"] if current_winner in ["left", "tie"] else config["RIGHT_HAND_CLICK"]
            pyautogui.click(pos[0], pos[1])
            print(f"Clicked {current_winner}!")
    
    def stop():
        nonlocal running
        running = False
    
    # Global hotkeys (work even when unfocused)
    keyboard.add_hotkey('p', do_click)
    keyboard.add_hotkey('esc', stop)
    
    # Create window
    cv2.namedWindow("Poker Bot (NN)", cv2.WINDOW_NORMAL)
    
    frame_count = 0
    while running:
        DEBUG_DATA.clear()
        frame = grab_screen()
        
        board = read_cards(frame, config["BOARD_RANK_ROIS"], config["BOARD_SUIT_ROIS"], "B")
        left = read_cards(frame, config["LEFT_RANK_ROIS"], config["LEFT_SUIT_ROIS"], "L")
        right = read_cards(frame, config["RIGHT_RANK_ROIS"], config["RIGHT_SUIT_ROIS"], "R")
        
        current_winner, desc = evaluate_hands(board, left, right)
        
        panel = build_display()
        summary = np.zeros((130, max(420, panel.shape[1]), 3), np.uint8)
        if panel.shape[1] < summary.shape[1]:
            panel = cv2.copyMakeBorder(panel, 0, 0, 0, summary.shape[1]-panel.shape[1], cv2.BORDER_CONSTANT)
        
        lines = [f"Board: {board}", f"Left:  {left}", f"Right: {right}",
                 f"Winner: {current_winner.upper()}", desc, "P=Click (global) | Esc=Exit"]
        y = 20
        for line in lines:
            c = (0,255,0) if current_winner in ["left","right"] and "Winner" in line else (255,255,255)
            if current_winner == "error" and "Winner" in line: c = (0,0,255)
            cv2.putText(summary, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1)
            y += 20
        
        cv2.imshow("Poker Bot (NN)", np.vstack([panel, summary]))
        
        # Set topmost on first frame
        if frame_count == 0:
            set_window_topmost("Poker Bot (NN)")
        frame_count += 1
        
        # Fast refresh (10ms instead of 100ms)
        cv2.waitKey(10)
    
    keyboard.unhook_all()
    cv2.destroyAllWindows()
    SCT.close()
    print("Bot stopped.")

if __name__ == "__main__":
    main()


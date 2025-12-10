import cv2
import numpy as np
import mss
import pyautogui
import os
import json

from treys import Card, Evaluator

CONFIG_FILE = "config.json"
TEMPLATE_DIR = "card"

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


# ============ TEMPLATE LOADING ============

RANK_TEMPLATES = {}
SUIT_TEMPLATES = {}

def load_templates():
    rank_map = {
        "ace": "A", "two": "2", "three": "3", "four": "4", "five": "5",
        "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "T",
        "jack": "J", "queen": "Q", "king": "K"
    }
    suit_map = {"spades": "s", "hearts": "h", "diamonds": "d", "clubs": "c"}
    
    for fname in os.listdir(TEMPLATE_DIR):
        if not fname.lower().endswith(".png"):
            continue
        parts = os.path.splitext(fname)[0].lower().split()
        if len(parts) < 2:
            continue
        rank_str, suit_str = parts[0], parts[-1]
        if rank_str not in rank_map or suit_str not in suit_map:
            continue
        
        rank_key = rank_map[rank_str]
        suit_key = suit_map[suit_str]
        
        img = cv2.imread(os.path.join(TEMPLATE_DIR, fname))
        if img is None:
            continue
        
        h, w = img.shape[:2]
        
        # RANK: Top portion of corner (where the letter/number is)
        rank_region = img[0:int(h*0.25), 0:int(w*0.25)]
        
        # SUIT: Just below rank in corner (where suit symbol is)
        suit_region = img[int(h*0.18):int(h*0.38), 0:int(w*0.22)]
        
        if rank_key not in RANK_TEMPLATES:
            RANK_TEMPLATES[rank_key] = []
        RANK_TEMPLATES[rank_key].append(cv2.cvtColor(rank_region, cv2.COLOR_BGR2GRAY))
        
        if suit_key not in SUIT_TEMPLATES:
            SUIT_TEMPLATES[suit_key] = []
        SUIT_TEMPLATES[suit_key].append(cv2.cvtColor(suit_region, cv2.COLOR_BGR2GRAY))
    
    print(f"Loaded: {list(RANK_TEMPLATES.keys())} ranks, {list(SUIT_TEMPLATES.keys())} suits")

load_templates()


# ============ MATCHING ============

def match_template(img_gray, templates, min_score=0.4):
    best_match = None
    best_score = -1
    
    if img_gray.shape[0] < 5 or img_gray.shape[1] < 5:
        return None, 0
    
    img_eq = cv2.equalizeHist(img_gray)
    
    for name, tmpls in templates.items():
        for tmpl in tmpls:
            tmpl_eq = cv2.equalizeHist(tmpl)
            
            for scale in [0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0]:
                new_h = int(tmpl_eq.shape[0] * scale)
                new_w = int(tmpl_eq.shape[1] * scale)
                if new_h < 5 or new_w < 5:
                    continue
                
                scaled = cv2.resize(tmpl_eq, (new_w, new_h))
                
                # Make sure input is large enough
                if scaled.shape[0] > img_eq.shape[0] or scaled.shape[1] > img_eq.shape[1]:
                    factor = max(scaled.shape[0]/img_eq.shape[0], scaled.shape[1]/img_eq.shape[1]) * 1.1
                    img_test = cv2.resize(img_eq, None, fx=factor, fy=factor)
                else:
                    img_test = img_eq
                
                try:
                    result = cv2.matchTemplate(img_test, scaled, cv2.TM_CCOEFF_NORMED)
                    _, max_val, _, _ = cv2.minMaxLoc(result)
                    if max_val > best_score:
                        best_score = max_val
                        best_match = name
                except:
                    continue
    
    return (best_match, best_score) if best_score > min_score else (None, best_score)


# ============ SUIT SHAPE ANALYSIS (BACKUP) ============

def analyze_suit_shape(img_gray, color):
    """Distinguish suits by shape characteristics."""
    _, binary = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return "h" if color == "red" else "s"
    
    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)
    if area < 20:
        return "h" if color == "red" else "s"
    
    hull = cv2.convexHull(c)
    hull_area = cv2.contourArea(hull)
    solidity = area / hull_area if hull_area > 0 else 1
    
    x, y, w, h = cv2.boundingRect(c)
    aspect = w / h if h > 0 else 1
    
    # Approximate polygon to count vertices
    peri = cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, 0.04 * peri, True)
    vertices = len(approx)
    
    if color == "red":
        # Diamonds: aspect ratio closer to 1, more angular (fewer vertices after approx)
        # Hearts: wider, more curved (more vertices)
        if aspect > 0.65 and aspect < 1.1 and vertices <= 6:
            return "d"
        else:
            return "h"
    else:
        # Clubs: low solidity (gaps between lobes), more vertices
        # Spades: higher solidity, pointed shape
        if solidity < 0.78 or vertices > 8:
            return "c"
        else:
            return "s"


# ============ DETECTION ============

def detect_rank(img, rotate=False):
    if img is None or img.size < 50:
        return None, 0
    if rotate:
        img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    return match_template(gray, RANK_TEMPLATES, min_score=0.35)


def detect_suit_color(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask1 = cv2.inRange(hsv, np.array([0, 60, 60]), np.array([15, 255, 255]))
    mask2 = cv2.inRange(hsv, np.array([155, 60, 60]), np.array([180, 255, 255]))
    red_ratio = (cv2.countNonZero(mask1) + cv2.countNonZero(mask2)) / (img.shape[0] * img.shape[1])
    return "red" if red_ratio > 0.05 else "black"


def detect_suit(img, rotate=False):
    if img is None or img.size < 50:
        return "s", "black", 0
    if rotate:
        img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    
    color = detect_suit_color(img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    
    # Filter by color
    candidates = {k: v for k, v in SUIT_TEMPLATES.items() if k in (["h","d"] if color=="red" else ["s","c"])}
    
    suit, score = match_template(gray, candidates, min_score=0.3)
    
    # If template matching is uncertain, use shape analysis
    if suit is None or score < 0.6:
        suit_shape = analyze_suit_shape(gray, color)
        if suit is None:
            suit = suit_shape
        # If scores are close, trust shape analysis for same-color discrimination
        elif score < 0.7:
            suit = suit_shape
    
    if suit is None:
        suit = "h" if color == "red" else "s"
    
    return suit, color, score


# ============ CARD RECOGNITION ============

DEBUG_DATA = []

def recognize_card(frame, rank_roi, suit_roi, slot):
    rank_img = extract_roi(frame, rank_roi)
    suit_img = extract_roi(frame, suit_roi)
    # Rotation is handled by configurator angle in extract_roi - no extra rotation needed
    
    rank, rank_score = detect_rank(rank_img, rotate=False)
    suit, color, suit_score = detect_suit(suit_img, rotate=False)
    
    disp_rank = rank_img
    disp_suit = suit_img
    
    DEBUG_DATA.append({
        "slot": slot, "rank_img": disp_rank, "suit_img": disp_suit,
        "rank": rank, "suit": suit, "color": color,
        "rank_score": rank_score, "suit_score": suit_score
    })
    
    return f"{rank}{suit}" if rank else None


def read_cards(frame, rank_rois, suit_rois, prefix):
    return [recognize_card(frame, r, s, f"{prefix}{i+1}") or "??"
            for i, (r, s) in enumerate(zip(rank_rois, suit_rois))]


# ============ EVALUATION ============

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


# ============ UI ============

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
        
        info = np.zeros((60, 110, 3), np.uint8)
        cv2.putText(info, d["slot"], (3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)
        card = f"{d['rank'] or '?'}{d['suit'] or '?'}"
        cv2.putText(info, card, (3, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        cv2.putText(info, f"R:{d['rank_score']:.2f} S:{d['suit_score']:.2f}", (3, 55), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (200,200,200), 1)
        
        rows.append(np.hstack([ri, si, info]))
    return np.vstack(rows) if rows else np.zeros((60, 210, 3), np.uint8)


def main():
    config = load_config()
    print("="*50)
    print("POKER BOT | P=Click winner | Esc=Exit")
    print("="*50)
    
    while True:
        DEBUG_DATA.clear()
        frame = grab_screen()
        
        board = read_cards(frame, config["BOARD_RANK_ROIS"], config["BOARD_SUIT_ROIS"], "B")
        left = read_cards(frame, config["LEFT_RANK_ROIS"], config["LEFT_SUIT_ROIS"], "L")
        right = read_cards(frame, config["RIGHT_RANK_ROIS"], config["RIGHT_SUIT_ROIS"], "R")
        
        winner, desc = evaluate_hands(board, left, right)
        
        panel = build_display()
        summary = np.zeros((130, max(400, panel.shape[1]), 3), np.uint8)
        if panel.shape[1] < summary.shape[1]:
            panel = cv2.copyMakeBorder(panel, 0, 0, 0, summary.shape[1]-panel.shape[1], cv2.BORDER_CONSTANT)
        
        lines = [f"Board: {board}", f"Left:  {left}", f"Right: {right}",
                 f"Winner: {winner.upper()}", desc, "P=Click | Esc=Exit"]
        y = 20
        for line in lines:
            c = (0,255,0) if winner in ["left","right"] and "Winner" in line else (255,255,255)
            if winner == "error" and "Winner" in line: c = (0,0,255)
            cv2.putText(summary, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1)
            y += 20
        
        cv2.imshow("Poker Bot", np.vstack([panel, summary]))
        
        key = cv2.waitKey(100) & 0xFF
        if key == 27: break
        if key in (ord('p'), ord('P')) and winner in ["left", "right", "tie"]:
            pos = config["LEFT_HAND_CLICK"] if winner == "left" else config["RIGHT_HAND_CLICK"]
            pyautogui.click(pos[0], pos[1])
    
    cv2.destroyAllWindows()
    SCT.close()

if __name__ == "__main__":
    main()

"""
Template Capture Tool
=====================
Use this to capture card images directly from your game.
This ensures templates match the exact visual style of your game.

Instructions:
1. Run this script
2. Position a card on screen so its top-left corner is visible
3. Click and drag to select JUST the corner (rank + suit area)
4. Type the card name when prompted (e.g., "As" for Ace of Spades)
5. Repeat for all 52 cards (or at least the ones you need)
6. Press Esc when done
"""

import cv2
import numpy as np
import mss
import os

OUTPUT_DIR = "templates_game"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Global state for mouse selection
selection = {"start": None, "end": None, "selecting": False, "done": False}


def mouse_callback(event, x, y, flags, param):
    global selection
    if event == cv2.EVENT_LBUTTONDOWN:
        selection["start"] = (x, y)
        selection["selecting"] = True
    elif event == cv2.EVENT_MOUSEMOVE and selection["selecting"]:
        selection["end"] = (x, y)
    elif event == cv2.EVENT_LBUTTONUP:
        selection["end"] = (x, y)
        selection["selecting"] = False
        selection["done"] = True


def grab_screen():
    with mss.mss() as sct:
        monitor = sct.monitors[1]
        sct_img = sct.grab(monitor)
        img = np.array(sct_img)
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        return img


def main():
    print("=" * 50)
    print("TEMPLATE CAPTURE TOOL")
    print("=" * 50)
    print("\nInstructions:")
    print("1. Position a card on screen")
    print("2. Click and drag to select the CORNER (rank + suit)")
    print("3. Press ENTER to confirm selection")
    print("4. Type card name (e.g., As, Kh, 2d, Tc)")
    print("5. Press Esc to quit\n")
    
    cv2.namedWindow("Capture", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Capture", mouse_callback)
    
    captured_count = 0
    
    while True:
        frame = grab_screen()
        display = frame.copy()
        
        # Draw selection rectangle
        if selection["start"] and selection["end"]:
            cv2.rectangle(display, selection["start"], selection["end"], (0, 255, 0), 2)
        
        # Show instructions on screen
        cv2.putText(display, "Select card corner, press ENTER to capture, ESC to quit", 
                    (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(display, f"Captured: {captured_count} templates", 
                    (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imshow("Capture", display)
        key = cv2.waitKey(30) & 0xFF
        
        if key == 27:  # Esc
            break
        elif key == 13 and selection["done"]:  # Enter
            x1, y1 = selection["start"]
            x2, y2 = selection["end"]
            x1, x2 = min(x1, x2), max(x1, x2)
            y1, y2 = min(y1, y2), max(y1, y2)
            
            if x2 - x1 > 10 and y2 - y1 > 10:
                crop = frame[y1:y2, x1:x2]
                
                # Show the crop
                cv2.imshow("Captured Corner", crop)
                cv2.waitKey(100)
                
                # Get card name from user
                card_name = input("Enter card name (e.g., As, Kh, 2d, Tc) or 'skip': ").strip()
                
                if card_name.lower() != 'skip' and len(card_name) >= 2:
                    # Normalize name
                    rank = card_name[:-1].upper()
                    suit = card_name[-1].lower()
                    
                    # Convert 10 to T
                    if rank == "10":
                        rank = "T"
                    
                    filename = f"{rank}{suit}.png"
                    filepath = os.path.join(OUTPUT_DIR, filename)
                    cv2.imwrite(filepath, crop)
                    print(f"Saved: {filepath}")
                    captured_count += 1
                
                # Reset selection
                selection["start"] = None
                selection["end"] = None
                selection["done"] = False
                
                cv2.destroyWindow("Captured Corner")
    
    cv2.destroyAllWindows()
    print(f"\nDone! Captured {captured_count} templates in '{OUTPUT_DIR}/'")
    print("Update TEMPLATE_DIR in main.py to 'templates_game' to use these.")


if __name__ == "__main__":
    main()


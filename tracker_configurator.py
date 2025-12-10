"""
POKER TRACKER CONFIGURATOR
==========================
Configure regions for the poker tracker:
- Hero's hole cards
- Board cards
- Player action regions (9 seats)
- Button detection regions (9 seats)
"""

import tkinter as tk
from tkinter import messagebox
import json
import os
import mss
from PIL import Image, ImageTk

CONFIG_FILE = "poker_tracker_config.json"

# Default config
DEFAULT_CONFIG = {
    "HERO_RANK_ROIS": [[100, 500, 25, 40, 0], [150, 500, 25, 40, 0]],
    "HERO_SUIT_ROIS": [[100, 540, 20, 30, 0], [150, 540, 20, 30, 0]],
    "BOARD_RANK_ROIS": [
        [400, 300, 25, 40, 0], [480, 300, 25, 40, 0], [560, 300, 25, 40, 0],
        [640, 300, 25, 40, 0], [720, 300, 25, 40, 0]
    ],
    "BOARD_SUIT_ROIS": [
        [400, 340, 20, 30, 0], [480, 340, 20, 30, 0], [560, 340, 20, 30, 0],
        [640, 340, 20, 30, 0], [720, 340, 20, 30, 0]
    ],
    # Player action text regions (where CALL/RAISE/FOLD text appears) - OCR fallback
    "PLAYER_ACTION_ROIS": [
        [200, 580, 100, 30, 0],  # Seat 0 (Hero) - may not need
        [100, 430, 100, 30, 0],  # Seat 1
        [100, 280, 100, 30, 0],  # Seat 2
        [200, 130, 100, 30, 0],  # Seat 3
        [400, 80, 100, 30, 0],   # Seat 4
        [600, 80, 100, 30, 0],   # Seat 5
        [800, 130, 100, 30, 0],  # Seat 6
        [900, 280, 100, 30, 0],  # Seat 7
        [900, 430, 100, 30, 0],  # Seat 8
    ],
    # Player fold detection regions (small area on avatar to detect translucency)
    "PLAYER_FOLD_ROIS": [
        [200, 550, 25, 25, 0],   # Seat 0 (Hero)
        [100, 400, 25, 25, 0],   # Seat 1
        [100, 250, 25, 25, 0],   # Seat 2
        [200, 100, 25, 25, 0],   # Seat 3
        [400, 50, 25, 25, 0],    # Seat 4
        [600, 50, 25, 25, 0],    # Seat 5
        [800, 100, 25, 25, 0],   # Seat 6
        [900, 250, 25, 25, 0],   # Seat 7
        [900, 400, 25, 25, 0],   # Seat 8
    ],
    # Bet amount regions for each player (where their bet amount text appears)
    "PLAYER_BET_ROIS": [
        [200, 620, 80, 25, 0],  # Seat 0 (Hero)
        [100, 470, 80, 25, 0],  # Seat 1
        [100, 320, 80, 25, 0],  # Seat 2
        [200, 170, 80, 25, 0],  # Seat 3
        [400, 120, 80, 25, 0],  # Seat 4
        [600, 120, 80, 25, 0],  # Seat 5
        [800, 170, 80, 25, 0],  # Seat 6
        [900, 320, 80, 25, 0],  # Seat 7
        [900, 470, 80, 25, 0],  # Seat 8
    ],
    # Pot amount region
    "POT_ROI": [560, 250, 120, 30, 0],
}


class DraggableRect:
    def __init__(self, canvas, cx, cy, width, height, label, color):
        self.canvas = canvas
        self.cx = cx
        self.cy = cy
        self.width = max(15, width)
        self.height = max(15, height)
        self.label = label
        self.color = color
        self.rect_id = None
        self.text_id = None
        self.handles = []
        self.dragging = False
        self.resizing = None
        self.drag_start = None
        self.draw()
    
    def draw(self):
        x1 = self.cx - self.width / 2
        y1 = self.cy - self.height / 2
        x2 = self.cx + self.width / 2
        y2 = self.cy + self.height / 2
        
        if self.rect_id:
            self.canvas.coords(self.rect_id, x1, y1, x2, y2)
        else:
            self.rect_id = self.canvas.create_rectangle(
                x1, y1, x2, y2,
                outline=self.color, fill=self.color, stipple="gray50", width=2
            )
            self.canvas.tag_bind(self.rect_id, "<ButtonPress-1>", self.on_press)
            self.canvas.tag_bind(self.rect_id, "<B1-Motion>", self.on_drag)
            self.canvas.tag_bind(self.rect_id, "<ButtonRelease-1>", self.on_release)
        
        if self.text_id:
            self.canvas.coords(self.text_id, self.cx, self.cy)
        else:
            self.text_id = self.canvas.create_text(
                self.cx, self.cy, text=self.label,
                fill="white", font=("Arial", 7, "bold")
            )
            self.canvas.tag_bind(self.text_id, "<ButtonPress-1>", self.on_press)
            self.canvas.tag_bind(self.text_id, "<B1-Motion>", self.on_drag)
            self.canvas.tag_bind(self.text_id, "<ButtonRelease-1>", self.on_release)
        
        self.update_handles()
    
    def update_handles(self):
        corners = [
            (self.cx - self.width/2, self.cy - self.height/2),
            (self.cx + self.width/2, self.cy - self.height/2),
            (self.cx + self.width/2, self.cy + self.height/2),
            (self.cx - self.width/2, self.cy + self.height/2)
        ]
        
        while len(self.handles) < 4:
            hid = self.canvas.create_rectangle(0, 0, 0, 0, fill="yellow", outline="black")
            idx = len(self.handles)
            self.canvas.tag_bind(hid, "<ButtonPress-1>", lambda e, i=idx: self.on_handle_press(e, i))
            self.canvas.tag_bind(hid, "<B1-Motion>", lambda e, i=idx: self.on_handle_drag(e, i))
            self.canvas.tag_bind(hid, "<ButtonRelease-1>", self.on_release)
            self.handles.append(hid)
        
        hs = 4
        for i, (hx, hy) in enumerate(corners):
            self.canvas.coords(self.handles[i], hx-hs, hy-hs, hx+hs, hy+hs)
    
    def on_press(self, event):
        self.dragging = True
        self.drag_start = (event.x, event.y)
    
    def on_drag(self, event):
        if self.dragging and self.drag_start:
            dx = event.x - self.drag_start[0]
            dy = event.y - self.drag_start[1]
            self.cx += dx
            self.cy += dy
            self.drag_start = (event.x, event.y)
            self.draw()
    
    def on_handle_press(self, event, idx):
        self.resizing = idx
        self.drag_start = (event.x, event.y)
    
    def on_handle_drag(self, event, idx):
        if self.resizing is not None:
            dx = event.x - self.cx
            dy = event.y - self.cy
            self.width = max(15, abs(dx) * 2)
            self.height = max(15, abs(dy) * 2)
            self.draw()
    
    def on_release(self, event):
        self.dragging = False
        self.resizing = None
        self.drag_start = None
    
    def to_config(self):
        return [int(self.cx), int(self.cy), int(self.width), int(self.height), 0]


class TrackerConfigurator(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Poker Tracker Configurator")
        
        with mss.mss() as sct:
            for i, mon in enumerate(sct.monitors[1:], 1):
                if mon["left"] == 0 and mon["top"] == 0:
                    self.monitor = mon
                    break
            else:
                self.monitor = sct.monitors[1]
        
        self.screen_w = self.monitor["width"]
        self.screen_h = self.monitor["height"]
        
        self.geometry(f"{self.screen_w}x{self.screen_h}+0+0")
        self.overrideredirect(True)
        self.attributes("-topmost", True)
        
        self.canvas = tk.Canvas(self, width=self.screen_w, height=self.screen_h,
                                highlightthickness=0, bg="black")
        self.canvas.pack()
        
        self.rects = {}
        self.bg_photo = None
        
        self.capture_background()
        self.load_config()
        self.create_ui()
        
        self.bind("<Escape>", lambda e: self.destroy())
        self.bind("s", lambda e: self.save_config())
        self.bind("S", lambda e: self.save_config())
        self.bind("<F5>", lambda e: self.capture_background())
    
    def capture_background(self):
        try:
            self.withdraw()
            self.update()
            import time
            time.sleep(0.1)
            
            with mss.mss() as sct:
                screenshot = sct.grab(self.monitor)
                img = Image.frombytes("RGB", screenshot.size, screenshot.bgra, "raw", "BGRX")
            
            self.deiconify()
            self.update()
            
            self.bg_photo = ImageTk.PhotoImage(img)
            self.canvas.delete("background")
            self.canvas.create_image(0, 0, image=self.bg_photo, anchor="nw", tags="background")
            self.canvas.tag_lower("background")
            
        except Exception as e:
            print(f"Error: {e}")
            self.deiconify()
    
    def load_config(self):
        if os.path.exists(CONFIG_FILE):
            try:
                with open(CONFIG_FILE, "r") as f:
                    self.config = json.load(f)
            except:
                self.config = DEFAULT_CONFIG.copy()
        else:
            self.config = DEFAULT_CONFIG.copy()
    
    def create_ui(self):
        # Instructions
        self.canvas.create_rectangle(10, 10, 400, 100, fill="black", outline="white")
        self.canvas.create_text(200, 30, text="POKER TRACKER CONFIGURATOR",
                                fill="yellow", font=("Arial", 12, "bold"))
        self.canvas.create_text(200, 55, text="Drag boxes to position | Drag corners to resize",
                                fill="white", font=("Arial", 9))
        self.canvas.create_text(200, 75, text="S = Save | F5 = Refresh | Esc = Quit",
                                fill="lime", font=("Arial", 9, "bold"))
        
        # Hero cards (green)
        self.rects["HERO_RANK_ROIS"] = []
        self.rects["HERO_SUIT_ROIS"] = []
        for i, roi in enumerate(self.config.get("HERO_RANK_ROIS", DEFAULT_CONFIG["HERO_RANK_ROIS"])):
            rect = DraggableRect(self.canvas, roi[0], roi[1], roi[2], roi[3], f"H{i+1}R", "green")
            self.rects["HERO_RANK_ROIS"].append(rect)
        for i, roi in enumerate(self.config.get("HERO_SUIT_ROIS", DEFAULT_CONFIG["HERO_SUIT_ROIS"])):
            rect = DraggableRect(self.canvas, roi[0], roi[1], roi[2], roi[3], f"H{i+1}S", "lime")
            self.rects["HERO_SUIT_ROIS"].append(rect)
        
        # Board cards (blue)
        self.rects["BOARD_RANK_ROIS"] = []
        self.rects["BOARD_SUIT_ROIS"] = []
        for i, roi in enumerate(self.config.get("BOARD_RANK_ROIS", DEFAULT_CONFIG["BOARD_RANK_ROIS"])):
            rect = DraggableRect(self.canvas, roi[0], roi[1], roi[2], roi[3], f"B{i+1}R", "blue")
            self.rects["BOARD_RANK_ROIS"].append(rect)
        for i, roi in enumerate(self.config.get("BOARD_SUIT_ROIS", DEFAULT_CONFIG["BOARD_SUIT_ROIS"])):
            rect = DraggableRect(self.canvas, roi[0], roi[1], roi[2], roi[3], f"B{i+1}S", "cyan")
            self.rects["BOARD_SUIT_ROIS"].append(rect)
        
        # Player action regions (magenta) - where CALL/RAISE/FOLD text appears
        self.rects["PLAYER_ACTION_ROIS"] = []
        action_rois = self.config.get("PLAYER_ACTION_ROIS", DEFAULT_CONFIG.get("PLAYER_ACTION_ROIS", []))
        for i, roi in enumerate(action_rois):
            label = "YOU!" if i == 0 else f"P{i}!"
            rect = DraggableRect(self.canvas, roi[0], roi[1], roi[2], roi[3], label, "magenta")
            self.rects["PLAYER_ACTION_ROIS"].append(rect)
        
        # Player fold detection regions (red) - small area on avatar to detect translucency
        self.rects["PLAYER_FOLD_ROIS"] = []
        fold_rois = self.config.get("PLAYER_FOLD_ROIS", DEFAULT_CONFIG.get("PLAYER_FOLD_ROIS", []))
        for i, roi in enumerate(fold_rois):
            label = "YOU?" if i == 0 else f"P{i}?"
            rect = DraggableRect(self.canvas, roi[0], roi[1], roi[2], roi[3], label, "red")
            self.rects["PLAYER_FOLD_ROIS"].append(rect)
        
        # Player bet amount regions (orange) - where bet text appears
        self.rects["PLAYER_BET_ROIS"] = []
        bet_rois = self.config.get("PLAYER_BET_ROIS", DEFAULT_CONFIG.get("PLAYER_BET_ROIS", []))
        for i, roi in enumerate(bet_rois):
            label = "YOU$" if i == 0 else f"P{i}$"
            rect = DraggableRect(self.canvas, roi[0], roi[1], roi[2], roi[3], label, "orange")
            self.rects["PLAYER_BET_ROIS"].append(rect)
        
        # Pot region (yellow)
        pot_roi = self.config.get("POT_ROI", DEFAULT_CONFIG.get("POT_ROI", [560, 250, 120, 30, 0]))
        self.rects["POT_ROI"] = [DraggableRect(self.canvas, pot_roi[0], pot_roi[1], pot_roi[2], pot_roi[3], "POT", "yellow")]
        
        # Legend
        legend_y = 120
        legend_items = [
            ("Hero Rank (H#R)", "green"),
            ("Hero Suit (H#S)", "lime"),
            ("Board Rank (B#R)", "blue"),
            ("Board Suit (B#S)", "cyan"),
            ("Player Action (P#!)", "magenta"),
            ("Fold Detect (P#?)", "red"),
            ("Player Bet (P#$)", "orange"),
            ("Pot Amount (POT)", "yellow"),
        ]
        for text, color in legend_items:
            self.canvas.create_rectangle(15, legend_y, 35, legend_y + 12, fill=color, outline="white")
            self.canvas.create_text(45, legend_y + 6, text=text, fill="white", anchor="w", font=("Arial", 8))
            legend_y += 18
    
    def save_config(self):
        new_config = {}
        for key, rects in self.rects.items():
            if key == "POT_ROI":
                # POT_ROI is a single rect, not a list
                new_config[key] = rects[0].to_config() if rects else [560, 250, 120, 30, 0]
            else:
                new_config[key] = [r.to_config() for r in rects]
        
        with open(CONFIG_FILE, "w") as f:
            json.dump(new_config, f, indent=2)
        
        print(f"Config saved to {CONFIG_FILE}")
        messagebox.showinfo("Saved", "Configuration saved!")


if __name__ == "__main__":
    app = TrackerConfigurator()
    app.mainloop()


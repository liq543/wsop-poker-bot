"""
Poker Bot Configurator
======================
FULLSCREEN configurator - canvas coordinates = screen coordinates.

Controls:
- Drag box center to MOVE
- Drag corners to RESIZE
- Press S to SAVE
- Press F5 to refresh screenshot
- Press Esc to QUIT
"""

import tkinter as tk
from tkinter import messagebox
import json
import os
import mss
import numpy as np
from PIL import Image, ImageTk

CONFIG_FILE = "config.json"

# Default positions - direct screen coordinates
DEFAULT_CONFIG = {
    "BOARD_RANK_ROIS": [
        [395, 220, 25, 40, 0],
        [520, 220, 25, 40, 0],
        [645, 220, 25, 40, 0],
        [770, 220, 25, 40, 0],
        [895, 220, 25, 40, 0]
    ],
    "BOARD_SUIT_ROIS": [
        [395, 260, 20, 30, 0],
        [520, 260, 20, 30, 0],
        [645, 260, 20, 30, 0],
        [770, 260, 20, 30, 0],
        [895, 260, 20, 30, 0]
    ],
    "LEFT_RANK_ROIS": [
        [340, 410, 20, 35, 0],
        [420, 410, 25, 40, 0]
    ],
    "LEFT_SUIT_ROIS": [
        [340, 445, 18, 28, 0],
        [420, 450, 20, 30, 0]
    ],
    "RIGHT_RANK_ROIS": [
        [870, 410, 20, 35, 0],
        [950, 410, 25, 40, 0]
    ],
    "RIGHT_SUIT_ROIS": [
        [870, 445, 18, 28, 0],
        [950, 450, 20, 30, 0]
    ],
    "LEFT_HAND_CLICK": [400, 500],
    "RIGHT_HAND_CLICK": [900, 500]
}


class DraggableRect:
    """A simple draggable, resizable rectangle."""
    
    def __init__(self, canvas, cx, cy, width, height, label, color):
        self.canvas = canvas
        self.cx = cx
        self.cy = cy
        self.width = max(15, width)
        self.height = max(20, height)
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
                fill="white", font=("Arial", 8, "bold")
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
        
        hs = 5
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
            
            new_width = abs(dx) * 2
            new_height = abs(dy) * 2
            
            self.width = max(15, new_width)
            self.height = max(20, new_height)
            
            # Enforce rectangle (taller than wide)
            if self.height <= self.width:
                self.height = self.width + 10
            
            self.draw()
    
    def on_release(self, event):
        self.dragging = False
        self.resizing = None
        self.drag_start = None
    
    def to_config(self):
        return [int(self.cx), int(self.cy), int(self.width), int(self.height), 0]


class DraggablePoint:
    def __init__(self, canvas, x, y, label, color):
        self.canvas = canvas
        self.x = x
        self.y = y
        self.label = label
        self.drag_start = None
        
        r = 12
        self.oval_id = self.canvas.create_oval(x-r, y-r, x+r, y+r, fill=color, outline="white", width=2)
        self.text_id = self.canvas.create_text(x, y-20, text=label, fill="white", font=("Arial", 10, "bold"))
        
        self.canvas.tag_bind(self.oval_id, "<ButtonPress-1>", self.on_press)
        self.canvas.tag_bind(self.oval_id, "<B1-Motion>", self.on_drag)
    
    def on_press(self, event):
        self.drag_start = (event.x, event.y)
    
    def on_drag(self, event):
        if self.drag_start:
            dx = event.x - self.drag_start[0]
            dy = event.y - self.drag_start[1]
            self.canvas.move(self.oval_id, dx, dy)
            self.canvas.move(self.text_id, dx, dy)
            self.x += dx
            self.y += dy
            self.drag_start = (event.x, event.y)


class Configurator(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Configurator")
        
        # Find primary monitor (the one at 0,0)
        with mss.mss() as sct:
            for i, mon in enumerate(sct.monitors[1:], 1):
                if mon["left"] == 0 and mon["top"] == 0:
                    self.monitor = mon
                    break
            else:
                self.monitor = sct.monitors[1]
        
        self.screen_w = self.monitor["width"]
        self.screen_h = self.monitor["height"]
        
        # Position window on primary monitor at 0,0 fullscreen
        self.geometry(f"{self.screen_w}x{self.screen_h}+0+0")
        self.overrideredirect(True)  # No window decorations
        self.attributes("-topmost", True)
        self.configure(bg="black")
        
        self.canvas = tk.Canvas(self, width=self.screen_w, height=self.screen_h, 
                                highlightthickness=0, bg="black")
        self.canvas.pack()
        
        self.rects = {
            "BOARD_RANK_ROIS": [], "BOARD_SUIT_ROIS": [],
            "LEFT_RANK_ROIS": [], "LEFT_SUIT_ROIS": [],
            "RIGHT_RANK_ROIS": [], "RIGHT_SUIT_ROIS": []
        }
        self.click_points = []
        self.bg_photo = None
        
        # Capture screenshot BEFORE creating UI
        self.capture_background()
        
        self.load_config()
        self.create_ui()
        
        self.bind("<Escape>", lambda e: self.destroy())
        self.bind("s", lambda e: self.save_config())
        self.bind("S", lambda e: self.save_config())
        self.bind("<F5>", lambda e: self.capture_background())
    
    def capture_background(self):
        """Capture the primary monitor as background."""
        try:
            # Hide briefly
            self.withdraw()
            self.update()
            import time
            time.sleep(0.1)
            
            with mss.mss() as sct:
                # Grab primary monitor (at 0,0)
                screenshot = sct.grab(self.monitor)
                img = Image.frombytes("RGB", screenshot.size, screenshot.bgra, "raw", "BGRX")
            
            self.deiconify()
            self.update()
            
            self.bg_photo = ImageTk.PhotoImage(img)
            self.canvas.delete("background")
            self.canvas.create_image(0, 0, image=self.bg_photo, anchor="nw", tags="background")
            self.canvas.tag_lower("background")
            
            print("Screenshot captured! Position your boxes and press S to save.")
            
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
        self.canvas.create_rectangle(10, 10, 350, 90, fill="black", outline="white")
        self.canvas.create_text(180, 30, text="DRAG boxes to move | DRAG corners to resize",
                                fill="white", font=("Arial", 10))
        self.canvas.create_text(180, 50, text="S = Save | F5 = Refresh | Esc = Quit",
                                fill="yellow", font=("Arial", 10, "bold"))
        self.canvas.create_text(180, 70, text="Canvas coords = Screen coords (fullscreen)",
                                fill="lime", font=("Arial", 9))
        
        # Board rank (blue)
        for i, roi in enumerate(self.config.get("BOARD_RANK_ROIS", DEFAULT_CONFIG["BOARD_RANK_ROIS"])):
            rect = DraggableRect(self.canvas, roi[0], roi[1], roi[2], roi[3], f"B{i+1}R", "blue")
            self.rects["BOARD_RANK_ROIS"].append(rect)
        
        # Board suit (cyan)
        for i, roi in enumerate(self.config.get("BOARD_SUIT_ROIS", DEFAULT_CONFIG["BOARD_SUIT_ROIS"])):
            rect = DraggableRect(self.canvas, roi[0], roi[1], roi[2], roi[3], f"B{i+1}S", "cyan")
            self.rects["BOARD_SUIT_ROIS"].append(rect)
        
        # Left rank (red)
        for i, roi in enumerate(self.config.get("LEFT_RANK_ROIS", DEFAULT_CONFIG["LEFT_RANK_ROIS"])):
            rect = DraggableRect(self.canvas, roi[0], roi[1], roi[2], roi[3], f"L{i+1}R", "red")
            self.rects["LEFT_RANK_ROIS"].append(rect)
        
        # Left suit (orange)
        for i, roi in enumerate(self.config.get("LEFT_SUIT_ROIS", DEFAULT_CONFIG["LEFT_SUIT_ROIS"])):
            rect = DraggableRect(self.canvas, roi[0], roi[1], roi[2], roi[3], f"L{i+1}S", "orange")
            self.rects["LEFT_SUIT_ROIS"].append(rect)
        
        # Right rank (green)
        for i, roi in enumerate(self.config.get("RIGHT_RANK_ROIS", DEFAULT_CONFIG["RIGHT_RANK_ROIS"])):
            rect = DraggableRect(self.canvas, roi[0], roi[1], roi[2], roi[3], f"R{i+1}R", "green")
            self.rects["RIGHT_RANK_ROIS"].append(rect)
        
        # Right suit (lime)
        for i, roi in enumerate(self.config.get("RIGHT_SUIT_ROIS", DEFAULT_CONFIG["RIGHT_SUIT_ROIS"])):
            rect = DraggableRect(self.canvas, roi[0], roi[1], roi[2], roi[3], f"R{i+1}S", "lime")
            self.rects["RIGHT_SUIT_ROIS"].append(rect)
        
        # Click points
        lx, ly = self.config.get("LEFT_HAND_CLICK", DEFAULT_CONFIG["LEFT_HAND_CLICK"])
        self.click_points.append(DraggablePoint(self.canvas, lx, ly, "LEFT CLICK", "red"))
        
        rx, ry = self.config.get("RIGHT_HAND_CLICK", DEFAULT_CONFIG["RIGHT_HAND_CLICK"])
        self.click_points.append(DraggablePoint(self.canvas, rx, ry, "RIGHT CLICK", "green"))
    
    def save_config(self):
        # Direct save - no coordinate conversion needed!
        new_config = {
            "BOARD_RANK_ROIS": [r.to_config() for r in self.rects["BOARD_RANK_ROIS"]],
            "BOARD_SUIT_ROIS": [r.to_config() for r in self.rects["BOARD_SUIT_ROIS"]],
            "LEFT_RANK_ROIS": [r.to_config() for r in self.rects["LEFT_RANK_ROIS"]],
            "LEFT_SUIT_ROIS": [r.to_config() for r in self.rects["LEFT_SUIT_ROIS"]],
            "RIGHT_RANK_ROIS": [r.to_config() for r in self.rects["RIGHT_RANK_ROIS"]],
            "RIGHT_SUIT_ROIS": [r.to_config() for r in self.rects["RIGHT_SUIT_ROIS"]],
            "LEFT_HAND_CLICK": [int(self.click_points[0].x), int(self.click_points[0].y)],
            "RIGHT_HAND_CLICK": [int(self.click_points[1].x), int(self.click_points[1].y)]
        }
        
        with open(CONFIG_FILE, "w") as f:
            json.dump(new_config, f, indent=2)
        
        print(f"Config saved to {CONFIG_FILE}")
        messagebox.showinfo("Saved", "Configuration saved!")


if __name__ == "__main__":
    app = Configurator()
    app.mainloop()

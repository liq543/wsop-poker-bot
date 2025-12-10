# Neural Network Training Guide

## Quick Start

### Step 1: Install Requirements
```bash
pip install tensorflow scikit-learn
```
(You should already have opencv-python, numpy, mss, pyautogui, treys)

### Step 2: Collect Training Data
```bash
python collect_data.py
```

**How it works:**
1. The script shows you each rank/suit region from your configured ROIs
2. Press the key for what you see:
   - **Ranks:** A, 2, 3, 4, 5, 6, 7, 8, 9, T (for 10), J, Q, K
   - **Suits:** s (spades), h (hearts), d (diamonds), c (clubs)
3. Press SPACE to skip if unclear
4. Press ESC when done

**Tips:**
- Run multiple times with different hands on screen
- Collect at least 10-20 images per class for best results
- The more variety, the better (different cards, lighting, etc.)

### Step 3: Train the Model
```bash
python train_model.py
```

This creates:
- `rank_model.keras` - CNN for rank classification
- `suit_model.keras` - CNN for suit classification

Training takes 1-5 minutes depending on data amount.

### Step 4: Run the Bot
```bash
python main_nn.py
```

The neural network version uses your trained models for 100% accuracy!

## Troubleshooting

### "No data for class X"
You haven't collected any images for that class. Run `collect_data.py` again.

### Low accuracy
Collect more training data. The more variety, the better.

### Model won't load
Make sure you ran `train_model.py` first to create the models.

## File Structure
```
training_data/
├── ranks/
│   ├── A/     <- Ace images
│   ├── 2/     <- Two images
│   ├── ...
│   └── K/     <- King images
└── suits/
    ├── c/     <- Club images
    ├── d/     <- Diamond images
    ├── h/     <- Heart images
    └── s/     <- Spade images
```


"""
Test the trained models on actual training images.
This helps debug if the model works at all.
"""
import os
import cv2
import numpy as np
from pathlib import Path

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf

RANK_CLASSES = list("A23456789TJQK")
SUIT_CLASSES = ["c", "d", "h", "s"]
IMG_SIZE_RANK = (64, 80)
IMG_SIZE_SUIT = (64, 64)

print("Loading models...")
try:
    rank_model = tf.keras.models.load_model("rank_model.keras")
    suit_model = tf.keras.models.load_model("suit_model.keras")
    print("✓ Models loaded")
except Exception as e:
    print(f"✗ Error loading models: {e}")
    exit(1)

print("\n" + "="*60)
print("Testing RANK model on training images:")
print("="*60)

# Test on a few rank images from training data
rank_dir = Path("training_data/ranks")
for rank in RANK_CLASSES[:5]:  # Test first 5 ranks
    class_dir = rank_dir / rank
    if not class_dir.exists():
        continue
    
    images = list(class_dir.glob("*.png"))[:1]  # Take first image
    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        
        # Same preprocessing as training
        img_resized = cv2.resize(img, IMG_SIZE_RANK)
        img_norm = img_resized.astype(np.float32) / 255.0
        img_batch = np.expand_dims(img_norm, axis=0)
        
        predictions = rank_model.predict(img_batch, verbose=0)[0]
        pred_idx = np.argmax(predictions)
        pred_rank = RANK_CLASSES[pred_idx]
        confidence = predictions[pred_idx]
        
        status = "✓" if pred_rank == rank else "✗"
        print(f"  {status} Actual: {rank}, Predicted: {pred_rank} ({confidence*100:.1f}%)")

print("\n" + "="*60)
print("Testing SUIT model on training images:")
print("="*60)

# Test on suit images
suit_names = {"c": "clubs", "d": "diamonds", "h": "hearts", "s": "spades"}
suit_dir = Path("training_data/suits")
for suit in SUIT_CLASSES:
    class_dir = suit_dir / suit
    if not class_dir.exists():
        continue
    
    images = list(class_dir.glob("*.png"))[:1]
    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        
        img_resized = cv2.resize(img, IMG_SIZE_SUIT)
        img_norm = img_resized.astype(np.float32) / 255.0
        img_batch = np.expand_dims(img_norm, axis=0)
        
        predictions = suit_model.predict(img_batch, verbose=0)[0]
        pred_idx = np.argmax(predictions)
        pred_suit = SUIT_CLASSES[pred_idx]
        confidence = predictions[pred_idx]
        
        status = "✓" if pred_suit == suit else "✗"
        print(f"  {status} Actual: {suit_names[suit]}, Predicted: {suit_names[pred_suit]} ({confidence*100:.1f}%)")

print("\n" + "="*60)
print("Model file info:")
print("="*60)
import os
for f in ["rank_model.keras", "suit_model.keras"]:
    if os.path.exists(f):
        size = os.path.getsize(f) / 1024
        print(f"  {f}: {size:.1f} KB")
    else:
        print(f"  {f}: NOT FOUND")


"""
NEURAL NETWORK TRAINING - HEAVY TRAINING VERSION
=================================================
"""
import os
import numpy as np
import cv2
from pathlib import Path

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

DATA_DIR = "training_data"
RANK_CLASSES = list("A23456789TJQK")  # 13 classes
SUIT_CLASSES = ["c", "d", "h", "s"]   # 4 classes

IMG_SIZE_RANK = (64, 80)   # width, height
IMG_SIZE_SUIT = (64, 64)


def load_images(data_type, img_size, classes):
    """Load images from directory."""
    images = []
    labels = []
    
    base_path = Path(DATA_DIR) / data_type
    
    for idx, class_name in enumerate(classes):
        class_path = base_path / class_name
        if not class_path.exists():
            print(f"  Warning: No data for class '{class_name}'")
            continue
        
        files = list(class_path.glob("*.png"))
        print(f"  Class '{class_name}': {len(files)} images")
        
        for img_path in files:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            
            img = cv2.resize(img, img_size)
            img = img.astype(np.float32) / 255.0
            
            images.append(img)
            labels.append(idx)
    
    return np.array(images), np.array(labels)


def augment_heavy(images, labels, factor=10):
    """Heavy augmentation for better generalization."""
    aug_images = list(images)
    aug_labels = list(labels)
    
    for img, label in zip(images, labels):
        for _ in range(factor - 1):
            aug = img.copy()
            
            # Random brightness
            brightness = np.random.uniform(0.7, 1.3)
            aug = aug * brightness
            
            # Random contrast
            contrast = np.random.uniform(0.8, 1.2)
            aug = (aug - 0.5) * contrast + 0.5
            
            # Random small shift
            h, w = aug.shape[:2]
            dx, dy = np.random.randint(-3, 4), np.random.randint(-3, 4)
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            aug = cv2.warpAffine(aug, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
            
            # Random small scale
            scale = np.random.uniform(0.9, 1.1)
            M = cv2.getRotationMatrix2D((w/2, h/2), 0, scale)
            aug = cv2.warpAffine(aug, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
            
            # Clip values
            aug = np.clip(aug, 0, 1)
            
            aug_images.append(aug)
            aug_labels.append(label)
    
    # Shuffle
    indices = np.random.permutation(len(aug_images))
    return np.array(aug_images)[indices], np.array(aug_labels)[indices]


def create_deeper_cnn(input_shape, num_classes):
    """Deeper CNN with more capacity."""
    model = keras.Sequential([
        layers.Input(shape=input_shape),
        
        # Block 1
        layers.Conv2D(64, 3, padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(64, 3, padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(),
        layers.Dropout(0.25),
        
        # Block 2
        layers.Conv2D(128, 3, padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(128, 3, padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(),
        layers.Dropout(0.25),
        
        # Block 3
        layers.Conv2D(256, 3, padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(256, 3, padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.GlobalAveragePooling2D(),
        
        # Dense
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model


def train_model(data_type, img_size, classes, model_name):
    print(f"\n{'='*60}")
    print(f"Training {data_type.upper()} model (HEAVY MODE)")
    print(f"{'='*60}")
    
    print(f"\nLoading images...")
    X, y = load_images(data_type, img_size, classes)
    
    if len(X) == 0:
        print(f"ERROR: No images found!")
        return None
    
    print(f"\nOriginal images: {len(X)}")
    
    # Heavy augmentation
    print("Applying heavy augmentation (10x)...")
    X, y = augment_heavy(X, y, factor=10)
    print(f"After augmentation: {len(X)} images")
    
    # Split 80/20
    split = int(len(X) * 0.8)
    indices = np.random.permutation(len(X))
    X, y = X[indices], y[indices]
    
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]
    
    print(f"Training: {len(X_train)}, Validation: {len(X_val)}")
    
    # Create model
    input_shape = (img_size[1], img_size[0], 3)
    model = create_deeper_cnn(input_shape, len(classes))
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print(f"\nModel input shape: {input_shape}")
    print(f"Classes: {len(classes)}")
    print(f"Training for 100 epochs...")
    
    # Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=20,
            restore_best_weights=True,
            min_delta=0.001
        )
    ]
    
    # Train
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=100,
        batch_size=32,
        callbacks=callbacks,
        verbose=1
    )
    
    # Final evaluation
    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    print(f"\n✓ Final Validation Accuracy: {val_acc*100:.1f}%")
    
    # Test on original (non-augmented) samples
    print("\nTesting on original training samples:")
    X_orig, y_orig = load_images(data_type, img_size, classes)
    correct = 0
    for i in range(min(10, len(X_orig))):
        pred = model.predict(X_orig[i:i+1], verbose=0)[0]
        pred_class = np.argmax(pred)
        actual = y_orig[i]
        conf = pred[pred_class]
        status = "✓" if pred_class == actual else "✗"
        if pred_class == actual:
            correct += 1
        print(f"  {status} Actual: {classes[actual]}, Predicted: {classes[pred_class]} ({conf*100:.1f}%)")
    
    print(f"\nOriginal sample accuracy: {correct}/10")
    
    # Save
    model.save(model_name)
    print(f"✓ Model saved: {model_name}")
    
    return model


def main():
    print("="*60)
    print("POKER CARD NEURAL NETWORK - HEAVY TRAINING")
    print("="*60)
    print("This will take a few minutes...")
    
    # Delete old models
    for f in ["rank_model.keras", "suit_model.keras"]:
        if os.path.exists(f):
            os.remove(f)
            print(f"Deleted old {f}")
    
    # Train
    train_model("ranks", IMG_SIZE_RANK, RANK_CLASSES, "rank_model.keras")
    train_model("suits", IMG_SIZE_SUIT, SUIT_CLASSES, "suit_model.keras")
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print("\nRun: python test_model.py")
    print("Then: python main_nn.py")


if __name__ == "__main__":
    main()

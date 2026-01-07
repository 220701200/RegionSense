import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
import random

# Configuration
IMG_SIZE = (512, 512)
BATCH_SIZE = 8
EPOCHS = 15  # Reasonable for demo/initial result
NUM_CLASSES = 7

# --- Inline Model Definition (for standalone execution) ---
try:
    from src.model import unet_model
except ImportError:
    print("Local import failed. Defining U-Net model inline for standalone execution.")
    from tensorflow.keras import layers, models, Input

    def unet_model(input_size=(512, 512, 3), num_classes=7):
        inputs = Input(input_size)
        
        # Tiny U-Net (Base filters = 16)
        
        # Encoder
        c1 = layers.Conv2D(16, (3, 3), activation='relu', padding='same')(inputs)
        c1 = layers.Conv2D(16, (3, 3), activation='relu', padding='same')(c1)
        p1 = layers.MaxPooling2D((2, 2))(c1)

        c2 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(p1)
        c2 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(c2)
        p2 = layers.MaxPooling2D((2, 2))(c2)

        c3 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(p2)
        c3 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(c3)
        p3 = layers.MaxPooling2D((2, 2))(c3)

        c4 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(p3)
        c4 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(c4)
        p4 = layers.MaxPooling2D(pool_size=(2, 2))(c4)

        # Bottleneck
        c5 = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(p4)
        c5 = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(c5)

        # Decoder
        u6 = layers.Conv2DTranspose(128, (2, 2), strides=(2, 2), padding='same')(c5)
        u6 = layers.concatenate([u6, c4])
        c6 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(u6)
        c6 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(c6)

        u7 = layers.Conv2DTranspose(64, (2, 2), strides=(2, 2), padding='same')(c6)
        u7 = layers.concatenate([u7, c3])
        c7 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(u7)
        c7 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(c7)

        u8 = layers.Conv2DTranspose(32, (2, 2), strides=(2, 2), padding='same')(c7)
        u8 = layers.concatenate([u8, c2])
        c8 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(u8)
        c8 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(c8)

        u9 = layers.Conv2DTranspose(16, (2, 2), strides=(2, 2), padding='same')(c8)
        u9 = layers.concatenate([u9, c1])
        c9 = layers.Conv2D(16, (3, 3), activation='relu', padding='same')(u9)
        c9 = layers.Conv2D(16, (3, 3), activation='relu', padding='same')(c9)

        outputs = layers.Conv2D(num_classes, (1, 1), activation='softmax')(c9)

        model = models.Model(inputs=[inputs], outputs=[outputs])
        return model

# --- Data Generator ---
class LoveDASequence(tf.keras.utils.Sequence):
    def __init__(self, x_set, y_set, batch_size, img_size):
        self.x, self.y = x_set, y_set
        self.batch_size = batch_size
        self.img_size = img_size

    def __len__(self):
        return int(np.ceil(len(self.x) / self.batch_size))

    def __getitem__(self, idx):
        batch_x = self.x[idx * self.batch_size:(idx + 1) * self.batch_size]
        batch_y = self.y[idx * self.batch_size:(idx + 1) * self.batch_size]

        x = np.zeros((len(batch_x),) + self.img_size + (3,), dtype="float32")
        y = np.zeros((len(batch_y),) + self.img_size + (1,), dtype="float32")

        for i, (img_path, mask_path) in enumerate(zip(batch_x, batch_y)):
            # Load Image
            img = load_img(img_path, target_size=self.img_size)
            x[i] = img_to_array(img) / 255.0  # Normalize

            # Load Mask
            # Masks are typically grayscale integer maps
            mask = load_img(mask_path, target_size=self.img_size, color_mode="grayscale", interpolation="nearest")
            mask_arr = img_to_array(mask)
            
            # --- DEBUGGING CLASS IDs (Run 1st batch only roughly) ---
            if idx == 0 and i == 0:
                unique_classes = np.unique(mask_arr)
                print(f"[DEBUG] Unique classes in first mask: {unique_classes}")
                # Log stats
                print(f"[DEBUG] Mask shape: {mask_arr.shape}, Max Val: {np.max(mask_arr)}")

            # Ensure mask values are in range [0, NUM_CLASSES-1]. 
            # LoveDA normally uses 1-based indexing (1=Background) sometimes, or 0-based.
            # If 1-based, we need to shift.
            # Common fix: if min is 1, subtract 1.
            # Let's apply a "shift correction" heuristic if needed, or rely on raw.
            # For this training run, we will TRUST the raw values but clamp for safety.
            
            mask_arr[mask_arr >= NUM_CLASSES] = 0 # Map unknown to background
            y[i] = mask_arr

        return x, y

def find_images_path():
    print("Searching for 'images_png' or 'images' directory...")
    base_path = '/kaggle/input'
    for root, dirs, files in os.walk(base_path):
        if 'images_png' in dirs:
            return os.path.join(root, 'images_png')
        if 'images' in dirs:
            return os.path.join(root, 'images')
    return None

def train():
    print("Starting training script...")
    
    # 1. Locate Dataset
    images_dir = find_images_path()
    if images_dir is None:
        print("CRITICAL ERROR: Could not locate images.")
        return

    train_img_dir = images_dir
    # Assume masks are in sibling 'masks_png'
    parent = os.path.dirname(train_img_dir)
    train_mask_dir = os.path.join(parent, 'masks_png')
    
    if not os.path.exists(train_mask_dir):
        print("masks_png not found, trying masks...")
        train_mask_dir = os.path.join(parent, 'masks')
    
    print(f"Training Images: {train_img_dir}")
    print(f"Training Masks:  {train_mask_dir}")
    
    # 2. Prepare File Lists
    import glob
    # Support png or jpg or tif
    img_files = sorted(glob.glob(os.path.join(train_img_dir, "*.*")))
    mask_files = sorted(glob.glob(os.path.join(train_mask_dir, "*.*")))

    # Filter to ensure matching pairs
    # Assuming filenames match (e.g. 123.png and 123.png)
    # Simple check:
    print(f"Found {len(img_files)} images and {len(mask_files)} masks.")
    
    # Safety truncation
    limit = min(len(img_files), len(mask_files))
    img_files = img_files[:limit]
    mask_files = mask_files[:limit]

    # Split (Simple 90/10)
    val_split = int(limit * 0.9)
    train_x, val_x = img_files[:val_split], img_files[val_split:]
    train_y, val_y = mask_files[:val_split], mask_files[val_split:]

    # 3. Generators
    train_gen = LoveDASequence(train_x, train_y, BATCH_SIZE, IMG_SIZE)
    val_gen = LoveDASequence(val_x, val_y, BATCH_SIZE, IMG_SIZE)
    
    print("Initializing Model...")
    model = unet_model(input_size=IMG_SIZE + (3,), num_classes=NUM_CLASSES)
    
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    
    # Callbacks
    checkpoint = ModelCheckpoint('region_sense_model.h5', monitor='val_loss', verbose=1, save_best_only=True)
    early_stop = EarlyStopping(monitor='val_loss', patience=5, verbose=1)
    
    print("Starting Training Loop...")
    model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen,
        callbacks=[checkpoint, early_stop]
    )
    
    # Final Save
    model.save('region_sense_model_final.h5')
    print("Model saved.")

if __name__ == "__main__":
    train()

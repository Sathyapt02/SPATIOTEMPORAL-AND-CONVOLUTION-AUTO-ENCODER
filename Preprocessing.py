import os
import glob
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models.segmentation import deeplabv3_resnet50
from PIL import Image
import numpy as np



ROOT = "Adverse Condition Dataset"
PREPROCESSED_ROOT = "ACDC_preprocessed"

CONDITION = "snow"  # Options: rain, snow, night, fog
SPLIT_ADV = "train"
SPLIT_REF = "train_ref"

NUM_CLASSES = 19
BATCH_SIZE = 4
EPOCHS_TEACHER = 10
EPOCHS_STUDENT = 20
LR = 1e-4

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

lambda_seg = 1.0
lambda_kd = 1.0
lambda_adv = 0.01
lambda_gp = 10

TEACHER_PATH = "teacher_train_ref.pth"

def minmax_normalize_np(img):
    img = img.astype(np.float32)
    min_val = img.min(axis=(0,1), keepdims=True)
    max_val = img.max(axis=(0,1), keepdims=True)
    img = (img - min_val) / (max_val - min_val + 1e-8)
    img = (img * 255).astype(np.uint8)
    return img

def preprocess_and_save():
    input_paths = glob.glob(
        os.path.join(ROOT, "rgb_anon", CONDITION, SPLIT_ADV, "*", "*.png")
    )

    for img_path in input_paths:
        img = np.array(Image.open(img_path).convert("RGB"))
        img_norm = minmax_normalize_np(img)

        save_path = img_path.replace(ROOT, PREPROCESSED_ROOT)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        Image.fromarray(img_norm).save(save_path)

    print("✅ Preprocessing Completed")

import random
import matplotlib.pyplot as plt

def display_random_images(num_images=20):
    # Collect all preprocessed images
    image_paths = glob.glob(
        os.path.join(PREPROCESSED_ROOT, "rgb_anon", CONDITION, SPLIT_ADV, "*", "*.png")
    )

    if len(image_paths) == 0:
        print("No images found in preprocessed folder.")
        return

    selected_images = random.sample(
        image_paths, 
        min(num_images, len(image_paths))
    )

    plt.figure(figsize=(15, 10))

    for i, img_path in enumerate(selected_images):
        img = Image.open(img_path).convert("RGB")

        plt.subplot(4, 5, i + 1)
        plt.imshow(img)
        plt.axis("off")
        plt.title(os.path.basename(img_path), fontsize=6)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":

    print("Step 1: Preprocessing")
    preprocess_and_save()
    
    print("Step 2: Displaying Random Images")
    display_random_images(25)
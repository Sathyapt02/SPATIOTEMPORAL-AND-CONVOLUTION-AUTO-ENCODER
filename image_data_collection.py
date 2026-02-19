import os
import glob
import random
import matplotlib.pyplot as plt
from PIL import Image

ROOT = "Adverse Condition Dataset"
SPLIT = "train"
CLASSES = ["fog", "night", "rain", "snow"]
NUM_IMAGES = 20

def display_random_images_per_class():
    for cls in CLASSES:

        class_path = os.path.join(ROOT, "rgb_anon", cls, SPLIT)

        image_paths = glob.glob(os.path.join(class_path, "*", "*.png"))

        if len(image_paths) == 0:
            print(f"No images found for class: {cls}")
            continue

        selected_images = random.sample(
            image_paths,
            min(NUM_IMAGES, len(image_paths))
        )

        plt.figure(figsize=(20, 12))
        plt.suptitle(f"Class: {cls}", fontsize=18)

        for i, img_path in enumerate(selected_images):
            img = Image.open(img_path).convert("RGB")

            plt.subplot(4, 5, i + 1)
            plt.imshow(img)
            plt.axis("off")

        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    display_random_images_per_class()

import os
import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import random
import matplotlib.pyplot as plt



DATA_PATH = r"Adverse Condition Dataset"
EPOCHS = 10
BATCH_SIZE = 32
LR = 1e-4
MODEL_NAME = "robust_student.pth"


class ACDCDataset(Dataset):
    def __init__(self, root_dir, split="train", transform=None):
        self.root_dir = root_dir
        self.split = split.lower()
        self.transform = transform

        self.samples = []
        self.class_to_idx = {}

        self._prepare()
        print(f"{self.split} samples found:", len(self.samples))

    def _prepare(self):
        rgb_root = os.path.join(self.root_dir, "rgb_anon")

        if not os.path.exists(rgb_root):
            print("rgb_anon folder not found!")
            return

        weather_folders = [
            f for f in os.listdir(rgb_root)
            if os.path.isdir(os.path.join(rgb_root, f))
        ]

        for idx, weather in enumerate(sorted(weather_folders)):
            self.class_to_idx[weather] = idx

        for weather in weather_folders:
            split_path = os.path.join(rgb_root, weather, self.split)
            if not os.path.exists(split_path):
                continue

            for root, _, files in os.walk(split_path):
                for file in files:
                    if file.lower().endswith((".png", ".jpg", ".jpeg")):
                        img_path = os.path.join(root, file)
                        label = self.class_to_idx[weather]
                        self.samples.append((img_path, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label

class SpatioTemporalAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.spatial = nn.Sequential(
            nn.Conv2d(channels, channels // 8, 1),
            nn.ReLU(),
            nn.Conv2d(channels // 8, 1, 1),
            nn.Sigmoid()
        )

        self.channel = nn.Sequential(
            nn.Linear(channels, channels // 4),
            nn.ReLU(),
            nn.Linear(channels // 4, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        spatial_map = self.spatial(x)
        x = x * spatial_map

        gap = F.adaptive_avg_pool2d(x, 1).view(x.size(0), -1)
        channel_map = self.channel(gap).unsqueeze(-1).unsqueeze(-1)

        return x * channel_map

class PurifierAE(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.ReLU()
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 3, 4, 2, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))



class StudentModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        base = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

        self.features = nn.Sequential(*list(base.children())[:-2])
        self.attn = SpatioTemporalAttention(512)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, num_classes)

        self.purifier = PurifierAE()

    def forward(self, x):
        purified = self.purifier(x)
        feat = self.attn(self.features(purified))
        pooled = self.pool(feat).view(x.size(0), -1)
        logits = self.fc(pooled)
        return logits, purified


def train_model(model, loader, device):
    optimizer = optim.Adam(model.parameters(), lr=LR)

    for epoch in range(EPOCHS):
        model.train()
        total, correct, loss_sum = 0, 0, 0

        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            logits, purified = model(images)

            loss = (
                F.cross_entropy(logits, labels) +
                0.1 * F.mse_loss(purified, images)
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loss_sum += loss.item()
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)

        print(f"Epoch {epoch+1}/{EPOCHS} | "
              f"Loss {loss_sum:.4f} | "
              f"Acc {correct/total:.4f}")

    torch.save(model.state_dict(), MODEL_NAME)
    print("Model saved:", MODEL_NAME)

def run_inference(model, dataset, device, class_names, num_images=20):
    model.eval()

    total_samples = len(dataset)
    num_images = min(num_images, total_samples)

    random_indices = random.sample(range(total_samples), num_images)

    plt.figure(figsize=(20, 12))

    with torch.no_grad():
        for i, idx in enumerate(random_indices):

            image, label = dataset[idx]
            image_input = image.unsqueeze(0).to(device)

            logits, _ = model(image_input)
            probs = torch.softmax(logits, dim=1)
            conf, pred = torch.max(probs, 1)

            pred_label = class_names[pred.item()]
            true_label = class_names[label]

            # Convert tensor → numpy
            img = image.permute(1, 2, 0).cpu().numpy()
            img = np.clip(img, 0, 1)

            plt.subplot(4, 5, i + 1)
            plt.imshow(img)
            plt.axis("off")

            title_color = "green" if pred_label == true_label else "red"

            plt.title(
                f"P: {pred_label}\nT: {true_label}\nConf: {conf.item():.2f}",
                fontsize=10,
                color=title_color
            )

    plt.tight_layout()
    plt.show()

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor()
    ])

    train_ds = ACDCDataset(DATA_PATH, "train", transform)
    test_ds = ACDCDataset(DATA_PATH, "test", transform)

    class_names = sorted(train_ds.class_to_idx, key=train_ds.class_to_idx.get)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

    model = StudentModel(num_classes=len(class_names)).to(device)

    if os.path.exists(MODEL_NAME):
        print("Loading existing model...")
        model.load_state_dict(torch.load(MODEL_NAME, map_location=device))
    else:
        print("Training started...")
        train_model(model, train_loader, device)

    print("Inference started...")
    run_inference(model, test_ds, device, class_names)

    print("DONE")


if __name__ == "__main__":
    main()

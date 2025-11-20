#!/usr/bin/env python3
import argparse
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np


# =====================
#   MODEL DEFINITION
# =====================

class SmallCNN(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),      # 32x32

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),      # 16x16

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),      # 8x8
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# =====================
#   TRAINING LOOP
# =====================

def train(model, train_loader, val_loader, device, epochs, lr, save_path):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val_acc = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)

            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += preds.eq(labels).sum().item()
            total += labels.size(0)

            pbar.set_postfix(loss=loss.item())

        train_acc = correct / total
        train_loss = total_loss / total
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")

        # =====================
        # Validation
        # =====================
        model.eval()
        v_loss = 0
        v_correct = 0
        v_total = 0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                v_loss += loss.item() * images.size(0)
                preds = outputs.argmax(dim=1)
                v_correct += preds.eq(labels).sum().item()
                v_total += labels.size(0)

                all_preds.extend(preds.cpu())
                all_labels.extend(labels.cpu())

        val_loss = v_loss / v_total
        val_acc = v_correct / v_total
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

        # Print classification report each epoch
        print("\n", classification_report(all_labels, all_preds, target_names=["clean", "overlap"]))

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "model_state_dict": model.state_dict(),
                "val_acc": val_acc,
            }, save_path)
            print(f"Saved BEST model with acc {val_acc:.4f} to {save_path}")

    print(f"Training finished. Best accuracy = {best_val_acc:.4f}")


# =====================
#    MAIN SCRIPT
# =====================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--root", type=str, default="synthetic_modeA",
                        help="Root dataset directory (auto-created by generator)")

    parser.add_argument("--mode", type=str, default="pair",
                        choices=["pair", "line"],
                        help="train on pair dataset or line dataset")

    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)

    args = parser.parse_args()
    root = Path(args.root)

    # dataset folders
    train_dir = root / args.mode / "train"
    val_dir = root / args.mode / "val"

    print("Training on:", train_dir)

    # transforms
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
    ])

    train_dataset = datasets.ImageFolder(train_dir, transform=transform)
    val_dataset = datasets.ImageFolder(val_dir, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=args.batch, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=args.batch, shuffle=False, num_workers=2)

    print("Classes:", train_dataset.classes)  # should be ['clean', 'overlap']

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    # model
    model = SmallCNN(num_classes=2).to(device)

    # path to save best model
    save_path = Path(f"best_{args.mode}_classifier.pt")

    train(model, train_loader, val_loader, device, args.epochs, args.lr, save_path)

    print("Done!")


if __name__ == "__main__":
    main()

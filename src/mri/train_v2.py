
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader
from .dataset import MRISegmentationDataset
from .model import UNet


class DiceLoss(nn.Module):
    def __init__(self, num_classes=4, smooth=1e-6):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth

    def forward(self, logits, targets):
        probabilities = torch.softmax(logits, dim=1)

        targets_one_hot = F.one_hot(
            targets, num_classes=self.num_classes
        ).permute(0, 3, 1, 2).float()

        intersection = (
            probabilities * targets_one_hot
        ).sum(dim=(0, 2, 3))

        denominator = (
            probabilities.sum(dim=(0, 2, 3))
            + targets_one_hot.sum(dim=(0, 2, 3))
        )

        dice = (
            2 * intersection + self.smooth
        ) / (denominator + self.smooth)

        return 1 - dice[1:].mean()


def train_model_v2(
    train_csv,
    validation_csv,
    data_dir,
    output_dir,
    class_weights,
    baseline_checkpoint_path,
    epochs=5,
    batch_size=4,
    learning_rate=1e-4,
    num_workers=2
):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    train_dataset = MRISegmentationDataset(train_csv, data_dir)
    val_dataset = MRISegmentationDataset(validation_csv, data_dir)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda")
    )

    model = UNet(
        in_channels=4,
        num_classes=4,
        base_channels=16
    ).to(device)

    checkpoint = torch.load(
        baseline_checkpoint_path,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    print("Baseline model loaded for fine-tuning!")
    print("Training device:", device)

    weights = torch.tensor(
        class_weights,
        dtype=torch.float32,
        device=device
    )

    ce_loss = nn.CrossEntropyLoss(weight=weights)
    dice_loss = DiceLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate
    )

    os.makedirs(output_dir, exist_ok=True)

    best_val_loss = float("inf")

    for epoch in range(epochs):
        model.train()
        train_total = 0.0

        for images, masks in train_loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            logits = model(images)

            loss = (
                ce_loss(logits, masks)
                + dice_loss(logits, masks)
            )

            loss.backward()
            optimizer.step()

            train_total += loss.item()

        model.eval()
        val_total = 0.0

        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)

                logits = model(images)

                loss = (
                    ce_loss(logits, masks)
                    + dice_loss(logits, masks)
                )

                val_total += loss.item()

        train_loss = train_total / len(train_loader)
        val_loss = val_total / len(val_loader)

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Validation Loss: {val_loss:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss

            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "validation_loss": val_loss
            }, os.path.join(
                output_dir,
                "best_mri_unet_v2.pth"
            ))

            print("V2 checkpoint saved.")

    print("V2 training complete.")
    print("Best validation loss:", best_val_loss)

    return model

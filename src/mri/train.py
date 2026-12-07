
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from .dataset import MRISegmentationDataset
from .model import UNet


def train_model(
    train_csv,
    validation_csv,
    data_dir,
    output_dir,
    epochs=5,
    batch_size=4,
    learning_rate=1e-3,
    num_workers=2
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Training device:", device)

    train_dataset = MRISegmentationDataset(train_csv, data_dir)
    val_dataset = MRISegmentationDataset(validation_csv, data_dir)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=(device.type == "cuda")
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=(device.type == "cuda")
    )

    model = UNet(in_channels=4, num_classes=4, base_channels=16).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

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
            loss = criterion(logits, masks)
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
                val_total += criterion(logits, masks).item()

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
            }, os.path.join(output_dir, "best_mri_unet.pth"))
            print("Best checkpoint saved.")

    print("Training complete. Best validation loss:", best_val_loss)
    return model

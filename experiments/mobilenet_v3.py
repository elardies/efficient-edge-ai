
from pathlib import Path
import argparse
import time
import json

import torch
import torch.nn as nn
from torchvision import models, datasets, transforms
from torch.utils.data import DataLoader, random_split


# RUN SETTINGS
parser = argparse.ArgumentParser(description="Train MobileNetV3-Small on CIFAR-10.")
parser.add_argument(
    "--lr", type=float, default=0.001,
    help="initial learning rate (default: 0.001)"
)
parser.add_argument(
    "--scheduler", action="store_true",
    help="reduce the learning rate with ReduceLROnPlateau"
)
parser.add_argument(
    "--overwrite", action="store_true",
    help="replace existing files from a run with the same settings"
)
args = parser.parse_args()

if not 0 < args.lr < 1:
    parser.error("--lr must be between 0 and 1")

# Early stopping patience used in the original experiments
patience = 7 if args.scheduler else 5


# OUTPUT FILES (named after the settings, e.g. 0.001 -> lr001)
lr_name = "lr" + f"{args.lr:.10f}".rstrip("0").split(".")[1]

if not args.scheduler:
    run_name = f"mobilenet_v3_{lr_name}"
elif args.lr == 0.001:
    run_name = "mobilenet_v3_scheduler"
else:
    run_name = f"mobilenet_v3_scheduler_{lr_name}"

project_dir = Path(__file__).resolve().parent.parent
checkpoint_path = project_dir / "checkpoints" / f"{run_name}_best.pth"
results_path = project_dir / "results" / f"{run_name}_results.json"

# Stop before training if this run would replace saved files
if not args.overwrite:
    existing_files = [
        path for path in (checkpoint_path, results_path) if path.exists()
    ]
    if existing_files:
        parser.error(
            "these files already exist:\n  "
            + "\n  ".join(str(path) for path in existing_files)
            + "\nUse --overwrite to replace them."
        )

checkpoint_path.parent.mkdir(exist_ok=True)
results_path.parent.mkdir(exist_ok=True)

print("Run:", run_name)


# REPRODUCIBILITY
torch.manual_seed(42)

# DEVICE
device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)
print("Using device:", device, flush=True)


# MODEL
model = models.mobilenet_v3_small(weights=None)

# Adapt MobileNetV3 to CIFAR-10 (10 classes)
model.classifier[3] = nn.Linear(
    model.classifier[3].in_features,
    10
)

model = model.to(device)

parameters = sum(p.numel() for p in model.parameters())
print("Total parameters:", parameters)


# DATASET
dataset = datasets.CIFAR10(
    root=str(Path(__file__).resolve().parent / "data"),
    train=True,
    download=False,
    transform=transforms.ToTensor()
)

train_data, val_data = random_split(
    dataset,
    [40000, 10000],
    generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(
    train_data,
    batch_size=64,
    shuffle=True
)

val_loader = DataLoader(
    val_data,
    batch_size=64,
    shuffle=False
)

print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))


# TRAINING SETUP
criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

scheduler = None
if args.scheduler:
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )


epochs = 30
epochs_without_improvement = 0

best_val_loss = float("inf")
best_val_accuracy = 0
best_epoch = 0
saved_val_accuracy = 0
saved_epoch = 0

train_losses = []
val_losses = []
val_accuracies = []
learning_rates = []


# TRAINING
start_time = time.perf_counter()

for epoch in range(epochs):

    model.train()
    total_train_loss = 0

    for batch_idx, (images, labels) in enumerate(train_loader):

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_train_loss += loss.item() * images.size(0)

        if (batch_idx + 1) % 100 == 0:
            print(
                f"Epoch {epoch + 1}/{epochs} | "
                f"Batch {batch_idx + 1}/{len(train_loader)}",
                flush=True
            )

    avg_train_loss = total_train_loss / len(train_data)
    train_losses.append(avg_train_loss)

    # VALIDATION
    model.eval()
    total_val_loss = 0
    correct = 0

    with torch.no_grad():
        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_val_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()

    avg_val_loss = total_val_loss / len(val_data)
    val_accuracy = 100 * correct / len(val_data)
    learning_rates.append(optimizer.param_groups[0]["lr"])
    if scheduler is not None:
        scheduler.step(avg_val_loss)

    # TRACK BEST ACCURACY
    if val_accuracy > best_val_accuracy:
        best_val_accuracy = val_accuracy
        best_epoch = epoch + 1

    # SAVE BEST MODEL BY VALIDATION LOSS
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        epochs_without_improvement = 0

        saved_val_accuracy = val_accuracy
        saved_epoch = epoch + 1

        torch.save(
            model.state_dict(),
            checkpoint_path
        )
    else:
        epochs_without_improvement += 1

    val_losses.append(avg_val_loss)
    val_accuracies.append(val_accuracy)

    print(
        f"Epoch {epoch + 1}/{epochs} | "
        f"Train loss: {avg_train_loss:.4f} | "
        f"Val loss: {avg_val_loss:.4f} | "
        f"Val accuracy: {val_accuracy:.2f}%",
        flush=True
    )
    print(f"Learning rate for next epoch: {optimizer.param_groups[0]['lr']:.6f}")

    # SAVE RESULTS AFTER EVERY EPOCH
    training_time = time.perf_counter() - start_time

    results = {
        "device": str(device),
        "parameters": parameters,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "val_accuracies": val_accuracies,
        "best_val_accuracy": best_val_accuracy,
        "best_epoch": best_epoch,
        "saved_val_accuracy": saved_val_accuracy,
        "saved_epoch": saved_epoch,
        "best_val_loss": best_val_loss,
        "training_time_seconds": training_time,
        "epochs_completed": len(train_losses),
        "learning_rates": learning_rates,
        "initial_learning_rate": args.lr,
        "scheduler": "ReduceLROnPlateau" if args.scheduler else None,
        "scheduler_factor": 0.5 if args.scheduler else None,
        "scheduler_patience": 2 if args.scheduler else None,
        "early_stopping_patience": patience,
    }

    with open(results_path, "w") as f:
        json.dump(results, f, indent=4)

    # EARLY STOPPING
    if epochs_without_improvement >= patience:
        print("Early stopping triggered.")
        break


# FINAL RESULTS
training_time = time.perf_counter() - start_time

print("\nTraining finished!")
print(f"Training time: {training_time:.2f} seconds")
print(f"Best validation accuracy: {best_val_accuracy:.2f}%")
print(f"Best epoch: {best_epoch}")
print(f"Saved checkpoint epoch: {saved_epoch}")
print(f"Saved checkpoint accuracy: {saved_val_accuracy:.2f}%")


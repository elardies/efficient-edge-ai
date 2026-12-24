from pathlib import Path
import argparse
import copy
import json
import platform
import warnings

import torch
import torch.nn as nn
from torch.ao.quantization import get_default_qconfig_mapping
from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx
from torchvision import models, datasets, transforms
from torch.utils.data import DataLoader, Subset, random_split

# PyTorch is moving these tools to a separate package (torchao). They still
# work in the version pinned in requirements.txt, so hide the repeated notices.
for message in (
    "torch.ao.quantization is deprecated",
    "torch.quantize_per_tensor",
    "TypedStorage is deprecated",
    "must run observer"  # expected when rebuilding a model to reload a file
):
    warnings.filterwarnings("ignore", message=message)


# RUN SETTINGS
parser = argparse.ArgumentParser(
    description="Quantize the trained CIFAR-10 models to 8-bit integers."
)
parser.add_argument(
    "--calibration-images", type=int, default=1000,
    help="number of training images used for calibration (default: 1000)"
)
parser.add_argument(
    "--overwrite", action="store_true",
    help="replace existing files from a run with the same settings"
)
args = parser.parse_args()

if not 1 <= args.calibration_images <= 40000:
    parser.error("--calibration-images must be between 1 and 40000")


# OUTPUT FILES (named after the settings)
run_name = "int8"
if args.calibration_images != 1000:
    run_name += f"_cal{args.calibration_images}"

project_dir = Path(__file__).resolve().parent.parent
checkpoint_dir = project_dir / "checkpoints"
results_path = project_dir / "results" / f"quantization_{run_name}_results.json"


# SIMPLE CNN
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.relu = nn.ReLU()
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(32 * 8 * 8, 10)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.flatten(x)
        return self.fc(x)


# MOBILENETV3
def create_mobilenet():
    model = models.mobilenet_v3_small(weights=None)
    model.classifier[3] = nn.Linear(
        model.classifier[3].in_features, 10
    )
    return model


# The two models used in the README's main comparison
experiments = {
    "SimpleCNN": (SimpleCNN, "baseline_cnn"),
    "MobileNetV3-Small": (create_mobilenet, "mobilenet_v3_lr001")
}

# Stop before starting if this run would replace saved files
if not args.overwrite:
    output_files = [results_path] + [
        checkpoint_dir / f"{name}_{run_name}.pth"
        for _, name in experiments.values()
    ]
    existing_files = [path for path in output_files if path.exists()]
    if existing_files:
        parser.error(
            "these files already exist:\n  "
            + "\n  ".join(str(path) for path in existing_files)
            + "\nUse --overwrite to replace them."
        )

results_path.parent.mkdir(exist_ok=True)


# QUANTIZATION BACKEND
# QNNPACK is PyTorch's 8-bit backend for ARM chips, including Apple silicon.
torch.backends.quantized.engine = "qnnpack"

qconfig_mapping = get_default_qconfig_mapping("qnnpack")


# DATASET (same split as the training scripts)
dataset = datasets.CIFAR10(
    root=str(project_dir / "experiments" / "data"),
    train=True,
    download=False,
    transform=transforms.ToTensor()
)

train_data, val_data = random_split(
    dataset,
    [40000, 10000],
    generator=torch.Generator().manual_seed(42)
)

# Calibrate on training images only, so validation images stay unseen
calibration_loader = DataLoader(
    Subset(train_data, range(args.calibration_images)),
    batch_size=64,
    shuffle=False
)
val_loader = DataLoader(val_data, batch_size=64, shuffle=False)


# EVALUATION
def evaluate(model):
    predictions = []
    all_labels = []

    with torch.no_grad():
        for images, labels in val_loader:
            predictions.append(model(images).argmax(dim=1))
            all_labels.append(labels)

    predictions = torch.cat(predictions)
    accuracy = 100 * (predictions == torch.cat(all_labels)).sum().item() / len(val_data)
    return accuracy, predictions


# QUANTIZE AND COMPARE
results = {
    "method": "post-training static quantization",
    "backend": "qnnpack",
    "calibration_images": args.calibration_images,
    "validation_images": len(val_data),
    "torch_version": torch.__version__,
    "machine": f"{platform.system()} {platform.machine()}",
    "models": {}
}

for name, (create_model, checkpoint_name) in experiments.items():
    print(f"\n{name}")

    float_path = checkpoint_dir / f"{checkpoint_name}_best.pth"
    int8_path = checkpoint_dir / f"{checkpoint_name}_{run_name}.pth"

    model = create_model()
    model.load_state_dict(
        torch.load(float_path, map_location="cpu", weights_only=True)
    )
    model.eval()

    # Insert observers, then let them record the range of values in each layer
    example_images = next(iter(calibration_loader))[0][:1]
    prepared = prepare_fx(
        copy.deepcopy(model), qconfig_mapping, (example_images,)
    )
    with torch.no_grad():
        for images, _ in calibration_loader:
            prepared(images)

    # Replace the 32-bit layers with 8-bit layers
    quantized = convert_fx(prepared)
    torch.save(quantized.state_dict(), int8_path)

    # Reload the saved file into a new 8-bit model, so the accuracy below
    # belongs to the file on disk
    reloaded = convert_fx(prepare_fx(
        create_model().eval(), qconfig_mapping, (example_images,)
    ))
    reloaded.load_state_dict(
        torch.load(int8_path, map_location="cpu", weights_only=True)
    )

    float_accuracy, float_predictions = evaluate(model)
    int8_accuracy, int8_predictions = evaluate(reloaded)

    float_size = float_path.stat().st_size
    int8_size = int8_path.stat().st_size
    agreement = (
        100 * (float_predictions == int8_predictions).sum().item() / len(val_data)
    )

    results["models"][name] = {
        "float_checkpoint": float_path.name,
        "int8_checkpoint": int8_path.name,
        "float_val_accuracy": float_accuracy,
        "int8_val_accuracy": int8_accuracy,
        "prediction_agreement": agreement,
        "float_size_bytes": float_size,
        "int8_size_bytes": int8_size
    }

    print(f"  Validation accuracy: {float_accuracy:.2f}% -> {int8_accuracy:.2f}%")
    print(f"  Same prediction:     {agreement:.2f}% of images")
    print(f"  Checkpoint size:     {float_size / 1024:.1f} KiB -> "
          f"{int8_size / 1024:.1f} KiB ({float_size / int8_size:.2f}x smaller)")

with open(results_path, "w") as f:
    json.dump(results, f, indent=4)

print("\nResults saved in:", results_path)

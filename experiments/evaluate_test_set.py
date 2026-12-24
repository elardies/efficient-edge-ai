from pathlib import Path
import argparse
import json
import platform
import warnings

import torch
import torch.nn as nn
from torch.ao.quantization import get_default_qconfig_mapping
from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx
from torchvision import models, datasets, transforms
from torch.utils.data import DataLoader, random_split

# Same notices hidden in quantize_models.py
for message in (
    "torch.ao.quantization is deprecated",
    "torch.quantize_per_tensor",
    "TypedStorage is deprecated",
    "must run observer"
):
    warnings.filterwarnings("ignore", message=message)


# RUN SETTINGS
parser = argparse.ArgumentParser(
    description="Score the final CIFAR-10 models once on the official test set."
)
parser.add_argument(
    "--check-only", action="store_true",
    help="only reproduce the validation accuracies, without using the test set"
)
args = parser.parse_args()


# FILES
project_dir = Path(__file__).resolve().parent.parent
checkpoint_dir = project_dir / "checkpoints"
data_dir = project_dir / "experiments" / "data"
validation_path = project_dir / "results" / "quantization_int8_results.json"
results_path = project_dir / "results" / "test_set_results.json"

# The test set is meant to be used once, so there is no --overwrite option
if results_path.exists() and not args.check_only:
    parser.error(
        f"the test set has already been scored:\n  {results_path}"
    )


# QUANTIZATION BACKEND (same as quantize_models.py)
torch.backends.quantized.engine = "qnnpack"

qconfig_mapping = get_default_qconfig_mapping("qnnpack")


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


# LOAD MODELS
def load_float_model(create_model, path):
    model = create_model()
    model.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True)
    )
    return model.eval()


def load_int8_model(create_model, path):
    # Build an empty 8-bit model, then fill it with the saved values
    model = convert_fx(prepare_fx(
        create_model().eval(), qconfig_mapping, (torch.rand(1, 3, 32, 32),)
    ))
    model.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True)
    )
    return model.eval()


# EVALUATION
def evaluate(model, data):
    correct = 0

    with torch.no_grad():
        for images, labels in DataLoader(data, batch_size=64, shuffle=False):
            correct += (model(images).argmax(dim=1) == labels).sum().item()

    return 100 * correct / len(data)


# STEP 1: CHECK THE MODELS ON THE VALIDATION IMAGES
# Same split as the training scripts
dataset = datasets.CIFAR10(
    root=str(data_dir),
    train=True,
    download=False,
    transform=transforms.ToTensor()
)

_, val_data = random_split(
    dataset,
    [40000, 10000],
    generator=torch.Generator().manual_seed(42)
)

with open(validation_path) as f:
    saved_models = json.load(f)["models"]

creators = {
    "SimpleCNN": SimpleCNN,
    "MobileNetV3-Small": create_mobilenet
}

# 8-bit accuracy can differ slightly between computers, so allow a small gap
allowed_difference = 0.5

final_models = {}
failed = []

print("Step 1: checking the models on the validation images")

for model_name, create_model in creators.items():
    saved = saved_models[model_name]

    for version, key, load_model in (
        ("32-bit", "float", load_float_model),
        ("8-bit", "int8", load_int8_model)
    ):
        name = f"{model_name} {version}"
        checkpoint = saved[f"{key}_checkpoint"]
        expected = saved[f"{key}_val_accuracy"]

        model = load_model(create_model, checkpoint_dir / checkpoint)
        accuracy = evaluate(model, val_data)
        final_models[name] = (model, checkpoint, accuracy)

        if abs(accuracy - expected) > allowed_difference:
            failed.append(name)

        print(f"  {name:<26}{accuracy:.2f}% (saved result: {expected:.2f}%)",
              flush=True)

if failed:
    raise SystemExit(
        "\nStopped before using the test set. These models do not match "
        "their saved results: " + ", ".join(failed)
    )

if args.check_only:
    print("\nCheck passed. The test set was not used.")
    raise SystemExit


# STEP 2: SCORE ONCE ON THE OFFICIAL TEST SET
test_data = datasets.CIFAR10(
    root=str(data_dir),
    train=False,
    download=False,
    transform=transforms.ToTensor()
)

results = {
    "dataset": "official CIFAR-10 test set",
    "test_images": len(test_data),
    "torch_version": torch.__version__,
    "backend_8bit": "qnnpack",
    "machine": f"{platform.system()} {platform.machine()}",
    "models": {}
}

print(f"\nStep 2: scoring on the {len(test_data):,} official test images")

for name, (model, checkpoint, val_accuracy) in final_models.items():
    test_accuracy = evaluate(model, test_data)

    results["models"][name] = {
        "checkpoint": checkpoint,
        "val_accuracy": val_accuracy,
        "test_accuracy": test_accuracy
    }

    print(f"  {name:<26}{test_accuracy:.2f}%", flush=True)

with open(results_path, "w") as f:
    json.dump(results, f, indent=4)

print("\nResults saved in:", results_path)

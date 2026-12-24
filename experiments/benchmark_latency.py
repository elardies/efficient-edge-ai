from pathlib import Path
import argparse
import json
import platform
import subprocess
import time
import warnings

import numpy as np
import torch
import torch.nn as nn
from torch.ao.quantization import get_default_qconfig_mapping
from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx
from torchvision import models, datasets, transforms
from torch.utils.data import random_split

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
    description="Time the 32-bit and 8-bit CIFAR-10 models on the CPU."
)
parser.add_argument(
    "--threads", type=int, default=1,
    help="number of CPU threads (default: 1)"
)
parser.add_argument(
    "--rounds", type=int, default=20,
    help="how many times to go through all the models (default: 20)"
)
parser.add_argument(
    "--overwrite", action="store_true",
    help="replace existing results from a run with the same settings"
)
args = parser.parse_args()

if args.threads < 1:
    parser.error("--threads must be at least 1")
if args.rounds < 1:
    parser.error("--rounds must be at least 1")

images_per_round = 100
warmup_runs = 20  # not timed, at the start of each model's turn


# OUTPUT FILE (named after the settings)
run_name = "latency"
if args.threads != 1:
    run_name += f"_threads{args.threads}"
if args.rounds != 20:
    run_name += f"_rounds{args.rounds}"

project_dir = Path(__file__).resolve().parent.parent
checkpoint_dir = project_dir / "checkpoints"
results_path = project_dir / "results" / f"{run_name}_results.json"

if results_path.exists() and not args.overwrite:
    parser.error(
        f"this file already exists:\n  {results_path}"
        "\nUse --overwrite to replace it."
    )

results_path.parent.mkdir(exist_ok=True)


# CPU SETTINGS
# The 8-bit models only run on the CPU, so all the models are timed there.
torch.set_num_threads(args.threads)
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


experiments = {
    "SimpleCNN 32-bit": (load_float_model, SimpleCNN, "baseline_cnn_best.pth"),
    "SimpleCNN 8-bit": (load_int8_model, SimpleCNN, "baseline_cnn_int8.pth"),
    "MobileNetV3-Small 32-bit": (
        load_float_model, create_mobilenet, "mobilenet_v3_lr001_best.pth"
    ),
    "MobileNetV3-Small 8-bit": (
        load_int8_model, create_mobilenet, "mobilenet_v3_lr001_int8.pth"
    )
}

loaded_models = {
    name: load_model(create_model, checkpoint_dir / checkpoint)
    for name, (load_model, create_model, checkpoint) in experiments.items()
}


# IMAGES (from the same validation split as the other scripts)
dataset = datasets.CIFAR10(
    root=str(project_dir / "experiments" / "data"),
    train=True,
    download=False,
    transform=transforms.ToTensor()
)

_, val_data = random_split(
    dataset,
    [40000, 10000],
    generator=torch.Generator().manual_seed(42)
)

# Load the images beforehand, so only the model is timed
images = [val_data[i][0].unsqueeze(0) for i in range(images_per_round)]


# TIMING
def time_model(model):
    times = []

    with torch.inference_mode():
        for i in range(warmup_runs):
            model(images[i % len(images)])

        for image in images:
            start = time.perf_counter()
            model(image)
            times.append(1000 * (time.perf_counter() - start))

    return times


print(f"Timing {len(loaded_models)} models, one image at a time, "
      f"on {args.threads} CPU thread(s)")

all_times = {name: [] for name in loaded_models}
names = list(loaded_models)

for round_number in range(args.rounds):
    # Start each round with a different model, so heat or background work
    # does not always affect the same one
    shift = round_number % len(names)

    for name in names[shift:] + names[:shift]:
        all_times[name].append(time_model(loaded_models[name]))

    print(f"Round {round_number + 1}/{args.rounds}", flush=True)


# RESULTS
def get_processor():
    if platform.system() == "Darwin":
        return subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True, text=True
        ).stdout.strip()
    return platform.processor()


results = {
    "machine": f"{platform.system()} {platform.machine()}",
    "processor": get_processor(),
    "torch_version": torch.__version__,
    "backend_8bit": "qnnpack",
    "device": "cpu",
    "threads": args.threads,
    "batch_size": 1,
    "timed_runs_per_model": args.rounds * images_per_round,
    "models": {}
}

print(f"\n{'Model':<26}{'Median':>11}{'95th pct.':>12}{'Round medians':>20}")

for name, rounds in all_times.items():
    median = float(np.median(rounds))
    p95 = float(np.percentile(rounds, 95))
    round_medians = [float(np.median(times)) for times in rounds]

    results["models"][name] = {
        "checkpoint": experiments[name][2],
        "median_ms": median,
        "p95_ms": p95,
        "mean_ms": float(np.mean(rounds)),
        "round_medians_ms": round_medians
    }

    spread = f"{min(round_medians):.3f}-{max(round_medians):.3f} ms"
    print(f"{name:<26}{median:>8.3f} ms{p95:>9.3f} ms{spread:>20}")

print()
for name in ("SimpleCNN", "MobileNetV3-Small"):
    float_median = results["models"][f"{name} 32-bit"]["median_ms"]
    int8_median = results["models"][f"{name} 8-bit"]["median_ms"]
    print(f"{name}: the 8-bit model takes {int8_median / float_median:.2f}x "
          "the time of the 32-bit model")

with open(results_path, "w") as f:
    json.dump(results, f, indent=4)

print("\nResults saved in:", results_path)

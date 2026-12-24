# Efficient Edge AI

A machine learning engineering project exploring the trade-offs between **neural network accuracy, model size, and inference efficiency** on resource-constrained devices.

This project uses PyTorch to train and compare image classification models, investigate optimization strategies, and evaluate their suitability for edge deployment.

## Project Goal

Investigate how neural network architecture and optimization techniques affect classification accuracy, model size, and inference performance.

The project focuses on three questions:

1. How does a simple convolutional neural network compare with a mobile-oriented architecture?
2. How do training strategies affect model convergence and validation accuracy?
3. What trade-offs arise when optimizing neural networks for resource-constrained hardware?

## Project Progress

**November 2026 — Model Development and Evaluation**

The first stage of the project focused on learning PyTorch, implementing a baseline CNN, and comparing it with MobileNetV3-Small on CIFAR-10. Both models have been trained and evaluated, including additional experiments with learning rates and scheduling strategies.

The results and learning curves are documented below.

**December 2026 — Compression, Speed, and Trade-Offs**

Both models were compressed with 8-bit quantization (Phase 3), and all four versions were timed (Phase 4) and scored once on the official test set (Phase 5). Phase 6 compares their accuracy, size, and speed. All planned phases are complete.

**Main result:** the 8-bit SimpleCNN is the best choice of the four for a small device. It reaches 68.55% test accuracy with a 31.0 KiB file and takes 0.082 ms per image on a laptop CPU.

## Technologies

- Python
- PyTorch
- Torchvision
- NumPy
- Matplotlib

## Phase 1: PyTorch Foundations

**Status: Completed — November 2, 2026**

Completed exercises included tensor operations, automatic differentiation, manual gradient descent, multilayer perceptrons, optimization, and model evaluation.

### Introductory MLP Experiment

A 1–8–1 multilayer perceptron was trained to approximate:

$$
y = 3x + 2
$$

**Experimental setup:**

- Dataset: 100 synthetic observations
- Split: 70 training, 15 validation, and 15 test observations
- Optimizer: Adam, learning rate 0.01
- Loss function: Mean Squared Error
- Training: 500 epochs

| Dataset    |     MSE |
| ---------- | ------: |
| Training   | 0.01986 |
| Validation | 0.02577 |
| Test       | 0.01769 |

The model achieved low prediction errors on both training and held-out observations.

These introductory exercises are separate from the main image classification experiments. The code is available in `learning/`.

## Phase 2: CIFAR-10 Image Classification

**Status: Training experiments completed — November 2026**

Two convolutional neural network architectures were trained on CIFAR-10:

- **SimpleCNN:** A small custom CNN used as the baseline.
- **MobileNetV3-Small:** A mobile-oriented convolutional architecture implemented using Torchvision.

Both architectures were trained from randomly initialized weights, without pretrained ImageNet parameters.

### Dataset and Experimental Setup

CIFAR-10 contains 60,000 color images across 10 classes.

The experiments use 40,000 training images and 10,000 validation images selected from the official 50,000-image training partition.

The official 10,000-image CIFAR-10 test partition was not used for training, model selection, or the validation results. It was used once, at the end of the project, for the final scores in Phase 5.

| Parameter                   | Value                   |
| --------------------------- | ----------------------- |
| Dataset                     | CIFAR-10                |
| Training images             | 40,000                  |
| Validation images           | 10,000                  |
| Random seed                 | 42                      |
| Batch size                  | 64                      |
| Optimizer                   | Adam                    |
| Loss function               | CrossEntropyLoss        |
| Maximum epochs              | 30                      |
| Checkpoint selection        | Lowest validation loss  |
| Data preprocessing          | `transforms.ToTensor()` |
| SimpleCNN training device   | CPU                     |
| MobileNetV3 training device | Apple MPS               |

A fixed random seed and the same 40,000/10,000 split were used across experiments.

Training was stopped early when validation loss failed to improve for a specified number of epochs.

### Model Architectures

**SimpleCNN**

The baseline model contains:

- Convolutional layer: 3 → 16 channels
- ReLU activation and 2×2 max pooling
- Convolutional layer: 16 → 32 channels
- ReLU activation and 2×2 max pooling
- Flatten layer
- Fully connected classifier with 10 outputs

Total trainable parameters: **25,578**

**MobileNetV3-Small**

MobileNetV3-Small was initialized without pretrained weights, and its final classifier layer was replaced to predict 10 CIFAR-10 classes.

Total trainable parameters: **1,528,106**

### Model Comparison

The following table reports the accuracy of the saved checkpoint selected by minimum validation loss.

| Model             | Parameters | Checkpoint size | Validation accuracy |
| ----------------- | ---------: | --------------: | ------------------: |
| SimpleCNN         |     25,578 |        0.10 MiB |          **68.28%** |
| MobileNetV3-Small |  1,528,106 |        5.96 MiB |              63.11% |

The SimpleCNN achieved 5.17 percentage points higher validation accuracy while using approximately 59.7 times fewer parameters.

These results describe the specific architectures and training configurations evaluated in this project. They do not establish that SimpleCNN is generally more efficient than MobileNetV3.

Inference latency is reported in Phase 4. Runtime memory usage has not yet been benchmarked.

### MobileNetV3 Learning-Rate Experiments

Three training strategies were investigated:

1. Constant learning rate of 0.001.
2. Constant learning rate of 0.0001.
3. Initial learning rate of 0.001 with `ReduceLROnPlateau`.

| Experiment   | Best observed accuracy | Saved checkpoint accuracy | Epochs completed |
| ------------ | ---------------------: | ------------------------: | ---------------: |
| LR = 0.001   |                 63.11% |                **63.11%** |               28 |
| LR = 0.0001  |                 48.55% |                    47.82% |               14 |
| LR scheduler |                 62.73% |                    62.29% |               21 |

The original learning rate achieved the highest saved validation accuracy but produced substantial fluctuations during training.

Reducing the learning rate to 0.0001 produced a smoother learning trajectory but substantially lower validation accuracy within the training budget.

The scheduler experiment used `ReduceLROnPlateau` with a reduction factor of 0.5 and patience of 2 epochs. Early stopping patience was increased to 7 epochs, compared with 5 in the constant-learning-rate experiments.

The scheduler reduced learning-rate values during training and produced more stable later validation accuracy, but it did not outperform the original experiment.

The original MobileNetV3 checkpoint was selected for the primary model comparison.

### Learning Curves

#### SimpleCNN vs. MobileNetV3 — Validation Accuracy

![SimpleCNN vs. MobileNetV3 validation accuracy](figures/model_validation_accuracy.png)

#### Training Loss

![SimpleCNN vs. MobileNetV3 training loss](figures/model_training_loss.png)

#### Validation Loss

![SimpleCNN vs. MobileNetV3 validation loss](figures/model_validation_loss.png)

### MobileNetV3 Hyperparameter Analysis

#### Validation Accuracy Comparison

![MobileNetV3 validation accuracy by learning-rate strategy](figures/mobilenet_validation_accuracy.png)

#### Training Loss Comparison

![MobileNetV3 training loss by learning-rate strategy](figures/mobilenet_training_loss.png)

#### Validation Loss Comparison

![MobileNetV3 validation loss by learning-rate strategy](figures/mobilenet_validation_loss.png)

#### Learning-Rate Schedule

![MobileNetV3 learning-rate schedule](figures/mobilenet_learning_rate.png)

### Checkpoint Verification

The selected SimpleCNN and MobileNetV3 checkpoints were reloaded and independently evaluated on the same 10,000-image validation split.

The verified accuracies were:

| Model             | Reproduced validation accuracy |
| ----------------- | -----------------------------: |
| SimpleCNN         |                         68.28% |
| MobileNetV3-Small |                         63.11% |

This confirms that the saved model weights reproduce the validation accuracies recorded during training.

**Note on `baseline_cnn_original.pth`:** This local checkpoint comes from an earlier 10-epoch SimpleCNN run that used a different training/validation split. It scores 70.90% on the current validation split, but 8,017 of those 10,000 images were in its training data, so that score is not comparable with the results above. On its own validation split, it scored 66.23%.

## Phase 3: Model Compression

**Status: Completed — December 2026**

### 8-bit Quantization

The selected SimpleCNN and MobileNetV3-Small checkpoints were converted from 32-bit floating-point numbers to 8-bit integers using post-training static quantization. The models were not retrained.

The value range of each layer was measured on 1,000 images from the training split. Accuracy was then measured on the same 10,000 validation images as in Phase 2, using the 8-bit checkpoints reloaded from disk.

| Model             | Accuracy (32-bit) | Accuracy (8-bit) | Size (32-bit) | Size (8-bit) | Size reduction |
| ----------------- | ----------------: | ---------------: | ------------: | -----------: | -------------: |
| SimpleCNN         |            68.28% |           68.26% |     103.0 KiB |     31.0 KiB |          3.32× |
| MobileNetV3-Small |            63.11% |           62.85% |   6,099.0 KiB |  1,611.4 KiB |          3.78× |

Validation accuracy fell by 0.02 percentage points for SimpleCNN and 0.26 for MobileNetV3-Small. The 8-bit model predicted the same class as the original on 98.00% of validation images for SimpleCNN and 93.21% for MobileNetV3-Small.

The size reduction is below the theoretical 4× because bias values stay in 32-bit format and each file also stores scaling values and metadata.

These results were measured with PyTorch 2.15.0 and its QNNPACK backend on an Apple M5 MacBook Air.

## Phase 4: Inference Speed

**Status: Completed — December 2026**

The 32-bit and 8-bit versions of both models were timed on the CPU of an Apple M5 MacBook Air, using one thread and one image at a time. Each model was timed on 2,000 runs, split into 20 rounds in which the four models took turns. Warm-up runs were not counted.

| Model             | Version | Median time per image | 95th percentile |
| ----------------- | ------- | --------------------: | --------------: |
| SimpleCNN         | 32-bit  |              0.082 ms |        0.087 ms |
| SimpleCNN         | 8-bit   |              0.082 ms |        0.091 ms |
| MobileNetV3-Small | 32-bit  |              2.877 ms |        2.925 ms |
| MobileNetV3-Small | 8-bit   |              1.003 ms |        1.037 ms |

Quantization made MobileNetV3-Small 2.87 times faster but did not change the median time of SimpleCNN. The 8-bit MobileNetV3-Small still took about 12 times as long per image as SimpleCNN.

The MobileNetV3-Small speedup does not come only from using 8-bit numbers. Quantization also merges the batch normalization layers into the convolutions, while the 32-bit model runs them separately. The two effects were not measured separately.

## Phase 5: Final Test

**Status: Completed — December 2026**

The 32-bit and 8-bit versions of both models were scored once on the 10,000 official CIFAR-10 test images. These images were not used for training, calibration, or choosing between models, and no model was changed after seeing the scores.

| Model             | Version | Validation accuracy | Test accuracy |
| ----------------- | ------- | ------------------: | ------------: |
| SimpleCNN         | 32-bit  |              68.28% |    **68.55%** |
| SimpleCNN         | 8-bit   |              68.26% |    **68.55%** |
| MobileNetV3-Small | 32-bit  |              63.11% |        62.60% |
| MobileNetV3-Small | 8-bit   |              62.85% |        62.09% |

All test accuracies are within 0.8 percentage points of the validation accuracies, and SimpleCNN remains the more accurate model. Its lead over MobileNetV3-Small is 5.95 percentage points for the 32-bit versions and 6.46 for the 8-bit versions.

On the test set, quantization did not change the accuracy of SimpleCNN and lowered that of MobileNetV3-Small by 0.51 percentage points.

## Phase 6: Trade-Off Analysis

**Status: Completed — December 2026**

This phase brings together the test accuracy from Phase 5, the file size from Phase 3, and the median time per image from Phase 4.

![Test accuracy, file size and time per image for the four models](figures/model_trade_offs.png)

| Model             | Version | Test accuracy |        Size | Median time per image |
| ----------------- | ------- | ------------: | ----------: | --------------------: |
| SimpleCNN         | 32-bit  |        68.55% |   103.0 KiB |              0.082 ms |
| SimpleCNN         | 8-bit   |        68.55% |    31.0 KiB |              0.082 ms |
| MobileNetV3-Small | 32-bit  |        62.60% | 6,099.0 KiB |              2.877 ms |
| MobileNetV3-Small | 8-bit   |        62.09% | 1,611.4 KiB |              1.003 ms |

### What Each Choice Costs

- **SimpleCNN or MobileNetV3-Small:** There is no trade-off between the two architectures here. SimpleCNN is more accurate, smaller, and faster in both versions.
- **Compressing SimpleCNN:** The file becomes 3.32 times smaller, with the same test accuracy and the same median time.
- **Compressing MobileNetV3-Small:** This is the only real trade-off. The model becomes 3.78 times smaller and 2.87 times faster but loses 0.51 percentage points of test accuracy.

### Conclusion

Of these four models, the **8-bit SimpleCNN** is the best choice for a small device. Compared with the 8-bit MobileNetV3-Small, its test accuracy is 6.46 percentage points higher, its file is about 52 times smaller, and it takes about one twelfth of the time per image. The validation accuracies from Phase 3 lead to the same choice, so it does not depend on the test scores.

This does not mean that SimpleCNN is better than MobileNetV3 in general. MobileNetV3 was designed for much larger images, and it reduces a 32×32 image to a single position before classifying it. This probably explains part of its lower accuracy, but it was not tested here. Each architecture was also trained only once, and speed was measured on a laptop, so the times on a real edge device could differ.

## Reproducing the Experiments

### Requirements

- Python
- PyTorch
- Torchvision
- Matplotlib
- NumPy

### Dataset

Download the CIFAR-10 Python dataset from the official source:

[https://www.cs.toronto.edu/\~kriz/cifar.html](https://www.cs.toronto.edu/~kriz/cifar.html)

Extract the dataset so that the directory structure contains:

```text
experiments/
└── data/
    └── cifar-10-batches-py/
```

The dataset is excluded from Git version control.

### Training

The training scripts are located in `experiments/`.

Run the scripts with the working directory set to `experiments/`, because the current training implementations load CIFAR-10 from `./data`.

```bash
cd experiments
python baseline_cnn.py
python mobilenet_v3.py --lr 0.001
python mobilenet_v3.py --lr 0.0001
python mobilenet_v3.py --lr 0.001 --scheduler
```

The three MobileNetV3 commands correspond to the three learning-rate experiments above. Output files are named after the settings, for example `mobilenet_v3_lr001_best.pth` and `mobilenet_v3_lr001_results.json`.

Each script stops before training if its checkpoint or results file already exists. Add `--overwrite` to replace the existing files. For SimpleCNN, use `--name` to save a new run under a different name:

```bash
python baseline_cnn.py --name baseline_cnn_run2
```

### Quantization

After training, create and evaluate the 8-bit models:

```bash
python quantize_models.py
```

The script saves the 8-bit checkpoints in `checkpoints/` and the measurements in `results/quantization_int8_results.json`. Add `--overwrite` to replace the files from an earlier run.

### Inference Speed

After quantization, time the 32-bit and 8-bit models:

```bash
python benchmark_latency.py
```

The script saves the timings in `results/latency_results.json`. Add `--overwrite` to replace them.

### Final Test

After quantization, score the four models on the official test set:

```bash
python evaluate_test_set.py
```

The script first checks that the models reproduce their saved validation accuracies, then saves the test scores in `results/test_set_results.json`. It does not run the test again if that file exists. Use `--check-only` to run only the validation check.

### Trade-Off Chart

Create the chart in Phase 6 from the saved results:

```bash
python plot_trade_offs.py
```

The script reads the test, latency, and quantization files in `results/` and saves `figures/model_trade_offs.png`. It does not run any model.

### Analysis and Verification

The repository includes scripts for:

- Plotting learning curves from saved JSON results
- Comparing model parameter counts and checkpoint sizes
- Reloading and verifying saved checkpoints

Saved model checkpoints are stored locally and excluded from Git version control. JSON experiment results and generated figures document the reported measurements.

## Limitations

- Results are based on a single seeded training run per configuration.
- Accuracies in Phases 2 and 3 are validation accuracies. The same validation images were used to select checkpoints and the learning rate, so the test accuracies in Phase 5 are the fairer final estimate.
- Models were trained from random initialization rather than pretrained weights.
- The architectures differ substantially in parameter count and design.
- SimpleCNN and MobileNetV3 were trained on different devices, so their training times are not directly comparable.
- Inference latency was measured on a laptop CPU with one thread, so it does not predict the speed on a phone, microcontroller, or other edge device.
- Memory consumption and energy efficiency have not yet been evaluated.
- Hyperparameter tuning was exploratory rather than exhaustive.

## Possible Extensions

The planned work is complete. These ideas could extend it:

- Measure speed, memory use, and energy on a real edge device, such as a Raspberry Pi.
- Train each architecture with several random seeds to see how much the accuracies vary.
- Adapt MobileNetV3 to 32×32 images by shrinking them less in the early layers, to test the explanation in Phase 6.
- Try other compression methods, such as pruning.

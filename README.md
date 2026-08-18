# Semiconductor Image Restoration (KLA Hackathon)

This repository contains a deep learning pipeline designed to restore degraded, noisy, and downsampled microscopic semiconductor inspection images. It was built as a solution for the KLA Hackathon challenge.

## 🎯 The Challenge
During semiconductor manufacturing, microscopic images are used to inspect chips for defects. However, these images often suffer from two major signal degradations:
1. **Speckle Noise**: Multiplicative, random noise that severely corrupts pixel intensity values.
2. **Spatial Resolution Loss**: Heavy downsampling (e.g., 256x256 ground truths degraded to 128x128).

Traditional filters fail to separate this noise from actual microscopic textures, causing crucial chip defects to be hidden in the blur. 

## 🧠 Our Solution
This project implements a highly-optimized **U-Net** architecture equipped with a **PixelShuffle** super-resolution layer to jointly denoise and upscale the raw `.npy` signal arrays without losing high-frequency granular textures.

### Key Features
* **Raw Signal Ingestion**: A custom PyTorch `Dataset` that natively reads `.npy` floating-point arrays, preserving extreme out-of-bounds intensity values caused by speckle noise (which standard PIL/JPEG loaders would destroy).
* **High-Capacity Architecture**: A 64-base-filter U-Net with deep residual shortcut connections and a `PixelShuffle` mechanism for artifact-free 2x upscaling.
* **Hybrid Perceptual Loss**: A sophisticated composite loss function tuned specifically for the hackathon grading rubric:
  * **MSE (0.1)**: Ensures baseline pixel fidelity without over-smoothing.
  * **SSIM (0.5)**: Maintains large-scale structural integrity.
  * **LPIPS (1.5)**: A heavy perceptual penalty that forces the network to hallucinate and preserve sharp, realistic microscopic textures.
  * **Gradient/Edge Loss (0.5)**: A custom Sobel-filter penalty to ensure sharp boundaries.
* **H100 Speed Optimizations**: Built-in support for Automatic Mixed Precision (AMP) to maximize training and inference throughput on modern NVIDIA GPUs.

## 🚀 Usage

### 1. Installation
Clone the repository and install the required dependencies (requires a CUDA-enabled PyTorch installation for GPU acceleration):
```bash
pip install -r requirements.txt
```

### 2. Training
To train the model from scratch on your local GPU:
```bash
python train.py --degraded_dir path/to/train/NoisyLR --gt_dir path/to/train/GT --epochs 50 --batch_size 4
```
*Model weights will be saved automatically in the `checkpoints/` directory every 5 epochs.*

### 3. Evaluation
To run inference and generate restored `.npy` outputs from the degraded input data (this is the script used for final benchmarking):
```bash
python evaluate.py --input_dir path/to/test/NoisyLR --output_dir test_restored_outputs --weights checkpoints/model_epoch_50.pt
```

### 4. Visualization (Local Testing)
Because the data relies on raw `.npy` arrays, a custom visualization script is included to render grayscale PNG comparisons of the Degraded Input, Restored Output, and Ground Truth.
```bash
python visualize.py --index 0
```

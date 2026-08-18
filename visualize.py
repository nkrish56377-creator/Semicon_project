import os
import argparse
import numpy as np
import matplotlib.pyplot as plt

def visualize(args):
    # Construct paths based on the index
    filename = f"{args.index:06d}.npy"
    deg_path = os.path.join(args.degraded_dir, filename)
    restored_path = os.path.join(args.restored_dir, filename)
    gt_path = os.path.join(args.gt_dir, filename)

    # Load arrays
    if not os.path.exists(deg_path) or not os.path.exists(restored_path) or not os.path.exists(gt_path):
        print(f"Could not find one or more files for index {args.index}")
        print(f"Looking for:\n{deg_path}\n{restored_path}\n{gt_path}")
        return

    deg_img = np.load(deg_path)
    restored_img = np.load(restored_path)
    gt_img = np.load(gt_path)

    # The degraded image is 128x128. Restored and GT are 256x256.
    # Clip values to [0, 1] for safe visualization, as matplotlib expects floats in [0, 1]
    deg_img = np.clip(deg_img, 0, 1)
    restored_img = np.clip(restored_img, 0, 1)
    gt_img = np.clip(gt_img, 0, 1)

    # Plot side by side
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    axes[0].imshow(deg_img, cmap='gray')
    axes[0].set_title(f"Degraded Input (128x128)\nSpeckle + Downsampled")
    axes[0].axis('off')

    axes[1].imshow(restored_img, cmap='gray')
    axes[1].set_title(f"Model Restored Output (256x256)\nDenoised + Upsampled")
    axes[1].axis('off')

    axes[2].imshow(gt_img, cmap='gray')
    axes[2].set_title(f"Ground Truth (256x256)\nClean Reference")
    axes[2].axis('off')

    plt.tight_layout()
    
    # Save the figure
    out_file = f"comparison_{args.index:06d}.png"
    plt.savefig(out_file, dpi=150, bbox_inches='tight')
    print(f"Successfully generated comparison image: {out_file}")
    
    # Open the image automatically on Windows
    os.startfile(out_file)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Visualize Before and After")
    parser.add_argument('--index', type=int, default=0, help="The file index to visualize (e.g. 0 for 000000.npy)")
    parser.add_argument('--degraded_dir', type=str, default="train/NoisyLR")
    parser.add_argument('--gt_dir', type=str, default="train/GT")
    parser.add_argument('--restored_dir', type=str, default="test_restored_outputs")
    
    args = parser.parse_args()
    visualize(args)

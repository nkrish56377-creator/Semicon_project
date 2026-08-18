import os
import argparse
import torch
import numpy as np
from tqdm import tqdm

from model import RestorationUNet
from dataset import RestorationDataset
from torch.utils.data import DataLoader

def evaluate(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running on {device}")

    # Ensure output directory exists
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load Model
    model = RestorationUNet().to(device)
    if args.weights and os.path.exists(args.weights):
        model.load_state_dict(torch.load(args.weights, map_location=device))
        print(f"Loaded weights from {args.weights}")
    else:
        print("WARNING: No weights provided, running with random initialization for demonstration.")

    model.eval()

    # Inference optimizations
    # TorchScript conversion for faster inference
    dummy_input = torch.randn(1, 1, 256, 256).to(device)
    try:
        traced_model = torch.jit.trace(model, dummy_input)
        model = traced_model
        print("Successfully traced model with TorchScript.")
    except Exception as e:
        print(f"TorchScript tracing failed, falling back to standard PyTorch: {e}")

    # TensorRT conversion on H100 (requires torch_tensorrt)
    try:
        import torch_tensorrt
        print("Compiling with TensorRT for optimal inference speed...")
        # Compile for 128x128 to 256x256 shapes up to batch size 8
        model = torch_tensorrt.compile(model, 
            inputs=[torch_tensorrt.Input(
                min_shape=(1, 1, 128, 128),
                opt_shape=(args.batch_size, 1, 256, 256),
                max_shape=(args.batch_size, 1, 256, 256)
            )],
            enabled_precisions={torch.float, torch.half}
        )
        print("Successfully compiled with TensorRT.")
    except ImportError:
        print("torch_tensorrt not found. Sticking with standard PyTorch/TorchScript inference.")
    except Exception as e:
        print(f"TensorRT compilation failed: {e}. Sticking with standard PyTorch/TorchScript inference.")


    # Dataset & Loader
    dataset = RestorationDataset(args.input_dir, gt_dir=None, is_train=False)
    # Batch size can be tuned for H100, here we use a small batch for compatibility
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    print(f"Processing {len(dataset)} images from {args.input_dir}...")
    with torch.no_grad():
        with torch.cuda.amp.autocast(enabled=args.use_amp):
            for deg, paths in tqdm(loader, desc="Inference"):
                deg = deg.to(device, non_blocking=True)
                out = model(deg)
                
                # Post-process and save
                out_clamped = torch.clamp(out, 0, 1)
                
                for i in range(out_clamped.size(0)):
                    # Convert single image tensor back to numpy array [H, W]
                    arr = out_clamped[i].squeeze(0).cpu().numpy()
                    
                    # Keep same filename but save in output_dir
                    base_name = os.path.basename(paths[i])
                    out_path = os.path.join(args.output_dir, base_name)
                    np.save(out_path, arr)
                    
    print(f"Outputs saved to {args.output_dir}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluate Image Restoration Model")
    parser.add_argument('--input_dir', type=str, required=True, help="Directory with degraded input images")
    parser.add_argument('--output_dir', type=str, required=True, help="Directory to save restored images")
    parser.add_argument('--weights', type=str, default='', help="Path to model weights (.pt file)")
    parser.add_argument('--batch_size', type=int, default=8, help="Inference batch size")
    parser.add_argument('--use_amp', action='store_true', default=True, help="Use Automatic Mixed Precision (faster)")
    
    args = parser.parse_args()
    evaluate(args)

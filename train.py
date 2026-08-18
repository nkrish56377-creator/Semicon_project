import os
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    from piq import ssim, SSIMLoss
except ImportError:
    print("Please install piq: pip install piq")
    SSIMLoss = None

try:
    import lpips
except ImportError:
    print("Please install lpips: pip install lpips")
    lpips = None

from model import RestorationUNet
from dataset import RestorationDataset

class GradientLoss(nn.Module):
    """Calculates L1 loss on the image gradients (edges)"""
    def __init__(self):
        super(GradientLoss, self).__init__()
        # Sobel kernels
        kernel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).view(1, 1, 3, 3)
        kernel_y = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]]).view(1, 1, 3, 3)
        self.register_buffer('kernel_x', kernel_x)
        self.register_buffer('kernel_y', kernel_y)

    def forward(self, output, target):
        grad_out_x = F.conv2d(output, self.kernel_x, padding=1)
        grad_out_y = F.conv2d(output, self.kernel_y, padding=1)
        grad_target_x = F.conv2d(target, self.kernel_x, padding=1)
        grad_target_y = F.conv2d(target, self.kernel_y, padding=1)
        
        loss = F.l1_loss(grad_out_x, grad_target_x) + F.l1_loss(grad_out_y, grad_target_y)
        return loss

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Starting training on {device}...")
    
    train_dataset = RestorationDataset(args.degraded_dir, args.gt_dir, is_train=True)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    
    model = RestorationUNet().to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=args.use_amp)
    
    # Losses
    mse_loss = nn.MSELoss()
    grad_loss_fn = GradientLoss().to(device)
    ssim_loss_fn = SSIMLoss(data_range=1.0) if SSIMLoss is not None else None
    lpips_loss_fn = lpips.LPIPS(net='alex').to(device) if lpips is not None else None
    
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for deg, gt in pbar:
            deg, gt = deg.to(device, non_blocking=True), gt.to(device, non_blocking=True)
            
            optimizer.zero_grad(set_to_none=True)
            
            with torch.cuda.amp.autocast(enabled=args.use_amp):
                out = model(deg)
                
                # 1. MSE Loss (Pixel fidelity) - Reduced weight
                loss = 0.1 * mse_loss(out, gt)
                
                # 2. Gradient Edge Loss (Sharpness)
                loss += 0.5 * grad_loss_fn(out, gt)
                
                # 3. SSIM Loss (Structure)
                if ssim_loss_fn is not None:
                    out_clamped = torch.clamp(out, 0, 1)
                    loss += 0.5 * ssim_loss_fn(out_clamped, gt)
                    
                # 4. LPIPS Loss (Perceptual Texture) - Heavily boosted
                if lpips_loss_fn is not None:
                    out_3c = out.repeat(1, 3, 1, 1) * 2 - 1
                    gt_3c = gt.repeat(1, 3, 1, 1) * 2 - 1
                    loss += 1.5 * lpips_loss_fn.forward(out_3c, gt_3c).mean()

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            running_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
            
        avg_loss = running_loss / len(train_loader)
        print(f"Epoch {epoch+1} finished. Avg Total Loss: {avg_loss:.4f}")
        
        if (epoch + 1) % args.save_every == 0:
            chkpt_path = os.path.join(args.checkpoint_dir, f"model_epoch_{epoch+1}.pt")
            torch.save(model.state_dict(), chkpt_path)
            print(f"Saved checkpoint to {chkpt_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train Image Restoration Model")
    parser.add_argument('--degraded_dir', type=str, required=True, help="Path to degraded training images")
    parser.add_argument('--gt_dir', type=str, required=True, help="Path to ground truth training images")
    parser.add_argument('--checkpoint_dir', type=str, default="checkpoints", help="Directory to save models")
    parser.add_argument('--epochs', type=int, default=50, help="Number of training epochs")
    parser.add_argument('--batch_size', type=int, default=4, help="Batch size")
    parser.add_argument('--lr', type=float, default=2e-4, help="Learning rate")
    parser.add_argument('--save_every', type=int, default=5, help="Save checkpoint every X epochs")
    parser.add_argument('--use_amp', action='store_true', default=True, help="Use Automatic Mixed Precision")
    
    args = parser.parse_args()
    train(args)

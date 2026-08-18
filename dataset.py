import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset

class RestorationDataset(Dataset):
    """
    Dataset for paired degraded and ground truth images.
    Loads .npy files as float32 tensors.
    """
    def __init__(self, degraded_dir, gt_dir=None, is_train=True):
        super(RestorationDataset, self).__init__()
        self.degraded_dir = degraded_dir
        self.gt_dir = gt_dir
        self.is_train = is_train
        
        # Load .npy extensions
        self.degraded_paths = sorted(glob.glob(os.path.join(degraded_dir, '*.npy')))

        if self.gt_dir:
            self.gt_paths = []
            for p in self.degraded_paths:
                base = os.path.basename(p)
                self.gt_paths.append(os.path.join(self.gt_dir, base))
        else:
            self.gt_paths = None

    def __len__(self):
        return len(self.degraded_paths)

    def __getitem__(self, idx):
        deg_path = self.degraded_paths[idx]
        deg_arr = np.load(deg_path).astype(np.float32)
        
        # Add channel dimension (1, H, W)
        deg_tensor = torch.from_numpy(deg_arr).unsqueeze(0)
        
        if self.gt_paths:
            gt_path = self.gt_paths[idx]
            gt_arr = np.load(gt_path).astype(np.float32)
            gt_tensor = torch.from_numpy(gt_arr).unsqueeze(0)
            
            return deg_tensor, gt_tensor
        else:
            # Inference mode
            return deg_tensor, deg_path

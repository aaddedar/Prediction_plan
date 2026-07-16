from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class TrajectoryDataset(Dataset):
    def __init__(self, path_to_X: Union[str, Path], path_to_y: Optional[Union[str, Path]] = None) -> None:
        self.path_to_X = Path(path_to_X)
        self.path_to_y = Path(path_to_y) if path_to_y else None

        if not self.path_to_X.exists():
            raise FileNotFoundError(f"Feature file not found: {self.path_to_X}")

        # mmap_mode removed; the entire array is loaded into memory
        self.X = np.load(self.path_to_X)
        
        if self.path_to_y:
            if not self.path_to_y.exists():
                raise FileNotFoundError(f"Label file not found: {self.path_to_y}")
            
            self.y = np.load(self.path_to_y)
            assert len(self.y) == len(self.X), f"Length mismatch: X ({len(self.X)}) vs y ({len(self.y)})"
        else:
            self.y = None

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> Union[Tuple[int, torch.Tensor, torch.Tensor], Tuple[int, torch.Tensor]]:
        past = torch.tensor(self.X[idx], dtype=torch.float32)

        if self.y is not None:
            future = torch.tensor(self.y[idx], dtype=torch.float32)
            # Return the index as the first element of the tuple
            return idx, past, future
        
        # Return the index alongside the past trajectory
        return idx, past

if __name__ == "__main__":
    path_to_X_train = Path("data/pos_train_X.npy")
    path_to_y_train = Path("data/pos_train_y.npy") 

    train_dataset = TrajectoryDataset(path_to_X=path_to_X_train, path_to_y=path_to_y_train)
    
    train_dataloader = DataLoader(
        train_dataset, 
        batch_size=64, 
        shuffle=True,      
        num_workers=2,
    )
    
    # Example of how to unpack the batch now that idx is included
    for batch_indices, past_batch, future_batch in train_dataloader:
        print(f"Batch indices: {batch_indices}")
        print(f"Past batch shape: {past_batch.shape}")
        break
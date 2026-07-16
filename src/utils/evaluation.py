import json
from pathlib import Path
from typing import Any, Dict, Union

import torch


class PredictionSaver:
    """
    A utility class to aggregate and save batch-wise trajectory predictions into a JSON file.
    """
    def __init__(self, filepath: Union[str, Path] = "predictions.json"):
        """
        Helper class to accumulate batch predictions and save them to a JSON file.
        """
        self.filepath = Path(filepath)
        self.results: Dict[int, Any] = {}

    def add_batch(self, batch_indices: torch.Tensor, predictions: torch.Tensor) -> None:
        """
        Converts tensors to Python lists and stores them by their original dataset index.
        """
        # Convert tensors to standard Python lists
        if isinstance(batch_indices, torch.Tensor):
            batch_indices = batch_indices.tolist()
        
        # Pull the tensor off the GPU (if applicable) and convert to nested lists
        preds_list = predictions.detach().cpu().tolist()

        # Map each index DIRECTLY to its corresponding prediction list
        for idx, pred in zip(batch_indices, preds_list):
            self.results[int(idx)] = pred

    def save(self) -> None:
        """
        Writes the accumulated dictionary to disk as a formatted JSON file.
        """
        # Ensure the directory exists before saving
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        
        # Consider removing indent=4 if the file size becomes too large
        with open(self.filepath, "w") as f:
            json.dump(self.results, f, indent=4)
            
        print(f"Successfully saved {len(self.results)} predictions to {self.filepath}")
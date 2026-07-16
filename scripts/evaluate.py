import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.utils.data_loading import TrajectoryDataset


def evaluate_predictions(predictions_path: str | Path):
    """
    Evaluates trajectory predictions against the ground truth dataset.
    """
    path_to_X_test, path_to_y_test = "data/pos_test_X.npy", "data/pos_test_y.npy"
    test_dataset = TrajectoryDataset(path_to_X=path_to_X_test, path_to_y=path_to_y_test)
    test_dataloader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    # Use the variable passed into the function
    path_to_json_results = Path(predictions_path)
    
    # Quick check to make sure the file actually exists before running the heavy loop
    if not path_to_json_results.exists():
        raise FileNotFoundError(f"Could not find predictions file at: {path_to_json_results}")

    with open(path_to_json_results, "r") as f:
        loaded_predictions = json.load(f)

    total_ade0 = 0.0
    total_minade3 = 0.0
    num_samples = 0

    print(f"Evaluating predictions from: {path_to_json_results}")

    for batch_indices, past_batch, future_batch in tqdm(test_dataloader, desc="Evaluating Trajectories"):
        for i, batch_index in enumerate(batch_indices):
            batch_index_str = str(int(batch_index))

            prediction = torch.tensor(loaded_predictions[batch_index_str], dtype=torch.float32)
            gt = future_batch[i].unsqueeze(0)

            assert prediction.shape[0] == 3
            assert prediction.shape[1] == 40
            assert prediction.shape[2] == 4

            # --- Calculate Distances ---
            dist_car1 = torch.norm(prediction[:, :, 0:2] - gt[:, :, 0:2], dim=-1)
            dist_car2 = torch.norm(prediction[:, :, 2:4] - gt[:, :, 2:4], dim=-1)

            mean_dist_per_step = (dist_car1 + dist_car2) / 2.0

            # --- Calculate Metrics ---
            ade_per_mode = mean_dist_per_step.mean(dim=1)

            ade0 = ade_per_mode[0].item()        # mode 0 must be the best-confidence prediction
            minade3 = ade_per_mode.min().item()  # best of all 3 modes

            total_ade0 += ade0
            total_minade3 += minade3
            num_samples += 1

    print("\n--- Evaluation Results ---")
    print(f"Total Samples: {num_samples}")
    print(f"ADE@0:   {total_ade0 / num_samples:.4f} meters")
    print(f"minADE3: {total_minade3 / num_samples:.4f} meters")

if __name__ == "__main__":
    # Set up argument parsing
    parser = argparse.ArgumentParser(description="Evaluate trajectory predictions.")
    
    # Add the predictions path argument with a default fallback
    parser.add_argument(
        "--preds", 
        type=str, 
        default="predictions/const_pos_predictions.json",
        help="Path to the JSON file containing the model predictions."
    )
    
    args = parser.parse_args()
    
    # Pass the argument to our function
    evaluate_predictions(predictions_path=args.preds)
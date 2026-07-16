from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.models.baseline import MLPBaseline
from src.utils.data_loading import TrajectoryDataset
from src.utils.evaluation import PredictionSaver


def main():
    # 1. Configuration & Setup
    path_to_X_test = Path("data/pos_test_X.npy")
    path_to_y_test = None  # No ground truth for the test set
    path_to_json_results = Path("predictions/mlp_predictions.json")
    batch_size = 64

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 2. Data Loading
    test_dataset = TrajectoryDataset(path_to_X=path_to_X_test, path_to_y=path_to_y_test)
    
    test_dataloader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
    )

    # 3. Model & Utility Initialization
    model = MLPBaseline().to(device)
    model.load_state_dict(torch.load("model_checkpoints/mlp_baseline.pth"))
    model.eval()  # Locks dropout/batchnorm layers (crucial for evaluation)

    prediction_saver = PredictionSaver(filepath=path_to_json_results)

    # 4. Inference Loop
    print("Starting inference...")
    
    # Disable gradient computation to save massive amounts of memory and time
    with torch.no_grad():
        # tqdm wraps the dataloader to give you a nice loading bar in the terminal
        for batch in tqdm(test_dataloader, desc="Predicting Trajectories"):
            
            # Safely unpack the batch depending on whether targets exist
            if len(batch) == 3:
                batch_indices, past_batch, _ = batch
            else:
                batch_indices, past_batch = batch

            # Move data to the same device as the model
            past_batch = past_batch.to(device)

            # Forward pass
            future_pred, _ = model(past_batch)
            
            # Accumulate results
            prediction_saver.add_batch(batch_indices=batch_indices, predictions=future_pred)

    # 5. Save to Disk
    prediction_saver.save()
    print("Inference complete!")

# This ensures the code only runs if the script is executed directly
if __name__ == "__main__":
    main()
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.models.baseline import MLPBaseline
from src.utils.data_loading import TrajectoryDataset


def min_ade_loss(predictions: torch.Tensor, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    Calculates a Winner-Takes-All (WTA) loss based on minimum Average Displacement Error (ADE).
    Only the predicted mode closest to the ground truth gets regression gradients.
    Also calculates CrossEntropy loss to boost the probability of the best mode.
    """
    # Expand targets to (batch_size, 1, future_len, 4) to match predictions shape
    targets_expanded = targets.unsqueeze(1)
    
    # L2 distance between predictions and targets per timestep
    distances = torch.norm(predictions - targets_expanded, dim=-1)  # (batch_size, num_modes, future_len)
    
    # Average Displacement Error (ADE) per mode
    ade = distances.mean(dim=-1)  # (batch_size, num_modes)
    
    # Find the mode with the minimum ADE
    _, best_mode_idx = ade.min(dim=-1)
    
    # Select the best mode for each sample in the batch
    batch_size = predictions.shape[0]
    best_preds = predictions[torch.arange(batch_size), best_mode_idx]  # (batch_size, future_len, 4)
    
    # Calculate MSE loss only for the best prediction
    reg_loss = nn.functional.mse_loss(best_preds, targets)
    
    # Calculate Classification loss to increase the probability of the best mode
    cls_loss = nn.functional.cross_entropy(logits, best_mode_idx)
    
    return reg_loss + cls_loss


def main():
    """
    Main function to execute the training loop for the MLP baseline model.
    It loads the dataset, initializes the model and optimizer, runs the training
    over a specified number of epochs, and saves the trained model checkpoints.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Configuration & Setup
    path_to_X_train = "data/pos_train_X.npy"
    path_to_y_train = "data/pos_train_y.npy"
    batch_size = 32
    epochs = 5000
    learning_rate = 1e-3

    # 2. Data Loading
    train_dataset = TrajectoryDataset(path_to_X=path_to_X_train, path_to_y=path_to_y_train)
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # 3. Model & Optimizer Initialization
    model = MLPBaseline(history_len=20, num_modes=3, future_len=40).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # 4. Training Loop
    model.train()
    for epoch in tqdm(range(epochs)):
        total_loss = 0.0
        
        for batch in train_dataloader:
            batch_indices, past_batch, future_batch = batch
            past_batch, future_batch = past_batch.to(device), future_batch.to(device)

            optimizer.zero_grad()
            predictions, logits = model(past_batch)
            loss = min_ade_loss(predictions, logits, future_batch)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
    print(f"Epoch {epoch+1} Average Loss: {total_loss / len(train_dataloader):.4f}")

    # 5. Save the trained model
    save_dir = Path("model_checkpoints")
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / "mlp_baseline.pth"
    torch.save(model.state_dict(), save_path)
    print(f"Training complete! Model saved to {save_path}")

if __name__ == "__main__":
    main()

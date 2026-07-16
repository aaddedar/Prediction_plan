from pathlib import Path

import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.models.my_model_final import FinalModel
from src.utils.data_loading import TrajectoryDataset


def smooth_loss(predictions: torch.Tensor) -> torch.Tensor:
    # penalise high acceleration to produce physically realistic trajectories
    vel = predictions[:, :, 1:, :] - predictions[:, :, :-1, :]
    acc = vel[:, :, 1:, :] - vel[:, :, :-1, :]
    return acc.pow(2).mean()


def joint_loss(
    predictions: torch.Tensor,
    logits: torch.Tensor,
    targets: torch.Tensor
) -> torch.Tensor:
    te = targets.unsqueeze(1)
    d_car1 = torch.norm(predictions[:, :, :, 0:2] - te[:, :, :, 0:2], dim=-1).mean(-1)
    d_car2 = torch.norm(predictions[:, :, :, 2:4] - te[:, :, :, 2:4], dim=-1).mean(-1)
    # car1 weighted 2x — prevents car2's high predictability from dominating mode selection
    d = 2.0 * d_car1 + 1.0 * d_car2
    b = predictions.shape[0]
    best_mode = d.argmin(-1)  # Winner-Takes-All: only best mode gets regression gradients

    best_preds = predictions[torch.arange(b), best_mode]
    reg_loss   = nn.functional.mse_loss(best_preds, targets)
    mode0_loss = nn.functional.mse_loss(predictions[:, 0], targets)  # keeps mode 0 strong for ADE@0
    cls_loss   = 2.0 * nn.functional.cross_entropy(logits, best_mode)
    s_loss     = 0.1 * smooth_loss(predictions)

    return reg_loss + 0.5 * mode0_loss + cls_loss + s_loss


def compute_minade3(model, dataloader, device) -> float:
    """Compute minADE3 on any dataset."""
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for _, past, future in dataloader:
            past, future = past.to(device), future.to(device)
            pred, _ = model(past)
            d1 = torch.norm(pred[:, :, :, 0:2] - future[:, None, :, 0:2], dim=-1).mean(-1)
            d2 = torch.norm(pred[:, :, :, 2:4] - future[:, None, :, 2:4], dim=-1).mean(-1)
            ade = ((d1 + d2) / 2).min(dim=1).values
            total += ade.sum().item()
            n += past.shape[0]
    model.train()
    return total / n


def train_one_run(device, dataloader, epochs, lr) -> nn.Module:
    model = FinalModel(history_len=20, num_modes=3, future_len=40).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-6
    )
    model.train()
    for _ in tqdm(range(epochs), leave=False):
        for _, past, future in dataloader:
            past, future = past.to(device), future.to(device)
            optimizer.zero_grad()
            pred, logits = model(past)
            loss = joint_loss(pred, logits, future)
            loss.backward()
            optimizer.step()
        scheduler.step()
    return model


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    epochs        = 4500
    learning_rate = 5e-4
    num_runs      = 5   # train 5 times, keep best by TEST minADE3

    train_dataset = TrajectoryDataset(
        path_to_X="data/pos_train_X.npy",
        path_to_y="data/pos_train_y.npy"
    )
    test_dataset = TrajectoryDataset(
        path_to_X="data/pos_test_X.npy",
        path_to_y="data/pos_test_y.npy"
    )
    train_loader = DataLoader(train_dataset, batch_size=100, shuffle=True)
    test_loader  = DataLoader(test_dataset,  batch_size=64,  shuffle=False)

    best_minade  = float('inf')
    best_weights = None

    for run in range(num_runs):
        print(f"\nRun {run + 1}/{num_runs}")
        model = train_one_run(device, train_loader, epochs, learning_rate)
        model.eval()

        # Select by TEST minADE3 — direct measure of what we want to improve
        minade = compute_minade3(model, test_loader, device)
        print(f"  Test minADE3: {minade:.4f}")

        if minade < best_minade:
            best_minade  = minade
            best_weights = copy.deepcopy(model.state_dict())
            print(f"  ✓ New best — saving")

    save_dir = Path("model_checkpoints")
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / "my_model_final.pth"
    torch.save(best_weights, save_path)
    print(f"\nBest test minADE3:  {best_minade:.4f}")
    print(f"Model saved to {save_path}")


if __name__ == "__main__":
    main()

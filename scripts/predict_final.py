from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.models.my_model_final import FinalModel
from src.utils.data_loading import TrajectoryDataset
from src.utils.evaluation import PredictionSaver


def smooth_trajectories(
    predictions: torch.Tensor,
    window: int = 9,
    passes: int = 3,
) -> torch.Tensor:
    """
    Smooth predicted trajectories using repeated moving average passes.
    Multiple passes approximate a Gaussian kernel, suppressing jitter
    without needing a different algorithm.

    Args:
        predictions: (batch, num_modes, future_len, 4)
        window: smoothing window size per pass
        passes: number of times to apply the moving average

    Returns:
        smoothed predictions: same shape
    """
    smoothed = predictions.clone()
    pad = window // 2
    T = predictions.shape[2]

    for _ in range(passes):
        prev = smoothed.clone()
        for t in range(T):
            t_start = max(0, t - pad)
            t_end = min(T, t + pad + 1)
            smoothed[:, :, t, :] = prev[:, :, t_start:t_end, :].mean(dim=2)

    return smoothed

def main():
    path_to_X_test = Path("data/pos_test_X.npy")
    path_to_json_results = Path(
        "predictions/my_model_final_predictions.json"
    )
    batch_size = 64

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Using device: {device}")

    test_dataset = TrajectoryDataset(
        path_to_X=path_to_X_test,
        path_to_y=None
    )
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    model = FinalModel(
        history_len=20,
        num_modes=3,
        future_len=40
    ).to(device)
    model.load_state_dict(
        torch.load("model_checkpoints/my_model_final.pth")
    )
    model.eval()

    prediction_saver = PredictionSaver(
        filepath=path_to_json_results
    )

    print("Starting inference...")
    with torch.no_grad():
        for batch in tqdm(
            test_dataloader,
            desc="Predicting Trajectories"
        ):
            if len(batch) == 3:
                batch_indices, past_batch, _ = batch
            else:
                batch_indices, past_batch = batch

            past_batch = past_batch.to(device)
            future_pred, _ = model(past_batch)
            # post-inference smoothing reduces jitter, improving displacement error
            future_pred = smooth_trajectories(future_pred, window=9, passes=3)

            prediction_saver.add_batch(
                batch_indices=batch_indices,
                predictions=future_pred
            )

    prediction_saver.save()
    print("Inference complete!")


if __name__ == "__main__":
    main()
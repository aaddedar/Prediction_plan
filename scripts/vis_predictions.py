import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

# Adjust this import to match your project structure
from src.utils.data_loading import TrajectoryDataset


def save_scene_plot(past: np.ndarray, gt: np.ndarray, preds: np.ndarray, scene_idx: str, save_path: Path):
    """
    Generates and saves a visualization of a single traffic scene to disk.
    
    Args:
        past: Numpy array of past trajectory coordinates.
        gt: Numpy array of ground truth future trajectory coordinates.
        preds: Numpy array of predicted future trajectory coordinates for all modes.
        scene_idx: String identifier for the current scene.
        save_path: Path object specifying where the PNG image should be saved.
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # ------------------- CAR 1 (Blue Theme) -------------------
    ax.plot(past[:, 0], past[:, 1], color='darkblue', marker='o', markersize=4, 
            linewidth=2, label='Car 1: Past')
    ax.plot(gt[:, 0], gt[:, 1], color='dodgerblue', marker='*', markersize=6, 
            linewidth=2, label='Car 1: Ground Truth')
    
    car1_colors = ['cyan', 'dodgerblue', 'deepskyblue']
    car1_labels = ['Car 1: Mode 0 (best)', 'Car 1: Mode 1', 'Car 1: Mode 2']
    num_modes = preds.shape[0]
    for m in range(num_modes):
        ax.plot(preds[m, :, 0], preds[m, :, 1],
                color=car1_colors[m], linestyle='--',
                marker='.', alpha=0.8, linewidth=2,
                label=car1_labels[m])

    # ------------------- CAR 2 (Red Theme) -------------------
    ax.plot(past[:, 2], past[:, 3], color='darkred', marker='o', markersize=4, 
            linewidth=2, label='Car 2: Past')
    ax.plot(gt[:, 2], gt[:, 3], color='red', marker='*', markersize=6, 
            linewidth=2, label='Car 2: Ground Truth')
    
    car2_colors = ['orange', 'darkorange', 'gold']
    car2_labels = ['Car 2: Mode 0 (best)', 'Car 2: Mode 1', 'Car 2: Mode 2']
    for m in range(num_modes):
        ax.plot(preds[m, :, 2], preds[m, :, 3],
                color=car2_colors[m], linestyle='--',
                marker='.', alpha=0.8, linewidth=2,
                label=car2_labels[m])

    # ------------------- Plot Formatting -------------------
    ax.set_title(f"Scene Index: {scene_idx}", fontsize=14, pad=15)
    ax.set_xlabel("X Coordinate (meters)")
    ax.set_ylabel("Y Coordinate (meters)")
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(loc='best')
    
    plt.tight_layout()
    
    # Save the figure
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    
    # CRITICAL: Close the figure to free up RAM!
    plt.close(fig)

def main():
    """
    Main script entry point for visualizing trajectory predictions.
    Parses command line arguments, loads the predictions JSON file and the
    test dataset, and generates plot images for each scene up to a specified limit.
    """
    parser = argparse.ArgumentParser(description="Generate PNG plots for trajectory predictions.")
    parser.add_argument("--preds", type=str, default="predictions/const_pos_predictions.json", 
                        help="Path to the JSON file containing predictions.")
    parser.add_argument("--out_dir", type=str, default="visu/const_pos", 
                        help="Directory where the PNG files will be saved.")
    parser.add_argument("--limit", type=int, default=10,
                        help="Maximum number of plots to generate (useful for quick tests).")
    args = parser.parse_args()

    # 1. Setup paths and directories
    preds_path = Path(args.preds)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not preds_path.exists():
        raise FileNotFoundError(f"Predictions file not found: {preds_path}")

    # 2. Load JSON predictions
    print(f"Loading predictions from {preds_path}...")
    with open(preds_path, "r") as f:
        loaded_predictions = json.load(f)

    # 3. Load Dataset
    path_to_X_test, path_to_y_test = "data/pos_test_X.npy", "data/pos_test_y.npy"
    test_dataset = TrajectoryDataset(path_to_X=path_to_X_test, path_to_y=path_to_y_test)
    test_dataloader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    print(f"Saving plots to {out_dir}...")
    plots_generated = 0

    # 4. Iteration Loop
    for batch_indices, past_batch, future_batch in tqdm(test_dataloader, desc="Generating Plots"):
        
        # Convert tensors to numpy arrays once per batch for faster plotting
        past_batch_np = past_batch.numpy()
        future_batch_np = future_batch.numpy()

        for i, batch_index in enumerate(batch_indices):
            
            # Stop if we hit the user-defined limit
            if args.limit is not None and plots_generated >= args.limit:
                print(f"\nReached limit of {args.limit} plots. Stopping early.")
                return

            scene_idx = str(int(batch_index))
            
            # Extract data for this specific scene
            past = past_batch_np[i]
            gt = future_batch_np[i]
            preds = np.array(loaded_predictions[scene_idx])

            # Define filename and save
            save_path = out_dir / f"scene_{scene_idx.zfill(5)}.png"
            save_scene_plot(past, gt, preds, scene_idx, save_path)
            
            plots_generated += 1

    print(f"\nSuccessfully generated {plots_generated} plots in {out_dir}/")

if __name__ == "__main__":
    main()
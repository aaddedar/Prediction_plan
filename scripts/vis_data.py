import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

# Adjust this import to match your project structure
from src.utils.data_loading import TrajectoryDataset


def save_scene_plot(past: np.ndarray, gt: np.ndarray, scene_idx: str, save_path: Path):
    """
    Generates and saves a visualization of the past and ground-truth future.
    
    Args:
        past: Numpy array of past trajectory coordinates.
        gt: Numpy array of ground truth future trajectory coordinates.
        scene_idx: String identifier for the current scene.
        save_path: Path object specifying where the PNG image should be saved.
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # ------------------- CAR 1 (Blue Theme) -------------------
    ax.plot(past[:, 0], past[:, 1], color='darkblue', marker='o', markersize=4, 
            linewidth=2, label='Car 1: Past')
    ax.plot(gt[:, 0], gt[:, 1], color='dodgerblue', marker='*', markersize=6, 
            linewidth=2, label='Car 1: Ground Truth')

    # ------------------- CAR 2 (Red Theme) -------------------
    ax.plot(past[:, 2], past[:, 3], color='darkred', marker='o', markersize=4, 
            linewidth=2, label='Car 2: Past')
    ax.plot(gt[:, 2], gt[:, 3], color='red', marker='*', markersize=6, 
            linewidth=2, label='Car 2: Ground Truth')

    # ------------------- Plot Formatting -------------------
    ax.set_title(f"Ground Truth Scene Index: {scene_idx}", fontsize=14, pad=15)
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
    Main script entry point for visualizing ground truth data.
    Parses command line arguments, loads the test dataset, and generates
    plot images for the past and ground truth trajectories of each scene.
    """
    parser = argparse.ArgumentParser(description="Generate PNG plots for ground truth trajectories.")
    parser.add_argument("--out_dir", type=str, default="visu/ground_truth", 
                        help="Directory where the PNG files will be saved.")
    parser.add_argument("--limit", type=int, default=None, 
                        help="Maximum number of plots to generate (useful for quick tests).")
    args = parser.parse_args()

    # 1. Setup paths and directories
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 2. Load Dataset
    path_to_X_test, path_to_y_test = "data/pos_test_X.npy", "data/pos_test_y.npy"
    test_dataset = TrajectoryDataset(path_to_X=path_to_X_test, path_to_y=path_to_y_test)
    test_dataloader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    print(f"Saving plots to {out_dir}...")
    plots_generated = 0

    # 3. Iteration Loop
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
            
            # Extract data for this specific scene (no predictions needed here)
            past = past_batch_np[i]
            gt = future_batch_np[i]

            # Define filename and save
            save_path = out_dir / f"scene_{scene_idx.zfill(5)}.png"
            save_scene_plot(past, gt, scene_idx, save_path)
            
            plots_generated += 1

    print(f"\nSuccessfully generated {plots_generated} plots in {out_dir}/")

if __name__ == "__main__":
    main()
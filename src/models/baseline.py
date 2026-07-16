from typing import Tuple

import torch
import torch.nn as nn


class ConstantPosition(nn.Module):
    """
    A baseline model that predicts the future trajectory by assuming the agents
    will remain stationary at their last observed positions.
    """
    def __init__(self, num_modes: int = 3, future_len: int = 40):
        """
        Args:
            num_modes: Number of trajectory hypotheses to output.
            future_len: Number of future timesteps to predict (e.g., 40 for 4 seconds at dt=0.1s).
        """
        super().__init__()
        self.num_modes = num_modes
        self.future_len = future_len

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (batch_size, history_len, 4)
               history_len is typically 20. The last dim is (x1, y1, x2, y2).
               t=0 is at idx 0, and the last observed timestep is at idx -1.
               
        Returns:
            Tensor of shape (batch_size, num_modes, future_len, 4)
        """
        # 1. Extract the last observed position for the entire batch
        # x[:, -1, :] grabs the 19th index (the last timestep) across all batches
        # Shape goes from (batch_size, 20, 4) -> (batch_size, 4)
        last_position = x[:, -1, :]
        
        # 2. Add empty dimensions for num_modes and future_len so we can broadcast
        # Shape goes from (batch_size, 4) -> (batch_size, 1, 1, 4)
        last_position = last_position.unsqueeze(1).unsqueeze(2)
        
        # 3. Expand the tensor to the target future shape
        # We use -1 for dimensions we want to leave alone (batch_size and feature dim)
        # Shape becomes: (batch_size, num_modes, future_len, 4)
        predictions = last_position.expand(-1, self.num_modes, self.future_len, -1)
        return predictions

class ConstantVelocity(nn.Module):
    """
    A baseline model that predicts the future trajectory by assuming the agents
    will continue moving at a constant velocity derived from their last two observed positions.
    """
    def __init__(self, num_modes: int = 3, future_len: int = 40):
        """
        Args:
            num_modes: Number of trajectory hypotheses to output.
            future_len: Number of future timesteps to predict.
        """
        super().__init__()
        self.num_modes = num_modes
        self.future_len = future_len

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (batch_size, history_len, 4)
               The last dim is (x1, y1, x2, y2).
               
        Returns:
            Tensor of shape (batch_size, num_modes, future_len, 4)
        """
        # 1. Grab the last two observed positions to calculate current velocity
        pos_last = x[:, -1, :]  # Shape: (batch_size, 4)
        pos_prev = x[:, -2, :]  # Shape: (batch_size, 4)
        
        # Velocity is simply the displacement between the last two timesteps
        velocity = pos_last - pos_prev  # Shape: (batch_size, 4)
        
        # 2. Create an array of future time multipliers: [1, 2, 3, ..., future_len]
        # device=x.device ensures this tensor stays on the same hardware (CPU/GPU) as the input
        steps = torch.arange(1, self.future_len + 1, device=x.device, dtype=torch.float32)
        
        # 3. Reshape tensors so PyTorch can broadcast the multiplication
        pos_last = pos_last.unsqueeze(1)    # (batch_size, 1, 4)
        velocity = velocity.unsqueeze(1)    # (batch_size, 1, 4)
        steps = steps.view(1, -1, 1)        # (1, future_len, 1)
        
        # 4. Calculate future trajectory using basic kinematics: position = initial_position + (velocity * time)
        # Broadcasting automatically expands the shapes to (batch_size, future_len, 4)
        future_traj = pos_last + (velocity * steps)
        
        # 5. Add the num_modes dimension and expand
        # Shape goes from (batch_size, future_len, 4) -> (batch_size, num_modes, future_len, 4)
        predictions = future_traj.unsqueeze(1).expand(-1, self.num_modes, -1, -1)
        
        return predictions

class MLPBaseline(nn.Module):
    """
    A Multi-Layer Perceptron (MLP) baseline model for trajectory prediction.
    It uses a shared feature extractor and two separate linear heads to predict 
    trajectory offsets and mode confidence probabilities.
    """
    def __init__(self, history_len: int = 20, num_modes: int = 3, future_len: int = 40):
        """
        Args:
            history_len: Number of past timesteps.
            num_modes: Number of trajectory hypotheses to output.
            future_len: Number of future timesteps to predict.
        """
        super().__init__()
        self.history_len = history_len
        self.num_modes = num_modes
        self.future_len = future_len
        
        in_features = history_len * 4
        out_features = num_modes * future_len * 4
        
        # Shared feature extractor with increased capacity to reduce noise
        self.feature_extractor = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # Output 1: Trajectory Regression Head
        self.reg_head = nn.Linear(256, out_features)
        
        # Output 2: Mode Classification Head (Probabilities)
        self.cls_head = nn.Linear(256, num_modes)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass of the MLP Baseline.
        
        Args:
            x: Tensor of shape (batch_size, history_len, 4) representing past trajectories.
               
        Returns:
            predictions: Tensor of shape (batch_size, num_modes, future_len, 4) containing
                         predicted absolute future coordinates.
            logits: Tensor of shape (batch_size, num_modes) containing confidence logits
                    for each predicted mode.
        """
        batch_size = x.shape[0]
        
        # 1. Extract the last observed position to act as an anchor
        last_pos = x[:, -1:, :]  # Shape: (batch_size, 1, 4)
        
        # 2. Make the input trajectory relative to the last position (Translation Invariance)
        x_rel = x - last_pos
        
        x_flat = x_rel.view(batch_size, -1)
        features = self.feature_extractor(x_flat)
        
        # 3. The model predicts *offsets*, so we add the anchor back to get absolute coordinates
        out_reg = self.reg_head(features)
        offsets = out_reg.view(batch_size, self.num_modes, self.future_len, 4)
        predictions = last_pos.unsqueeze(1) + offsets
        
        # 4. Predict mode probabilities (logits)
        logits = self.cls_head(features)
        
        return predictions, logits
from typing import Tuple
import torch
import torch.nn as nn


class FinalModel(nn.Module):
    """
    Physics-informed trajectory prediction.

    Same 3-stage architecture with one key change:
    - Encoder input is augmented with explicit physics features:
      heading, speed, and yaw-rate for each car (6 scalars total)
    - These are appended to the relative-position history before encoding
    - The model can use or ignore them — no constraint is forced

    This is safer than a bicycle model decoder: the model learns
    which physics features to trust vs correct, rather than being
    forced to predict circular arcs.

    Input:  (batch, 20, 4) = [x1, y1, x2, y2]
    Output: (batch, 3, 40, 4) sorted by confidence
    """
    def __init__(
        self,
        history_len: int = 20,
        num_modes: int = 3,
        future_len: int = 40
    ):
        super().__init__()
        self.history_len = history_len
        self.num_modes = num_modes
        self.future_len = future_len

        # 80 relative positions + 3 physics scalars:
        # (cos_heading, sin_heading, speed)
        encoder_in = history_len * 4 + 3

        self.car1_encoder = nn.Sequential(
            nn.Linear(encoder_in, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
        )

        self.car2_encoder = nn.Sequential(
            nn.Linear(encoder_in, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
        )

        self.interaction = nn.Sequential(
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
        )

        self.joint_heads = nn.ModuleList([
            nn.Linear(128, future_len * 4)
            for _ in range(num_modes)
        ])

        self.cls_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_modes)
        )

    def _physics_features(
        self, hist: torch.Tensor
    ) -> torch.Tensor:
        """
        Extract 3 physics scalars from position history:
        (cos_heading, sin_heading, speed)

        Args:
            hist: (batch, history_len, 2)

        Returns:
            feats: (batch, 3)
        """
        vel = hist[:, -4:, :] - hist[:, -5:-1, :]   # (batch, 4, 2)
        avg_vel = vel[:, -3:, :].mean(dim=1)          # (batch, 2)

        speed = torch.norm(avg_vel, dim=-1, keepdim=True).clamp(min=1e-6)
        direction = avg_vel / speed                    # unit vector (cos, sin)

        return torch.cat([direction, speed], dim=-1)   # (batch, 3)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, history_len, 4) = [x1, y1, x2, y2]

        Returns:
            predictions: (batch, num_modes, future_len, 4) sorted by confidence
            logits:      (batch, num_modes)
        """
        batch_size = x.shape[0]

        car1_hist = x[:, :, 0:2]
        car2_hist = x[:, :, 2:4]

        car1_last = car1_hist[:, -1:, :]
        car2_last = car2_hist[:, -1:, :]

        # Relative positions (same as original)
        car1_rel = (car1_hist - car1_last).reshape(batch_size, -1)
        car2_rel_to_car1 = (car2_hist - car1_last).reshape(batch_size, -1)
        car2_rel = (car2_hist - car2_last).reshape(batch_size, -1)
        car1_rel_to_car2 = (car1_hist - car2_last).reshape(batch_size, -1)

        # Physics features: heading direction + speed
        phys1 = self._physics_features(car1_hist)  # (batch, 3)
        phys2 = self._physics_features(car2_hist)

        # Car 1 encoder: relative history (80) + physics (3) = 83
        feat1 = self.car1_encoder(
            torch.cat([car1_rel, car2_rel_to_car1, phys1], dim=-1)
        )
        # Car 2 encoder: relative history (80) + physics (3) = 83
        feat2 = self.car2_encoder(
            torch.cat([car2_rel, car1_rel_to_car2, phys2], dim=-1)
        )

        scene_feat = self.interaction(
            torch.cat([feat1, feat2], dim=-1)
        )

        modes = []
        for head in self.joint_heads:
            out = head(scene_feat).view(batch_size, self.future_len, 4)
            # add last observed position back — model predicts offsets, not absolute coords
            pred = torch.cat([
                car1_last + out[:, :, :2],
                car2_last + out[:, :, 2:]
            ], dim=-1)
            modes.append(pred)

        predictions = torch.stack(modes, dim=1)

        logits = self.cls_head(scene_feat)

        if not self.training:
            # sort modes by confidence so mode 0 is always the best prediction (required for ADE@0)
            probs = torch.softmax(logits, dim=-1)
            sorted_indices = torch.argsort(probs, dim=-1, descending=True)
            logits = torch.gather(logits, 1, sorted_indices)
            sorted_indices = (
                sorted_indices
                .unsqueeze(-1)
                .unsqueeze(-1)
                .expand_as(predictions)
            )
            predictions = torch.gather(predictions, 1, sorted_indices)

        return predictions, logits

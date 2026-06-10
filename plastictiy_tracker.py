import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional

class PlasticityTracker:
    """
    Tracks plasticity metrics: s-Rank and Feature Norm.
    
    Metrics:
    - s-Rank (Stable Rank): Measure of the effective rank of the feature matrix.
      s-Rank = sum_j I(sigma_j > tau), where sigma_j are singular values.
      Higher is better (more diverse features).
      
    - Feature Norm (L2): Average L2 norm of feature vectors.
      Norm = 1/N * sum_i ||F_i||_2
      Stable values are preferred; exploding values indicate instability.
    """
    
    def __init__(self, s_rank_threshold: float = 1e-3):
        """
        Args:
            s_rank_threshold: Threshold tau for singular values in s-Rank calculation.
                              Singular values > tau are counted.
        """
        self.s_rank_threshold = s_rank_threshold

    @torch.inference_mode()
    def compute_metrics(self, critic: nn.Module, obs: torch.Tensor, actions: torch.Tensor) -> Dict[str, float]:
        """
        Compute plasticity metrics for the Critic network using a batch of data.
        
        Args:
            critic: The Critic network instance.
            obs: Observation tensor [batch_size, obs_dim].
            actions: Action tensor [batch_size, action_dim].
            
        Returns:
            Dictionary containing 'feature_norm' and 's_rank' for qnet1 and qnet2.
        """
        # Get embeddings (features) from the critic
        # Note: Your Critic class already has a get_embeddings method
        emb1, emb2 = critic.get_embeddings(obs, actions)
        
        metrics = {}
        
        # --- Compute metrics for Q-Net 1 ---
        metrics.update(self._compute_single_network_metrics(emb1, "q1"))
        
        # --- Compute metrics for Q-Net 2 ---
        metrics.update(self._compute_single_network_metrics(emb2, "q2"))
        
        return metrics

    def _compute_single_network_metrics(self, features: torch.Tensor, prefix: str) -> Dict[str, float]:
        """
        Helper to compute metrics for a single feature matrix.
        
        Args:
            features: Feature matrix [batch_size, hidden_dim].
            prefix: Prefix for metric keys (e.g., "q1").
        """
        # 1. Feature Norm: Average L2 norm over the batch
        # shape: [batch_size] -> scalar
        norms = torch.norm(features, p=2, dim=1)
        feature_norm = norms.mean().item()
        
        # 2. s-Rank (Stable Rank / Effective Rank variant)
        # SVD singular values calculation
        # Note: torch.linalg.svdvals is efficient as it doesn't compute vectors
        try:
            singular_values = torch.linalg.svdvals(features)
            # Count singular values greater than threshold
            s_rank = (singular_values > self.s_rank_threshold).sum().float().item()
        except RuntimeError as e:
            # Fallback for potential SVD convergence errors
            print(f"Warning: SVD failed for {prefix}, setting s-rank to 0. Error: {e}")
            s_rank = 0.0

        return {
            f"plasticity/{prefix}_feature_norm": feature_norm,
            f"plasticity/{prefix}_s_rank": s_rank
        }

    def get_wandb_logs(self, critic: nn.Module, obs: torch.Tensor, actions: torch.Tensor) -> Dict[str, float]:
        """
        Convenience wrapper to get logs directly for WandB.
        """
        return self.compute_metrics(critic, obs, actions)
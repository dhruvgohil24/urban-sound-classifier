"""
Advanced Loss Functions for Audio Classification

Includes:
- Focal Loss for class imbalance
- Label Smoothing Cross Entropy
- Class-balanced loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.
    
    Reference: "Focal Loss for Dense Object Detection" (Lin et al., 2017)
    
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """
    
    def __init__(
        self,
        alpha: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
        reduction: str = 'mean'
    ):
        """
        Initialize Focal Loss.
        
        Args:
            alpha: Class weights (None = equal weights)
            gamma: Focusing parameter (higher = more focus on hard examples)
            reduction: Reduction method ('mean', 'sum', 'none')
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            inputs: Model predictions (batch, num_classes)
            targets: Ground truth labels (batch,)
            
        Returns:
            Loss value
        """
        # Compute cross entropy
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        
        # Get probabilities
        p = torch.exp(-ce_loss)
        
        # Compute focal loss
        focal_loss = (1 - p) ** self.gamma * ce_loss
        
        # Apply class weights
        if self.alpha is not None:
            if self.alpha.device != inputs.device:
                self.alpha = self.alpha.to(inputs.device)
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_loss
        
        # Reduction
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class LabelSmoothingCrossEntropy(nn.Module):
    """
    Cross Entropy with Label Smoothing.
    
    Prevents overconfident predictions and improves generalization.
    """
    
    def __init__(
        self,
        epsilon: float = 0.1,
        reduction: str = 'mean'
    ):
        """
        Initialize Label Smoothing CE.
        
        Args:
            epsilon: Smoothing parameter (0 = no smoothing)
            reduction: Reduction method
        """
        super().__init__()
        self.epsilon = epsilon
        self.reduction = reduction
    
    def forward(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            inputs: Model predictions (batch, num_classes)
            targets: Ground truth labels (batch,)
            
        Returns:
            Loss value
        """
        num_classes = inputs.size(-1)
        log_probs = F.log_softmax(inputs, dim=-1)
        
        # Create smoothed labels
        with torch.no_grad():
            true_dist = torch.zeros_like(log_probs)
            true_dist.fill_(self.epsilon / (num_classes - 1))
            true_dist.scatter_(1, targets.unsqueeze(1), 1.0 - self.epsilon)
        
        loss = -torch.sum(true_dist * log_probs, dim=-1)
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class MixupLoss(nn.Module):
    """
    Loss function for mixup-augmented training.
    """
    
    def __init__(self, base_criterion: nn.Module):
        """
        Initialize Mixup Loss.
        
        Args:
            base_criterion: Base loss function (e.g., CrossEntropyLoss)
        """
        super().__init__()
        self.base_criterion = base_criterion
    
    def forward(
        self,
        inputs: torch.Tensor,
        targets_a: torch.Tensor,
        targets_b: torch.Tensor,
        lam: float
    ) -> torch.Tensor:
        """
        Forward pass for mixup.
        
        Args:
            inputs: Model predictions
            targets_a: First set of targets
            targets_b: Second set of targets
            lam: Mixing coefficient
            
        Returns:
            Mixed loss
        """
        return lam * self.base_criterion(inputs, targets_a) + \
               (1 - lam) * self.base_criterion(inputs, targets_b)


def get_loss_function(
    loss_type: str,
    num_classes: int,
    class_weights: Optional[torch.Tensor] = None,
    focal_gamma: float = 2.0,
    label_smoothing: float = 0.1
) -> nn.Module:
    """
    Factory function to create loss function.
    
    Args:
        loss_type: Type of loss ('focal', 'cross_entropy', 'label_smoothing')
        num_classes: Number of classes
        class_weights: Class weights for imbalanced data
        focal_gamma: Gamma parameter for focal loss
        label_smoothing: Epsilon for label smoothing
        
    Returns:
        Loss function module
    """
    if loss_type == 'focal':
        if class_weights is not None:
            alpha = class_weights
        else:
            alpha = torch.ones(num_classes)
        return FocalLoss(alpha=alpha, gamma=focal_gamma)
    
    elif loss_type == 'label_smoothing':
        return LabelSmoothingCrossEntropy(epsilon=label_smoothing)
    
    elif loss_type == 'cross_entropy':
        return nn.CrossEntropyLoss(weight=class_weights)
    
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


if __name__ == "__main__":
    # Test loss functions
    batch_size = 32
    num_classes = 8
    
    # Dummy data
    logits = torch.randn(batch_size, num_classes)
    targets = torch.randint(0, num_classes, (batch_size,))
    
    # Test Focal Loss
    focal_loss = FocalLoss(gamma=2.0)
    loss_value = focal_loss(logits, targets)
    print(f"Focal Loss: {loss_value.item():.4f}")
    
    # Test Label Smoothing
    ls_loss = LabelSmoothingCrossEntropy(epsilon=0.1)
    loss_value = ls_loss(logits, targets)
    print(f"Label Smoothing Loss: {loss_value.item():.4f}")
    
    print("\nLoss functions initialized successfully!")

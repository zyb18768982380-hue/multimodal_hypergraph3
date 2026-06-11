#!/usr/bin/env python3
"""
Robust loss functions for handling noisy labels and class imbalance.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GeneralizedCrossEntropy(nn.Module):
    """
    Generalized Cross Entropy (GCE) Loss
    
    Paper: "Generalized Cross Entropy Loss for Training Deep Neural Networks 
            with Noisy Labels" (NeurIPS 2018)
    
    GCE is robust to label noise by using Box-Cox transformation.
    When q=0, GCE becomes MAE; when q=1, GCE becomes CE.
    Typical value: q=0.7
    """
    def __init__(self, q: float = 0.7, reduction: str = 'mean'):
        super().__init__()
        self.q = q
        self.reduction = reduction
    
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=-1)
        probs = torch.clamp(probs, min=1e-7, max=1.0)
        
        target_probs = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        
        if self.q == 0:
            loss = 1 - target_probs
        else:
            loss = (1 - target_probs ** self.q) / self.q
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class SymmetricCrossEntropy(nn.Module):
    """
    Symmetric Cross Entropy (SCE) Loss
    
    Paper: "Symmetric Cross Entropy for Robust Learning with Noisy Labels" (ICCV 2019)
    
    SCE = alpha * CE + beta * RCE
    where RCE (Reverse Cross Entropy) = -sum(y_pred * log(y_true))
    """
    def __init__(self, alpha: float = 0.1, beta: float = 1.0, num_classes: int = 3):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.num_classes = num_classes
    
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=-1)
        probs = torch.clamp(probs, min=1e-7, max=1.0)
        
        ce = F.cross_entropy(logits, targets, reduction='none')
        
        targets_one_hot = F.one_hot(targets, num_classes=self.num_classes).float()
        rce = -torch.sum(probs * torch.log(targets_one_hot + 1e-7), dim=1)
        
        loss = self.alpha * ce + self.beta * rce
        return loss.mean()


class FocalLoss(nn.Module):
    """
    Focal Loss
    
    Paper: "Focal Loss for Dense Object Detection" (ICCV 2017)
    
    Focal Loss down-weights easy examples and focuses on hard examples.
    FL = -alpha * (1 - p_t)^gamma * log(p_t)
    """
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = 'mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=-1)
        target_probs = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        
        focal_weight = (1 - target_probs) ** self.gamma
        ce_loss = F.cross_entropy(logits, targets, reduction='none')
        
        loss = self.alpha * focal_weight * ce_loss
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class LogitAdjustedLoss(nn.Module):
    """
    Logit-Adjusted Loss for long-tailed recognition
    
    Paper: "Long-tail Learning via Logit Adjustment" (ICLR 2021)
    """
    def __init__(self, priors: torch.Tensor, tau: float = 1.0):
        super().__init__()
        self.register_buffer('logit_adjustments', tau * torch.log(priors + 1e-12))
        
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        adjusted_logits = logits + self.logit_adjustments.to(logits.device)
        return F.cross_entropy(adjusted_logits, targets)


class ConflictAwareLoss(nn.Module):
    """
    Conflict-Aware Loss: reweight samples based on text-image conflict
    
    High conflict samples get lower weights during training.
    """
    def __init__(self, base_loss: nn.Module, min_weight: float = 0.2):
        super().__init__()
        self.base_loss = base_loss
        self.min_weight = min_weight
    
    def forward(self, logits: torch.Tensor, targets: torch.Tensor, conflict_scores: torch.Tensor) -> torch.Tensor:
        if hasattr(self.base_loss, 'reduction'):
            original_reduction = self.base_loss.reduction
            self.base_loss.reduction = 'none'
        
        loss = self.base_loss(logits, targets)
        
        if hasattr(self.base_loss, 'reduction'):
            self.base_loss.reduction = original_reduction
        
        weights = torch.clamp(1.0 - conflict_scores, min=self.min_weight, max=1.0)
        weighted_loss = loss * weights
        
        return weighted_loss.mean()


def build_loss_function(loss_type: str, **kwargs):
    """
    Build loss function based on type
    
    Args:
        loss_type: one of ['ce', 'gce', 'sce', 'focal', 'logit_adjusted', 'conflict_aware']
        **kwargs: additional arguments for specific loss functions
    """
    if loss_type == 'ce':
        return nn.CrossEntropyLoss()
    elif loss_type == 'gce':
        q = kwargs.get('q', 0.7)
        return GeneralizedCrossEntropy(q=q)
    elif loss_type == 'sce':
        alpha = kwargs.get('alpha', 0.1)
        beta = kwargs.get('beta', 1.0)
        num_classes = kwargs.get('num_classes', 3)
        return SymmetricCrossEntropy(alpha=alpha, beta=beta, num_classes=num_classes)
    elif loss_type == 'focal':
        alpha = kwargs.get('alpha', 0.25)
        gamma = kwargs.get('gamma', 2.0)
        return FocalLoss(alpha=alpha, gamma=gamma)
    elif loss_type == 'logit_adjusted':
        priors = kwargs.get('priors')
        tau = kwargs.get('tau', 1.0)
        if priors is None:
            raise ValueError("priors must be provided for logit_adjusted loss")
        return LogitAdjustedLoss(priors=priors, tau=tau)
    elif loss_type == 'conflict_aware':
        base_loss = kwargs.get('base_loss')
        min_weight = kwargs.get('min_weight', 0.2)
        if base_loss is None:
            raise ValueError("base_loss must be provided for conflict_aware loss")
        return ConflictAwareLoss(base_loss=base_loss, min_weight=min_weight)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")

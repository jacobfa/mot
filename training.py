"""
Training utilities for Mixture of Thoughts framework.
Implements multi-objective training with various regularization losses.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
import wandb


class GumbelSoftmax:
    """Gumbel-Softmax for differentiable top-k selection."""
    
    @staticmethod
    def sample_gumbel(shape: Tuple, device: torch.device, eps: float = 1e-20) -> torch.Tensor:
        """Sample from Gumbel(0, 1) distribution."""
        U = torch.rand(shape, device=device)
        return -torch.log(-torch.log(U + eps) + eps)
    
    @staticmethod
    def gumbel_softmax_sample(logits: torch.Tensor, temperature: float) -> torch.Tensor:
        """Sample from Gumbel-Softmax distribution."""
        gumbel_noise = GumbelSoftmax.sample_gumbel(logits.size(), logits.device)
        y = logits + gumbel_noise
        return F.softmax(y / temperature, dim=-1)
    
    @staticmethod
    def differentiable_topk(
        logits: torch.Tensor, 
        k: int, 
        temperature: float = 1.0,
        hard: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Differentiable top-k selection using Gumbel-Softmax.
        
        Args:
            logits: Input logits [batch_size, num_experts]
            k: Number of experts to select
            temperature: Temperature for Gumbel-Softmax
            hard: Whether to use straight-through estimator
            
        Returns:
            indices: Selected expert indices [batch_size, k]
            weights: Soft or hard selection weights [batch_size, num_experts]
        """
        batch_size, num_experts = logits.size()
        
        # Gumbel-Softmax sampling
        y_soft = GumbelSoftmax.gumbel_softmax_sample(logits, temperature)
        
        if hard:
            # Straight-through estimator: hard forward, soft backward
            _, indices = torch.topk(logits, k, dim=-1)
            y_hard = torch.zeros_like(y_soft)
            y_hard.scatter_(1, indices, 1.0)
            y = y_hard - y_soft.detach() + y_soft
        else:
            # Soft selection
            _, indices = torch.topk(y_soft, k, dim=-1)
            y = y_soft
        
        return indices, y


class MoTLoss(nn.Module):
    """Multi-objective loss for MoT training."""
    
    def __init__(
        self,
        lambda_entropy: float = 0.01,
        lambda_balance: float = 0.01,
        lambda_consistency: float = 0.05,
        lambda_auxiliary: float = 0.1,
        consistency_temperature: float = 2.0
    ):
        super().__init__()
        self.lambda_entropy = lambda_entropy
        self.lambda_balance = lambda_balance
        self.lambda_consistency = lambda_consistency
        self.lambda_auxiliary = lambda_auxiliary
        self.consistency_temperature = consistency_temperature
        
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=-100)
        self.kl_loss = nn.KLDivLoss(reduction='batchmean')
    
    def compute_lm_loss(
        self, 
        logits: torch.Tensor, 
        labels: torch.Tensor
    ) -> torch.Tensor:
        """Compute language modeling loss."""
        # Shift for next-token prediction
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        
        # Flatten for loss computation
        loss = self.ce_loss(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1)
        )
        
        return loss
    
    def compute_entropy_loss(
        self, 
        router_scores: torch.Tensor,
        temperature: float = 1.0
    ) -> torch.Tensor:
        """
        Compute entropy regularization for router scores.
        Higher entropy encourages exploration of different experts.
        """
        probs = F.softmax(router_scores / temperature, dim=-1)
        log_probs = F.log_softmax(router_scores / temperature, dim=-1)
        entropy = -(probs * log_probs).sum(dim=-1).mean()
        
        # We want to maximize entropy (minimize negative entropy)
        return -entropy
    
    def compute_balance_loss(
        self,
        expert_indices: torch.Tensor,
        num_experts: int
    ) -> torch.Tensor:
        """
        Compute load balancing loss using coefficient of variation.
        Encourages uniform distribution of expert selection.
        """
        batch_size, top_k = expert_indices.size()
        
        # Count frequency of each expert
        expert_counts = torch.zeros(num_experts, device=expert_indices.device)
        for i in range(num_experts):
            expert_counts[i] = (expert_indices == i).float().sum()
        
        # Normalize by total selections
        expert_freq = expert_counts / (batch_size * top_k)
        
        # Coefficient of variation squared
        mean_freq = expert_freq.mean()
        std_freq = expert_freq.std()
        cv_squared = (std_freq / (mean_freq + 1e-8)) ** 2
        
        return cv_squared
    
    def compute_consistency_loss(
        self,
        logits_1: torch.Tensor,
        logits_2: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute consistency loss between two routing choices.
        Encourages stable outputs across different expert selections.
        """
        # Convert to probability distributions
        probs_1 = F.softmax(logits_1 / self.consistency_temperature, dim=-1)
        log_probs_2 = F.log_softmax(logits_2 / self.consistency_temperature, dim=-1)
        
        # KL divergence
        kl_div = self.kl_loss(log_probs_2, probs_1)
        
        return kl_div
    
    def compute_auxiliary_loss(
        self,
        auxiliary_logits: List[torch.Tensor],
        labels: torch.Tensor,
        weights: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute auxiliary loss for non-primary experts.
        Helps maintain quality of all experts during training.
        """
        total_aux_loss = 0.0
        num_auxiliary = len(auxiliary_logits)
        
        if num_auxiliary == 0:
            return torch.tensor(0.0, device=labels.device)
        
        for i, aux_logits in enumerate(auxiliary_logits):
            # Compute loss for this auxiliary expert
            aux_loss = self.compute_lm_loss(aux_logits, labels)
            
            # Apply weight if provided
            if weights is not None:
                aux_loss = aux_loss * weights[i]
            
            total_aux_loss += aux_loss
        
        # Average over auxiliary experts
        return total_aux_loss / num_auxiliary
    
    def forward(
        self,
        primary_logits: torch.Tensor,
        labels: torch.Tensor,
        router_scores: torch.Tensor,
        expert_indices: torch.Tensor,
        num_experts: int,
        auxiliary_logits: Optional[List[torch.Tensor]] = None,
        consistency_logits: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Compute total loss with all components.
        
        Returns:
            Dictionary with total loss and individual loss components
        """
        # Primary language modeling loss
        lm_loss = self.compute_lm_loss(primary_logits, labels)
        
        # Router regularization losses
        entropy_loss = self.compute_entropy_loss(router_scores)
        balance_loss = self.compute_balance_loss(expert_indices, num_experts)
        
        # Optional losses
        consistency_loss = torch.tensor(0.0, device=labels.device)
        if consistency_logits is not None:
            consistency_loss = self.compute_consistency_loss(
                consistency_logits[0], 
                consistency_logits[1]
            )
        
        auxiliary_loss = torch.tensor(0.0, device=labels.device)
        if auxiliary_logits is not None:
            auxiliary_loss = self.compute_auxiliary_loss(auxiliary_logits, labels)
        
        # Combine all losses
        total_loss = (
            lm_loss +
            self.lambda_entropy * entropy_loss +
            self.lambda_balance * balance_loss +
            self.lambda_consistency * consistency_loss +
            self.lambda_auxiliary * auxiliary_loss
        )
        
        return {
            'loss': total_loss,
            'lm_loss': lm_loss,
            'entropy_loss': entropy_loss,
            'balance_loss': balance_loss,
            'consistency_loss': consistency_loss,
            'auxiliary_loss': auxiliary_loss
        }


class MoTTrainer:
    """Trainer for Mixture of Thoughts framework."""
    
    def __init__(
        self,
        model: nn.Module,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        learning_rate: float = 1e-4,
        warmup_steps: int = 1000,
        gradient_clip: float = 1.0,
        device: str = 'cuda',
        use_wandb: bool = False,
        checkpoint_dir: str = './checkpoints'
    ):
        self.model = model
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.device = torch.device(device)
        self.gradient_clip = gradient_clip
        self.use_wandb = use_wandb
        self.checkpoint_dir = checkpoint_dir
        
        # Move model to device
        self.model = self.model.to(self.device)
        
        # Initialize loss function
        self.loss_fn = MoTLoss()
        
        # Setup optimizer with different learning rates
        self.optimizer = self._setup_optimizer(learning_rate)
        
        # Setup scheduler
        self.scheduler = CosineAnnealingWarmRestarts(
            self.optimizer, 
            T_0=warmup_steps, 
            T_mult=2
        )
        
        # Training state
        self.global_step = 0
        self.best_val_loss = float('inf')
    
    def _setup_optimizer(self, base_lr: float) -> torch.optim.Optimizer:
        """
        Setup optimizer with different learning rates for different components.
        """
        # Group parameters
        router_params = []
        interaction_params = []
        auxiliary_params = []
        
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                if 'router' in name:
                    router_params.append(param)
                elif 'interaction' in name:
                    interaction_params.append(param)
                elif 'auxiliary' in name:
                    auxiliary_params.append(param)
        
        # Different learning rates for different components
        param_groups = [
            {'params': router_params, 'lr': base_lr * 2.0},  # Higher LR for router
            {'params': interaction_params, 'lr': base_lr},
            {'params': auxiliary_params, 'lr': base_lr * 0.5}  # Lower LR for auxiliary
        ]
        
        return AdamW(param_groups, weight_decay=0.01)
    
    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Single training step."""
        self.model.train()
        
        # Move batch to device
        input_ids = batch['input_ids'].to(self.device)
        attention_mask = batch['attention_mask'].to(self.device)
        labels = batch['labels'].to(self.device)
        
        # Forward pass
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            return_dict=True
        )
        
        # Get loss components
        loss = outputs['loss']
        
        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), 
            self.gradient_clip
        )
        
        # Optimizer step
        self.optimizer.step()
        self.scheduler.step()
        
        # Prepare metrics
        metrics = {
            'loss': loss.item(),
            'learning_rate': self.optimizer.param_groups[0]['lr']
        }
        
        # Extract additional metrics from outputs
        if 'router_scores' in outputs:
            router_scores = outputs['router_scores']
            entropy = -torch.sum(
                F.softmax(router_scores, dim=-1) * F.log_softmax(router_scores, dim=-1),
                dim=-1
            ).mean().item()
            metrics['router_entropy'] = entropy
        
        return metrics
    
    @torch.no_grad()
    def validation_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Single validation step."""
        self.model.eval()
        
        # Move batch to device
        input_ids = batch['input_ids'].to(self.device)
        attention_mask = batch['attention_mask'].to(self.device)
        labels = batch['labels'].to(self.device)
        
        # Forward pass
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            return_dict=True
        )
        
        # Get metrics
        metrics = {
            'val_loss': outputs['loss'].item()
        }
        
        return metrics
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch."""
        epoch_metrics = {
            'loss': [],
            'learning_rate': [],
            'router_entropy': []
        }
        
        progress_bar = tqdm(
            self.train_dataloader, 
            desc=f"Training Epoch {epoch}"
        )
        
        for batch_idx, batch in enumerate(progress_bar):
            metrics = self.train_step(batch)
            self.global_step += 1
            
            # Accumulate metrics
            for key, value in metrics.items():
                if key in epoch_metrics:
                    epoch_metrics[key].append(value)
            
            # Update progress bar
            progress_bar.set_postfix({
                'loss': f"{metrics['loss']:.4f}",
                'lr': f"{metrics['learning_rate']:.6f}"
            })
            
            # Log to wandb
            if self.use_wandb and batch_idx % 10 == 0:
                wandb.log(metrics, step=self.global_step)
        
        # Average epoch metrics
        avg_metrics = {
            key: np.mean(values) for key, values in epoch_metrics.items()
            if len(values) > 0
        }
        
        return avg_metrics
    
    @torch.no_grad()
    def validate(self, epoch: int) -> Dict[str, float]:
        """Validate the model."""
        if self.val_dataloader is None:
            return {}
        
        val_losses = []
        
        progress_bar = tqdm(
            self.val_dataloader,
            desc=f"Validation Epoch {epoch}"
        )
        
        for batch in progress_bar:
            metrics = self.validation_step(batch)
            val_losses.append(metrics['val_loss'])
            
            progress_bar.set_postfix({
                'val_loss': f"{metrics['val_loss']:.4f}"
            })
        
        avg_val_loss = np.mean(val_losses)
        
        # Save checkpoint if best
        if avg_val_loss < self.best_val_loss:
            self.best_val_loss = avg_val_loss
            self.save_checkpoint(epoch, is_best=True)
        
        return {'val_loss': avg_val_loss}
    
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save model checkpoint."""
        import os
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'global_step': self.global_step,
            'best_val_loss': self.best_val_loss
        }
        
        # Save checkpoint
        checkpoint_path = os.path.join(
            self.checkpoint_dir,
            f'checkpoint_epoch_{epoch}.pt'
        )
        torch.save(checkpoint, checkpoint_path)
        
        # Save best checkpoint
        if is_best:
            best_path = os.path.join(self.checkpoint_dir, 'best_checkpoint.pt')
            torch.save(checkpoint, best_path)
            print(f"Saved best checkpoint with val_loss: {self.best_val_loss:.4f}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.global_step = checkpoint['global_step']
        self.best_val_loss = checkpoint['best_val_loss']
        
        print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
    
    def train(self, num_epochs: int):
        """Main training loop."""
        print(f"Starting training for {num_epochs} epochs")
        print(f"Total training steps: {len(self.train_dataloader) * num_epochs}")
        
        for epoch in range(1, num_epochs + 1):
            # Training
            train_metrics = self.train_epoch(epoch)
            print(f"Epoch {epoch} - Train Loss: {train_metrics['loss']:.4f}")
            
            # Validation
            val_metrics = self.validate(epoch)
            if 'val_loss' in val_metrics:
                print(f"Epoch {epoch} - Val Loss: {val_metrics['val_loss']:.4f}")
            
            # Log epoch metrics
            if self.use_wandb:
                wandb.log({
                    'epoch': epoch,
                    'train_loss_epoch': train_metrics['loss'],
                    'val_loss_epoch': val_metrics.get('val_loss', 0),
                    'best_val_loss': self.best_val_loss
                }, step=self.global_step)
            
            # Save periodic checkpoint
            if epoch % 5 == 0:
                self.save_checkpoint(epoch)
        
        print("Training completed!")
        return self.model

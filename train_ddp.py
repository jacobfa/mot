"""
Distributed Data Parallel (DDP) training script for Mixture of Thoughts experiments.
Replicates the RouterDC experiments with the same models and datasets.
"""

import os
import json
import argparse
import random
import numpy as np
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM,
    set_seed
)

from mixture_of_thoughts import MixtureOfThoughts, MoTConfig
from training import MoTLoss
from utils import ExpertConfig, ExpertLoader, CheckpointManager, compute_model_size

import wandb
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')


class DDPTrainer:
    """Distributed Data Parallel trainer for MoT."""
    
    def __init__(
        self,
        model: nn.Module,
        train_dataloader: DataLoader,
        val_dataloader: DataLoader,
        config: dict,
        rank: int,
        world_size: int
    ):
        self.rank = rank
        self.world_size = world_size
        self.is_main_process = rank == 0
        
        # Training configuration
        self.config = config
        self.num_epochs = config['training']['num_epochs']
        self.gradient_clip = config['training'].get('gradient_clip', 1.0)
        self.accumulation_steps = config['training'].get('accumulation_steps', 1)
        self.eval_steps = config['training'].get('eval_steps', 100)
        self.save_steps = config['training'].get('save_steps', 500)
        self.logging_steps = config['training'].get('logging_steps', 10)
        
        # Dataloaders
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        
        # Model setup
        self.device = torch.device(f'cuda:{rank}')
        self.model = model.to(self.device)
        self.model = DDP(
            self.model, 
            device_ids=[rank],
            output_device=rank,
            find_unused_parameters=True  # Needed for MoT with sparse routing
        )
        
        # Loss function
        self.loss_fn = MoTLoss(
            lambda_entropy=config['loss_weights'].get('lambda_entropy', 0.01),
            lambda_balance=config['loss_weights'].get('lambda_balance', 0.01),
            lambda_consistency=config['loss_weights'].get('lambda_consistency', 0.05),
            lambda_auxiliary=config['loss_weights'].get('lambda_auxiliary', 0.1)
        )
        
        # Optimizer setup
        self.optimizer = self._setup_optimizer()
        
        # Scheduler setup
        total_steps = len(train_dataloader) * self.num_epochs // self.accumulation_steps
        warmup_steps = config['training'].get('warmup_steps', min(1000, total_steps // 10))
        self.scheduler = CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=warmup_steps,
            T_mult=2
        )
        
        # Checkpoint manager
        if self.is_main_process:
            self.checkpoint_manager = CheckpointManager(
                checkpoint_dir=config['infrastructure']['output_dir'],
                max_checkpoints=5
            )
        
        # Metrics tracking
        self.global_step = 0
        self.best_val_loss = float('inf')
        self.metrics_history = []
        
        # WandB setup
        if self.is_main_process and config['infrastructure'].get('use_wandb', False):
            wandb.init(
                project=config['infrastructure'].get('wandb_project', 'mot-experiments'),
                name=config.get('experiment_name', f'mot-ddp-{datetime.now().strftime("%Y%m%d_%H%M%S")}'),
                config=config
            )
    
    def _setup_optimizer(self):
        """Setup optimizer with different learning rates for different components."""
        base_lr = self.config['training']['learning_rate']
        weight_decay = self.config['training'].get('weight_decay', 0.01)
        
        # Group parameters
        router_params = []
        interaction_params = []
        auxiliary_params = []
        other_params = []
        
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                if 'router' in name:
                    router_params.append(param)
                elif 'interaction' in name:
                    interaction_params.append(param)
                elif 'auxiliary' in name:
                    auxiliary_params.append(param)
                else:
                    other_params.append(param)
        
        # Different learning rates
        param_groups = [
            {'params': router_params, 'lr': base_lr * 2.0, 'name': 'router'},
            {'params': interaction_params, 'lr': base_lr, 'name': 'interaction'},
            {'params': auxiliary_params, 'lr': base_lr * 0.5, 'name': 'auxiliary'},
            {'params': other_params, 'lr': base_lr, 'name': 'other'}
        ]
        
        return AdamW(param_groups, weight_decay=weight_decay)
    
    def train_step(self, batch: dict) -> dict:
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
        
        # Compute loss with all components
        loss_dict = self.loss_fn(
            primary_logits=outputs['logits'],
            labels=labels,
            router_scores=outputs['router_scores'],
            expert_indices=outputs['active_experts'],
            num_experts=len(self.model.module.experts),
            auxiliary_logits=None,  # Will be implemented if needed
            consistency_logits=None  # Will be implemented if needed
        )
        
        loss = loss_dict['loss'] / self.accumulation_steps
        
        # Backward pass
        loss.backward()
        
        # Gradient accumulation
        if (self.global_step + 1) % self.accumulation_steps == 0:
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.gradient_clip
            )
            
            # Optimizer step
            self.optimizer.step()
            self.scheduler.step()
            self.optimizer.zero_grad()
        
        # Prepare metrics
        metrics = {
            'loss': loss.item() * self.accumulation_steps,
            'lm_loss': loss_dict['lm_loss'].item(),
            'entropy_loss': loss_dict['entropy_loss'].item(),
            'balance_loss': loss_dict['balance_loss'].item(),
            'learning_rate': self.optimizer.param_groups[0]['lr']
        }
        
        return metrics
    
    @torch.no_grad()
    def eval_step(self, batch: dict) -> dict:
        """Single evaluation step."""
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
        
        # Compute loss
        loss_dict = self.loss_fn(
            primary_logits=outputs['logits'],
            labels=labels,
            router_scores=outputs['router_scores'],
            expert_indices=outputs['active_experts'],
            num_experts=len(self.model.module.experts)
        )
        
        metrics = {
            'val_loss': loss_dict['loss'].item(),
            'val_lm_loss': loss_dict['lm_loss'].item()
        }
        
        return metrics
    
    def train_epoch(self, epoch: int) -> dict:
        """Train for one epoch."""
        self.model.train()
        epoch_metrics = []
        
        # Setup progress bar only on main process
        if self.is_main_process:
            progress_bar = tqdm(
                self.train_dataloader,
                desc=f"Epoch {epoch}/{self.num_epochs}"
            )
        else:
            progress_bar = self.train_dataloader
        
        for batch_idx, batch in enumerate(progress_bar):
            metrics = self.train_step(batch)
            epoch_metrics.append(metrics)
            self.global_step += 1
            
            # Logging
            if self.is_main_process and self.global_step % self.logging_steps == 0:
                avg_metrics = self._average_metrics(epoch_metrics[-self.logging_steps:])
                
                if isinstance(progress_bar, tqdm):
                    progress_bar.set_postfix({
                        'loss': f"{avg_metrics['loss']:.4f}",
                        'lr': f"{avg_metrics['learning_rate']:.6f}"
                    })
                
                if self.config['infrastructure'].get('use_wandb', False):
                    wandb.log(avg_metrics, step=self.global_step)
            
            # Evaluation
            if self.global_step % self.eval_steps == 0:
                val_metrics = self.evaluate()
                
                if self.is_main_process:
                    print(f"\nStep {self.global_step} - Val Loss: {val_metrics['val_loss']:.4f}")
                    
                    if self.config['infrastructure'].get('use_wandb', False):
                        wandb.log(val_metrics, step=self.global_step)
                    
                    # Save best model
                    if val_metrics['val_loss'] < self.best_val_loss:
                        self.best_val_loss = val_metrics['val_loss']
                        self.save_checkpoint(is_best=True)
            
            # Periodic checkpoint
            if self.is_main_process and self.global_step % self.save_steps == 0:
                self.save_checkpoint(is_best=False)
        
        # End of epoch metrics
        avg_epoch_metrics = self._average_metrics(epoch_metrics)
        return avg_epoch_metrics
    
    @torch.no_grad()
    def evaluate(self) -> dict:
        """Evaluate on validation set."""
        self.model.eval()
        val_metrics = []
        
        for batch in self.val_dataloader:
            metrics = self.eval_step(batch)
            val_metrics.append(metrics)
        
        # Average metrics across all batches
        avg_metrics = self._average_metrics(val_metrics)
        
        # Gather metrics from all processes
        if self.world_size > 1:
            gathered_metrics = self._gather_metrics(avg_metrics)
            if self.is_main_process:
                avg_metrics = self._average_metrics(gathered_metrics)
        
        return avg_metrics
    
    def _average_metrics(self, metrics_list: list) -> dict:
        """Average metrics over a list of metric dictionaries."""
        if not metrics_list:
            return {}
        
        avg_metrics = {}
        for key in metrics_list[0].keys():
            values = [m[key] for m in metrics_list if key in m]
            avg_metrics[key] = np.mean(values) if values else 0.0
        
        return avg_metrics
    
    def _gather_metrics(self, metrics: dict) -> list:
        """Gather metrics from all processes."""
        gathered = [None] * self.world_size
        
        # Convert metrics to tensor
        metrics_tensor = torch.tensor(
            list(metrics.values()),
            device=self.device
        )
        
        if self.is_main_process:
            gathered_tensors = [torch.zeros_like(metrics_tensor) for _ in range(self.world_size)]
            dist.gather(metrics_tensor, gathered_tensors, dst=0)
            
            # Convert back to dictionaries
            gathered = []
            for tensor in gathered_tensors:
                gathered.append({
                    key: tensor[i].item()
                    for i, key in enumerate(metrics.keys())
                })
        else:
            dist.gather(metrics_tensor, dst=0)
            gathered = []
        
        return gathered
    
    def save_checkpoint(self, is_best: bool = False):
        """Save model checkpoint."""
        if not self.is_main_process:
            return
        
        checkpoint = {
            'epoch': self.global_step // len(self.train_dataloader) + 1,
            'global_step': self.global_step,
            'model_state_dict': self.model.module.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'config': self.config
        }
        
        # Save checkpoint
        checkpoint_path = os.path.join(
            self.config['infrastructure']['output_dir'],
            f'checkpoint-{self.global_step}.pt'
        )
        torch.save(checkpoint, checkpoint_path)
        
        if is_best:
            best_path = os.path.join(self.config['infrastructure']['output_dir'], 'best_model.pt')
            torch.save(checkpoint, best_path)
            print(f"Saved best model with val_loss: {self.best_val_loss:.4f}")
    
    def train(self):
        """Main training loop."""
        if self.is_main_process:
            print(f"Starting training for {self.num_epochs} epochs")
            print(f"Total training steps: {len(self.train_dataloader) * self.num_epochs}")
            print(f"World size: {self.world_size}")
        
        for epoch in range(1, self.num_epochs + 1):
            # Set epoch for distributed sampler
            if hasattr(self.train_dataloader.sampler, 'set_epoch'):
                self.train_dataloader.sampler.set_epoch(epoch)
            
            # Training
            train_metrics = self.train_epoch(epoch)
            
            if self.is_main_process:
                print(f"\nEpoch {epoch} completed - Avg Loss: {train_metrics['loss']:.4f}")
            
            # End of epoch evaluation
            val_metrics = self.evaluate()
            
            if self.is_main_process:
                print(f"Epoch {epoch} - Val Loss: {val_metrics['val_loss']:.4f}")
                
                if self.config['infrastructure'].get('use_wandb', False):
                    wandb.log({
                        'epoch': epoch,
                        'train_loss_epoch': train_metrics['loss'],
                        'val_loss_epoch': val_metrics['val_loss']
                    }, step=self.global_step)
        
        if self.is_main_process:
            print("Training completed!")
            self.save_checkpoint(is_best=False)


def setup_ddp(rank: int, world_size: int, backend: str = 'nccl'):
    """Initialize DDP environment."""
    os.environ['MASTER_ADDR'] = os.environ.get('MASTER_ADDR', 'localhost')
    os.environ['MASTER_PORT'] = os.environ.get('MASTER_PORT', '12355')
    
    dist.init_process_group(backend, rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def cleanup_ddp():
    """Clean up DDP environment."""
    dist.destroy_process_group()


def load_expert_models(config: dict, rank: int) -> tuple:
    """Load expert models based on configuration."""
    expert_configs = []
    
    for model_name in config['expert_models']:
        expert_config = ExpertConfig(
            model_name=model_name,
            model_type='causal_lm',
            torch_dtype=torch.float16 if config['training'].get('use_fp16', False) else torch.float32,
            device_map=None  # We'll handle device placement manually for DDP
        )
        expert_configs.append(expert_config)
    
    # Get cache directory from config or use default
    cache_dir = config.get('cache_dir', None)
    if cache_dir is None:
        cache_dir = os.path.expanduser("~/.cache/huggingface/hub")
    
    # Load models
    if rank == 0:
        print(f"Loading {len(expert_configs)} expert models...")
        print(f"Cache directory: {cache_dir}")
        print("=" * 60)
    
    models, tokenizers = ExpertLoader.load_multiple_experts(
        expert_configs,
        cache_dir=cache_dir
    )
    
    return models, tokenizers


def create_dataloaders(config: dict, tokenizer, rank: int, world_size: int) -> tuple:
    """Create distributed dataloaders."""
    # This is a placeholder - you would load actual datasets here
    from dataset_loaders import load_benchmark_dataset
    
    train_dataset = load_benchmark_dataset(
        dataset_names=config['train_datasets'],
        tokenizer=tokenizer,
        max_length=config['training']['max_length'],
        split='train'
    )
    
    val_dataset = load_benchmark_dataset(
        dataset_names=config['val_datasets'],
        tokenizer=tokenizer,
        max_length=config['training']['max_length'],
        split='validation'
    )
    
    # Distributed samplers
    train_sampler = DistributedSampler(
        train_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True
    )
    
    val_sampler = DistributedSampler(
        val_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=False
    )
    
    # Create dataloaders
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        sampler=train_sampler,
        num_workers=config['infrastructure'].get('num_workers', 4),
        pin_memory=True
    )
    
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        sampler=val_sampler,
        num_workers=config['infrastructure'].get('num_workers', 4),
        pin_memory=True
    )
    
    return train_dataloader, val_dataloader


def main_worker(rank: int, world_size: int, config_path: str):
    """Main worker function for DDP training."""
    # Setup DDP
    setup_ddp(rank, world_size)
    
    # Load configuration
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    # Set random seeds
    set_seed(config['training']['seed'] + rank)
    
    # Load expert models
    expert_models, tokenizers = load_expert_models(config, rank)
    
    # Configure MoT
    mot_config = MoTConfig(
        num_stacks=config['mot_config']['num_stacks'],
        top_k=config['mot_config']['top_k'],
        shared_dim=config['mot_config']['shared_dim'],
        router_hidden_dim=config['mot_config']['router_hidden_dim'],
        interaction_heads=config['mot_config']['interaction_heads'],
        dropout_rate=config['mot_config'].get('dropout_rate', 0.1),
        enable_auxiliary_loss=config['mot_config'].get('enable_auxiliary_loss', True)
    )
    
    # Initialize MoT model
    model = MixtureOfThoughts(
        expert_models=expert_models,
        tokenizers=tokenizers,
        config=mot_config
    )
    
    # Print model statistics on main process
    if rank == 0:
        stats = compute_model_size(model)
        print(f"Model Statistics:")
        print(f"  Total parameters: {stats['total_params_M']:.2f}M")
        print(f"  Trainable parameters: {stats['trainable_params_M']:.2f}M")
        print(f"  Trainable percentage: {stats['trainable_percentage']:.2f}%")
    
    # Create dataloaders
    # Use first tokenizer for simplicity (in practice, handle multi-tokenizer alignment)
    train_dataloader, val_dataloader = create_dataloaders(
        config, tokenizers[0], rank, world_size
    )
    
    # Initialize trainer
    trainer = DDPTrainer(
        model=model,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        config=config,
        rank=rank,
        world_size=world_size
    )
    
    # Train
    trainer.train()
    
    # Cleanup
    cleanup_ddp()


def main():
    """Main entry point for DDP training."""
    parser = argparse.ArgumentParser(description='MoT DDP Training')
    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help='Path to configuration file'
    )
    parser.add_argument(
        '--world-size',
        type=int,
        default=None,
        help='Number of GPUs to use (default: all available)'
    )
    
    args = parser.parse_args()
    
    # Determine world size
    if args.world_size is None:
        world_size = torch.cuda.device_count()
    else:
        world_size = args.world_size
    
    if world_size == 0:
        raise ValueError("No GPUs available for training")
    
    print(f"Starting DDP training with {world_size} GPUs")
    
    # Spawn processes
    torch.multiprocessing.spawn(
        main_worker,
        args=(world_size, args.config),
        nprocs=world_size,
        join=True
    )


if __name__ == '__main__':
    main()

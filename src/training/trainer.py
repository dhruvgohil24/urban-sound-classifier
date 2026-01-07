"""
Comprehensive Training Pipeline with Advanced Techniques

Features:
- Mixed precision training
- Learning rate scheduling
- Early stopping
- Model checkpointing
- MLflow experiment tracking
- Gradient accumulation
- Stochastic Weight Averaging
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.optim.swa_utils import AveragedModel, SWALR
import torch.nn.functional as F

import os
from pathlib import Path
from typing import Dict, Optional, List, Tuple
import numpy as np
from tqdm import tqdm
import mlflow
import json
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, confusion_matrix, classification_report
)


class EarlyStopping:
    """Early stopping to prevent overfitting."""
    
    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.0,
        mode: str = 'min'
    ):
        """
        Initialize early stopping.
        
        Args:
            patience: Number of epochs to wait
            min_delta: Minimum change to qualify as improvement
            mode: 'min' or 'max'
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
    def __call__(self, score: float) -> bool:
        """
        Check if should stop.
        
        Args:
            score: Current metric value
            
        Returns:
            True if should stop
        """
        if self.best_score is None:
            self.best_score = score
            return False
        
        if self.mode == 'min':
            improved = score < (self.best_score - self.min_delta)
        else:
            improved = score > (self.best_score + self.min_delta)
        
        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                return True
        
        return False


class Trainer:
    """
    Advanced training pipeline for urban sound classification.
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
        criterion: nn.Module,
        optimizer: optim.Optimizer,
        scheduler: Optional[optim.lr_scheduler._LRScheduler] = None,
        device: str = 'cuda',
        config: Optional[Dict] = None
    ):
        """
        Initialize trainer.
        
        Args:
            model: Neural network model
            train_loader: Training data loader
            val_loader: Validation data loader
            criterion: Loss function
            optimizer: Optimizer
            scheduler: Learning rate scheduler
            device: Device to train on
            config: Training configuration
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.config = config or {}
        
        # Mixed precision training
        self.use_amp = self.config.get('use_mixed_precision', True)
        self.scaler = GradScaler() if self.use_amp else None
        
        # Gradient accumulation
        self.accumulation_steps = self.config.get('gradient_accumulation_steps', 1)
        
        # Early stopping
        early_stop_config = self.config.get('early_stopping', {})
        self.early_stopping = EarlyStopping(
            patience=early_stop_config.get('patience', 10),
            min_delta=early_stop_config.get('min_delta', 0.001),
            mode=early_stop_config.get('mode', 'max')
        )
        
        # SWA
        swa_config = self.config.get('swa', {})
        self.use_swa = swa_config.get('enabled', False)
        self.swa_start = swa_config.get('start_epoch', 80)
        
        if self.use_swa:
            self.swa_model = AveragedModel(self.model)
            self.swa_scheduler = SWALR(
                self.optimizer,
                swa_lr=swa_config.get('lr', 0.0005)
            )
        
        # Checkpointing
        self.checkpoint_dir = Path(self.config.get('checkpoint_dir', './models/checkpoints'))
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Tracking
        self.best_val_score = 0.0
        self.current_epoch = 0
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'val_f1': [],
            'lr': []
        }
    
    def train_epoch(self) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Returns:
            Dictionary of training metrics
        """
        self.model.train()
        
        running_loss = 0.0
        all_preds = []
        all_targets = []
        
        progress_bar = tqdm(self.train_loader, desc=f'Epoch {self.current_epoch}')
        
        self.optimizer.zero_grad()
        
        for batch_idx, (inputs, targets) in enumerate(progress_bar):
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            
            # Forward pass with mixed precision
            if self.use_amp:
                with autocast():
                    outputs = self.model(inputs)
                    loss = self.criterion(outputs, targets)
                    loss = loss / self.accumulation_steps
                
                # Backward pass
                self.scaler.scale(loss).backward()
                
                # Gradient accumulation
                if (batch_idx + 1) % self.accumulation_steps == 0:
                    # Gradient clipping
                    if self.config.get('gradient_clip_val'):
                        self.scaler.unscale_(self.optimizer)
                        nn.utils.clip_grad_norm_(
                            self.model.parameters(),
                            self.config['gradient_clip_val']
                        )
                    
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
            else:
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                loss = loss / self.accumulation_steps
                
                loss.backward()
                
                if (batch_idx + 1) % self.accumulation_steps == 0:
                    if self.config.get('gradient_clip_val'):
                        nn.utils.clip_grad_norm_(
                            self.model.parameters(),
                            self.config['gradient_clip_val']
                        )
                    
                    self.optimizer.step()
                    self.optimizer.zero_grad()
            
            # Metrics
            running_loss += loss.item() * self.accumulation_steps
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(targets.cpu().numpy())
            
            # Update progress bar
            progress_bar.set_postfix({'loss': loss.item() * self.accumulation_steps})
        
        # Calculate metrics
        avg_loss = running_loss / len(self.train_loader)
        accuracy = accuracy_score(all_targets, all_preds)
        
        return {
            'loss': avg_loss,
            'accuracy': accuracy
        }
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """
        Validate model.
        
        Returns:
            Dictionary of validation metrics
        """
        self.model.eval()
        
        running_loss = 0.0
        all_preds = []
        all_targets = []
        all_probs = []
        
        for inputs, targets in tqdm(self.val_loader, desc='Validation'):
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            
            # Forward pass
            if self.use_amp:
                with autocast():
                    outputs = self.model(inputs)
                    loss = self.criterion(outputs, targets)
            else:
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
            
            # Metrics
            running_loss += loss.item()
            probs = F.softmax(outputs, dim=1)
            preds = outputs.argmax(dim=1)
            
            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
        
        # Calculate metrics
        avg_loss = running_loss / len(self.val_loader)
        accuracy = accuracy_score(all_targets, all_preds)
        f1_macro = f1_score(all_targets, all_preds, average='macro')
        f1_weighted = f1_score(all_targets, all_preds, average='weighted')
        precision = precision_score(all_targets, all_preds, average='macro')
        recall = recall_score(all_targets, all_preds, average='macro')
        
        return {
            'loss': avg_loss,
            'accuracy': accuracy,
            'f1_macro': f1_macro,
            'f1_weighted': f1_weighted,
            'precision': precision,
            'recall': recall,
            'predictions': all_preds,
            'targets': all_targets,
            'probabilities': all_probs
        }
    
    def save_checkpoint(
        self,
        filename: str,
        is_best: bool = False,
        additional_info: Optional[Dict] = None
    ):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_score': self.best_val_score,
            'history': self.history,
            'config': self.config
        }
        
        if additional_info:
            checkpoint.update(additional_info)
        
        if self.scheduler:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        # Save checkpoint
        save_path = self.checkpoint_dir / filename
        torch.save(checkpoint, save_path)
        
        # Save best model
        if is_best:
            best_path = self.checkpoint_dir / 'best_model.pth'
            torch.save(checkpoint, best_path)
    
    def train(
        self,
        epochs: int,
        use_mlflow: bool = True
    ):
        """
        Main training loop.
        
        Args:
            epochs: Number of epochs to train
            use_mlflow: Whether to log to MLflow
        """
        if use_mlflow:
            mlflow.start_run()
            mlflow.log_params(self.config)
        
        print(f"\n{'='*60}")
        print(f"Starting Training for {epochs} epochs")
        print(f"Device: {self.device}")
        print(f"Mixed Precision: {self.use_amp}")
        print(f"{'='*60}\n")
        
        for epoch in range(1, epochs + 1):
            self.current_epoch = epoch
            
            # Train
            train_metrics = self.train_epoch()
            
            # Validate
            val_metrics = self.validate()
            
            # Update history
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['train_acc'].append(train_metrics['accuracy'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_acc'].append(val_metrics['accuracy'])
            self.history['val_f1'].append(val_metrics['f1_macro'])
            self.history['lr'].append(self.optimizer.param_groups[0]['lr'])
            
            # Log metrics
            print(f"\nEpoch {epoch}/{epochs}")
            print(f"Train Loss: {train_metrics['loss']:.4f} | Train Acc: {train_metrics['accuracy']:.4f}")
            print(f"Val Loss: {val_metrics['loss']:.4f} | Val Acc: {val_metrics['accuracy']:.4f}")
            print(f"Val F1: {val_metrics['f1_macro']:.4f} | LR: {self.optimizer.param_groups[0]['lr']:.6f}")
            
            if use_mlflow:
                mlflow.log_metrics({
                    'train_loss': train_metrics['loss'],
                    'train_acc': train_metrics['accuracy'],
                    'val_loss': val_metrics['loss'],
                    'val_acc': val_metrics['accuracy'],
                    'val_f1_macro': val_metrics['f1_macro'],
                    'val_f1_weighted': val_metrics['f1_weighted'],
                    'val_precision': val_metrics['precision'],
                    'val_recall': val_metrics['recall'],
                    'learning_rate': self.optimizer.param_groups[0]['lr']
                }, step=epoch)
            
            # Learning rate scheduling
            if self.scheduler:
                if self.use_swa and epoch >= self.swa_start:
                    self.swa_model.update_parameters(self.model)
                    self.swa_scheduler.step()
                else:
                    if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                        self.scheduler.step(val_metrics['f1_macro'])
                    else:
                        self.scheduler.step()
            
            # Save checkpoint
            is_best = val_metrics['f1_macro'] > self.best_val_score
            if is_best:
                self.best_val_score = val_metrics['f1_macro']
            
            self.save_checkpoint(
                f'checkpoint_epoch_{epoch}.pth',
                is_best=is_best,
                additional_info={'val_metrics': val_metrics}
            )
            
            # Early stopping
            if self.early_stopping(val_metrics['f1_macro']):
                print(f"\nEarly stopping triggered at epoch {epoch}")
                break
        
        # Finalize SWA
        if self.use_swa:
            print("\nFinalizing Stochastic Weight Averaging...")
            torch.optim.swa_utils.update_bn(self.train_loader, self.swa_model, device=self.device)
            
            # Save SWA model
            swa_checkpoint = {
                'model_state_dict': self.swa_model.state_dict(),
                'config': self.config
            }
            torch.save(swa_checkpoint, self.checkpoint_dir / 'swa_model.pth')
        
        if use_mlflow:
            mlflow.end_run()
        
        print(f"\n{'='*60}")
        print(f"Training Complete!")
        print(f"Best Val F1: {self.best_val_score:.4f}")
        print(f"{'='*60}\n")


if __name__ == "__main__":
    print("Training pipeline initialized successfully!")

import torch
import torch.nn as nn
import os
from typing import Dict, Any
from torch.utils.data import DataLoader
from config import CONFIG
from models.d2_autotod import D2AutoTOD
from training.loss import MultiTaskLoss

class D2AutoTODTrainer:
    def __init__(self, model: D2AutoTOD, config: Dict[str, Any] = None):
        self.model = model
        if config is None:
            config = CONFIG
        self.config = config
        
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), 
            lr=config['training']['learning_rate']
        )
        
        self.criterion = MultiTaskLoss(config)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.model.to(self.device)
        self.criterion.to(self.device)
        
        self.current_epoch = 0
        self.global_step = 0
        self.best_loss = float('inf')
        
        os.makedirs(config['paths']['model_save_dir'], exist_ok=True)
        os.makedirs(config['paths']['log_dir'], exist_ok=True)
    
    def train_epoch(self, train_loader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, batch in enumerate(train_loader):
            batch = self._move_batch_to_device(batch)
            
            outputs = self.model(batch)
            loss = self.criterion(outputs, batch['ground_truths'])
            
            self.optimizer.zero_grad()
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), 
                self.config['training']['gradient_clip']
            )
            
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            self.global_step += 1
            
            if batch_idx % 100 == 0:
                print(f"Batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.4f}")
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        return avg_loss
    
    def validate(self, val_loader: DataLoader) -> float:
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in val_loader:
                batch = self._move_batch_to_device(batch)
                
                outputs = self.model(batch)
                loss = self.criterion(outputs, batch['ground_truths'])
                
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        return avg_loss
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader = None, num_epochs: int = None):
        if num_epochs is None:
            num_epochs = self.config['training']['num_epochs']
        
        print(f"Starting training for {num_epochs} epochs...")
        
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            
            train_loss = self.train_epoch(train_loader)
            print(f"Training Loss: {train_loss:.4f}")
            
            if val_loader is not None:
                val_loss = self.validate(val_loader)
                print(f"Validation Loss: {val_loss:.4f}")
                
                if val_loss < self.best_loss:
                    self.best_loss = val_loss
                    self.save_checkpoint(f"best_model_epoch_{epoch + 1}.pt")
                    print(f"New best model saved with validation loss: {val_loss:.4f}")
            else:
                if train_loss < self.best_loss:
                    self.best_loss = train_loss
                    self.save_checkpoint(f"best_model_epoch_{epoch + 1}.pt")
            
            if (epoch + 1) % 5 == 0:
                self.save_checkpoint(f"checkpoint_epoch_{epoch + 1}.pt")
        
        print("Training completed!")
    
    def save_checkpoint(self, filename: str):
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_loss': self.best_loss,
            'global_step': self.global_step,
            'config': self.config
        }
        
        filepath = os.path.join(self.config['paths']['model_save_dir'], filename)
        torch.save(checkpoint, filepath)
        print(f"Checkpoint saved: {filepath}")
    
    def load_checkpoint(self, filepath: str):
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.best_loss = checkpoint['best_loss']
        self.global_step = checkpoint['global_step']
        
        print(f"Checkpoint loaded: {filepath}")
        print(f"Resumed from epoch {self.current_epoch + 1}, best loss: {self.best_loss:.4f}")
    
    def _move_batch_to_device(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        device_batch = {}
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                device_batch[key] = value.to(self.device)
            else:
                device_batch[key] = value
        return device_batch

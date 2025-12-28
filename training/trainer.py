import os
import json
import time
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple
from collections import defaultdict

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import CONFIG
from models.d2_autotod import D2AutoTODForTraining
from training.loss import MultiTaskLoss
from data.dataset import create_dataloader


class MetricsLogger:


    def __init__(self, log_dir: str, use_tensorboard: bool = True):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)

        self.use_tensorboard = use_tensorboard
        self.writer = None

        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.writer = SummaryWriter(log_dir)
                print(f"TensorBoard logging to: {log_dir}")
            except ImportError:
                print("TensorBoard not available, using CSV only")
                self.use_tensorboard = False

        # CSV 日志
        self.csv_path = os.path.join(log_dir, 'training_log.csv')
        self.metrics_history = []
        self._header_written = False

    def log(self, metrics: Dict[str, float], step: int, epoch: int):
        """记录指标"""
        # TensorBoard
        if self.writer is not None:
            for name, value in metrics.items():
                if isinstance(value, (int, float)):
                    self.writer.add_scalar(name, value, step)

        # CSV
        record = {'step': step, 'epoch': epoch}
        record.update(metrics)
        self.metrics_history.append(record)

        # 写入 CSV
        if not self._header_written:
            with open(self.csv_path, 'w') as f:
                headers = list(record.keys())
                f.write(','.join(headers) + '\n')
            self._header_written = True

        with open(self.csv_path, 'a') as f:
            values = [str(record.get(k, '')) for k in record.keys()]
            f.write(','.join(values) + '\n')

    def log_text(self, tag: str, text: str, step: int):
        """记录文本"""
        if self.writer is not None:
            self.writer.add_text(tag, text, step)

    def close(self):
        """关闭记录器"""
        if self.writer is not None:
            self.writer.close()

        # 保存完整历史
        history_path = os.path.join(self.log_dir, 'metrics_history.json')
        with open(history_path, 'w') as f:
            json.dump(self.metrics_history, f, indent=2)


class EarlyStopping:
    """Early Stopping 机制"""

    def __init__(self, patience: int = 3, min_delta: float = 0.001, mode: str = 'min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode

        self.counter = 0
        self.best_score = None
        self.should_stop = False

    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False

        if self.mode == 'min':
            improved = score < self.best_score - self.min_delta
        else:
            improved = score > self.best_score + self.min_delta

        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True

        return self.should_stop


class D2AutoTODTrainer:


    def __init__(
        self,
        config: Dict[str, Any] = None,
        model: nn.Module = None,
        train_dataloader: DataLoader = None,
        val_dataloader: DataLoader = None,
        device: str = None,
        use_llm: bool = False
    ):
        if config is None:
            config = CONFIG

        self.config = config
        self.training_config = config.get('training', {})
        self.use_llm = use_llm

        # 设备
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)

        # 模型
        if model is None:
            model = D2AutoTODForTraining(config, use_llm=use_llm)
        self.model = model.to(self.device)

        # LLM 分词器（仅在 LLM 模式下加载）
        self.tokenizer = None
        if use_llm:
            self._load_tokenizer()

        # 数据加载器
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader

        # 损失函数
        self.criterion = MultiTaskLoss(config).to(self.device)

        # 优化器（只优化可训练参数）
        self.optimizer = self._create_optimizer()

        # 学习率调度器
        self.scheduler = self._create_scheduler()

        # 日志记录器
        log_dir = os.path.join(
            config['paths']['log_dir'],
            datetime.now().strftime('%Y%m%d_%H%M%S')
        )
        self.logger = MetricsLogger(log_dir)

        # Early Stopping
        self.early_stopping = EarlyStopping(
            patience=self.training_config.get('early_stopping_patience', 3)
        )

        # 训练状态
        self.global_step = 0
        self.current_epoch = 0
        self.best_val_loss = float('inf')

        # 保存路径
        self.save_dir = config['paths']['model_save_dir']
        os.makedirs(self.save_dir, exist_ok=True)

    def _load_tokenizer(self):
        try:
            from transformers import AutoTokenizer
            llm_config = self.config.get('llm', {})
            model_path = llm_config.get('model_path', llm_config.get('model_name'))

            if model_path:
                print(f"Loading tokenizer from: {model_path}")
                self.tokenizer = AutoTokenizer.from_pretrained(
                    model_path,
                    trust_remote_code=True,
                    padding_side='left'
                )
                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
                print("Tokenizer loaded successfully")
            else:
                print("Warning: No LLM model path specified, LLM training disabled")
                self.use_llm = False
        except Exception as e:
            print(f"Warning: Failed to load tokenizer: {e}")
            print("LLM training disabled")
            self.use_llm = False

    def _tokenize_for_llm(self, batch: Dict[str, Any]) -> Dict[str, Any]:

        if self.tokenizer is None:
            return batch

        max_length = self.training_config.get('max_seq_length', 512)

        # 构建输入文本
        input_texts = []
        for i in range(len(batch['user_utterances'])):
            context = self._build_context(
                batch['user_utterances'][i],
                batch['dialogue_histories'][i]
            )
            target = batch['target_responses'][i]
            # 完整文本 = 上下文 + 目标响应
            full_text = f"{context}\nAssistant: {target}"
            input_texts.append(full_text)

        # Tokenize
        tokenized = self.tokenizer(
            input_texts,
            max_length=max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        batch['input_ids'] = tokenized['input_ids'].to(self.device)
        batch['attention_mask'] = tokenized['attention_mask'].to(self.device)

        # Labels = input_ids，但填充位置设为 -100
        labels = tokenized['input_ids'].clone()
        labels[labels == self.tokenizer.pad_token_id] = -100
        batch['labels'] = labels.to(self.device)

        return batch

    def _build_context(self, user_utterance: str, dialogue_history: str) -> str:
        """构建 LLM 输入上下文"""
        parts = []
        parts.append("You are an intelligent AI Assistant for task-oriented dialogues.")

        if dialogue_history:
            parts.append(f"\nDialogue History:\n{dialogue_history}")

        parts.append(f"\nUser: {user_utterance}")

        return "\n".join(parts)

    def _create_optimizer(self) -> AdamW:
        """创建优化器（只优化可训练参数）"""
        # 获取可训练参数
        trainable_params = list(self.model.get_trainable_parameters())

        # 添加损失函数的参数
        trainable_params.extend(list(self.criterion.parameters()))

        # 过滤重复和 None
        trainable_params = [p for p in trainable_params if p is not None and p.requires_grad]

        optimizer = AdamW(
            trainable_params,
            lr=self.training_config.get('learning_rate', 1e-4),
            weight_decay=self.training_config.get('weight_decay', 0.01),
            betas=(0.9, 0.999)
        )

        return optimizer

    def _create_scheduler(self):
        """创建学习率调度器"""
        warmup_steps = self.training_config.get('warmup_steps', 500)

        if self.train_dataloader is not None:
            total_steps = (
                len(self.train_dataloader) *
                self.training_config.get('num_epochs', 10) //
                self.training_config.get('gradient_accumulation_steps', 1)
            )
        else:
            total_steps = 10000

        # Warmup + Cosine Annealing
        warmup_scheduler = LinearLR(
            self.optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=warmup_steps
        )

        cosine_scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=max(total_steps - warmup_steps, 1),
            eta_min=1e-6
        )

        scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup_steps]
        )

        return scheduler

    def train_epoch(self) -> Dict[str, float]:
        """训练一个 epoch"""
        self.model.train()
        epoch_metrics = defaultdict(float)
        num_batches = 0
        accumulation_steps = self.training_config.get('gradient_accumulation_steps', 1)

        progress_bar = tqdm(
            self.train_dataloader,
            desc=f"Epoch {self.current_epoch + 1}",
            leave=False
        )

        self.optimizer.zero_grad()

        for batch_idx, batch in enumerate(progress_bar):
            # 移动数据到设备
            batch = self._move_batch_to_device(batch)

            # 前向传播
            outputs = self.model(batch)

            # 计算损失
            targets = batch.get('ground_truth_actions', batch.get('ground_truths', []))
            losses = self.criterion(outputs, targets)

            # 梯度累积
            loss = losses['total_loss'] / accumulation_steps
            loss.backward()

            # 更新指标
            for key, value in losses.items():
                if isinstance(value, torch.Tensor):
                    epoch_metrics[key] += value.item()
                else:
                    epoch_metrics[key] += value
            num_batches += 1

            # 梯度更新
            if (batch_idx + 1) % accumulation_steps == 0:
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.training_config.get('max_grad_norm', 1.0)
                )

                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()

                self.global_step += 1

                # 日志记录
                if self.global_step % self.training_config.get('logging_steps', 50) == 0:
                    log_metrics = {
                        f'train/{k}': v / num_batches for k, v in epoch_metrics.items()
                    }
                    log_metrics['train/lr'] = self.scheduler.get_last_lr()[0]
                    self.logger.log(log_metrics, self.global_step, self.current_epoch)

            # 更新进度条
            progress_bar.set_postfix({
                'loss': f"{losses['total_loss'].item():.4f}",
                'acc': f"{losses.get('accuracy', torch.tensor(0)).item():.2%}"
            })

        # 计算平均指标
        avg_metrics = {k: v / max(num_batches, 1) for k, v in epoch_metrics.items()}
        return avg_metrics

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """验证"""
        if self.val_dataloader is None:
            return {}

        self.model.eval()
        val_metrics = defaultdict(float)
        num_batches = 0

        for batch in tqdm(self.val_dataloader, desc="Validating", leave=False):
            batch = self._move_batch_to_device(batch)

            outputs = self.model(batch)
            targets = batch.get('ground_truth_actions', batch.get('ground_truths', []))
            losses = self.criterion(outputs, targets)

            for key, value in losses.items():
                if isinstance(value, torch.Tensor):
                    val_metrics[key] += value.item()
                else:
                    val_metrics[key] += value
            num_batches += 1

        avg_metrics = {f'val/{k}': v / max(num_batches, 1) for k, v in val_metrics.items()}
        self.logger.log(avg_metrics, self.global_step, self.current_epoch)

        return avg_metrics

    def _move_batch_to_device(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """移动批次数据到设备，并在 LLM 模式下进行 tokenization"""
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                batch[key] = value.to(self.device)

        # 如果使用 LLM 模式，添加 tokenized 输入
        if self.use_llm and self.tokenizer is not None:
            batch = self._tokenize_for_llm(batch)

        return batch

    def save_checkpoint(self, path: str = None, is_best: bool = False):
        """保存检查点"""
        if path is None:
            path = os.path.join(
                self.save_dir,
                f'checkpoint_epoch{self.current_epoch}_step{self.global_step}.pt'
            )

        checkpoint = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'config': self.config
        }

        torch.save(checkpoint, path)
        print(f"Checkpoint saved: {path}")

        if is_best:
            best_path = os.path.join(self.save_dir, 'best_model.pt')
            torch.save(checkpoint, best_path)
            print(f"Best model saved: {best_path}")

    def load_checkpoint(self, filepath: str):
        """加载检查点"""
        checkpoint = torch.load(filepath, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        self.current_epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))

        print(f"Checkpoint loaded: {filepath}")

    def train(self, num_epochs: int = None):
        if num_epochs is None:
            num_epochs = self.training_config.get('num_epochs', 10)

        print("=" * 60)
        print("D²-AutoTOD Training")
        print("=" * 60)

        # 打印训练模式
        if self.use_llm:
            print("  - Meta-Network + Prompt Generator + LM Loss")
        else:
            print("  - Meta-Network + Prompt Generator + Action Loss")
        print("-" * 60)

        # 打印参数统计
        param_stats = self.model.count_parameters()
        print(f"Total parameters: {param_stats['total']:,}")
        print(f"Trainable parameters: {param_stats['trainable']:,}")
        print(f"Frozen parameters: {param_stats['frozen']:,}")
        print("=" * 60)

        for epoch in range(self.current_epoch, num_epochs):
            self.current_epoch = epoch
            epoch_start_time = time.time()

            # 训练
            train_metrics = self.train_epoch()

            # 验证
            val_metrics = self.validate()

            epoch_time = time.time() - epoch_start_time

            # 打印 epoch 总结
            print(f"\nEpoch {epoch + 1}/{num_epochs} ({epoch_time:.1f}s)")
            print(f"  Train Loss: {train_metrics.get('total_loss', 0):.4f}")
            print(f"  Train Acc:  {train_metrics.get('accuracy', 0):.2%}")

            if val_metrics:
                val_loss = val_metrics.get('val/total_loss', float('inf'))
                print(f"  Val Loss:   {val_loss:.4f}")
                print(f"  Val Acc:    {val_metrics.get('val/accuracy', 0):.2%}")

                # 保存最佳模型
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.save_checkpoint(is_best=True)

                # Early Stopping
                if self.early_stopping(val_loss):
                    print("\nEarly stopping triggered!")
                    break

            # 定期保存
            save_epochs = self.training_config.get('save_epochs', 5)
            if (epoch + 1) % save_epochs == 0:
                self.save_checkpoint()

        # 最终保存
        self.save_checkpoint()
        self.logger.close()

        print("\nTraining completed!")
        print(f"Best validation loss: {self.best_val_loss:.4f}")


def train_d2_autotod(
    train_data_path: str = None,
    val_data_path: str = None,
    config: Dict[str, Any] = None,
    num_epochs: int = None,
    use_llm: bool = False
):

    if config is None:
        config = CONFIG

    if train_data_path is None:
        train_data_path = config['data']['train_data_path']
    if val_data_path is None:
        val_data_path = config['data']['val_data_path']

    # 创建数据加载器
    train_dataloader = create_dataloader(
        train_data_path,
        batch_size=config['training']['batch_size'],
        shuffle=True
    )

    val_dataloader = None
    if os.path.exists(val_data_path):
        val_dataloader = create_dataloader(
            val_data_path,
            batch_size=config['training']['batch_size'],
            shuffle=False
        )

    # 创建训练器
    trainer = D2AutoTODTrainer(
        config=config,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        use_llm=use_llm
    )

    # 开始训练
    trainer.train(num_epochs=num_epochs)

    return trainer


if __name__ == "__main__":
    train_d2_autotod()

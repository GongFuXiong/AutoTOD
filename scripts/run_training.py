#!/usr/bin/env python
"""
D²-AutoTOD Training Script
==========================

训练脚本，支持参数配置和断点续训

使用方法:
    python scripts/run_training.py
    python scripts/run_training.py --epochs 20 --batch_size 8
    python scripts/run_training.py --resume checkpoints/checkpoint_epoch5.pt
"""

import argparse
import os
import sys

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from config import CONFIG
from training.trainer import D2AutoTODTrainer, train_d2_autotod


def main():
    parser = argparse.ArgumentParser(description="D²-AutoTOD Training")

    # 数据参数
    parser.add_argument(
        '--train_data',
        type=str,
        default=None,
        help='Path to training data'
    )
    parser.add_argument(
        '--val_data',
        type=str,
        default=None,
        help='Path to validation data'
    )

    # 训练参数
    parser.add_argument(
        '--epochs',
        type=int,
        default=None,
        help='Number of training epochs'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=None,
        help='Batch size'
    )
    parser.add_argument(
        '--learning_rate',
        type=float,
        default=None,
        help='Learning rate'
    )
    parser.add_argument(
        '--gradient_accumulation',
        type=int,
        default=None,
        help='Gradient accumulation steps'
    )

    # 其他参数
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Path to checkpoint to resume from'
    )
    parser.add_argument(
        '--save_dir',
        type=str,
        default=None,
        help='Directory to save checkpoints'
    )
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        help='Device to use (cuda/cpu)'
    )

    args = parser.parse_args()

    # 更新配置
    config = CONFIG.copy()

    if args.epochs:
        config['training']['num_epochs'] = args.epochs
    if args.batch_size:
        config['training']['batch_size'] = args.batch_size
    if args.learning_rate:
        config['training']['learning_rate'] = args.learning_rate
    if args.gradient_accumulation:
        config['training']['gradient_accumulation_steps'] = args.gradient_accumulation
    if args.save_dir:
        config['paths']['model_save_dir'] = args.save_dir

    # 打印配置
    print("=" * 60)
    print("D²-AutoTOD Training")
    print("=" * 60)
    print(f"\nTraining Configuration:")
    print(f"  Epochs: {config['training'].get('num_epochs', 10)}")
    print(f"  Batch Size: {config['training'].get('batch_size', 4)}")
    print(f"  Learning Rate: {config['training'].get('learning_rate', 1e-4)}")
    print(f"  Device: {args.device or 'auto'}")
    print("=" * 60)

    # 开始训练
    if args.resume:
        # 断点续训
        from data.dataset import create_dataloader

        train_dataloader = create_dataloader(
            args.train_data or config['data']['train_data_path'],
            batch_size=config['training']['batch_size'],
            shuffle=True
        )

        val_dataloader = None
        val_path = args.val_data or config['data']['val_data_path']
        if os.path.exists(val_path):
            val_dataloader = create_dataloader(
                val_path,
                batch_size=config['training']['batch_size'],
                shuffle=False
            )

        trainer = D2AutoTODTrainer(
            config=config,
            train_dataloader=train_dataloader,
            val_dataloader=val_dataloader,
            device=args.device
        )

        trainer.load_checkpoint(args.resume)
        trainer.train(args.epochs or config['training'].get('num_epochs', 10))
    else:
        # 从头训练
        train_d2_autotod(
            train_data_path=args.train_data,
            val_data_path=args.val_data,
            config=config,
            num_epochs=args.epochs
        )

    print("\nTraining completed!")


if __name__ == "__main__":
    main()

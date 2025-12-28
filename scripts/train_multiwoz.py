#!/usr/bin/env python
"""
MultiWOZ 训练脚本
=================

在 MultiWOZ 2.0 数据集上训练 D²-AutoTOD 模型

使用方法:
    python scripts/train_multiwoz.py
    python scripts/train_multiwoz.py --epochs 15 --batch_size 8
    python scripts/train_multiwoz.py --resume checkpoints/multiwoz/checkpoint_epoch5.pt
    python scripts/train_multiwoz.py --use_llm  # 使用完整 LLM 训练（论文方法）
"""

import os
import sys
import argparse
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import CONFIG
from training.trainer import D2AutoTODTrainer
from data.dataset import create_dataloader


def main():
    parser = argparse.ArgumentParser(description="Train D²-AutoTOD on MultiWOZ 2.0")
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--gradient_accumulation', type=int, default=4, help='Gradient accumulation steps')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    parser.add_argument('--save_dir', type=str, default='checkpoints/multiwoz', help='Save directory')
    parser.add_argument('--use_llm', action='store_true',
                        help='Use full LLM training with LM Loss (paper method, requires ~50GB GPU)')
    args = parser.parse_args()

    print("=" * 60)
    print("D²-AutoTOD Training on MultiWOZ 2.0")
    print("=" * 60)

    # 数据路径
    train_data = CONFIG['data']['train_data_path']
    val_data = CONFIG['data']['val_data_path']

    # 检查数据
    if not os.path.exists(train_data):
        print(f"ERROR: Training data not found: {train_data}")
        print("Please run: python data/convert_legacy_data.py --convert-all")
        sys.exit(1)

    # 更新配置
    config = CONFIG.copy()
    config['training'] = config.get('training', {}).copy()
    config['training']['batch_size'] = args.batch_size
    config['training']['num_epochs'] = args.epochs
    config['training']['learning_rate'] = args.learning_rate
    config['training']['gradient_accumulation_steps'] = args.gradient_accumulation

    # 保存目录
    os.makedirs(args.save_dir, exist_ok=True)
    config['paths'] = config.get('paths', {}).copy()
    config['paths']['model_save_dir'] = args.save_dir

    # 打印配置
    print(f"\nConfiguration:")
    print(f"  Train Data: {train_data}")
    print(f"  Val Data:   {val_data}")
    print(f"  Epochs:     {args.epochs}")
    print(f"  Batch Size: {args.batch_size}")
    print(f"  LR:         {args.learning_rate}")
    print(f"  Save Dir:   {args.save_dir}")
    print(f"  Use LLM:    {args.use_llm}")
    print("=" * 60)

    # 加载数据
    print("\nLoading data...")
    train_loader = create_dataloader(train_data, batch_size=args.batch_size, shuffle=True)
    val_loader = create_dataloader(val_data, batch_size=args.batch_size, shuffle=False)

    print(f"  Training samples:   {len(train_loader.dataset)}")
    print(f"  Validation samples: {len(val_loader.dataset)}")

    # 初始化训练器
    print("\nInitializing trainer...")
    trainer = D2AutoTODTrainer(
        config=config,
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        use_llm=args.use_llm
    )

    # 恢复训练
    if args.resume:
        print(f"Resuming from: {args.resume}")
        trainer.load_checkpoint(args.resume)

    # 开始训练
    print("\nStarting training...")
    trainer.train(num_epochs=args.epochs)

    print("\n" + "=" * 60)
    print("Training completed!")
    print(f"Model saved to: {args.save_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()

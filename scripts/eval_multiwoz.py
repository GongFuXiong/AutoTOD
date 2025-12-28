#!/usr/bin/env python
"""
MultiWOZ 评估脚本
=================

在 MultiWOZ 2.0 测试集上评估 D²-AutoTOD 模型

使用方法:
    python scripts/eval_multiwoz.py
    python scripts/eval_multiwoz.py --checkpoint checkpoints/multiwoz/best_model.pt
    python scripts/eval_multiwoz.py --cross_domain  # 跨域评估
"""

import os
import sys
import json
import argparse
from datetime import datetime
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from tqdm import tqdm

from config import CONFIG
from models.d2_autotod import D2AutoTODForTraining
from evaluation.evaluator import D2AutoTODEvaluator


def load_model(checkpoint_path: str, device: str, use_llm: bool = False):
    """加载模型"""
    print(f"Loading model from: {checkpoint_path}")
    print(f"  Use LLM: {use_llm}")

    model = D2AutoTODForTraining(use_llm=use_llm)
    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")
        print(f"  Best Val Loss: {checkpoint.get('best_val_loss', 'N/A')}")
    else:
        model.load_state_dict(checkpoint, strict=False)

    model = model.to(device)
    model.eval()
    return model


def run_evaluation(model, test_data_path: str, output_dir: str, device: str):
    """运行评估"""
    evaluator = D2AutoTODEvaluator(model, device=device)

    result = evaluator.evaluate_dataset(
        test_data_path=test_data_path,
        save_predictions=True,
        output_dir=output_dir
    )

    return result


def run_cross_domain_evaluation(model, test_data_path: str, output_dir: str, device: str):
    """跨域评估"""
    print("\nRunning cross-domain evaluation...")

    # 加载测试数据
    with open(test_data_path) as f:
        all_samples = json.load(f)

    # MultiWOZ domains
    domains = ['restaurant', 'hotel', 'attraction', 'train', 'taxi']
    domain_samples = {d: [] for d in domains}
    domain_samples['other'] = []

    # 按 domain 分组
    for sample in all_samples:
        found = False
        dialogue_id = sample.get('dialogue_id', '').lower()
        user_utt = sample.get('user_utterance', '').lower()

        for domain in domains:
            if domain in dialogue_id or domain in user_utt:
                domain_samples[domain].append(sample)
                found = True
                break

        if not found:
            domain_samples['other'].append(sample)

    # 评估每个 domain
    evaluator = D2AutoTODEvaluator(model, device=device)
    results = {}

    print("\n" + "=" * 70)
    print(f"{'Domain':<15} {'Samples':<10} {'Action Acc':<12} {'BLEU':<10} {'Combined':<10}")
    print("-" * 70)

    for domain, samples in domain_samples.items():
        if len(samples) < 10:
            continue

        # 临时保存数据
        temp_file = f"/tmp/mwoz_{domain}_test.json"
        with open(temp_file, 'w') as f:
            json.dump(samples, f)

        result = evaluator.evaluate_dataset(
            test_data_path=temp_file,
            save_predictions=False
        )

        metrics = result.metrics
        results[domain] = metrics

        print(f"{domain:<15} {len(samples):<10} "
              f"{metrics.get('action_type_accuracy', 0):<12.4f} "
              f"{metrics.get('bleu_score', 0):<10.4f} "
              f"{metrics.get('combined_score', 0):<10.4f}")

        os.remove(temp_file)

    print("=" * 70)

    # 保存跨域结果
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_file = os.path.join(output_dir, f"multiwoz_cross_domain_{timestamp}.json")
    with open(result_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nCross-domain results saved to: {result_file}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate D²-AutoTOD on MultiWOZ 2.0")
    parser.add_argument('--checkpoint', type=str, default='checkpoints/multiwoz/best_model.pt',
                        help='Path to model checkpoint')
    parser.add_argument('--test_data', type=str, default=None,
                        help='Path to test data (default: from config)')
    parser.add_argument('--output_dir', type=str, default='eval_results/multiwoz',
                        help='Output directory')
    parser.add_argument('--cross_domain', action='store_true',
                        help='Run cross-domain evaluation')
    parser.add_argument('--device', type=str, default=None,
                        help='Device (cuda/cpu)')
    parser.add_argument('--use_llm', action='store_true',
                        help='Use LLM for response generation')
    args = parser.parse_args()

    print("=" * 60)
    print("D²-AutoTOD Evaluation on MultiWOZ 2.0")
    print("=" * 60)

    # 设置
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    test_data = args.test_data or CONFIG['data']['test_data_path']
    os.makedirs(args.output_dir, exist_ok=True)

    # 检查文件
    if not os.path.exists(args.checkpoint):
        # 尝试其他路径
        alt_paths = [
            'checkpoints/best_model.pt',
            'checkpoints/multiwoz/best_model.pt'
        ]
        for alt in alt_paths:
            if os.path.exists(alt):
                args.checkpoint = alt
                break
        else:
            print(f"ERROR: Checkpoint not found: {args.checkpoint}")
            sys.exit(1)

    if not os.path.exists(test_data):
        print(f"ERROR: Test data not found: {test_data}")
        sys.exit(1)

    print(f"\nConfiguration:")
    print(f"  Checkpoint: {args.checkpoint}")
    print(f"  Test Data:  {test_data}")
    print(f"  Device:     {device}")
    print(f"  Use LLM:    {args.use_llm}")
    print("=" * 60)

    # 加载模型
    model = load_model(args.checkpoint, device, use_llm=args.use_llm)

    # 运行评估
    if args.cross_domain:
        run_cross_domain_evaluation(model, test_data, args.output_dir, device)
    else:
        result = run_evaluation(model, test_data, args.output_dir, device)

        # 打印结果
        metrics = result.metrics
        print("\n" + "=" * 60)
        print("Final Results")
        print("=" * 60)
        print(f"  Action Type Accuracy: {metrics.get('action_type_accuracy', 0):.4f}")
        print(f"  API Name Accuracy:    {metrics.get('api_name_accuracy', 0):.4f}")
        print(f"  Entity F1:            {metrics.get('entity_f1', 0):.4f}")
        print(f"  BLEU Score:           {metrics.get('bleu_score', 0):.4f}")
        print(f"  Inform Rate:          {metrics.get('inform_rate', 0):.4f}")
        print(f"  Success Rate:         {metrics.get('success_rate', 0):.4f}")
        print(f"  Combined Score:       {metrics.get('combined_score', 0):.4f}")
        print("=" * 60)


if __name__ == "__main__":
    main()

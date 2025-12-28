#!/usr/bin/env python
"""
D²-AutoTOD 实验脚本
===================

支持 MultiWOZ 和 SGD 数据集的完整实验流程

使用方法:
    # MultiWOZ 实验
    python scripts/run_experiments.py --dataset multiwoz --mode full

    # SGD 实验
    python scripts/run_experiments.py --dataset sgd --mode full

    # 仅评估
    python scripts/run_experiments.py --dataset multiwoz --mode eval --checkpoint checkpoints/best_model.pt

    # 跨域评估
    python scripts/run_experiments.py --dataset multiwoz --mode cross_domain
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def download_sgd_data(data_dir: str = "data/sgd"):
    """下载 SGD 数据集"""
    import urllib.request
    import zipfile

    sgd_url = "https://github.com/google-research-datasets/dstc8-schema-guided-dialogue/archive/refs/heads/master.zip"

    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    zip_path = data_path / "sgd.zip"

    if not (data_path / "train").exists():
        print("Downloading SGD dataset...")
        urllib.request.urlretrieve(sgd_url, zip_path)

        print("Extracting...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(data_path)

        # 移动文件到正确位置
        extracted = data_path / "dstc8-schema-guided-dialogue-master"
        for split in ["train", "dev", "test"]:
            src = extracted / split
            dst = data_path / split
            if src.exists() and not dst.exists():
                src.rename(dst)

        zip_path.unlink()
        print("SGD dataset ready")
    else:
        print("SGD dataset already exists")

    return str(data_path)


def preprocess_sgd(sgd_dir: str, output_dir: str = "data"):
    """预处理 SGD 数据集为统一格式"""
    from data.schema import ActionType

    output_path = Path(output_dir)

    def process_split(split_name: str, split_dir: str):
        samples = []
        split_path = Path(split_dir)

        # 读取 schema
        schema_file = split_path / "schema.json"
        schemas = {}
        if schema_file.exists():
            with open(schema_file) as f:
                for s in json.load(f):
                    schemas[s["service_name"]] = s

        # 处理对话文件
        for dialogue_file in sorted(split_path.glob("dialogues_*.json")):
            with open(dialogue_file) as f:
                dialogues = json.load(f)

            for dialogue in dialogues:
                dialogue_id = dialogue["dialogue_id"]
                history = []

                for turn_idx, turn in enumerate(dialogue["turns"]):
                    speaker = turn["speaker"].lower()
                    utterance = turn["utterance"]

                    if speaker == "user":
                        # 提取用户意图和槽位
                        frames = turn.get("frames", [])

                        # 构建样本
                        sample = {
                            "dialogue_id": dialogue_id,
                            "turn_id": turn_idx,
                            "user_utterance": utterance,
                            "dialogue_history": [
                                {"role": h["role"], "utterance": h["utterance"]}
                                for h in history
                            ],
                            "last_action": {
                                "action_type": "NO_ACTION" if turn_idx == 0 else "RESPONSE",
                                "api_name": None,
                                "parameters": None,
                                "api_result": "NO_FEEDBACK"
                            },
                            "ground_truth_action": {
                                "action_type": "RESPONSE",
                                "api_name": None,
                                "parameters": None,
                                "text": ""
                            },
                            "metadata": {
                                "dataset": "sgd",
                                "services": [f.get("service") for f in frames if f.get("service")]
                            }
                        }

                        # 检查是否需要 API 调用
                        for frame in frames:
                            if frame.get("state", {}).get("active_intent") not in [None, "NONE"]:
                                intent = frame["state"]["active_intent"]
                                slots = frame["state"].get("slot_values", {})

                                if "request" in intent.lower() or "book" in intent.lower():
                                    sample["ground_truth_action"]["action_type"] = "API_CALL"
                                    sample["ground_truth_action"]["api_name"] = intent
                                    sample["ground_truth_action"]["parameters"] = {
                                        k: v[0] if v else None
                                        for k, v in slots.items()
                                    }

                        samples.append(sample)

                    history.append({"role": speaker, "utterance": utterance})

                    # 更新 ground_truth 的响应文本
                    if speaker == "system" and samples:
                        samples[-1]["ground_truth_action"]["text"] = utterance

        return samples

    # 处理各个分割
    sgd_path = Path(sgd_dir)

    for split, out_name in [("train", "sgd_train_data.json"),
                            ("dev", "sgd_val_data.json"),
                            ("test", "sgd_test_data.json")]:
        split_dir = sgd_path / split
        if split_dir.exists():
            print(f"Processing SGD {split}...")
            samples = process_split(split, str(split_dir))

            out_file = output_path / out_name
            with open(out_file, 'w') as f:
                json.dump(samples, f, indent=2)

            print(f"  -> {out_file} ({len(samples)} samples)")


def run_training(
    data_path: str,
    val_data_path: str = None,
    save_dir: str = "checkpoints",
    epochs: int = 10,
    batch_size: int = 4,
    learning_rate: float = 1e-4,
    experiment_name: str = None
):
    """运行训练"""
    from config import CONFIG
    from models.d2_autotod import D2AutoTODForTraining
    from training.trainer import D2AutoTODTrainer
    from data.dataset import create_dataloader

    # 设置实验目录
    if experiment_name:
        save_dir = os.path.join(save_dir, experiment_name)
    os.makedirs(save_dir, exist_ok=True)

    # 更新配置
    config = CONFIG.copy()
    config['training'] = config.get('training', {}).copy()
    config['training']['batch_size'] = batch_size
    config['training']['num_epochs'] = epochs
    config['training']['learning_rate'] = learning_rate
    config['paths'] = config.get('paths', {}).copy()
    config['paths']['model_save_dir'] = save_dir

    # 加载数据
    print(f"Loading training data: {data_path}")
    train_loader = create_dataloader(data_path, batch_size=batch_size, shuffle=True)

    val_loader = None
    if val_data_path and os.path.exists(val_data_path):
        print(f"Loading validation data: {val_data_path}")
        val_loader = create_dataloader(val_data_path, batch_size=batch_size, shuffle=False)

    print(f"Training samples: {len(train_loader.dataset)}")
    if val_loader:
        print(f"Validation samples: {len(val_loader.dataset)}")

    # 初始化训练器
    trainer = D2AutoTODTrainer(
        config=config,
        train_dataloader=train_loader,
        val_dataloader=val_loader
    )

    # 训练
    trainer.train(num_epochs=epochs)

    return os.path.join(save_dir, "best_model.pt")


def run_evaluation(
    model_path: str,
    test_data_path: str,
    output_dir: str = "eval_results",
    dataset_name: str = "multiwoz"
):
    """运行评估"""
    from evaluation.evaluator import D2AutoTODEvaluator
    from data.dataset import create_dataloader
    import torch

    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading model: {model_path}")
    print(f"Loading test data: {test_data_path}")

    # 加载模型 - 使用训练模型以支持 action_classifier
    from models.d2_autotod import D2AutoTODForTraining

    model = D2AutoTODForTraining()
    checkpoint = torch.load(model_path, map_location='cpu')
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    else:
        model.load_state_dict(checkpoint, strict=False)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()

    # 加载测试数据
    test_loader = create_dataloader(test_data_path, batch_size=1, shuffle=False)

    # 评估
    evaluator = D2AutoTODEvaluator(model, device=device)
    eval_result = evaluator.evaluate_dataset(
        test_data_path=test_data_path,
        save_predictions=True,
        output_dir=output_dir
    )

    results = eval_result.metrics

    # 保存结果
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_file = os.path.join(output_dir, f"{dataset_name}_results_{timestamp}.json")

    with open(result_file, 'w') as f:
        json.dump(results, f, indent=2)

    # 打印结果
    print("\n" + "=" * 60)
    print(f"Evaluation Results ({dataset_name.upper()})")
    print("=" * 60)
    print(f"Action Type Acc:  {results.get('action_type_accuracy', 0):.4f}")
    print(f"API Name Acc:     {results.get('api_name_accuracy', 0):.4f}")
    print(f"Entity F1:        {results.get('entity_f1', 0):.4f}")
    print(f"BLEU:             {results.get('bleu_score', 0):.4f}")
    print(f"Inform Rate:      {results.get('inform_rate', 0):.4f}")
    print(f"Success Rate:     {results.get('success_rate', 0):.4f}")
    print(f"Combined Score:   {results.get('combined_score', 0):.4f}")
    print("=" * 60)
    print(f"Results saved to: {result_file}")

    return results


def run_cross_domain_evaluation(
    model_path: str,
    test_data_path: str,
    output_dir: str = "eval_results"
):
    """跨域评估 - 按 domain 分别评估"""
    from data.dataset import D2AutoTODDataset
    from evaluation.evaluator import D2AutoTODEvaluator
    import torch

    os.makedirs(output_dir, exist_ok=True)

    # 加载测试数据
    with open(test_data_path) as f:
        all_samples = json.load(f)

    # 按 domain 分组
    domain_samples = {}
    for sample in all_samples:
        # 从 dialogue_id 或 metadata 提取 domain
        dialogue_id = sample.get('dialogue_id', '')

        # MultiWOZ dialogue IDs: MUL0001.json, SNG0001.json, etc.
        if dialogue_id.startswith('MUL') or dialogue_id.startswith('SNG'):
            # 从 metadata 获取 domain
            metadata = sample.get('metadata', {})
            domains = metadata.get('domains', ['general'])
            for domain in domains:
                if domain not in domain_samples:
                    domain_samples[domain] = []
                domain_samples[domain].append(sample)
        else:
            # SGD - 从 services 获取
            metadata = sample.get('metadata', {})
            services = metadata.get('services', ['general'])
            for service in services:
                domain = service.split('_')[0] if '_' in service else service
                if domain not in domain_samples:
                    domain_samples[domain] = []
                domain_samples[domain].append(sample)

    # 加载模型 - 使用训练模型以支持 action_classifier
    from models.d2_autotod import D2AutoTODForTraining

    model = D2AutoTODForTraining()
    checkpoint = torch.load(model_path, map_location='cpu')
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    else:
        model.load_state_dict(checkpoint, strict=False)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()

    evaluator = D2AutoTODEvaluator(model, device=device)

    # 评估每个 domain
    all_results = {}
    print("\n" + "=" * 60)
    print("Cross-Domain Evaluation Results")
    print("=" * 60)
    print(f"{'Domain':<15} {'Samples':<10} {'Action Acc':<12} {'BLEU':<10} {'Combined':<10}")
    print("-" * 60)

    for domain, samples in sorted(domain_samples.items()):
        if len(samples) < 10:  # 跳过样本太少的 domain
            continue

        # 创建临时数据文件
        temp_file = f"/tmp/temp_{domain}_test.json"
        with open(temp_file, 'w') as f:
            json.dump(samples, f)

        from data.dataset import create_dataloader
        loader = create_dataloader(temp_file, batch_size=1, shuffle=False)

        results = evaluator.evaluate(loader)
        all_results[domain] = results

        print(f"{domain:<15} {len(samples):<10} {results.get('action_accuracy', 0):<12.4f} "
              f"{results.get('bleu', 0):<10.4f} {results.get('combined_score', 0):<10.4f}")

        os.remove(temp_file)

    print("=" * 60)

    # 保存结果
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_file = os.path.join(output_dir, f"cross_domain_results_{timestamp}.json")
    with open(result_file, 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"Results saved to: {result_file}")

    return all_results


def run_full_experiment(dataset: str, config: dict):
    """运行完整实验"""
    print(f"\n{'='*60}")
    print(f"Running Full Experiment: {dataset.upper()}")
    print(f"{'='*60}\n")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_name = f"{dataset}_{timestamp}"

    # 数据准备
    if dataset == "multiwoz":
        train_data = "data/train_data.json"
        val_data = "data/val_data.json"
        test_data = "data/test_data.json"

        if not os.path.exists(train_data):
            print("Converting MultiWOZ data...")
            os.system("python data/convert_legacy_data.py --convert-all")

    elif dataset == "sgd":
        train_data = "data/sgd_train_data.json"
        val_data = "data/sgd_val_data.json"
        test_data = "data/sgd_test_data.json"

        if not os.path.exists(train_data):
            print("Preparing SGD data...")
            sgd_dir = download_sgd_data()
            preprocess_sgd(sgd_dir)

    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    # 训练
    print("\n[Step 1] Training...")
    model_path = run_training(
        data_path=train_data,
        val_data_path=val_data,
        save_dir="checkpoints",
        epochs=config.get('epochs', 10),
        batch_size=config.get('batch_size', 4),
        learning_rate=config.get('learning_rate', 1e-4),
        experiment_name=experiment_name
    )

    # 评估
    print("\n[Step 2] Evaluation...")
    results = run_evaluation(
        model_path=model_path,
        test_data_path=test_data,
        output_dir=f"eval_results/{experiment_name}",
        dataset_name=dataset
    )

    # 跨域评估
    print("\n[Step 3] Cross-Domain Evaluation...")
    cross_results = run_cross_domain_evaluation(
        model_path=model_path,
        test_data_path=test_data,
        output_dir=f"eval_results/{experiment_name}"
    )

    return {
        'model_path': model_path,
        'overall_results': results,
        'cross_domain_results': cross_results
    }


def main():
    parser = argparse.ArgumentParser(description="D²-AutoTOD Experiments")

    parser.add_argument('--dataset', type=str, choices=['multiwoz', 'sgd', 'both'],
                        default='multiwoz', help='Dataset to use')
    parser.add_argument('--mode', type=str,
                        choices=['full', 'train', 'eval', 'cross_domain', 'prepare_data'],
                        default='full', help='Experiment mode')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to checkpoint (for eval mode)')
    parser.add_argument('--epochs', type=int, default=10, help='Training epochs')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--output_dir', type=str, default='eval_results',
                        help='Output directory for results')

    args = parser.parse_args()

    config = {
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.learning_rate
    }

    if args.mode == 'prepare_data':
        if args.dataset in ['sgd', 'both']:
            sgd_dir = download_sgd_data()
            preprocess_sgd(sgd_dir)
        if args.dataset in ['multiwoz', 'both']:
            os.system("python data/convert_legacy_data.py --convert-all")

    elif args.mode == 'train':
        if args.dataset == 'multiwoz':
            run_training("data/train_data.json", "data/val_data.json",
                        epochs=args.epochs, batch_size=args.batch_size)
        elif args.dataset == 'sgd':
            run_training("data/sgd_train_data.json", "data/sgd_val_data.json",
                        epochs=args.epochs, batch_size=args.batch_size)

    elif args.mode == 'eval':
        if not args.checkpoint:
            args.checkpoint = "checkpoints/best_model.pt"

        test_data = "data/test_data.json" if args.dataset == 'multiwoz' else "data/sgd_test_data.json"
        run_evaluation(args.checkpoint, test_data, args.output_dir, args.dataset)

    elif args.mode == 'cross_domain':
        if not args.checkpoint:
            args.checkpoint = "checkpoints/best_model.pt"

        test_data = "data/test_data.json" if args.dataset == 'multiwoz' else "data/sgd_test_data.json"
        run_cross_domain_evaluation(args.checkpoint, test_data, args.output_dir)

    elif args.mode == 'full':
        if args.dataset == 'both':
            for ds in ['multiwoz', 'sgd']:
                run_full_experiment(ds, config)
        else:
            run_full_experiment(args.dataset, config)


if __name__ == "__main__":
    main()

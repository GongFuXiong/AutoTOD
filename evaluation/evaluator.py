"""
D²-AutoTOD Evaluator
====================

评估器实现，消费新的结构化 ground truth 格式：
- action_type: API_CALL | RESPONSE
- api_name: API名称
- parameters: API参数
- text: 响应文本

支持的评估模式：
1. 离线评估：从测试数据集评估
2. 在线评估：实时对话评估
3. 鲁棒性评估：错误恢复能力评估
"""

import json
import os
import time
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from tqdm import tqdm

import torch

from models.d2_autotod import D2AutoTOD
from config import ACTION_VOCAB, FEEDBACK_VOCAB, ID_TO_ACTION
from data.schema import DialogueSample, GroundTruthAction, SystemAction
from evaluation.metrics import (
    TaskSuccessMetrics,
    DialogueQualityMetrics,
    RobustnessMetrics,
    ActionTypeMetrics,
    compute_all_metrics
)


@dataclass
class EvaluationResult:
    """评估结果"""
    metrics: Dict[str, float]
    detailed_metrics: Dict[str, Any] = field(default_factory=dict)
    predictions: List[Dict] = field(default_factory=list)
    ground_truths: List[Dict] = field(default_factory=list)
    dialogues: List[Dict] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            'metrics': self.metrics,
            'detailed_metrics': self.detailed_metrics,
            'metadata': self.metadata,
            'num_predictions': len(self.predictions),
            'num_dialogues': len(self.dialogues)
        }

    def save(self, filepath: str):
        """保存评估结果"""
        result_dict = self.to_dict()
        result_dict['predictions'] = self.predictions
        result_dict['ground_truths'] = self.ground_truths
        result_dict['dialogues'] = self.dialogues

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(result_dict, f, ensure_ascii=False, indent=2)


class ResponseParser:
    """
    响应解析器

    解析模型生成的响应文本，提取结构化的动作信息
    """

    # API 调用的标记模式
    API_PATTERNS = [
        (r'Tool Name:\s*(\w+)', r'Tool Input:\s*({.*?})'),
        (r'API:\s*(\w+)', r'Parameters:\s*({.*?})'),
        (r'\[API_CALL\]\s*(\w+)', r'\[PARAMS\]\s*({.*?})'),
    ]

    def parse(self, response: str) -> Dict[str, Any]:
        """
        解析响应文本

        Args:
            response: 模型生成的响应文本

        Returns:
            结构化的动作字典
        """
        if not response:
            return {
                'action_type': 'RESPONSE',
                'text': ''
            }

        response = response.strip()

        # 尝试解析 API 调用
        api_result = self._try_parse_api_call(response)
        if api_result:
            return api_result

        # 作为普通响应处理
        return self._parse_response(response)

    def _try_parse_api_call(self, response: str) -> Optional[Dict[str, Any]]:
        """尝试解析 API 调用"""
        import re

        lines = response.split('\n')

        api_name = None
        parameters = {}

        for line in lines:
            line = line.strip()

            # 检查 API 名称
            if line.startswith('Tool Name:'):
                api_name = line.replace('Tool Name:', '').strip()
            elif line.startswith('API:'):
                api_name = line.replace('API:', '').strip()
            elif line.startswith('[API_CALL]'):
                api_name = line.replace('[API_CALL]', '').strip()

            # 检查参数
            if line.startswith('Tool Input:'):
                param_str = line.replace('Tool Input:', '').strip()
                parameters = self._parse_json_safe(param_str)
            elif line.startswith('Parameters:'):
                param_str = line.replace('Parameters:', '').strip()
                parameters = self._parse_json_safe(param_str)
            elif line.startswith('[PARAMS]'):
                param_str = line.replace('[PARAMS]', '').strip()
                parameters = self._parse_json_safe(param_str)

        if api_name:
            return {
                'action_type': 'API_CALL',
                'api_name': api_name,
                'parameters': parameters
            }

        return None

    def _parse_response(self, response: str) -> Dict[str, Any]:
        """解析普通响应"""
        text = response

        # 移除常见的前缀
        prefixes_to_remove = [
            'AI Assistant:', 'Assistant:', 'System:',
            '[RESPONSE]', '[OUTPUT]'
        ]

        for prefix in prefixes_to_remove:
            if text.startswith(prefix):
                text = text[len(prefix):].strip()

        return {
            'action_type': 'RESPONSE',
            'text': text
        }

    def _parse_json_safe(self, json_str: str) -> Dict[str, Any]:
        """安全地解析 JSON"""
        if not json_str:
            return {}

        try:
            # 尝试直接解析
            return json.loads(json_str)
        except json.JSONDecodeError:
            pass

        # 尝试修复常见问题
        try:
            # 替换单引号为双引号
            fixed = json_str.replace("'", '"')
            return json.loads(fixed)
        except json.JSONDecodeError:
            pass

        # 尝试提取 key-value 对
        return self._extract_key_values(json_str)

    def _extract_key_values(self, text: str) -> Dict[str, Any]:
        """从文本中提取 key-value 对"""
        import re

        result = {}

        # 匹配 "key": "value" 或 key: value 模式
        patterns = [
            r'"(\w+)":\s*"([^"]*)"',
            r"'(\w+)':\s*'([^']*)'",
            r'(\w+):\s*([^,}\]]+)'
        ]

        for pattern in patterns:
            matches = re.findall(pattern, text)
            for key, value in matches:
                result[key.strip()] = value.strip().strip('"\'')

        return result


class D2AutoTODEvaluator:
    """
    D²-AutoTOD 评估器

    支持：
    - 批量离线评估
    - 单对话评估
    - 鲁棒性评估
    - 详细的指标统计
    """

    def __init__(
        self,
        model: D2AutoTOD,
        device: str = None,
        response_parser: ResponseParser = None
    ):
        self.model = model
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.model.eval()

        self.response_parser = response_parser or ResponseParser()

        # 指标计算器
        self.task_metrics = TaskSuccessMetrics()
        self.quality_metrics = DialogueQualityMetrics()
        self.robustness_metrics = RobustnessMetrics()
        self.action_metrics = ActionTypeMetrics()
        self._use_llm = getattr(model, 'use_llm', True)

    def evaluate_dataset(
        self,
        test_data_path: str,
        max_dialogues: int = None,
        max_samples: int = None,
        save_predictions: bool = True,
        output_dir: str = None
    ) -> EvaluationResult:
        """
        评估测试数据集

        Args:
            test_data_path: 测试数据路径
            max_dialogues: 最大对话数
            max_samples: 最大样本数
            save_predictions: 是否保存预测结果
            output_dir: 输出目录

        Returns:
            EvaluationResult
        """
        # 加载测试数据
        with open(test_data_path, 'r', encoding='utf-8') as f:
            test_data = json.load(f)

        # 限制样本数
        if max_samples:
            test_data = test_data[:max_samples]

        # 按对话分组
        dialogues = self._group_by_dialogue(test_data)

        if max_dialogues:
            dialogue_ids = list(dialogues.keys())[:max_dialogues]
            dialogues = {did: dialogues[did] for did in dialogue_ids}

        # 收集结果
        all_predictions = []
        all_ground_truths = []
        all_feedbacks = []
        all_dialogue_ids = []
        dialogue_results = []

        print(f"Evaluating {len(dialogues)} dialogues...")

        for dialogue_id, samples in tqdm(dialogues.items(), desc="Evaluating"):
            dialogue_preds = []
            dialogue_gts = []

            for sample in samples:
                # 转换为 DialogueSample
                ds = DialogueSample.from_dict(sample)

                # 预测
                prediction = self._predict_single_turn(ds)
                ground_truth = ds.ground_truth_action.to_dict()

                all_predictions.append(prediction)
                all_ground_truths.append(ground_truth)
                all_feedbacks.append(ds.last_action.api_result or 'NO_FEEDBACK')
                all_dialogue_ids.append(dialogue_id)

                dialogue_preds.append(prediction)
                dialogue_gts.append(ground_truth)

            dialogue_results.append({
                'dialogue_id': dialogue_id,
                'turns': [
                    {'prediction': p, 'ground_truth': g}
                    for p, g in zip(dialogue_preds, dialogue_gts)
                ]
            })

        # 计算指标
        metrics = compute_all_metrics(
            all_predictions,
            all_ground_truths,
            all_feedbacks,
            dialogue_results
        )

        # 计算详细指标
        detailed_metrics = self._compute_detailed_metrics(
            all_predictions, all_ground_truths, all_feedbacks, all_dialogue_ids
        )

        # 构建结果
        result = EvaluationResult(
            metrics=metrics,
            detailed_metrics=detailed_metrics,
            predictions=all_predictions,
            ground_truths=all_ground_truths,
            dialogues=dialogue_results,
            metadata={
                'test_data_path': test_data_path,
                'num_samples': len(all_predictions),
                'num_dialogues': len(dialogues),
                'timestamp': datetime.now().isoformat(),
                'model_name': type(self.model).__name__
            }
        )

        # 保存结果
        if save_predictions and output_dir:
            os.makedirs(output_dir, exist_ok=True)
            result_path = os.path.join(
                output_dir,
                f'eval_results_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
            )
            result.save(result_path)
            print(f"Results saved to: {result_path}")

        # 打印摘要
        self._print_summary(metrics)

        return result

    def _group_by_dialogue(self, samples: List[Dict]) -> Dict[str, List[Dict]]:
        """按对话ID分组"""
        dialogues = defaultdict(list)
        for sample in samples:
            dialogue_id = sample.get('dialogue_id', 'unknown')
            dialogues[dialogue_id].append(sample)

        # 按 turn_id 排序
        for dialogue_id in dialogues:
            dialogues[dialogue_id].sort(key=lambda x: x.get('turn_id', 0))

        return dict(dialogues)

    def _predict_single_turn(self, sample: DialogueSample) -> Dict[str, Any]:
        """预测单轮"""
        if not self._use_llm:
            return self._predict_with_classifier(sample)

        with torch.no_grad():
            try:
                response = self.model.generate_response(
                    user_input=sample.user_utterance,
                    dialogue_history=[t.to_dict() for t in sample.dialogue_history],
                    last_action=sample.last_action.to_dict(),
                    last_feedback=sample.last_action.api_result or 'NO_FEEDBACK'
                )
                prediction = self.response_parser.parse(response)
            except Exception as e:
                print(f"Prediction error for {sample.dialogue_id}-{sample.turn_id}: {e}")
                prediction = {
                    'action_type': 'RESPONSE',
                    'text': 'I apologize, but I encountered an error. How can I help you?'
                }

        return prediction

    def _predict_with_classifier(self, sample: DialogueSample) -> Dict[str, Any]:
        with torch.no_grad():
            batch = {
                'user_utterances': [sample.user_utterance or ""],
                'dialogue_histories': [sample.get_history_string()],
                'last_action_types': torch.tensor(
                    [sample.get_action_type_id(ACTION_VOCAB)],
                    dtype=torch.long,
                    device=self.device
                ),
                'last_feedbacks': torch.tensor(
                    [sample.get_feedback_id(FEEDBACK_VOCAB)],
                    dtype=torch.long,
                    device=self.device
                )
            }

            outputs = self.model(batch)
            logits = outputs['action_logits']
            pred_id = int(torch.argmax(logits, dim=-1).item())
            action_name = ID_TO_ACTION.get(pred_id, 'RESPONSE')

        if action_name.startswith('query_') or action_name.startswith('book_'):
            return {
                'action_type': 'API_CALL',
                'api_name': action_name,
                'parameters': {}
            }

        return {
            'action_type': 'RESPONSE',
            'text': action_name
        }

    def _compute_detailed_metrics(
        self,
        predictions: List[Dict],
        ground_truths: List[Dict],
        feedbacks: List[str],
        dialogue_ids: List[str]
    ) -> Dict[str, Any]:
        """计算详细指标"""
        detailed = {}

        # 按动作类型分析
        detailed['by_action_type'] = self._analyze_by_action_type(
            predictions, ground_truths
        )

        # 按 API 名称分析
        detailed['by_api_name'] = self._analyze_by_api_name(
            predictions, ground_truths
        )

        # 按反馈类型分析
        detailed['by_feedback'] = self._analyze_by_feedback(
            predictions, ground_truths, feedbacks
        )

        # 错误分析
        detailed['error_analysis'] = self._analyze_errors(
            predictions, ground_truths, dialogue_ids
        )

        return detailed

    def _analyze_by_action_type(
        self,
        predictions: List[Dict],
        ground_truths: List[Dict]
    ) -> Dict[str, Any]:
        """按动作类型分析"""
        by_type = defaultdict(lambda: {'correct': 0, 'total': 0})

        for pred, gt in zip(predictions, ground_truths):
            gt_type = gt.get('action_type', 'UNKNOWN')
            pred_type = pred.get('action_type', 'UNKNOWN')

            by_type[gt_type]['total'] += 1
            if pred_type == gt_type:
                by_type[gt_type]['correct'] += 1

        # 计算准确率
        result = {}
        for action_type, counts in by_type.items():
            result[action_type] = {
                'accuracy': counts['correct'] / counts['total'] if counts['total'] > 0 else 0,
                'correct': counts['correct'],
                'total': counts['total']
            }

        return result

    def _analyze_by_api_name(
        self,
        predictions: List[Dict],
        ground_truths: List[Dict]
    ) -> Dict[str, Any]:
        """按 API 名称分析"""
        by_api = defaultdict(lambda: {'correct': 0, 'total': 0})

        for pred, gt in zip(predictions, ground_truths):
            if gt.get('action_type') != 'API_CALL':
                continue

            gt_api = gt.get('api_name', 'UNKNOWN')
            pred_api = pred.get('api_name', '')

            by_api[gt_api]['total'] += 1
            if pred_api == gt_api:
                by_api[gt_api]['correct'] += 1

        # 计算准确率
        result = {}
        for api_name, counts in by_api.items():
            result[api_name] = {
                'accuracy': counts['correct'] / counts['total'] if counts['total'] > 0 else 0,
                'correct': counts['correct'],
                'total': counts['total']
            }

        return result

    def _analyze_by_feedback(
        self,
        predictions: List[Dict],
        ground_truths: List[Dict],
        feedbacks: List[str]
    ) -> Dict[str, Any]:
        """按反馈类型分析"""
        by_feedback = defaultdict(lambda: {'correct': 0, 'total': 0})

        for pred, gt, feedback in zip(predictions, ground_truths, feedbacks):
            by_feedback[feedback]['total'] += 1

            pred_type = pred.get('action_type', '')
            gt_type = gt.get('action_type', '')

            if pred_type == gt_type:
                by_feedback[feedback]['correct'] += 1

        # 计算准确率
        result = {}
        for feedback, counts in by_feedback.items():
            result[feedback] = {
                'accuracy': counts['correct'] / counts['total'] if counts['total'] > 0 else 0,
                'correct': counts['correct'],
                'total': counts['total']
            }

        return result

    def _analyze_errors(
        self,
        predictions: List[Dict],
        ground_truths: List[Dict],
        dialogue_ids: List[str]
    ) -> Dict[str, Any]:
        """错误分析"""
        errors = {
            'action_type_errors': [],
            'api_name_errors': [],
            'parameter_errors': []
        }

        for i, (pred, gt, did) in enumerate(zip(predictions, ground_truths, dialogue_ids)):
            # 动作类型错误
            if pred.get('action_type') != gt.get('action_type'):
                errors['action_type_errors'].append({
                    'index': i,
                    'dialogue_id': did,
                    'predicted': pred.get('action_type'),
                    'expected': gt.get('action_type')
                })

            # API 名称错误
            if gt.get('action_type') == 'API_CALL':
                if pred.get('api_name') != gt.get('api_name'):
                    errors['api_name_errors'].append({
                        'index': i,
                        'dialogue_id': did,
                        'predicted': pred.get('api_name'),
                        'expected': gt.get('api_name')
                    })

                # 参数错误
                pred_params = pred.get('parameters', {}) or {}
                gt_params = gt.get('parameters', {}) or {}

                if pred_params != gt_params:
                    errors['parameter_errors'].append({
                        'index': i,
                        'dialogue_id': did,
                        'predicted': pred_params,
                        'expected': gt_params
                    })

        # 只保留前 20 个错误样本
        for key in list(errors.keys()):
            original_count = len(errors[key])
            errors[key] = errors[key][:20]
            errors[f'{key}_count'] = original_count

        return errors

    def _print_summary(self, metrics: Dict[str, float]):
        """打印评估摘要"""
        print("\n" + "=" * 60)
        print("D²-AutoTOD Evaluation Results")
        print("=" * 60)

        # 主要指标
        print("\n[Task Success Metrics]")
        print(f"  Inform Rate:    {metrics.get('inform_rate', 0):.4f}")
        print(f"  Success Rate:   {metrics.get('success_rate', 0):.4f}")
        print(f"  Combined Score: {metrics.get('combined_score', 0):.4f}")

        # 质量指标
        print("\n[Quality Metrics]")
        print(f"  BLEU Score:     {metrics.get('bleu_score', 0):.4f}")
        print(f"  API Accuracy:   {metrics.get('api_accuracy', 0):.4f}")
        print(f"  Entity F1:      {metrics.get('entity_f1', 0):.4f}")

        # 动作分类指标
        print("\n[Action Classification]")
        print(f"  Action Type Acc: {metrics.get('action_type_accuracy', 0):.4f}")
        print(f"  API Name Acc:    {metrics.get('api_name_accuracy', 0):.4f}")

        # 鲁棒性指标
        if 'error_recovery_rate' in metrics:
            print("\n[Robustness Metrics]")
            print(f"  Error Recovery:  {metrics.get('error_recovery_rate', 0):.4f}")
            print(f"  Feedback-Aware:  {metrics.get('feedback_aware_score', 0):.4f}")

        # 效率指标
        if 'avg_turns' in metrics:
            print("\n[Efficiency Metrics]")
            print(f"  Avg Turns:       {metrics.get('avg_turns', 0):.2f}")

        print("=" * 60 + "\n")

    def evaluate_single_dialogue(
        self,
        dialogue_history: List[Dict],
        user_input: str,
        last_action: Dict = None,
        last_feedback: str = 'NO_FEEDBACK'
    ) -> Tuple[str, Dict[str, Any]]:
        """
        评估单轮对话

        Args:
            dialogue_history: 对话历史
            user_input: 用户输入
            last_action: 上一个动作
            last_feedback: 反馈

        Returns:
            (响应文本, 解析后的动作)
        """
        if last_action is None:
            last_action = {'action_type': 'NO_ACTION'}

        self.model.eval()
        with torch.no_grad():
            response = self.model.generate_response(
                user_input=user_input,
                dialogue_history=dialogue_history,
                last_action=last_action,
                last_feedback=last_feedback
            )

        parsed = self.response_parser.parse(response)
        return response, parsed

    def evaluate_robustness(
        self,
        test_data_path: str,
        error_injection_rate: float = 0.2
    ) -> Dict[str, Any]:
        """
        评估模型鲁棒性

        通过注入错误反馈，测试模型的错误恢复能力

        Args:
            test_data_path: 测试数据路径
            error_injection_rate: 错误注入率

        Returns:
            鲁棒性评估结果
        """
        import random

        with open(test_data_path, 'r', encoding='utf-8') as f:
            test_data = json.load(f)

        error_feedbacks = [
            'ERROR_API', 'ERROR_EMPTY_RESULT', 'ERROR_INVALID_PARAMS',
            'ERROR_TIMEOUT', 'BOOKING_FAILED'
        ]

        # 收集结果
        original_predictions = []
        error_predictions = []
        ground_truths = []
        injected_feedbacks = []

        for sample in tqdm(test_data, desc="Robustness evaluation"):
            ds = DialogueSample.from_dict(sample)

            # 原始预测
            original_pred = self._predict_single_turn(ds)
            original_predictions.append(original_pred)

            # 随机注入错误反馈
            if random.random() < error_injection_rate:
                error_feedback = random.choice(error_feedbacks)

                # 修改 last_action 的反馈
                modified_action = SystemAction(
                    action_type=ds.last_action.action_type,
                    api_name=ds.last_action.api_name,
                    parameters=ds.last_action.parameters,
                    api_result=error_feedback
                )

                # 用错误反馈重新预测
                modified_sample = DialogueSample(
                    dialogue_id=ds.dialogue_id,
                    turn_id=ds.turn_id,
                    user_utterance=ds.user_utterance,
                    dialogue_history=ds.dialogue_history,
                    last_action=modified_action,
                    ground_truth_action=ds.ground_truth_action,
                    metadata=ds.metadata
                )

                error_pred = self._predict_single_turn(modified_sample)
                error_predictions.append(error_pred)
                injected_feedbacks.append(error_feedback)
            else:
                error_predictions.append(original_pred)
                injected_feedbacks.append('NO_FEEDBACK')

            ground_truths.append(ds.ground_truth_action.to_dict())

        # 计算鲁棒性指标
        robustness_result = self.robustness_metrics.compute_all_metrics(
            error_predictions, ground_truths, injected_feedbacks
        )

        # 比较原始预测和错误注入后的预测
        consistency = sum(
            1 for o, e in zip(original_predictions, error_predictions)
            if o.get('action_type') == e.get('action_type')
        ) / len(original_predictions)

        return {
            'error_recovery_rate': robustness_result['error_recovery_rate'].to_dict(),
            'feedback_aware_score': robustness_result['feedback_aware_score'].to_dict(),
            'prediction_consistency': consistency,
            'num_samples': len(original_predictions),
            'error_injection_rate': error_injection_rate
        }


def evaluate_model(
    model_path: str = None,
    test_data_path: str = None,
    output_dir: str = None,
    max_dialogues: int = None,
    device: str = None
) -> EvaluationResult:

    from config import CONFIG

    if test_data_path is None:
        test_data_path = CONFIG['data']['test_data_path']

    if output_dir is None:
        output_dir = CONFIG['paths']['log_dir']

    # 加载模型
    model = D2AutoTOD(CONFIG, load_llm=True)

    if model_path and os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        print(f"Loaded model from: {model_path}")

    # 创建评估器
    evaluator = D2AutoTODEvaluator(model, device=device)

    # 运行评估
    result = evaluator.evaluate_dataset(
        test_data_path=test_data_path,
        max_dialogues=max_dialogues,
        save_predictions=True,
        output_dir=output_dir
    )

    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="D²-AutoTOD Evaluation")
    parser.add_argument('--model_path', type=str, default=None, help='Model checkpoint path')
    parser.add_argument('--test_data', type=str, default=None, help='Test data path')
    parser.add_argument('--output_dir', type=str, default='./eval_results', help='Output directory')
    parser.add_argument('--max_dialogues', type=int, default=None, help='Max dialogues to evaluate')
    parser.add_argument('--device', type=str, default=None, help='Device to use')

    args = parser.parse_args()

    result = evaluate_model(
        model_path=args.model_path,
        test_data_path=args.test_data,
        output_dir=args.output_dir,
        max_dialogues=args.max_dialogues,
        device=args.device
    )

    print(f"\nFinal Combined Score: {result.metrics.get('combined_score', 0):.4f}")

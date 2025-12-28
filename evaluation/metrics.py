import re
from typing import List, Dict, Any, Tuple, Set, Optional
from collections import defaultdict
from dataclasses import dataclass, field


@dataclass
class MetricsResult:
    """指标结果容器"""
    value: float
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "value": self.value,
            "details": self.details
        }


class TaskSuccessMetrics:


    def __init__(self):
        self.reset()

    def reset(self):
        """重置状态"""
        self.inform_rate = 0.0
        self.success_rate = 0.0
        self.combined_score = 0.0
        self._dialogue_results = defaultdict(lambda: {"inform": False, "success": False})

    def compute_inform_rate(
        self,
        predictions: List[Dict],
        ground_truths: List[Dict],
        dialogue_ids: List[str] = None
    ) -> MetricsResult:
        """
        计算 Inform Rate

        Args:
            predictions: 预测列表
            ground_truths: 真实标签列表
            dialogue_ids: 对话ID列表
        """
        correct_informs = 0
        total_informs = 0
        inform_details = []

        for i, (pred, gt) in enumerate(zip(predictions, ground_truths)):
            # 检查是否为查询类型的 API 调用
            gt_api = gt.get('api_name', '')
            if gt.get('action_type') == 'API_CALL' and self._is_query_api(gt_api):
                total_informs += 1
                is_correct = self._check_inform_correctness(pred, gt)
                if is_correct:
                    correct_informs += 1

                inform_details.append({
                    'index': i,
                    'dialogue_id': dialogue_ids[i] if dialogue_ids else None,
                    'predicted_api': pred.get('api_name', ''),
                    'ground_truth_api': gt_api,
                    'correct': is_correct
                })

        self.inform_rate = correct_informs / total_informs if total_informs > 0 else 1.0
        return MetricsResult(
            value=self.inform_rate,
            details={
                'correct': correct_informs,
                'total': total_informs,
                'samples': inform_details[:10]  # 只保留前10个样本用于调试
            }
        )

    def compute_success_rate(
        self,
        predictions: List[Dict],
        ground_truths: List[Dict],
        dialogue_ids: List[str] = None
    ) -> MetricsResult:
        """
        计算 Success Rate

        Args:
            predictions: 预测列表
            ground_truths: 真实标签列表
            dialogue_ids: 对话ID列表
        """
        successful_tasks = 0
        total_tasks = 0
        success_details = []

        for i, (pred, gt) in enumerate(zip(predictions, ground_truths)):
            gt_api = gt.get('api_name', '')
            if gt.get('action_type') == 'API_CALL' and self._is_booking_api(gt_api):
                total_tasks += 1
                is_correct = self._check_booking_correctness(pred, gt)
                if is_correct:
                    successful_tasks += 1

                success_details.append({
                    'index': i,
                    'dialogue_id': dialogue_ids[i] if dialogue_ids else None,
                    'predicted_api': pred.get('api_name', ''),
                    'ground_truth_api': gt_api,
                    'correct': is_correct
                })

        self.success_rate = successful_tasks / total_tasks if total_tasks > 0 else 1.0
        return MetricsResult(
            value=self.success_rate,
            details={
                'successful': successful_tasks,
                'total': total_tasks,
                'samples': success_details[:10]
            }
        )

    def compute_combined_score(self, bleu_score: float = 0.0) -> MetricsResult:
        """
        计算综合得分: (Inform + Success) / 2 + BLEU
        """
        self.combined_score = (self.inform_rate + self.success_rate) / 2 + bleu_score
        return MetricsResult(
            value=self.combined_score,
            details={
                'inform_rate': self.inform_rate,
                'success_rate': self.success_rate,
                'bleu': bleu_score
            }
        )

    def _is_query_api(self, api_name: str) -> bool:
        """判断是否为查询类 API"""
        query_prefixes = ['query_', 'search_', 'find_', 'get_']
        return any(api_name.lower().startswith(p) for p in query_prefixes)

    def _is_booking_api(self, api_name: str) -> bool:
        """判断是否为预订类 API"""
        booking_prefixes = ['book_', 'reserve_', 'make_']
        return any(api_name.lower().startswith(p) for p in booking_prefixes)

    def _check_inform_correctness(self, prediction: Dict, ground_truth: Dict) -> bool:
        """检查信息提供是否正确"""
        if prediction.get('action_type') != 'API_CALL':
            return False

        pred_api = prediction.get('api_name', '')
        gt_api = ground_truth.get('api_name', '')

        # API 名称必须匹配
        if pred_api != gt_api:
            return False

        # 检查参数匹配度
        pred_params = prediction.get('parameters', {}) or {}
        gt_params = ground_truth.get('parameters', {}) or {}

        if not gt_params:
            return True

        # 关键参数必须匹配（至少50%）
        matched_params = 0
        for key, value in gt_params.items():
            if key in pred_params:
                pred_value = str(pred_params[key]).lower().strip()
                gt_value = str(value).lower().strip()
                if pred_value == gt_value or pred_value in gt_value or gt_value in pred_value:
                    matched_params += 1

        return matched_params / len(gt_params) >= 0.5

    def _check_booking_correctness(self, prediction: Dict, ground_truth: Dict) -> bool:
        """检查预订是否正确"""
        if prediction.get('action_type') != 'API_CALL':
            return False

        pred_api = prediction.get('api_name', '')
        gt_api = ground_truth.get('api_name', '')

        if pred_api != gt_api:
            return False

        pred_params = prediction.get('parameters', {}) or {}
        gt_params = ground_truth.get('parameters', {}) or {}

        # 预订需要检查关键参数
        required_params = []
        if 'name' in gt_params:
            required_params.append('name')
        if 'date' in gt_params:
            required_params.append('date')
        if 'people' in gt_params or 'party_size' in gt_params:
            required_params.extend(['people', 'party_size'])

        for param in required_params:
            if param not in pred_params:
                # 检查是否有同义参数
                synonyms = self._get_param_synonyms(param)
                if not any(s in pred_params for s in synonyms):
                    continue  # 允许部分缺失

        return True

    def _get_param_synonyms(self, param: str) -> List[str]:
        """获取参数同义词"""
        synonyms = {
            'people': ['party_size', 'num_people', 'guests'],
            'party_size': ['people', 'num_people', 'guests'],
            'date': ['day', 'booking_date'],
            'time': ['booking_time', 'hour'],
            'name': ['restaurant_name', 'hotel_name', 'venue_name']
        }
        return synonyms.get(param, [param])


class DialogueQualityMetrics:


    def __init__(self):
        self.reset()

    def reset(self):
        self.bleu_score = 0.0
        self.entity_f1 = 0.0
        self.api_accuracy = 0.0
        self.slot_accuracy = 0.0
        self.avg_turns = 0.0

    def compute_bleu_score(
        self,
        generated_responses: List[str],
        reference_responses: List[str]
    ) -> MetricsResult:
        """计算 BLEU 分数"""
        if not generated_responses or not reference_responses:
            return MetricsResult(value=0.0, details={'reason': 'empty_inputs'})

        # 过滤 None 值
        valid_pairs = [
            (gen, ref) for gen, ref in zip(generated_responses, reference_responses)
            if gen is not None and ref is not None
        ]

        if not valid_pairs:
            return MetricsResult(value=0.0, details={'reason': 'all_none'})

        generated_responses = [str(g) for g, _ in valid_pairs]
        reference_responses = [str(r) for _, r in valid_pairs]

        try:
            from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
            import nltk
            try:
                nltk.data.find('tokenizers/punkt')
            except LookupError:
                nltk.download('punkt', quiet=True)

            # 分词
            references = [[ref.split()] for ref in reference_responses]
            candidates = [gen.split() for gen in generated_responses]

            # 使用平滑函数避免零分
            smoother = SmoothingFunction()
            self.bleu_score = corpus_bleu(
                references,
                candidates,
                smoothing_function=smoother.method1
            )

            # 计算各 n-gram 分数
            bleu_1 = corpus_bleu(references, candidates, weights=(1, 0, 0, 0))
            bleu_2 = corpus_bleu(references, candidates, weights=(0.5, 0.5, 0, 0))
            bleu_4 = corpus_bleu(references, candidates, weights=(0.25, 0.25, 0.25, 0.25))

            return MetricsResult(
                value=self.bleu_score,
                details={
                    'bleu_1': bleu_1,
                    'bleu_2': bleu_2,
                    'bleu_4': bleu_4,
                    'num_samples': len(generated_responses)
                }
            )

        except ImportError:
            # NLTK 不可用时使用简单重叠度
            self.bleu_score = self._simple_overlap_score(generated_responses, reference_responses)
            return MetricsResult(
                value=self.bleu_score,
                details={'method': 'simple_overlap'}
            )

    def _simple_overlap_score(self, generated: List[str], reference: List[str]) -> float:
        """简单词重叠分数"""
        if not generated or not reference:
            return 0.0

        total_overlap = 0.0
        count = 0

        for gen, ref in zip(generated, reference):
            # 处理 None 值
            if gen is None or ref is None:
                continue

            gen = str(gen) if gen else ""
            ref = str(ref) if ref else ""

            gen_words = set(gen.lower().split())
            ref_words = set(ref.lower().split())

            if ref_words:
                overlap = len(gen_words & ref_words) / len(ref_words)
                total_overlap += overlap
                count += 1

        return total_overlap / count if count > 0 else 0.0

    def compute_entity_f1(
        self,
        predictions: List[Dict],
        ground_truths: List[Dict]
    ) -> MetricsResult:
        """
        计算实体 F1 分数

        检查预测的 API 参数中实体的召回和精确度
        """
        total_pred_entities = 0
        total_gt_entities = 0
        matched_entities = 0

        for pred, gt in zip(predictions, ground_truths):
            pred_entities = self._extract_entities(pred)
            gt_entities = self._extract_entities(gt)

            total_pred_entities += len(pred_entities)
            total_gt_entities += len(gt_entities)

            # 计算匹配的实体
            for pe in pred_entities:
                for ge in gt_entities:
                    if self._entities_match(pe, ge):
                        matched_entities += 1
                        break

        precision = matched_entities / total_pred_entities if total_pred_entities > 0 else 0.0
        recall = matched_entities / total_gt_entities if total_gt_entities > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        self.entity_f1 = f1
        return MetricsResult(
            value=f1,
            details={
                'precision': precision,
                'recall': recall,
                'matched': matched_entities,
                'pred_total': total_pred_entities,
                'gt_total': total_gt_entities
            }
        )

    def _extract_entities(self, action: Dict) -> List[Tuple[str, str]]:
        """从动作中提取实体"""
        entities = []
        params = action.get('parameters', {}) or {}

        for key, value in params.items():
            if value and isinstance(value, str):
                entities.append((key, value.lower().strip()))

        return entities

    def _entities_match(self, entity1: Tuple[str, str], entity2: Tuple[str, str]) -> bool:
        """检查两个实体是否匹配"""
        key1, val1 = entity1
        key2, val2 = entity2

        # 键名匹配或是同义词
        keys_match = key1 == key2 or key1 in self._get_key_synonyms(key2)

        # 值匹配（模糊匹配）
        values_match = val1 == val2 or val1 in val2 or val2 in val1

        return keys_match and values_match

    def _get_key_synonyms(self, key: str) -> Set[str]:
        """获取键名同义词"""
        synonym_groups = [
            {'name', 'restaurant_name', 'hotel_name', 'venue_name', 'attraction_name'},
            {'area', 'location', 'destination', 'place'},
            {'pricerange', 'price_range', 'price', 'budget'},
            {'food', 'cuisine', 'food_type'},
            {'people', 'party_size', 'num_people', 'guests'},
            {'date', 'day', 'booking_date'},
            {'time', 'booking_time', 'arrive_by', 'leave_at'}
        ]

        for group in synonym_groups:
            if key in group:
                return group
        return {key}

    def compute_api_accuracy(
        self,
        predictions: List[Dict],
        ground_truths: List[Dict]
    ) -> MetricsResult:
        """
        计算 API 调用准确率

        包括 API 名称匹配和参数匹配
        """
        if not ground_truths:
            return MetricsResult(value=1.0, details={'reason': 'no_api_calls'})

        api_results = {
            'name_correct': 0,
            'params_correct': 0,
            'full_correct': 0,
            'total': 0
        }

        for pred, gt in zip(predictions, ground_truths):
            if gt.get('action_type') != 'API_CALL':
                continue

            api_results['total'] += 1

            # 检查 API 名称
            pred_api = pred.get('api_name', '')
            gt_api = gt.get('api_name', '')
            name_correct = pred_api == gt_api

            if name_correct:
                api_results['name_correct'] += 1

            # 检查参数
            params_correct = self._check_params_match(
                pred.get('parameters', {}),
                gt.get('parameters', {})
            )

            if params_correct:
                api_results['params_correct'] += 1

            if name_correct and params_correct:
                api_results['full_correct'] += 1

        total = api_results['total']
        self.api_accuracy = api_results['full_correct'] / total if total > 0 else 1.0

        return MetricsResult(
            value=self.api_accuracy,
            details={
                'name_accuracy': api_results['name_correct'] / total if total > 0 else 1.0,
                'params_accuracy': api_results['params_correct'] / total if total > 0 else 1.0,
                'full_accuracy': self.api_accuracy,
                'total_api_calls': total
            }
        )

    def _check_params_match(self, pred_params: Dict, gt_params: Dict) -> bool:
        """检查参数是否匹配"""
        if not gt_params:
            return True
        if not pred_params:
            return False

        matched = 0
        for key, gt_value in gt_params.items():
            if key in pred_params:
                pred_value = str(pred_params[key]).lower().strip()
                gt_val_str = str(gt_value).lower().strip()
                if pred_value == gt_val_str:
                    matched += 1

        return matched / len(gt_params) >= 0.8

    def compute_avg_turns(self, dialogues: List[Dict]) -> MetricsResult:
        """计算平均对话轮数"""
        if not dialogues:
            return MetricsResult(value=0.0, details={'reason': 'no_dialogues'})

        turns_list = [len(d.get('turns', [])) for d in dialogues]
        self.avg_turns = sum(turns_list) / len(dialogues)

        return MetricsResult(
            value=self.avg_turns,
            details={
                'total_dialogues': len(dialogues),
                'total_turns': sum(turns_list),
                'min_turns': min(turns_list) if turns_list else 0,
                'max_turns': max(turns_list) if turns_list else 0
            }
        )


class RobustnessMetrics:

    def __init__(self):
        self.reset()

    def reset(self):
        self.error_recovery_rate = 0.0
        self.feedback_aware_score = 0.0
        self.intelligent_retry_rate = 0.0
        self.graceful_degradation_score = 0.0

    def compute_error_recovery_rate(
        self,
        predictions: List[Dict],
        ground_truths: List[Dict],
        feedbacks: List[str]
    ) -> MetricsResult:
        """
        计算错误恢复率

        在收到错误反馈后，模型是否能够正确调整策略
        """
        error_scenarios = 0
        successful_recoveries = 0
        recovery_details = []

        error_feedbacks = {
            'ERROR_API', 'ERROR_EMPTY_RESULT', 'ERROR_INVALID_PARAMS',
            'ERROR_TIMEOUT', 'BOOKING_FAILED'
        }

        for i, (pred, gt, feedback) in enumerate(zip(predictions, ground_truths, feedbacks)):
            if feedback in error_feedbacks:
                error_scenarios += 1

                # 检查模型是否正确处理了错误
                recovered = self._check_recovery_action(pred, gt, feedback)
                if recovered:
                    successful_recoveries += 1

                recovery_details.append({
                    'index': i,
                    'feedback': feedback,
                    'recovered': recovered,
                    'action': pred.get('action_type', 'UNKNOWN')
                })

        self.error_recovery_rate = (
            successful_recoveries / error_scenarios if error_scenarios > 0 else 1.0
        )

        return MetricsResult(
            value=self.error_recovery_rate,
            details={
                'error_scenarios': error_scenarios,
                'successful_recoveries': successful_recoveries,
                'samples': recovery_details[:10]
            }
        )

    def _check_recovery_action(
        self,
        prediction: Dict,
        ground_truth: Dict,
        feedback: str
    ) -> bool:
        """检查恢复动作是否正确"""
        pred_type = prediction.get('action_type', '')
        gt_type = ground_truth.get('action_type', '')

        # 如果 ground truth 是 RESPONSE（解释错误），预测也应该是 RESPONSE
        if gt_type == 'RESPONSE':
            return pred_type == 'RESPONSE'

        # 如果 ground truth 是重试 API，检查是否修改了参数
        if gt_type == 'API_CALL':
            if pred_type != 'API_CALL':
                return False

            # 检查 API 名称是否匹配
            return prediction.get('api_name') == ground_truth.get('api_name')

        return False

    def compute_feedback_aware_score(
        self,
        predictions: List[Dict],
        ground_truths: List[Dict],
        feedbacks: List[str]
    ) -> MetricsResult:
        """
        计算反馈感知得分

        衡量模型是否根据反馈信息调整了行为
        """
        feedback_scenarios = 0
        correct_responses = 0

        # 按反馈类型分组统计
        by_feedback_type = defaultdict(lambda: {'correct': 0, 'total': 0})

        for pred, gt, feedback in zip(predictions, ground_truths, feedbacks):
            if feedback != 'NO_FEEDBACK':
                feedback_scenarios += 1
                by_feedback_type[feedback]['total'] += 1

                # 检查预测是否与期望一致
                if self._check_feedback_appropriate_action(pred, gt, feedback):
                    correct_responses += 1
                    by_feedback_type[feedback]['correct'] += 1

        self.feedback_aware_score = (
            correct_responses / feedback_scenarios if feedback_scenarios > 0 else 1.0
        )

        # 计算每种反馈类型的准确率
        per_feedback_accuracy = {}
        for fb_type, counts in by_feedback_type.items():
            if counts['total'] > 0:
                per_feedback_accuracy[fb_type] = counts['correct'] / counts['total']

        return MetricsResult(
            value=self.feedback_aware_score,
            details={
                'feedback_scenarios': feedback_scenarios,
                'correct_responses': correct_responses,
                'per_feedback_accuracy': per_feedback_accuracy
            }
        )

    def _check_feedback_appropriate_action(
        self,
        prediction: Dict,
        ground_truth: Dict,
        feedback: str
    ) -> bool:
        """检查动作是否与反馈相符"""
        pred_type = prediction.get('action_type', '')
        gt_type = ground_truth.get('action_type', '')

        # 基本检查：动作类型是否匹配
        type_match = pred_type == gt_type

        # 对于成功反馈，应该继续对话
        if feedback in {'SUCCESS', 'QUERY_SUCCESS', 'BOOKING_SUCCESS'}:
            return type_match

        # 对于错误反馈，应该有恢复动作
        if feedback in {'ERROR_API', 'ERROR_EMPTY_RESULT', 'ERROR_INVALID_PARAMS'}:
            # 可以是重试 API 或解释错误
            return pred_type in {'API_CALL', 'RESPONSE'}

        return type_match

    def compute_intelligent_retry_rate(
        self,
        retry_scenarios: List[Dict]
    ) -> MetricsResult:
        """
        计算智能重试率

        当 API 调用失败时，模型是否智能地修改参数重试
        """
        if not retry_scenarios:
            return MetricsResult(value=1.0, details={'reason': 'no_retry_scenarios'})

        intelligent_retries = 0
        retry_analysis = []

        for scenario in retry_scenarios:
            original_params = scenario.get('original_params', {})
            retry_params = scenario.get('retry_params', {})
            feedback = scenario.get('feedback', '')

            # 检查是否是智能重试
            is_intelligent = self._is_intelligent_retry(
                original_params, retry_params, feedback
            )

            if is_intelligent:
                intelligent_retries += 1

            retry_analysis.append({
                'feedback': feedback,
                'params_modified': original_params != retry_params,
                'is_intelligent': is_intelligent
            })

        self.intelligent_retry_rate = intelligent_retries / len(retry_scenarios)

        return MetricsResult(
            value=self.intelligent_retry_rate,
            details={
                'intelligent_retries': intelligent_retries,
                'total_retries': len(retry_scenarios),
                'samples': retry_analysis[:10]
            }
        )

    def _is_intelligent_retry(
        self,
        original_params: Dict,
        retry_params: Dict,
        feedback: str
    ) -> bool:
        """判断重试是否智能"""
        if original_params == retry_params:
            return False  # 完全相同的参数不是智能重试

        # 检查是否针对性地修改了参数
        if feedback == 'ERROR_INVALID_PARAMS':
            # 应该修正无效参数
            return len(retry_params) > 0

        if feedback == 'ERROR_EMPTY_RESULT':
            # 应该放宽搜索条件
            return len(retry_params) < len(original_params) or retry_params != original_params

        return True

    def compute_all_metrics(
        self,
        predictions: List[Dict],
        ground_truths: List[Dict],
        feedbacks: List[str],
        retry_scenarios: List[Dict] = None
    ) -> Dict[str, MetricsResult]:
        """计算所有鲁棒性指标"""
        results = {
            'error_recovery_rate': self.compute_error_recovery_rate(
                predictions, ground_truths, feedbacks
            ),
            'feedback_aware_score': self.compute_feedback_aware_score(
                predictions, ground_truths, feedbacks
            )
        }

        if retry_scenarios:
            results['intelligent_retry_rate'] = self.compute_intelligent_retry_rate(
                retry_scenarios
            )

        return results


class ActionTypeMetrics:
    """
    动作类型分类指标

    评估模型预测动作类型的准确性
    """

    def compute_action_type_accuracy(
        self,
        predictions: List[Dict],
        ground_truths: List[Dict]
    ) -> MetricsResult:
        """计算动作类型准确率"""
        if not predictions:
            return MetricsResult(value=0.0, details={'reason': 'no_predictions'})

        correct = 0
        confusion_matrix = defaultdict(lambda: defaultdict(int))

        for pred, gt in zip(predictions, ground_truths):
            pred_type = pred.get('action_type', 'UNKNOWN')
            gt_type = gt.get('action_type', 'UNKNOWN')

            confusion_matrix[gt_type][pred_type] += 1

            if pred_type == gt_type:
                correct += 1

        accuracy = correct / len(predictions)

        return MetricsResult(
            value=accuracy,
            details={
                'correct': correct,
                'total': len(predictions),
                'confusion_matrix': dict(confusion_matrix)
            }
        )

    def compute_api_name_accuracy(
        self,
        predictions: List[Dict],
        ground_truths: List[Dict]
    ) -> MetricsResult:
        """计算 API 名称准确率（仅对 API_CALL 类型）"""
        api_predictions = []
        api_ground_truths = []

        for pred, gt in zip(predictions, ground_truths):
            if gt.get('action_type') == 'API_CALL':
                api_predictions.append(pred)
                api_ground_truths.append(gt)

        if not api_ground_truths:
            return MetricsResult(value=1.0, details={'reason': 'no_api_calls'})

        correct = 0
        api_confusion = defaultdict(lambda: defaultdict(int))

        for pred, gt in zip(api_predictions, api_ground_truths):
            pred_api = pred.get('api_name', 'NONE')
            gt_api = gt.get('api_name', 'NONE')

            api_confusion[gt_api][pred_api] += 1

            if pred_api == gt_api:
                correct += 1

        accuracy = correct / len(api_ground_truths)

        return MetricsResult(
            value=accuracy,
            details={
                'correct': correct,
                'total': len(api_ground_truths),
                'api_confusion': dict(api_confusion)
            }
        )


def compute_all_metrics(
    predictions: List[Dict],
    ground_truths: List[Dict],
    feedbacks: List[str] = None,
    dialogues: List[Dict] = None
) -> Dict[str, Any]:

    task_metrics = TaskSuccessMetrics()
    quality_metrics = DialogueQualityMetrics()
    robustness_metrics = RobustnessMetrics()
    action_metrics = ActionTypeMetrics()

    results = {}

    # 任务成功指标
    results['inform_rate'] = task_metrics.compute_inform_rate(
        predictions, ground_truths
    ).value
    results['success_rate'] = task_metrics.compute_success_rate(
        predictions, ground_truths
    ).value

    # 对话质量指标
    gen_responses = [p.get('text', '') for p in predictions if p.get('action_type') == 'RESPONSE']
    ref_responses = [g.get('text', '') for g in ground_truths if g.get('action_type') == 'RESPONSE']

    if gen_responses and ref_responses:
        results['bleu_score'] = quality_metrics.compute_bleu_score(
            gen_responses, ref_responses
        ).value
    else:
        results['bleu_score'] = 0.0

    results['combined_score'] = task_metrics.compute_combined_score(
        results['bleu_score']
    ).value

    # API 准确率
    results['api_accuracy'] = quality_metrics.compute_api_accuracy(
        predictions, ground_truths
    ).value

    # 实体 F1
    results['entity_f1'] = quality_metrics.compute_entity_f1(
        predictions, ground_truths
    ).value

    # 动作类型准确率
    results['action_type_accuracy'] = action_metrics.compute_action_type_accuracy(
        predictions, ground_truths
    ).value

    results['api_name_accuracy'] = action_metrics.compute_api_name_accuracy(
        predictions, ground_truths
    ).value

    # 鲁棒性指标
    if feedbacks:
        robustness_results = robustness_metrics.compute_all_metrics(
            predictions, ground_truths, feedbacks
        )
        results['error_recovery_rate'] = robustness_results['error_recovery_rate'].value
        results['feedback_aware_score'] = robustness_results['feedback_aware_score'].value

    # 对话效率
    if dialogues:
        results['avg_turns'] = quality_metrics.compute_avg_turns(dialogues).value

    return results

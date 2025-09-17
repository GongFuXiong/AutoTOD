from typing import List, Dict, Any

class TaskSuccessMetrics:
    def __init__(self):
        self.inform_rate = 0.0
        self.success_rate = 0.0
        self.combined_score = 0.0
    
    def compute_inform_rate(self, predictions: List[Dict], ground_truths: List[Dict]) -> float:
        correct_informs = 0
        total_informs = 0
        
        for pred, gt in zip(predictions, ground_truths):
            if gt.get('action_type') == 'API_CALL' and gt.get('api_name', '').startswith('query_'):
                total_informs += 1
                if self._check_inform_correctness(pred, gt):
                    correct_informs += 1
        
        self.inform_rate = correct_informs / total_informs if total_informs > 0 else 0.0
        return self.inform_rate
    
    def compute_success_rate(self, predictions: List[Dict], ground_truths: List[Dict]) -> float:
        successful_tasks = 0
        total_tasks = 0
        
        for pred, gt in zip(predictions, ground_truths):
            if gt.get('action_type') == 'API_CALL' and gt.get('api_name', '').startswith('book_'):
                total_tasks += 1
                if self._check_booking_correctness(pred, gt):
                    successful_tasks += 1
        
        self.success_rate = successful_tasks / total_tasks if total_tasks > 0 else 0.0
        return self.success_rate
    
    def compute_combined_score(self) -> float:
        self.combined_score = (self.inform_rate + self.success_rate) / 2
        return self.combined_score
    
    def _check_inform_correctness(self, prediction: Dict, ground_truth: Dict) -> bool:
        if prediction.get('action_type') != 'API_CALL':
            return False
        
        pred_api = prediction.get('api_name', '')
        gt_api = ground_truth.get('api_name', '')
        
        if pred_api != gt_api:
            return False
        
        pred_params = prediction.get('parameters', {})
        gt_params = ground_truth.get('parameters', {})
        
        if not gt_params:
            return True
        
        correct_params = 0
        for key, value in gt_params.items():
            if key in pred_params and pred_params[key] == value:
                correct_params += 1
        
        return correct_params / len(gt_params) >= 0.5
    
    def _check_booking_correctness(self, prediction: Dict, ground_truth: Dict) -> bool:
        if prediction.get('action_type') != 'API_CALL':
            return False
        
        pred_api = prediction.get('api_name', '')
        gt_api = ground_truth.get('api_name', '')
        
        if pred_api != gt_api:
            return False
        
        pred_params = prediction.get('parameters', {})
        gt_params = ground_truth.get('parameters', {})
        
        required_params = ['name'] if 'name' in gt_params else []
        
        for param in required_params:
            if param not in pred_params:
                return False
        
        return True

class DialogueQualityMetrics:
    def __init__(self):
        self.bleu_score = 0.0
        self.avg_turns = 0.0
        self.api_accuracy = 0.0
    
    def compute_bleu_score(self, generated_responses: List[str], reference_responses: List[str]) -> float:
        if not generated_responses or not reference_responses:
            return 0.0
        
        try:
            from nltk.translate.bleu_score import corpus_bleu
            import nltk
            nltk.download('punkt', quiet=True)
            
            references = [[ref.split()] for ref in reference_responses]
            candidates = [gen.split() for gen in generated_responses]
            
            self.bleu_score = corpus_bleu(references, candidates)
        except ImportError:
            print("NLTK not available, using simple word overlap metric")
            self.bleu_score = self._simple_overlap_score(generated_responses, reference_responses)
        except Exception as e:
            print(f"BLEU computation error: {e}")
            self.bleu_score = 0.0
        
        return self.bleu_score
    
    def _simple_overlap_score(self, generated: List[str], reference: List[str]) -> float:
        if not generated or not reference:
            return 0.0
        
        total_overlap = 0.0
        count = 0
        
        for gen, ref in zip(generated, reference):
            gen_words = set(gen.lower().split())
            ref_words = set(ref.lower().split())
            
            if ref_words:
                overlap = len(gen_words & ref_words) / len(ref_words)
                total_overlap += overlap
                count += 1
        
        return total_overlap / count if count > 0 else 0.0
    
    def compute_avg_turns(self, dialogues: List[Dict]) -> float:
        if not dialogues:
            return 0.0
        
        total_turns = sum(len(dialog.get('turns', [])) for dialog in dialogues)
        self.avg_turns = total_turns / len(dialogues)
        return self.avg_turns
    
    def compute_api_accuracy(self, api_calls: List[Dict], ground_truth_calls: List[Dict]) -> float:
        if not api_calls and not ground_truth_calls:
            return 1.0
        
        if not ground_truth_calls:
            return 0.0
        
        correct_calls = 0
        total_calls = len(ground_truth_calls)
        
        api_call_idx = 0
        for gt_call in ground_truth_calls:
            if api_call_idx < len(api_calls):
                pred_call = api_calls[api_call_idx]
                if self._check_api_call_correctness(pred_call, gt_call):
                    correct_calls += 1
                api_call_idx += 1
        
        self.api_accuracy = correct_calls / total_calls
        return self.api_accuracy
    
    def _check_api_call_correctness(self, prediction: Dict, ground_truth: Dict) -> bool:
        pred_api = prediction.get('api_name', '')
        gt_api = ground_truth.get('api_name', '')
        
        if pred_api != gt_api:
            return False
        
        pred_params = prediction.get('parameters', {})
        gt_params = ground_truth.get('parameters', {})
        
        if not gt_params:
            return True
        
        for key, value in gt_params.items():
            if key not in pred_params:
                return False
            if pred_params[key].lower() != value.lower():
                return False
        
        return True

class RobustnessMetrics:
    def __init__(self):
        self.error_recovery_rate = 0.0
        self.avg_recovery_turns = 0.0
        self.intelligent_retry_rate = 0.0
    
    def compute_error_recovery_rate(self, error_scenarios: List[Dict], recovery_outcomes: List[Dict]) -> float:
        if not error_scenarios:
            return 1.0
        
        successful_recoveries = sum(1 for outcome in recovery_outcomes if outcome.get('recovered', False))
        self.error_recovery_rate = successful_recoveries / len(error_scenarios)
        return self.error_recovery_rate
    
    def compute_avg_recovery_turns(self, recovery_outcomes: List[Dict]) -> float:
        recovery_turns = [outcome.get('turns_to_recover', 0) for outcome in recovery_outcomes if outcome.get('recovered', False)]
        
        if not recovery_turns:
            self.avg_recovery_turns = float('inf')
        else:
            self.avg_recovery_turns = sum(recovery_turns) / len(recovery_turns)
        
        return self.avg_recovery_turns
    
    def compute_intelligent_retry_rate(self, retry_actions: List[Dict]) -> float:
        if not retry_actions:
            return 0.0
        
        intelligent_retries = sum(1 for action in retry_actions if self._is_intelligent_retry(action))
        self.intelligent_retry_rate = intelligent_retries / len(retry_actions)
        return self.intelligent_retry_rate
    
    def _is_intelligent_retry(self, retry_action: Dict) -> bool:
        return (
            retry_action.get('modified_params', False) or
            retry_action.get('added_clarification', False) or
            retry_action.get('changed_strategy', False)
        )

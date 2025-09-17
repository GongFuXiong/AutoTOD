import json
import torch
from typing import Dict, Any, List
from models.d2_autotod import D2AutoTOD
from evaluation.metrics import TaskSuccessMetrics, DialogueQualityMetrics

class D2AutoTODEvaluator:
    def __init__(self, model: D2AutoTOD, device: str = None):
        self.model = model
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.model.eval()
        
        self.task_metrics = TaskSuccessMetrics()
        self.quality_metrics = DialogueQualityMetrics()
    
    def evaluate_dataset(self, test_data_path: str, max_dialogs: int = None) -> Dict[str, float]:
        with open(test_data_path, 'r') as f:
            test_data = json.load(f)
        
        if max_dialogs:
            test_data = test_data[:max_dialogs]
        
        results = {
            'predictions': [],
            'ground_truths': [],
            'dialogues': []
        }
        
        current_dialogue = None
        dialogue_turns = []
        
        for sample in test_data:
            if current_dialogue != sample['dialogue_id']:
                if current_dialogue is not None:
                    results['dialogues'].append({
                        'dialogue_id': current_dialogue,
                        'turns': dialogue_turns
                    })
                current_dialogue = sample['dialogue_id']
                dialogue_turns = []
            
            prediction = self._predict_single_turn(sample)
            ground_truth = sample['ground_truth']
            
            results['predictions'].append(prediction)
            results['ground_truths'].append(ground_truth)
            
            dialogue_turns.append({
                'turn_id': sample['turn_id'],
                'prediction': prediction,
                'ground_truth': ground_truth
            })
        
        if current_dialogue is not None:
            results['dialogues'].append({
                'dialogue_id': current_dialogue,
                'turns': dialogue_turns
            })
        
        metrics = self._compute_metrics(results)
        return metrics
    
    def _predict_single_turn(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        user_utterance = sample.get('user_utterance', '')
        dialogue_history = sample.get('dialogue_history', [])
        last_action = sample.get('last_system_action', {})
        last_feedback = last_action.get('api_result', 'NO_FEEDBACK')
        
        with torch.no_grad():
            if user_utterance:
                response = self.model.generate_response(
                    user_utterance, dialogue_history, last_action, last_feedback
                )
                
                prediction = self._parse_response(response)
            else:
                prediction = {
                    'action_type': 'RESPONSE',
                    'text': 'I understand. How can I help you further?'
                }
        
        return prediction
    
    def _parse_response(self, response: str) -> Dict[str, Any]:
        lines = response.strip().split('\n')
        
        action_type = 'RESPONSE'
        api_name = None
        parameters = {}
        text = response
        
        for line in lines:
            line = line.strip()
            if line.startswith('Tool Name:'):
                api_name = line.replace('Tool Name:', '').strip()
                action_type = 'API_CALL'
            elif line.startswith('Tool Input:'):
                try:
                    import json
                    param_str = line.replace('Tool Input:', '').strip()
                    parameters = json.loads(param_str)
                except:
                    parameters = {}
            elif line.startswith('AI Assistant:'):
                text = line.replace('AI Assistant:', '').strip()
                action_type = 'RESPONSE'
        
        if action_type == 'API_CALL' and api_name:
            return {
                'action_type': action_type,
                'api_name': api_name,
                'parameters': parameters
            }
        else:
            return {
                'action_type': 'RESPONSE',
                'text': text
            }
    
    def _compute_metrics(self, results: Dict[str, Any]) -> Dict[str, float]:
        predictions = results['predictions']
        ground_truths = results['ground_truths']
        dialogues = results['dialogues']
        
        inform_rate = self.task_metrics.compute_inform_rate(predictions, ground_truths)
        success_rate = self.task_metrics.compute_success_rate(predictions, ground_truths)
        combined_score = self.task_metrics.compute_combined_score()
        
        generated_responses = [p.get('text', '') for p in predictions if p.get('action_type') == 'RESPONSE']
        reference_responses = [gt.get('text', '') for gt in ground_truths if gt.get('action_type') == 'RESPONSE']
        
        bleu_score = 0.0
        if generated_responses and reference_responses:
            bleu_score = self.quality_metrics.compute_bleu_score(generated_responses, reference_responses)
        
        avg_turns = self.quality_metrics.compute_avg_turns(dialogues)
        
        api_calls = [p for p in predictions if p.get('action_type') == 'API_CALL']
        ground_truth_calls = [gt for gt in ground_truths if gt.get('action_type') == 'API_CALL']
        api_accuracy = self.quality_metrics.compute_api_accuracy(api_calls, ground_truth_calls)
        
        return {
            'inform_rate': inform_rate,
            'success_rate': success_rate,
            'combined_score': combined_score,
            'bleu_score': bleu_score,
            'avg_turns': avg_turns,
            'api_accuracy': api_accuracy
        }
    
    def evaluate_single_dialogue(self, dialogue_history: List[Dict], user_input: str, 
                                last_action: Dict, last_feedback: str) -> str:
        self.model.eval()
        with torch.no_grad():
            response = self.model.generate_response(user_input, dialogue_history, last_action, last_feedback)
        return response

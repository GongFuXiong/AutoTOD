import os
import sys
import argparse
import json
import torch

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import CONFIG
from models.d2_autotod import D2AutoTOD
from evaluation.evaluator import D2AutoTODEvaluator
from data.preprocessor import MultiWOZPreprocessor

def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate D²-AutoTOD model')
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to trained model checkpoint')
    parser.add_argument('--test_data_path', type=str, default='data/test_data.json',
                        help='Path to test data')
    parser.add_argument('--raw_test_data_path', type=str, default='../data/autotod-data/mwoz/origin/data.json',
                        help='Path to raw test data')
    parser.add_argument('--max_dialogs', type=int, default=100,
                        help='Maximum number of dialogs to evaluate')
    parser.add_argument('--output_path', type=str, default='results/evaluation_results.json',
                        help='Path to save evaluation results')
    parser.add_argument('--interactive', action='store_true',
                        help='Run interactive evaluation mode')
    
    return parser.parse_args()

def preprocess_test_data(raw_data_path: str, output_path: str, max_dialogs: int = None):
    print("Preprocessing test data...")
    preprocessor = MultiWOZPreprocessor(raw_data_path)
    
    raw_data = preprocessor.load_raw_data()
    test_dialogs = {}
    
    dialog_count = 0
    for dialog_id, dialog in raw_data.items():
        if dialog['goal'].get('police') or dialog['goal'].get('hospital'):
            continue
        
        test_dialogs[dialog_id] = dialog
        dialog_count += 1
        
        if max_dialogs and dialog_count >= max_dialogs:
            break
    
    all_samples = []
    for dialog_id, dialog in test_dialogs.items():
        samples = preprocessor.convert_dialog_to_training_samples(dialog_id, dialog)
        all_samples.extend(samples)
    
    with open(output_path, 'w') as f:
        json.dump(all_samples, f, indent=2)
    
    print(f"Test data preprocessing completed. {len(all_samples)} samples saved to {output_path}")
    return all_samples

def load_model(model_path: str, config: dict) -> D2AutoTOD:
    print(f"Loading model from {model_path}")
    
    model = D2AutoTOD(config)
    
    checkpoint = torch.load(model_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print("Model loaded successfully")
    return model

def run_evaluation(model: D2AutoTOD, test_data_path: str, max_dialogs: int = None) -> dict:
    print("Starting evaluation...")
    
    evaluator = D2AutoTODEvaluator(model)
    results = evaluator.evaluate_dataset(test_data_path, max_dialogs)
    
    print("Evaluation completed!")
    print(f"Results:")
    print(f"  Inform Rate: {results['inform_rate']:.4f}")
    print(f"  Success Rate: {results['success_rate']:.4f}")
    print(f"  Combined Score: {results['combined_score']:.4f}")
    print(f"  BLEU Score: {results['bleu_score']:.4f}")
    print(f"  Average Turns: {results['avg_turns']:.2f}")
    print(f"  API Accuracy: {results['api_accuracy']:.4f}")
    
    return results

def interactive_mode(model: D2AutoTOD):
    print("\n=== Interactive Evaluation Mode ===")
    print("Enter 'quit' to exit")
    
    evaluator = D2AutoTODEvaluator(model)
    dialogue_history = []
    last_action = {'action_type': 'NO_FEEDBACK', 'api_name': None, 'api_result': None}
    last_feedback = 'NO_FEEDBACK'
    
    while True:
        user_input = input("\nUser: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break
        
        if not user_input:
            continue
        
        try:
            response = evaluator.evaluate_single_dialogue(
                dialogue_history, user_input, last_action, last_feedback
            )
            
            print(f"System: {response}")
            
            dialogue_history.append({'role': 'user', 'utterance': user_input})
            dialogue_history.append({'role': 'system', 'utterance': response})
            
            last_action = {'action_type': 'RESPONSE', 'api_name': None, 'api_result': None}
            last_feedback = 'NO_FEEDBACK'
            
        except Exception as e:
            print(f"Error: {e}")

def main():
    args = parse_args()
    
    config = CONFIG.copy()
    
    if not os.path.exists(args.test_data_path):
        print(f"Test data not found at {args.test_data_path}")
        if os.path.exists(args.raw_test_data_path):
            print("Preprocessing raw test data...")
            preprocess_test_data(args.raw_test_data_path, args.test_data_path, args.max_dialogs)
        else:
            print(f"Raw test data not found at {args.raw_test_data_path}")
            print("Please provide valid data paths.")
            return
    
    model = load_model(args.model_path, config)
    
    if args.interactive:
        interactive_mode(model)
    else:
        results = run_evaluation(model, args.test_data_path, args.max_dialogs)
        
        os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
        with open(args.output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"Results saved to {args.output_path}")

if __name__ == "__main__":
    main()

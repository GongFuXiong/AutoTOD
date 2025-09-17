import torch
import torch.nn as nn
from openai import OpenAI
from typing import Dict, Any, List
from config import CONFIG
from models.encoders import DisentangledEncoder
from models.meta_net import DialogueMetaNet
from models.prompts import DynamicPromptManager

class LLMExecutor:
    def __init__(self, config: Dict[str, Any] = None):
        if config is None:
            config = CONFIG['llm']

        self.model_name = config['model_name']
        self.temperature = config['temperature']
        self.max_tokens = config['max_tokens']

        self.client = OpenAI(
            api_key=config['openrouter_api_key'],
            base_url=config['openrouter_base_url']
        )

    def generate(self, dynamic_prompt: torch.Tensor, context: str) -> str:
        prompt_text = self._convert_prompt_to_text(dynamic_prompt, context)

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You are an intelligent AI Assistant for task-oriented dialogues."},
                    {"role": "user", "content": prompt_text}
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"LLM generation error: {e}")
            return "I apologize, but I'm having trouble processing your request right now."
    
    def _convert_prompt_to_text(self, dynamic_prompt: torch.Tensor, context: str) -> str:
        prompt_magnitude = torch.norm(dynamic_prompt, dim=-1).mean().item()
        
        base_instruction = """You are an intelligent AI Assistant to help the user complete complex tasks. 
The task may contain several sub-tasks, and you first determine which sub-tasks are involved in the user's utterance, 
and then complete the user's request according to the instructions of the corresponding sub-tasks.

Available tools:
- query_restaurants: Query restaurants with constraints (area, price, food, name)
- query_hotels: Query hotels with constraints (area, price, type, parking, internet, stars, name)
- query_attractions: Query attractions with constraints (area, type, name)
- query_trains: Query trains with constraints (departure, destination, leave, arrive, day)
- book_restaurant: Book a restaurant (name, people, day, time)
- book_hotel: Book a hotel (name, people, day, stay)
- book_train: Buy train tickets (train_id, tickets)
- book_taxi: Book a taxi (departure, destination, leave/arrive)

Output format:
For API calls:
```
Thought: [reasoning]
Tool Name: [tool_name]
Tool Input: [json_parameters]
Tool Result: [leave empty]
```

For responses:
```
Thought: [reasoning]
AI Assistant: [response_text]
```
"""
        
        if prompt_magnitude > 1.0:
            base_instruction += "\nNote: Focus on API calls and structured responses."
        elif prompt_magnitude < 0.5:
            base_instruction += "\nNote: Provide natural conversational responses."
        
        return f"{base_instruction}\n\nContext: {context}"

class D2AutoTOD(nn.Module):
    def __init__(self, config: Dict[str, Any] = None):
        super().__init__()
        if config is None:
            config = CONFIG
        
        self.config = config
        self.encoder = DisentangledEncoder(config)
        self.meta_net = DialogueMetaNet(config['meta_net'])
        self.prompt_manager = DynamicPromptManager(config['prompt'])
        self.llm_executor = LLMExecutor(config['llm'])
    
    def forward(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:

        try:
            features = self.encoder(batch)
            modulation = self.meta_net(features)
            dynamic_prompt = self.prompt_manager(modulation)

            return {
                'dynamic_prompt': dynamic_prompt,
                'modulation_vector': modulation,
                'encoded_features': features
            }
        except Exception as e:
            print(f"Forward pass error: {e}")
            print(f"Batch keys: {list(batch.keys())}")
            print(f"Batch sizes: {[(k, len(v) if isinstance(v, list) else v.shape if hasattr(v, 'shape') else type(v)) for k, v in batch.items()]}")
            raise e
    
    def generate_response(self, user_input: str, dialogue_history: List[Dict], 
                         last_action: Dict, last_feedback: str) -> str:
        batch = self._prepare_inference_batch(user_input, dialogue_history, last_action, last_feedback)
        
        with torch.no_grad():
            output = self.forward(batch)
            dynamic_prompt = output['dynamic_prompt']
            
            context = self._build_context(user_input, dialogue_history, last_action, last_feedback)
            response = self.llm_executor.generate(dynamic_prompt, context)
        
        return response
    
    def _prepare_inference_batch(self, user_input: str, dialogue_history: List[Dict],
                                last_action: Dict, last_feedback: str) -> Dict[str, Any]:
        from config import ACTION_VOCAB, FEEDBACK_VOCAB

        dialogue_history_str = self._format_dialogue_history(dialogue_history)

        last_action_type = last_action.get('action_type', 'RESPONSE')
        last_action_id = ACTION_VOCAB.get(last_action_type, ACTION_VOCAB['RESPONSE'])

        last_feedback_id = FEEDBACK_VOCAB.get(last_feedback, FEEDBACK_VOCAB['NO_FEEDBACK'])


        device = next(self.parameters()).device

        return {
            'user_utterances': [user_input],
            'dialogue_histories': [dialogue_history_str],
            'last_action_types': torch.tensor([last_action_id], dtype=torch.long, device=device),
            'last_feedbacks': torch.tensor([last_feedback_id], dtype=torch.long, device=device)
        }
    
    def _format_dialogue_history(self, history) -> str:
        if not history:
            return ""

     
        if isinstance(history, str):
            return history

   
        if isinstance(history, list):
            formatted_history = []
            for turn in history[-10:]: 
                if isinstance(turn, dict):
                    role = turn.get('role', 'USER').upper()
                    utterance = turn.get('utterance', turn.get('text', ''))
                    formatted_history.append(f"{role}: {utterance}")
                elif isinstance(turn, str):
   
                    formatted_history.append(turn)
            return " [SEP] ".join(formatted_history)

        return str(history)
    
    def _build_context(self, user_input: str, dialogue_history: List[Dict], 
                      last_action: Dict, last_feedback: str) -> str:
        context_parts = []
        
        if dialogue_history:
            context_parts.append("Dialogue History:")
            for turn in dialogue_history[-5:]:
                context_parts.append(f"{turn['role'].title()}: {turn['utterance']}")
        
        if user_input:
            context_parts.append(f"\nCurrent User Input: {user_input}")
        
        if last_action and last_action.get('action_type') != 'NO_FEEDBACK':
            context_parts.append(f"\nLast System Action: {last_action['action_type']}")
            if last_feedback != 'NO_FEEDBACK':
                context_parts.append(f"Action Result: {last_feedback}")
        
        return "\n".join(context_parts)

import torch
import torch.nn as nn
from typing import Dict, Any, List
from config import CONFIG, ACTION_VOCAB

class TaskAbstractionLayer(nn.Module):
    
    def __init__(self, embed_dim: int = 768):
        super().__init__()
        self.embed_dim = embed_dim
        
        self.task_type_embeddings = nn.Embedding(4, embed_dim)  # query, book, multi, error
        
        self.domain_embeddings = nn.Embedding(5, embed_dim)  # restaurant, hotel, attraction, train, taxi
        
        self.pattern_embeddings = nn.Parameter(torch.randn(10, embed_dim))  
        
        self.cross_task_mapper = nn.Sequential(
            nn.Linear(embed_dim * 3, embed_dim * 2),
            nn.ReLU(),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Tanh()
        )
    
    def forward(self, task_context: Dict[str, Any]) -> torch.Tensor:

        task_type = self._infer_task_type(task_context)
        domain = self._infer_domain(task_context)
        pattern = self._infer_pattern(task_context)
        
        task_embed = self.task_type_embeddings(torch.tensor(task_type))
        domain_embed = self.domain_embeddings(torch.tensor(domain))
        pattern_embed = self.pattern_embeddings[pattern]
        
        combined = torch.cat([task_embed, domain_embed, pattern_embed], dim=-1)
        abstract_repr = self.cross_task_mapper(combined)
        
        return abstract_repr
    
    def _infer_task_type(self, context: Dict) -> int:
        if context.get('last_feedback') in ['ERROR_EMPTY_RESULT', 'BOOKING_FAILED']:
            return 3  # error handling
        elif 'book' in context.get('user_utterance', '').lower():
            return 1  # booking
        elif len(context.get('dialogue_history', [])) > 4:
            return 2  # multi-turn
        else:
            return 0  # query
    
    def _infer_domain(self, context: Dict) -> int:
        """0=restaurant, 1=hotel, 2=attraction, 3=train, 4=taxi"""
        text = context.get('user_utterance', '').lower()
        if any(word in text for word in ['restaurant', 'food', 'eat']):
            return 0
        elif any(word in text for word in ['hotel', 'stay', 'room']):
            return 1
        elif any(word in text for word in ['attraction', 'visit', 'see']):
            return 2
        elif any(word in text for word in ['train', 'railway']):
            return 3
        else:
            return 4
    
    def _infer_pattern(self, context: Dict) -> int:

        return hash(str(context)) % 10

class StructuralPromptGenerator(nn.Module):
    
    def __init__(self, embed_dim: int = 768):
        super().__init__()
        self.embed_dim = embed_dim
        
        self.task_desc_generator = nn.Linear(embed_dim, embed_dim)
        self.tool_selector = nn.Linear(embed_dim, embed_dim)
        self.strategy_generator = nn.Linear(embed_dim, embed_dim)
        self.format_controller = nn.Linear(embed_dim, embed_dim)
        
        self.template_library = self._build_template_library()
    
    def _build_template_library(self) -> Dict[str, str]:
        return {
            'task_patterns': {
                'query': "Find {entity_type} that matches: {constraints}",
                'book': "Make a reservation for {entity_type} with: {booking_details}",
                'error_recovery': "Handle {error_type} by {recovery_strategy}",
                'multi_domain': "Coordinate between {domain1} and {domain2} tasks"
            },
            'constraint_patterns': {
                'location': "in {area} area",
                'preference': "with {attribute} = {value}",
                'temporal': "for {time_expression}",
                'quantity': "for {number} {unit}"
            },
            'strategy_patterns': {
                'no_results': "Suggest relaxing constraints: {suggestions}",
                'multiple_results': "Ask for clarification: {clarification_options}",
                'booking_failed': "Offer alternatives: {alternatives}",
                'domain_switch': "Transfer context: {context_mapping}"
            }
        }
    
    def forward(self, abstract_repr: torch.Tensor, context: Dict) -> str:

        task_component = self.task_desc_generator(abstract_repr)
        tool_component = self.tool_selector(abstract_repr)
        strategy_component = self.strategy_generator(abstract_repr)
        format_component = self.format_controller(abstract_repr)
        
        prompt_structure = self._compose_prompt(
            task_component, tool_component, strategy_component, format_component, context
        )
        
        return prompt_structure
    
    def _compose_prompt(self, task_comp: torch.Tensor, tool_comp: torch.Tensor, 
                       strategy_comp: torch.Tensor, format_comp: torch.Tensor, 
                       context: Dict) -> str:

        task_type = self._select_task_pattern(task_comp, context)
        
        relevant_tools = self._select_relevant_tools(tool_comp, context)
        
        strategy = self._select_strategy(strategy_comp, context)
        
        #
        output_format = self._select_format(format_comp, context)
        
        prompt = f"""You are an intelligent AI Assistant for task-oriented dialogues.

Current Task: {task_type}

Available Tools: {relevant_tools}

Strategy: {strategy}

Output Format: {output_format}

Context: {context.get('user_utterance', '')}
History: {self._format_history(context.get('dialogue_history', []))}
Last Action: {context.get('last_action', {})}
"""
        
        return prompt
    
    def _select_task_pattern(self, task_comp: torch.Tensor, context: Dict) -> str:

        if context.get('last_feedback') == 'ERROR_EMPTY_RESULT':
            return "Handle empty query results by suggesting constraint relaxation"
        elif 'book' in context.get('user_utterance', '').lower():
            return "Execute booking process with confirmation steps"
        else:
            return "Query and recommend options based on user constraints"
    
    def _select_relevant_tools(self, tool_comp: torch.Tensor, context: Dict) -> str:

        user_text = context.get('user_utterance', '').lower()
        tools = []
        
        if any(word in user_text for word in ['restaurant', 'food']):
            tools.extend(['query_restaurants', 'book_restaurant'])
        if any(word in user_text for word in ['hotel', 'stay']):
            tools.extend(['query_hotels', 'book_hotel'])
        if any(word in user_text for word in ['train']):
            tools.extend(['query_trains', 'book_train'])
        if any(word in user_text for word in ['taxi']):
            tools.extend(['book_taxi'])
        if any(word in user_text for word in ['attraction', 'visit']):
            tools.extend(['query_attractions'])
        
        if not tools:  
            tools = ['query_restaurants', 'book_restaurant', 'query_hotels', 'book_hotel', 
                    'query_attractions', 'query_trains', 'book_train', 'book_taxi']
        
        return ', '.join(tools)
    
    def _select_strategy(self, strategy_comp: torch.Tensor, context: Dict) -> str:

        last_feedback = context.get('last_feedback', 'NO_FEEDBACK')
        
        if last_feedback == 'ERROR_EMPTY_RESULT':
            return "No results found - suggest relaxing constraints or trying alternative options"
        elif last_feedback == 'BOOKING_FAILED':
            return "Booking failed - offer alternative dates/options or different venues"
        elif last_feedback == 'MULTIPLE_RESULTS':
            return "Multiple options available - ask for user preference or provide top recommendations"
        else:
            return "Standard processing - understand intent, query relevant information, provide helpful response"
    
    def _select_format(self, format_comp: torch.Tensor, context: Dict) -> str:

        return """
For API calls:
```
Thought: [reasoning about which tool to use and why]
Tool Name: [exact tool name]
Tool Input: [JSON parameters]
Tool Result: [leave empty]
```

For responses:
```
Thought: [reasoning about response strategy]
AI Assistant: [natural response to user]
```
"""
    
    def _format_history(self, history: List[Dict]) -> str:

        if not history:
            return "No previous conversation"
        
        formatted = []
        for turn in history[-3:]:  
            role = turn.get('role', 'unknown')
            utterance = turn.get('utterance', '')
            formatted.append(f"{role.title()}: {utterance}")
        
        return " | ".join(formatted)

class TrulyDynamicPromptManager(nn.Module):
    
    def __init__(self, config: Dict[str, Any] = None):
        super().__init__()
        if config is None:
            config = CONFIG['prompt']
        
        embed_dim = config['base_prompt_dim']
        

        self.task_abstraction = TaskAbstractionLayer(embed_dim)
        

        self.prompt_generator = StructuralPromptGenerator(embed_dim)
        

        self.vector_fusion = nn.Linear(embed_dim, embed_dim)
    
    def forward(self, modulation_vector: torch.Tensor, context: Dict[str, Any]) -> str:

        abstract_repr = self.task_abstraction(context)
        

        fused_repr = self.vector_fusion(modulation_vector + abstract_repr)
        
 
        dynamic_prompt = self.prompt_generator(fused_repr, context)
        
        return dynamic_prompt

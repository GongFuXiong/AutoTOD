import torch
import torch.nn as nn
from typing import Dict, Any, List
from config import CONFIG

class DialogueStrategyLearner(nn.Module):
    
    def __init__(self, embed_dim: int = 768):
        super().__init__()
        self.embed_dim = embed_dim
        

        self.strategy_embeddings = nn.Embedding(10, embed_dim)
        

        self.strategy_selector = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Linear(embed_dim // 2, 10),
            nn.Softmax(dim=-1)
        )
        

        self.strategy_parameterizer = nn.Linear(embed_dim, embed_dim)
        

        self.strategy_library = self._build_strategy_library()
    
    def _build_strategy_library(self) -> Dict[int, Dict]:
        return {
            0: {
                "name": "standard_query",
                "pattern": "Understand user constraints → Query database → Present options",
                "adaptable_parts": ["constraint_types", "presentation_format"]
            },
            1: {
                "name": "standard_booking", 
                "pattern": "Collect booking details → Confirm information → Execute booking",
                "adaptable_parts": ["required_fields", "confirmation_format"]
            },
            2: {
                "name": "no_results_handling",
                "pattern": "Acknowledge empty results → Suggest constraint relaxation → Offer alternatives",
                "adaptable_parts": ["relaxation_suggestions", "alternative_options"]
            },
            3: {
                "name": "booking_failure_handling",
                "pattern": "Explain failure reason → Suggest modifications → Offer alternatives",
                "adaptable_parts": ["failure_explanations", "modification_suggestions"]
            },
            4: {
                "name": "multiple_options_handling",
                "pattern": "Present top options → Ask for preferences → Narrow down choices",
                "adaptable_parts": ["ranking_criteria", "preference_questions"]
            },
            5: {
                "name": "clarification_strategy",
                "pattern": "Identify missing information → Ask specific questions → Guide completion",
                "adaptable_parts": ["missing_info_types", "question_formats"]
            },
            6: {
                "name": "confirmation_strategy",
                "pattern": "Summarize details → Ask for confirmation → Proceed or modify",
                "adaptable_parts": ["summary_format", "confirmation_questions"]
            },
            7: {
                "name": "recommendation_strategy",
                "pattern": "Analyze preferences → Rank options → Present with reasoning",
                "adaptable_parts": ["ranking_factors", "reasoning_style"]
            },
            8: {
                "name": "error_recovery_strategy",
                "pattern": "Diagnose error → Explain to user → Guide correction",
                "adaptable_parts": ["error_types", "explanation_style"]
            },
            9: {
                "name": "multi_turn_coordination",
                "pattern": "Track conversation state → Maintain context → Coordinate actions",
                "adaptable_parts": ["state_tracking", "context_management"]
            }
        }
    
    def forward(self, context_vector: torch.Tensor, dialogue_context: Dict) -> torch.Tensor:

        strategy_probs = self.strategy_selector(context_vector)
        selected_strategy_id = torch.argmax(strategy_probs, dim=-1).item()
        

        strategy_embedding = self.strategy_embeddings(torch.tensor(selected_strategy_id))
        

        parameterized_strategy = self.strategy_parameterizer(strategy_embedding + context_vector)
        
        return parameterized_strategy, selected_strategy_id

class DomainAdaptiveToolSelector(nn.Module):
    
    def __init__(self, embed_dim: int = 768):
        super().__init__()
        self.embed_dim = embed_dim
        

        self.domain_detector = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Linear(embed_dim // 2, 5),
            nn.Softmax(dim=-1)
        )
        

        self.tool_relevance_scorer = nn.Linear(embed_dim, 8)
        

        self.tool_library = self._build_tool_library()
    
    def _build_tool_library(self) -> Dict[str, Dict]:
        return {
            "query_restaurants": {
                "domain": "restaurant",
                "type": "query",
                "slots": ["area", "price", "food", "name"],
                "description": "Query restaurants with constraints"
            },
            "book_restaurant": {
                "domain": "restaurant", 
                "type": "booking",
                "slots": ["name", "people", "day", "time"],
                "description": "Book a restaurant reservation"
            },
            "query_hotels": {
                "domain": "hotel",
                "type": "query", 
                "slots": ["area", "price", "type", "parking", "internet", "stars", "name"],
                "description": "Query hotels with constraints"
            },
            "book_hotel": {
                "domain": "hotel",
                "type": "booking",
                "slots": ["name", "people", "day", "stay"],
                "description": "Book a hotel reservation"
            },
            "query_attractions": {
                "domain": "attraction",
                "type": "query",
                "slots": ["area", "type", "name"],
                "description": "Query attractions with constraints"
            },
            "query_trains": {
                "domain": "train",
                "type": "query",
                "slots": ["departure", "destination", "leave", "arrive", "day"],
                "description": "Query trains with constraints"
            },
            "book_train": {
                "domain": "train",
                "type": "booking",
                "slots": ["train_id", "tickets"],
                "description": "Purchase train tickets"
            },
            "book_taxi": {
                "domain": "taxi",
                "type": "booking",
                "slots": ["departure", "destination", "leave_time", "arrive_time"],
                "description": "Book a taxi reservation"
            }
        }
    
    def forward(self, context_vector: torch.Tensor, dialogue_context: Dict) -> List[str]:

        domain_probs = self.domain_detector(context_vector)
        

        tool_scores = self.tool_relevance_scorer(context_vector)
        tool_probs = torch.softmax(tool_scores, dim=-1)
        

        relevant_tools = self._select_tools_by_context(
            dialogue_context, domain_probs, tool_probs
        )
        
        return relevant_tools
    
    def _select_tools_by_context(self, context: Dict, domain_probs: torch.Tensor, 
                                tool_probs: torch.Tensor) -> List[str]:
        user_text = context.get('user_utterance', '').lower()
        last_action = context.get('last_system_action', {}).get('action_type', '')
        
        selected_tools = []
        

        domain_keywords = {
            'restaurant': ['restaurant', 'food', 'eat', 'dine', 'cuisine'],
            'hotel': ['hotel', 'stay', 'room', 'accommodation'],
            'attraction': ['attraction', 'visit', 'see', 'museum', 'park'],
            'train': ['train', 'railway', 'travel'],
            'taxi': ['taxi', 'cab', 'ride']
        }
        

        detected_domains = []
        for domain, keywords in domain_keywords.items():
            if any(keyword in user_text for keyword in keywords):
                detected_domains.append(domain)
        

        if not detected_domains:
            top_domain_idx = torch.argmax(domain_probs).item()
            domain_names = ['restaurant', 'hotel', 'attraction', 'train', 'taxi']
            detected_domains = [domain_names[top_domain_idx]]
        

        for domain in detected_domains:
            for tool_name, tool_info in self.tool_library.items():
                if tool_info['domain'] == domain:
                    selected_tools.append(tool_name)
        

        if 'book' in user_text or 'reserve' in user_text:

            booking_tools = [name for name, info in self.tool_library.items() 
                           if info['type'] == 'booking' and name not in selected_tools]
            selected_tools.extend(booking_tools[:2])
        
        return selected_tools[:4]

class RealisticDynamicPromptManager(nn.Module):
    
    def __init__(self, config: Dict[str, Any] = None):
        super().__init__()
        if config is None:
            config = CONFIG['prompt']
        
        embed_dim = config['base_prompt_dim']
        

        self.strategy_learner = DialogueStrategyLearner(embed_dim)
        

        self.tool_selector = DomainAdaptiveToolSelector(embed_dim)
        

        self.prompt_assembler = nn.Linear(embed_dim, embed_dim)
    
    def forward(self, modulation_vector: torch.Tensor, context: Dict[str, Any]) -> str:
        

        strategy_vector, strategy_id = self.strategy_learner(modulation_vector, context)
        

        relevant_tools = self.tool_selector(modulation_vector, context)
        

        final_prompt = self._assemble_prompt(strategy_vector, strategy_id, relevant_tools, context)
        
        return final_prompt
    
    def _assemble_prompt(self, strategy_vector: torch.Tensor, strategy_id: int, 
                        tools: List[str], context: Dict) -> str:
        

        strategy_info = self.strategy_learner.strategy_library[strategy_id]
        strategy_name = strategy_info['name']
        strategy_pattern = strategy_info['pattern']
        

        tool_descriptions = self._build_tool_descriptions(tools)
        

        situation_analysis = self._analyze_situation(context)
        

        prompt = f"""You are an intelligent AI Assistant for task-oriented dialogues.

CURRENT SITUATION: {situation_analysis}

RECOMMENDED STRATEGY: {strategy_name}
Strategy Pattern: {strategy_pattern}

AVAILABLE TOOLS: {tool_descriptions}

OUTPUT FORMAT:
For tool usage:
```
Thought: [reasoning about which tool to use and why]
Action: [exact tool name from available tools]
Action Input: [parameters in the format specified for that tool]
Observation: [leave empty]
```

For direct response:
```
Thought: [reasoning about response strategy]
AI Assistant: [natural response following the recommended strategy]
```

CONTEXT:
User Input: {context.get('user_utterance', 'N/A')}
Dialogue History: {self._format_history(context.get('dialogue_history', []))}
Last System Action: {context.get('last_system_action', {}).get('action_type', 'N/A')}
Last Result: {context.get('last_system_action', {}).get('api_result', 'N/A')}
"""
        
        return prompt
    
    def _build_tool_descriptions(self, tools: List[str]) -> str:
        tool_lib = self.tool_selector.tool_library
        descriptions = []
        
        for tool_name in tools:
            if tool_name in tool_lib:
                tool_info = tool_lib[tool_name]
                desc = f"- {tool_name}: {tool_info['description']}"
                if tool_info['slots']:
                    desc += f" (slots: {', '.join(tool_info['slots'])})"
                descriptions.append(desc)
        
        return '\n'.join(descriptions) if descriptions else "No specific tools available"
    
    def _analyze_situation(self, context: Dict) -> str:
        user_input = context.get('user_utterance', '')
        last_feedback = context.get('last_system_action', {}).get('api_result', 'NO_FEEDBACK')
        history_length = len(context.get('dialogue_history', []))
        
        if last_feedback == 'ERROR_EMPTY_RESULT':
            return "Previous query returned no results - need to help user adjust constraints"
        elif last_feedback == 'BOOKING_FAILED':
            return "Previous booking attempt failed - need to offer alternatives or modifications"
        elif 'book' in user_input.lower() or 'reserve' in user_input.lower():
            return "User wants to make a booking - need to collect required details"
        elif history_length == 0:
            return "New conversation - need to understand user's intent and requirements"
        elif history_length > 6:
            return "Extended conversation - need to maintain context and work towards resolution"
        else:
            return "Ongoing conversation - need to continue helping user achieve their goal"
    
    def _format_history(self, history: List[Dict]) -> str:
        if not history:
            return "No previous conversation"
        
        recent_turns = history[-2:]
        formatted = []
        for turn in recent_turns:
            role = turn.get('role', 'unknown').title()
            utterance = turn.get('utterance', '')[:100]
            formatted.append(f"{role}: {utterance}")
        
        return ' | '.join(formatted)

import torch
import torch.nn as nn
from typing import Dict, Any
from config import CONFIG

class BasePromptVector(nn.Module):
    def __init__(self, prompt_dim: int):
        super().__init__()

        self.task_description_prompt = nn.Parameter(torch.randn(prompt_dim))  # 任务描述部分
        self.tool_selection_prompt = nn.Parameter(torch.randn(prompt_dim))    # 工具选择部分
        self.output_format_prompt = nn.Parameter(torch.randn(prompt_dim))     # 输出格式部分
        self.error_recovery_prompt = nn.Parameter(torch.randn(prompt_dim))    # 错误恢复部分
        self.domain_specific_prompt = nn.Parameter(torch.randn(prompt_dim))   # 领域特定部分

        # 固定的文本模板（不可微调）
        self.fixed_template = self._get_fixed_template()

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.task_description_prompt, std=0.02)
        nn.init.normal_(self.tool_selection_prompt, std=0.02)
        nn.init.normal_(self.output_format_prompt, std=0.02)
        nn.init.normal_(self.error_recovery_prompt, std=0.02)
        nn.init.normal_(self.domain_specific_prompt, std=0.02)

    def _get_fixed_template(self) -> str:
        return """You are an intelligent AI Assistant for task-oriented dialogues in Cambridge.

Available domains: Restaurant, Hotel, Attraction, Train, Taxi

Available tools:
- Restaurant Query/Reservation
- Hotel Query/Reservation
- Attraction Query
- Train Query/Tickets Purchase
- Taxi Reservation

Output format:
```
Thought: [reasoning]
Action: [tool_name]
Action Input: [parameters]
Observation: [leave empty]
```

OR

```
Thought: [reasoning]
AI Assistant: [response]
```
"""

    def get_base_prompt(self) -> torch.Tensor:
        combined_prompt = (
            self.task_description_prompt +
            self.tool_selection_prompt +
            self.output_format_prompt +
            self.error_recovery_prompt +
            self.domain_specific_prompt
        ) / 5.0  
        return combined_prompt

class FiLMLayer(nn.Module):
    def __init__(self, feature_dim: int):
        super().__init__()
        self.gamma_net = nn.Linear(feature_dim, feature_dim)
        self.beta_net = nn.Linear(feature_dim, feature_dim)
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.gamma_net.weight)
        nn.init.zeros_(self.gamma_net.bias)
        nn.init.xavier_uniform_(self.beta_net.weight)
        nn.init.zeros_(self.beta_net.bias)
    
    def forward(self, base_features: torch.Tensor, modulation_vector: torch.Tensor) -> torch.Tensor:
        gamma = torch.sigmoid(self.gamma_net(modulation_vector))
        beta = self.beta_net(modulation_vector)
        
        modulated_features = gamma * base_features + beta
        return modulated_features

class AdditiveFusion(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, base_features: torch.Tensor, modulation_vector: torch.Tensor) -> torch.Tensor:
        return base_features + modulation_vector

class DynamicPromptManager(nn.Module):
    def __init__(self, config: Dict[str, Any] = None):
        super().__init__()
        if config is None:
            config = CONFIG['prompt']
        
        prompt_dim = config['base_prompt_dim']
        use_film_layer = config['use_film_layer']
        
        self.base_prompt = BasePromptVector(prompt_dim)
        
        if use_film_layer:
            self.fusion_layer = FiLMLayer(prompt_dim)
        else:
            self.fusion_layer = AdditiveFusion()
    
    def forward(self, modulation_vector: torch.Tensor) -> torch.Tensor:
        batch_size = modulation_vector.size(0)
        base_prompt = self.base_prompt.get_base_prompt()
        base_prompt_batch = base_prompt.unsqueeze(0).expand(batch_size, -1)
        
        dynamic_prompt = self.fusion_layer(base_prompt_batch, modulation_vector)
        return dynamic_prompt

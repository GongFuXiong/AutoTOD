import torch
import torch.nn as nn
from typing import Dict, Any
from config import CONFIG

class DialogueMetaNet(nn.Module):
    def __init__(self, config: Dict[str, Any] = None):
        super().__init__()
        if config is None:
            config = CONFIG['meta_net']
        
        input_dim = config['input_dim']
        hidden_dim = config['hidden_dim']
        output_dim = config['output_dim']
        dropout = config['dropout']
        
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.Tanh()
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(self, disentangled_features: torch.Tensor) -> torch.Tensor:
        modulation_vector = self.layers(disentangled_features)
        return modulation_vector

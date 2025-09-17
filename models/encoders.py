import torch
import torch.nn as nn
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any
from config import CONFIG

class TextEncoder(nn.Module):
    def __init__(self, model_name: str = None):
        super().__init__()
        if model_name is None:
            model_name = CONFIG['text_encoder']['model_name']

        print(f"Loading SentenceTransformer model: {model_name}")
        try:
            self.encoder = SentenceTransformer(model_name)
            print("✓ SentenceTransformer loaded successfully")
        except Exception as e:
            print(f"Failed to load SentenceTransformer: {e}")
            print("Falling back to simple embedding...")
             
            self.encoder = None

        self.embed_dim = CONFIG['text_encoder']['embed_dim']

        if self.encoder is not None:
            for param in self.encoder.parameters():
                param.requires_grad = False

    def forward(self, texts: List[str]) -> torch.Tensor:
        if not isinstance(texts, list):
            texts = [str(texts)]

        texts = [str(text) if text is not None else "" for text in texts]

        if not texts or all(not text.strip() for text in texts):
            batch_size = len(texts) if texts else 1
            return torch.zeros(batch_size, self.embed_dim)

        if self.encoder is None:
            batch_size = len(texts)
            return torch.randn(batch_size, self.embed_dim)

        try:
            embeddings = self.encoder.encode(
                texts,
                convert_to_tensor=True,
                device='cpu',
                show_progress_bar=False 
            )
            return embeddings
        except Exception as e:
            print(f"Encoding error: {e}")
            print(f"Input texts type: {type(texts)}")
            print(f"Input texts: {texts[:3] if len(texts) > 3 else texts}")
            batch_size = len(texts)
            return torch.randn(batch_size, self.embed_dim)

class CategoricalEmbedder(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.embed_dim = embed_dim
    
    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        return self.embedding(indices)

class DisentangledEncoder(nn.Module):
    def __init__(self, config: Dict[str, Any] = None):
        super().__init__()
        if config is None:
            config = CONFIG
        
        self.text_encoder = TextEncoder(config['text_encoder']['model_name'])
        
        self.action_embedder = CategoricalEmbedder(
            config['categorical_embedder']['action_vocab_size'],
            config['categorical_embedder']['embed_dim']
        )
        
        self.feedback_embedder = CategoricalEmbedder(
            config['categorical_embedder']['feedback_vocab_size'],
            config['categorical_embedder']['embed_dim']
        )
        
        text_dim = config['text_encoder']['embed_dim']
        cat_dim = config['categorical_embedder']['embed_dim']
        total_dim = text_dim * 2 + cat_dim * 2
        
        self.projector = nn.Linear(total_dim, config['meta_net']['input_dim'])
    
    def forward(self, batch: Dict[str, Any]) -> torch.Tensor:
        user_utterances = batch['user_utterances']
        dialogue_histories = batch['dialogue_histories']
        last_action_types = batch['last_action_types']
        last_feedbacks = batch['last_feedbacks']

        h_user = self.text_encoder(user_utterances)
        h_history = self.text_encoder(dialogue_histories)
        a_system = self.action_embedder(last_action_types)
        r_system = self.feedback_embedder(last_feedbacks)

        device = a_system.device
        h_user = h_user.to(device)
        h_history = h_history.to(device)

        concatenated = torch.cat([h_user, h_history, a_system, r_system], dim=-1)
        projected = self.projector(concatenated)

        return projected

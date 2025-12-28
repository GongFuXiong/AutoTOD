import torch
import torch.nn as nn
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any, Optional

from config import CONFIG


class TextEncoder(nn.Module):
    """
    文本编码器

    使用 Sentence-BERT 编码文本，参数完全冻结。
    """

    def __init__(self, model_name: str = None, freeze: bool = True):
        super().__init__()

        if model_name is None:
            model_name = CONFIG['text_encoder']['model_name']

        self.embed_dim = CONFIG['text_encoder']['embed_dim']
        self._freeze = freeze

        print(f"Loading SentenceTransformer: {model_name}")
        try:
            self.encoder = SentenceTransformer(model_name)
            print("SentenceTransformer loaded successfully")
        except Exception as e:
            print(f"Failed to load SentenceTransformer: {e}")
            print("Using fallback random embeddings")
            self.encoder = None

        # 冻结预训练参数
        if self.encoder is not None and freeze:
            for param in self.encoder.parameters():
                param.requires_grad = False

    def forward(self, texts: List[str], target_device: torch.device = None) -> torch.Tensor:
        """
        编码文本

        Args:
            texts: 文本列表
            target_device: 目标设备（可选，用于确保返回的张量在正确设备上）

        Returns:
            embeddings: [batch_size, embed_dim]
        """
        # 确保输入是字符串列表
        if not isinstance(texts, list):
            texts = [str(texts)]

        # 将所有元素转换为字符串
        texts = [str(text) if text is not None else "" for text in texts]

        if not texts or all(not text.strip() for text in texts):
            batch_size = len(texts) if texts else 1
            embeddings = torch.zeros(batch_size, self.embed_dim)
            return embeddings.to(target_device) if target_device else embeddings

        if self.encoder is None:
            batch_size = len(texts)
            embeddings = torch.randn(batch_size, self.embed_dim)
            return embeddings.to(target_device) if target_device else embeddings

        try:
            # SentenceTransformer 编码（先在 CPU 上，然后移动到目标设备）
            embeddings = self.encoder.encode(
                texts,
                convert_to_tensor=True,
                device='cpu',
                show_progress_bar=False
            )
            return embeddings.to(target_device) if target_device else embeddings
        except Exception as e:
            print(f"Encoding error: {e}")
            batch_size = len(texts)
            embeddings = torch.randn(batch_size, self.embed_dim)
            return embeddings.to(target_device) if target_device else embeddings


class CategoricalEmbedder(nn.Module):
    """
    类别嵌入器

    将离散的动作/反馈类型映射到稠密向量。
    """

    def __init__(self, vocab_size: int, embed_dim: int):
        super().__init__()

        self.vocab_size = vocab_size
        self.embed_dim = embed_dim

        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        """
        获取类别嵌入

        Args:
            indices: [batch_size] 类别索引

        Returns:
            embeddings: [batch_size, embed_dim]
        """
        return self.embedding(indices)


class SignalProjector(nn.Module):
    """
    信号投影层

    对单路信号进行投影、归一化和 dropout。
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        dropout: float = 0.1,
        use_layer_norm: bool = True
    ):
        super().__init__()

        self.projection = nn.Linear(input_dim, output_dim)

        self.layer_norm = nn.LayerNorm(output_dim) if use_layer_norm else nn.Identity()
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        投影信号

        Args:
            x: [batch_size, input_dim]

        Returns:
            projected: [batch_size, output_dim]
        """
        x = self.projection(x)
        x = self.layer_norm(x)
        x = self.activation(x)
        x = self.dropout(x)
        return x


class DisentangledEncoder(nn.Module):
    """
    解耦上下文编码器

    处理四路信号并生成统一的上下文向量。

    四路信号：
    1. 用户话语 (U_t): 文本编码
    2. 对话历史 (H_{t-1}): 文本编码
    3. 前一动作 (A_{t-1}): 类别嵌入
    4. 执行反馈 (R_{t-1}): 类别嵌入

    每路信号独立投影后拼接，再通过融合投影层。
    """

    def __init__(self, config: Dict[str, Any] = None):
        super().__init__()

        if config is None:
            config = CONFIG

        # 配置
        text_dim = config['text_encoder']['embed_dim']
        cat_dim = config['categorical_embedder']['embed_dim']
        action_vocab_size = config['categorical_embedder']['action_vocab_size']
        feedback_vocab_size = config['categorical_embedder']['feedback_vocab_size']

        encoder_config = config.get('disentangled_encoder', {})
        dropout = encoder_config.get('dropout', 0.1)
        use_layer_norm = encoder_config.get('use_layer_norm', True)

        meta_net_input_dim = config['meta_net']['input_dim']

        # 文本编码器（共享，冻结）
        self.text_encoder = TextEncoder(
            config['text_encoder']['model_name'],
            freeze=config['text_encoder'].get('freeze', True)
        )

        # 类别嵌入器
        self.action_embedder = CategoricalEmbedder(action_vocab_size, cat_dim)
        self.feedback_embedder = CategoricalEmbedder(feedback_vocab_size, cat_dim)

        # 每路信号的投影维度
        signal_proj_dim = meta_net_input_dim // 4  # 四等分

        # 信号投影层
        self.user_projector = SignalProjector(
            text_dim, signal_proj_dim, dropout, use_layer_norm
        )
        self.history_projector = SignalProjector(
            text_dim, signal_proj_dim, dropout, use_layer_norm
        )
        self.action_projector = SignalProjector(
            cat_dim, signal_proj_dim, dropout, use_layer_norm
        )
        self.feedback_projector = SignalProjector(
            cat_dim, signal_proj_dim, dropout, use_layer_norm
        )

        # 融合投影层
        self.fusion_layer = nn.Sequential(
            nn.Linear(signal_proj_dim * 4, meta_net_input_dim),
            nn.LayerNorm(meta_net_input_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        self._init_fusion_weights()

    def _init_fusion_weights(self):
        """初始化融合层权重"""
        for module in self.fusion_layer.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, batch: Dict[str, Any]) -> torch.Tensor:
        """
        前向传播

        Args:
            batch: 包含以下键的字典:
                - user_utterances: List[str] 用户话语
                - dialogue_histories: List[str] 对话历史
                - last_action_types: torch.Tensor [batch] 动作类型 ID
                - last_feedbacks: torch.Tensor [batch] 反馈类型 ID

        Returns:
            context_features: [batch_size, output_dim] 上下文特征向量
        """
        user_utterances = batch['user_utterances']
        dialogue_histories = batch['dialogue_histories']
        last_action_types = batch['last_action_types']
        last_feedbacks = batch['last_feedbacks']

        # 获取目标设备
        device = last_action_types.device

        # 1. 编码文本信号（直接在目标设备上）
        h_user = self.text_encoder(user_utterances, target_device=device)      # [batch, text_dim]
        h_history = self.text_encoder(dialogue_histories, target_device=device)  # [batch, text_dim]

        # 2. 编码类别信号
        a_system = self.action_embedder(last_action_types)   # [batch, cat_dim]
        r_system = self.feedback_embedder(last_feedbacks)    # [batch, cat_dim]

        # 3. 投影每路信号
        proj_user = self.user_projector(h_user)         # [batch, proj_dim]
        proj_history = self.history_projector(h_history)
        proj_action = self.action_projector(a_system)
        proj_feedback = self.feedback_projector(r_system)

        # 4. 拼接四路信号
        concatenated = torch.cat([
            proj_user, proj_history, proj_action, proj_feedback
        ], dim=-1)  # [batch, proj_dim * 4]

        # 5. 融合投影
        context_features = self.fusion_layer(concatenated)  # [batch, output_dim]

        return context_features

    def get_signal_representations(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """
        获取各信号的独立表示（用于分析）

        Returns:
            字典，包含每路信号的投影后表示
        """
        user_utterances = batch['user_utterances']
        dialogue_histories = batch['dialogue_histories']
        last_action_types = batch['last_action_types']
        last_feedbacks = batch['last_feedbacks']

        device = last_action_types.device

        h_user = self.text_encoder(user_utterances, target_device=device)
        h_history = self.text_encoder(dialogue_histories, target_device=device)

        a_system = self.action_embedder(last_action_types)
        r_system = self.feedback_embedder(last_feedbacks)

        return {
            'user': self.user_projector(h_user),
            'history': self.history_projector(h_history),
            'action': self.action_projector(a_system),
            'feedback': self.feedback_projector(r_system)
        }


class LightweightEncoder(nn.Module):


    def __init__(self, config: Dict[str, Any] = None):
        super().__init__()

        if config is None:
            config = CONFIG

        vocab_size = 30000  # 假设词汇表大小
        text_dim = 256
        cat_dim = config['categorical_embedder']['embed_dim']
        output_dim = config['meta_net']['input_dim']

        # 简单的词嵌入
        self.word_embedding = nn.Embedding(vocab_size, text_dim)

        # 类别嵌入
        self.action_embedder = CategoricalEmbedder(
            config['categorical_embedder']['action_vocab_size'],
            cat_dim
        )
        self.feedback_embedder = CategoricalEmbedder(
            config['categorical_embedder']['feedback_vocab_size'],
            cat_dim
        )

        # 投影层
        self.projector = nn.Linear(text_dim * 2 + cat_dim * 2, output_dim)

    def forward(self, batch: Dict[str, Any]) -> torch.Tensor:
        # 简化实现，仅用于接口兼容
        batch_size = batch['last_action_types'].size(0)
        device = batch['last_action_types'].device

        a_system = self.action_embedder(batch['last_action_types'])
        r_system = self.feedback_embedder(batch['last_feedbacks'])

        # 用零向量代替文本编码
        h_text = torch.zeros(batch_size, 256 * 2, device=device)

        concatenated = torch.cat([h_text, a_system, r_system], dim=-1)
        return self.projector(concatenated)

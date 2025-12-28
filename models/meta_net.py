import torch
import torch.nn as nn
from typing import Dict, Any, Tuple

from config import CONFIG


class DialogueMetaNet(nn.Module):
    """
    对话元网络

    两层 MLP，bottleneck 架构，输出 FiLM 调制向量。
    """

    def __init__(self, config: Dict[str, Any] = None):
        super().__init__()

        if config is None:
            config = CONFIG['meta_net']

        self.input_dim = config['input_dim']
        self.hidden_dim = config['hidden_dim']
        self.output_dim = config['output_dim']
        self.dropout_rate = config.get('dropout', 0.1)

        # 共享的特征提取层
        self.shared_layers = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout_rate)
        )

        # γ (gamma) 生成分支 - 缩放向量
        self.gamma_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.output_dim),
            nn.Sigmoid()  # γ ∈ (0, 1)，用于缩放
        )

        # β (beta) 生成分支 - 偏移向量
        self.beta_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.output_dim),
            nn.Tanh()  # β ∈ (-1, 1)，用于偏移
        )

        self._init_weights()

    def _init_weights(self):
        """初始化权重"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        # 特殊初始化：让 gamma 初始接近 1，beta 初始接近 0
        # 这样初始时 P_final ≈ P_base
        with torch.no_grad():
            # gamma_head 最后一层的 bias 设为正值，使 sigmoid 输出接近 0.5-1
            if hasattr(self.gamma_head[-2], 'bias'):
                self.gamma_head[-2].bias.fill_(0.5)

    def forward(self, context_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播

        Args:
            context_features: [batch_size, input_dim] 解耦编码器输出

        Returns:
            gamma: [batch_size, output_dim] 缩放向量
            beta: [batch_size, output_dim] 偏移向量
        """
        # 共享特征提取
        shared_features = self.shared_layers(context_features)

        # 生成 γ 和 β
        gamma = self.gamma_head(shared_features)
        beta = self.beta_head(shared_features)

        return gamma, beta

    def forward_single(self, context_features: torch.Tensor) -> torch.Tensor:

        gamma, beta = self.forward(context_features)
        # 返回组合的调制向量
        return gamma * beta


class DialogueMetaNetV2(nn.Module):


    def __init__(self, config: Dict[str, Any] = None):
        super().__init__()

        if config is None:
            config = CONFIG['meta_net']

        self.input_dim = config['input_dim']
        self.hidden_dim = config['hidden_dim']
        self.output_dim = config['output_dim']
        self.num_prompt_tokens = config.get('num_prompt_tokens', 16)
        self.dropout_rate = config.get('dropout', 0.1)

        # 共享特征提取层
        self.shared_layers = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout_rate)
        )

        # 为每个 prompt token 生成 γ 和 β
        # 输出维度: num_prompt_tokens * output_dim * 2 (γ 和 β)
        self.modulation_head = nn.Linear(
            self.hidden_dim,
            self.num_prompt_tokens * self.output_dim * 2
        )

        self._init_weights()

    def _init_weights(self):
        """初始化权重"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        context_features: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播

        Args:
            context_features: [batch_size, input_dim]

        Returns:
            gamma: [batch_size, num_prompt_tokens, output_dim]
            beta: [batch_size, num_prompt_tokens, output_dim]
        """
        batch_size = context_features.size(0)

        # 特征提取
        features = self.shared_layers(context_features)

        # 生成调制参数
        modulation = self.modulation_head(features)

        # Reshape: [batch, num_tokens * dim * 2] -> [batch, num_tokens, dim, 2]
        modulation = modulation.view(
            batch_size,
            self.num_prompt_tokens,
            self.output_dim,
            2
        )

        # 分离 γ 和 β
        gamma = torch.sigmoid(modulation[..., 0])  # [batch, num_tokens, dim]
        beta = torch.tanh(modulation[..., 1])      # [batch, num_tokens, dim]

        return gamma, beta


class ContextAwareMetaNet(nn.Module):


    def __init__(self, config: Dict[str, Any] = None):
        super().__init__()

        if config is None:
            config = CONFIG['meta_net']

        self.input_dim = config['input_dim']
        self.hidden_dim = config['hidden_dim']
        self.output_dim = config['output_dim']
        self.dropout_rate = config.get('dropout', 0.1)

        # 信号维度（假设 4 路信号）
        self.num_signals = 4
        self.signal_dim = self.input_dim // self.num_signals

        # 信号投影
        self.signal_projections = nn.ModuleList([
            nn.Linear(self.signal_dim, self.hidden_dim)
            for _ in range(self.num_signals)
        ])

        # 信号交互注意力
        self.signal_attention = nn.MultiheadAttention(
            embed_dim=self.hidden_dim,
            num_heads=4,
            dropout=self.dropout_rate,
            batch_first=True
        )

        # 输出层
        self.output_layer = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout_rate)
        )

        # γ 和 β 头
        self.gamma_head = nn.Linear(self.hidden_dim, self.output_dim)
        self.beta_head = nn.Linear(self.hidden_dim, self.output_dim)

        self._init_weights()

    def _init_weights(self):
        """初始化权重"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        context_features: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        batch_size = context_features.size(0)

        # 分离 4 路信号
        signals = context_features.view(batch_size, self.num_signals, self.signal_dim)

        # 投影每路信号
        projected_signals = []
        for i, proj in enumerate(self.signal_projections):
            projected_signals.append(proj(signals[:, i, :]))

        # Stack: [batch, num_signals, hidden_dim]
        signal_embeds = torch.stack(projected_signals, dim=1)

        # 自注意力交互
        attn_output, _ = self.signal_attention(
            signal_embeds, signal_embeds, signal_embeds
        )

        # 聚合（取平均）
        aggregated = attn_output.mean(dim=1)  # [batch, hidden_dim]

        # 输出处理
        output = self.output_layer(aggregated)

        # 生成 γ 和 β
        gamma = torch.sigmoid(self.gamma_head(output))
        beta = torch.tanh(self.beta_head(output))

        return gamma, beta

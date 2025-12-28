import torch
import torch.nn as nn
from typing import Dict, Any, Tuple, Optional

from config import CONFIG


class BasePromptEmbeddings(nn.Module):
    """
    基础提示嵌入

    M 个可训练的提示向量，代表抽象的策略空间。
    """

    def __init__(
        self,
        num_tokens: int = 16,
        embed_dim: int = 768,
        init_from_vocab: bool = False
    ):
        super().__init__()

        self.num_tokens = num_tokens
        self.embed_dim = embed_dim

        # 可训练的基础提示 embeddings
        # Shape: [num_tokens, embed_dim]
        self.prompt_embeddings = nn.Parameter(
            torch.zeros(num_tokens, embed_dim)
        )

        self._init_weights()

    def _init_weights(self):
        """初始化提示 embeddings"""
        # 使用较小的标准差初始化，类似于 prefix-tuning
        nn.init.normal_(self.prompt_embeddings, mean=0.0, std=0.02)

    def forward(self, batch_size: int) -> torch.Tensor:
        """
        获取批量的基础提示

        Args:
            batch_size: 批次大小

        Returns:
            prompt_embeds: [batch_size, num_tokens, embed_dim]
        """
        # 扩展到 batch 维度
        return self.prompt_embeddings.unsqueeze(0).expand(batch_size, -1, -1)


class FiLMLayer(nn.Module):


    def __init__(self, feature_dim: int):
        super().__init__()
        self.feature_dim = feature_dim

    def forward(
        self,
        base_features: torch.Tensor,
        gamma: torch.Tensor,
        beta: torch.Tensor
    ) -> torch.Tensor:

        # 如果 gamma/beta 是 2D，扩展到 3D
        if gamma.dim() == 2:
            gamma = gamma.unsqueeze(1)  # [batch, 1, dim]
        if beta.dim() == 2:
            beta = beta.unsqueeze(1)    # [batch, 1, dim]

        # FiLM 调制: P_final = γ ⊙ P_base + β
        modulated = gamma * base_features + beta

        return modulated


class DynamicPromptGenerator(nn.Module):
    """
    动态提示生成器

    整合基础提示和 FiLM 调制，生成可注入 LLM 的连续提示。
    """

    def __init__(self, config: Dict[str, Any] = None, llm_hidden_size: int = None):
        super().__init__()

        if config is None:
            config = CONFIG['prompt']

        self.num_tokens = config.get('num_prompt_tokens', 16)
        self.prompt_dim = config.get('prompt_dim', 768)
        self.dropout_rate = config.get('prompt_dropout', 0.1)

        # LLM 隐藏层维度（用于最终投影）
        self.llm_hidden_size = llm_hidden_size

        # 基础提示
        self.base_prompt = BasePromptEmbeddings(
            num_tokens=self.num_tokens,
            embed_dim=self.prompt_dim
        )

        # FiLM 层
        self.film_layer = FiLMLayer(self.prompt_dim)

        # Dropout
        self.dropout = nn.Dropout(self.dropout_rate)

        # 如果 prompt_dim != llm_hidden_size，添加投影层
        self.projection = None
        if llm_hidden_size is not None and llm_hidden_size != self.prompt_dim:
            self.projection = nn.Linear(self.prompt_dim, llm_hidden_size)

    def forward(
        self,
        gamma: torch.Tensor,
        beta: torch.Tensor
    ) -> torch.Tensor:
        """
        生成动态提示

        Args:
            gamma: [batch, dim] 或 [batch, num_tokens, dim] 缩放向量
            beta: [batch, dim] 或 [batch, num_tokens, dim] 偏移向量

        Returns:
            prompt_embeds: [batch, num_tokens, llm_hidden_size] 动态提示嵌入
        """
        batch_size = gamma.size(0)

        # 获取基础提示
        base_prompt = self.base_prompt(batch_size)  # [batch, num_tokens, prompt_dim]

        # FiLM 调制
        modulated_prompt = self.film_layer(base_prompt, gamma, beta)

        # Dropout
        modulated_prompt = self.dropout(modulated_prompt)

        # 投影到 LLM 维度（如果需要）
        if self.projection is not None:
            modulated_prompt = self.projection(modulated_prompt)

        return modulated_prompt

    def set_llm_hidden_size(self, hidden_size: int):
        """
        设置 LLM 隐藏层维度并创建投影层

        Args:
            hidden_size: LLM 的隐藏层维度
        """
        self.llm_hidden_size = hidden_size

        if hidden_size != self.prompt_dim:
            self.projection = nn.Linear(self.prompt_dim, hidden_size)
            # 初始化投影层
            nn.init.xavier_uniform_(self.projection.weight)
            nn.init.zeros_(self.projection.bias)


class MultiComponentPrompt(nn.Module):

    def __init__(self, config: Dict[str, Any] = None):
        super().__init__()

        if config is None:
            config = CONFIG['prompt']

        self.prompt_dim = config.get('prompt_dim', 768)
        self.tokens_per_component = config.get('tokens_per_component', 4)
        self.num_components = 4  # 任务、工具、格式、错误恢复

        self.total_tokens = self.tokens_per_component * self.num_components

        # 每个组件的基础提示
        self.component_prompts = nn.ParameterList([
            nn.Parameter(torch.zeros(self.tokens_per_component, self.prompt_dim))
            for _ in range(self.num_components)
        ])

        # 组件级别的 FiLM 参数生成
        self.component_film_layers = nn.ModuleList([
            FiLMLayer(self.prompt_dim)
            for _ in range(self.num_components)
        ])

        self._init_weights()

    def _init_weights(self):
        for prompt in self.component_prompts:
            nn.init.normal_(prompt, mean=0.0, std=0.02)

    def forward(
        self,
        gamma: torch.Tensor,
        beta: torch.Tensor
    ) -> torch.Tensor:

        batch_size = gamma.size(0)
        modulated_components = []

        for i, (base_prompt, film_layer) in enumerate(
            zip(self.component_prompts, self.component_film_layers)
        ):
            # 扩展基础提示到 batch
            base = base_prompt.unsqueeze(0).expand(batch_size, -1, -1)

            # 获取该组件的 gamma 和 beta
            if gamma.dim() == 3:
                g = gamma[:, i, :]  # [batch, dim]
                b = beta[:, i, :]
            else:
                g = gamma
                b = beta

            # 应用 FiLM
            modulated = film_layer(base, g, b)
            modulated_components.append(modulated)

        # 拼接所有组件
        return torch.cat(modulated_components, dim=1)


# ============================================================================
# 向后兼容的包装器
# ============================================================================

class DynamicPromptManager(nn.Module):


    def __init__(self, config: Dict[str, Any] = None):
        super().__init__()

        if config is None:
            config = CONFIG['prompt']

        self.prompt_dim = config.get('prompt_dim', config.get('base_prompt_dim', 768))
        self.num_tokens = config.get('num_prompt_tokens', 16)

        # 使用新的生成器
        self.generator = DynamicPromptGenerator(config)

        # 旧接口：如果只传入单一调制向量，需要分解为 gamma 和 beta
        self.gamma_net = nn.Linear(self.prompt_dim, self.prompt_dim)
        self.beta_net = nn.Linear(self.prompt_dim, self.prompt_dim)

    def forward(self, modulation_vector: torch.Tensor) -> torch.Tensor:

        # 从单一向量生成 gamma 和 beta
        gamma = torch.sigmoid(self.gamma_net(modulation_vector))
        beta = torch.tanh(self.beta_net(modulation_vector))

        return self.generator(gamma, beta)

    def forward_with_film(
        self,
        gamma: torch.Tensor,
        beta: torch.Tensor
    ) -> torch.Tensor:
        """
        使用 FiLM 参数的前向传播

        Args:
            gamma: [batch, dim] 缩放向量
            beta: [batch, dim] 偏移向量

        Returns:
            dynamic_prompt: [batch, num_tokens, dim]
        """
        return self.generator(gamma, beta)


# ============================================================================
# ============================================================================

class BasePromptVector(nn.Module):
    """基础提示向量（保持向后兼容）"""

    def __init__(self, prompt_dim: int):
        super().__init__()
        self.prompt_dim = prompt_dim

        # 单一提示向量
        self.prompt = nn.Parameter(torch.zeros(prompt_dim))
        nn.init.normal_(self.prompt, std=0.02)

    def get_base_prompt(self) -> torch.Tensor:
        return self.prompt

    def forward(self, batch_size: int) -> torch.Tensor:
        return self.prompt.unsqueeze(0).expand(batch_size, -1)

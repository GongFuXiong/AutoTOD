import torch
import torch.nn as nn
from typing import Dict, Any, List, Optional, Tuple
import os

from config import CONFIG


class LocalLLMExecutor(nn.Module):


    def __init__(self, config: Dict[str, Any] = None):
        super().__init__()

        if config is None:
            config = CONFIG['llm']

        self.config = config
        self.model = None
        self.tokenizer = None
        self.embed_tokens = None  # LLM 的 embedding 层引用

        # 模型维度（加载后设置）
        self.hidden_size = None

        # 是否已加载
        self._loaded = False

    def load_model(self):
        """
        延迟加载模型

        在第一次使用时加载，避免初始化时占用显存
        """
        if self._loaded:
            return

        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch

        model_path = self.config.get('model_path', 'models/Qwen2.5-7B-Instruct')
        model_name = self.config.get('model_name', 'Qwen/Qwen2.5-7B-Instruct')

        # 确定加载路径
        if os.path.exists(model_path):
            load_path = model_path
            print(f"Loading local model from: {load_path}")
        else:
            load_path = model_name
            print(f"Loading model from HuggingFace: {load_path}")

        # 确定数据类型
        dtype_str = self.config.get('torch_dtype', 'bfloat16')
        if dtype_str == 'bfloat16':
            torch_dtype = torch.bfloat16
        elif dtype_str == 'float16':
            torch_dtype = torch.float16
        else:
            torch_dtype = torch.float32

        # 加载 tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            load_path,
            trust_remote_code=self.config.get('trust_remote_code', True),
            padding_side='left'
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # 加载模型
        self.model = AutoModelForCausalLM.from_pretrained(
            load_path,
            torch_dtype=torch_dtype,
            device_map=self.config.get('device_map', 'auto'),
            trust_remote_code=self.config.get('trust_remote_code', True)
        )

        # 获取 embedding 层引用
        self.embed_tokens = self.model.get_input_embeddings()
        self.hidden_size = self.model.config.hidden_size

        # 冻结 backbone
        if self.config.get('freeze_backbone', True):
            self._freeze_backbone()

        self._loaded = True
        print(f"Model loaded successfully. Hidden size: {self.hidden_size}")

    def _freeze_backbone(self):
        """冻结 LLM backbone 参数"""
        for param in self.model.parameters():
            param.requires_grad = False
        print("LLM backbone frozen")

    def get_hidden_size(self) -> int:
        """获取模型隐藏层维度"""
        if not self._loaded:
            self.load_model()
        return self.hidden_size

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        获取输入 token 的 embeddings

        Args:
            input_ids: [batch_size, seq_len]

        Returns:
            embeddings: [batch_size, seq_len, hidden_size]
        """
        if not self._loaded:
            self.load_model()

        return self.embed_tokens(input_ids)

    def get_embedding_device(self) -> torch.device:
        """获取 embedding 层所在的设备"""
        if self.embed_tokens is not None:
            return next(self.embed_tokens.parameters()).device
        return torch.device('cpu')

    def forward_with_prompt_embeddings(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        prompt_embeddings: torch.Tensor,
        labels: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:

        if not self._loaded:
            self.load_model()

        # 获取 embedding 层的设备并移动所有张量
        embed_device = self.get_embedding_device()
        input_ids = input_ids.to(embed_device)
        attention_mask = attention_mask.to(embed_device)
        prompt_embeddings = prompt_embeddings.to(embed_device)
        if labels is not None:
            labels = labels.to(embed_device)

        batch_size = input_ids.size(0)
        num_prompts = prompt_embeddings.size(1)

        # 获取输入文本的 embeddings
        input_embeds = self.embed_tokens(input_ids)  # [batch, seq_len, hidden]

        # 将 prompt embeddings 拼接到输入前面
        # [batch, num_prompts + seq_len, hidden]
        combined_embeds = torch.cat([prompt_embeddings, input_embeds], dim=1)

        # 扩展 attention mask 以包含 prompt tokens
        prompt_mask = torch.ones(
            batch_size, num_prompts,
            dtype=attention_mask.dtype,
            device=attention_mask.device
        )
        combined_attention_mask = torch.cat([prompt_mask, attention_mask], dim=1)

        # 如果有 labels，也需要扩展
        combined_labels = None
        if labels is not None:
            # prompt 部分不计算 loss，用 -100 标记
            prompt_labels = torch.full(
                (batch_size, num_prompts),
                fill_value=-100,
                dtype=labels.dtype,
                device=labels.device
            )
            combined_labels = torch.cat([prompt_labels, labels], dim=1)

        # 前向传播
        outputs = self.model(
            inputs_embeds=combined_embeds,
            attention_mask=combined_attention_mask,
            labels=combined_labels,
            return_dict=True
        )

        result = {
            'logits': outputs.logits,
            'hidden_states': outputs.hidden_states if hasattr(outputs, 'hidden_states') else None
        }

        if outputs.loss is not None:
            result['loss'] = outputs.loss

        return result

    def generate_with_prompt_embeddings(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        prompt_embeddings: torch.Tensor,
        max_new_tokens: int = None,
        **kwargs
    ) -> Tuple[torch.Tensor, List[str]]:
        """
        使用 soft prompt embeddings 生成文本

        Args:
            input_ids: [batch_size, seq_len]
            attention_mask: [batch_size, seq_len]
            prompt_embeddings: [batch_size, num_prompts, hidden_size]
            max_new_tokens: 最大生成 token 数
            **kwargs: 其他生成参数

        Returns:
            (generated_ids, decoded_texts)
        """
        if not self._loaded:
            self.load_model()

        # 获取 embedding 层的设备并移动所有张量
        embed_device = self.get_embedding_device()
        input_ids = input_ids.to(embed_device)
        attention_mask = attention_mask.to(embed_device)
        prompt_embeddings = prompt_embeddings.to(embed_device)

        batch_size = input_ids.size(0)
        num_prompts = prompt_embeddings.size(1)

        # 获取输入 embeddings
        input_embeds = self.embed_tokens(input_ids)

        # 拼接 prompt embeddings
        combined_embeds = torch.cat([prompt_embeddings, input_embeds], dim=1)

        # 扩展 attention mask
        prompt_mask = torch.ones(
            batch_size, num_prompts,
            dtype=attention_mask.dtype,
            device=attention_mask.device
        )
        combined_attention_mask = torch.cat([prompt_mask, attention_mask], dim=1)

        # 生成配置
        gen_config = {
            'max_new_tokens': max_new_tokens or self.config.get('max_new_tokens', 256),
            'temperature': self.config.get('temperature', 0.7),
            'top_p': self.config.get('top_p', 0.9),
            'do_sample': self.config.get('do_sample', True),
            'pad_token_id': self.tokenizer.pad_token_id,
            'eos_token_id': self.tokenizer.eos_token_id
        }
        gen_config.update(kwargs)

        # 生成
        with torch.no_grad():
            outputs = self.model.generate(
                inputs_embeds=combined_embeds,
                attention_mask=combined_attention_mask,
                **gen_config
            )

        # 解码
        # 注意：outputs 包含完整序列，需要截取生成部分
        generated_ids = outputs[:, combined_embeds.size(1):]
        decoded_texts = self.tokenizer.batch_decode(
            generated_ids,
            skip_special_tokens=True
        )

        return generated_ids, decoded_texts

    def encode_text(self, texts: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        编码文本为 token IDs

        Args:
            texts: 文本列表

        Returns:
            (input_ids, attention_mask)
        """
        if not self._loaded:
            self.load_model()

        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.config.get('max_length', 512),
            return_tensors='pt'
        )

        return encoded['input_ids'], encoded['attention_mask']


def create_llm_executor(config: Dict[str, Any] = None) -> LocalLLMExecutor:
    """
    创建 LLM 执行器

    Args:
        config: LLM 配置

    Returns:
        LocalLLMExecutor 实例
    """
    if config is None:
        config = CONFIG['llm']

    print("Creating local LLM executor")
    return LocalLLMExecutor(config)

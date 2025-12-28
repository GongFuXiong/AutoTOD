import torch
import torch.nn as nn
from typing import Dict, Any, List, Optional, Tuple

from config import CONFIG, ACTION_VOCAB, FEEDBACK_VOCAB, ID_TO_ACTION
from models.encoders import DisentangledEncoder
from models.meta_net import DialogueMetaNet
from models.prompts import DynamicPromptGenerator
from models.llm_executor import LocalLLMExecutor, create_llm_executor


class D2AutoTOD(nn.Module):


    def __init__(self, config: Dict[str, Any] = None, load_llm: bool = False):
        super().__init__()

        if config is None:
            config = CONFIG

        self.config = config

        # 1. 解耦上下文编码器
        self.encoder = DisentangledEncoder(config)

        # 2. 对话元网络 (输出 γ 和 β)
        self.meta_net = DialogueMetaNet(config['meta_net'])

        # 3. 动态提示生成器
        self.prompt_generator = DynamicPromptGenerator(config['prompt'])

        # 4. LLM 执行器（延迟加载以节省显存）
        self.llm_executor = None
        self._llm_loaded = False

        if load_llm:
            self._load_llm()

    def _load_llm(self):
        """加载 LLM 执行器"""
        if self._llm_loaded:
            return

        # 避免重复创建 executor（如果之前加载失败但 executor 已存在）
        if self.llm_executor is None:
            self.llm_executor = LocalLLMExecutor(self.config['llm'])

        # 只有未加载时才加载
        if not getattr(self.llm_executor, '_loaded', False):
            self.llm_executor.load_model()

        # 设置提示生成器的 LLM 隐藏层维度
        llm_hidden_size = self.llm_executor.get_hidden_size()
        self.prompt_generator.set_llm_hidden_size(llm_hidden_size)

        self._llm_loaded = True

    def forward(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:

        # 1. 编码上下文
        context_features = self.encoder(batch)

        # 2. 生成 FiLM 调制参数
        gamma, beta = self.meta_net(context_features)

        # 3. 生成动态提示
        dynamic_prompt = self.prompt_generator(gamma, beta)

        return {
            'context_features': context_features,
            'gamma': gamma,
            'beta': beta,
            'dynamic_prompt': dynamic_prompt,
            # 向后兼容
            'modulation_vector': gamma * beta,
            'encoded_features': context_features
        }

    def forward_with_llm(
        self,
        batch: Dict[str, Any],
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:

        if not self._llm_loaded:
            self._load_llm()

        # 获取动态提示
        outputs = self.forward(batch)
        dynamic_prompt = outputs['dynamic_prompt']

        # 通过 LLM 前向传播
        llm_outputs = self.llm_executor.forward_with_prompt_embeddings(
            input_ids=input_ids,
            attention_mask=attention_mask,
            prompt_embeddings=dynamic_prompt,
            labels=labels
        )

        # 合并输出
        outputs.update(llm_outputs)
        return outputs

    def generate_response(
        self,
        user_input: str,
        dialogue_history: List[Dict],
        last_action: Dict,
        last_feedback: str,
        max_new_tokens: int = None
    ) -> str:

        if not self._llm_loaded:
            self._load_llm()

        # 准备批次数据
        batch = self._prepare_inference_batch(
            user_input, dialogue_history, last_action, last_feedback
        )

        with torch.no_grad():
            # 获取动态提示
            outputs = self.forward(batch)
            dynamic_prompt = outputs['dynamic_prompt']

            # 构建 LLM 输入
            context_text = self._build_context_text(
                user_input, dialogue_history, last_action, last_feedback
            )

            # 编码输入文本
            input_ids, attention_mask = self.llm_executor.encode_text([context_text])

            # 移动到正确的设备
            device = dynamic_prompt.device
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)

            # 生成响应
            _, decoded_texts = self.llm_executor.generate_with_prompt_embeddings(
                input_ids=input_ids,
                attention_mask=attention_mask,
                prompt_embeddings=dynamic_prompt,
                max_new_tokens=max_new_tokens
            )

        return decoded_texts[0] if decoded_texts else ""

    def _prepare_inference_batch(
        self,
        user_input: str,
        dialogue_history: List[Dict],
        last_action: Dict,
        last_feedback: str
    ) -> Dict[str, Any]:
        """准备推理时的批次数据"""
        # 格式化对话历史
        history_str = self._format_dialogue_history(dialogue_history)

        # 获取动作类型 ID
        action_type = last_action.get('action_type', 'RESPONSE')
        api_name = last_action.get('api_name')

        if api_name and api_name in ACTION_VOCAB:
            action_id = ACTION_VOCAB[api_name]
        else:
            action_id = ACTION_VOCAB.get(action_type, ACTION_VOCAB['RESPONSE'])

        # 获取反馈 ID
        feedback_id = FEEDBACK_VOCAB.get(last_feedback, FEEDBACK_VOCAB['NO_FEEDBACK'])

        # 获取设备
        device = next(self.parameters()).device

        return {
            'user_utterances': [user_input],
            'dialogue_histories': [history_str],
            'last_action_types': torch.tensor([action_id], dtype=torch.long, device=device),
            'last_feedbacks': torch.tensor([feedback_id], dtype=torch.long, device=device)
        }

    def _format_dialogue_history(self, history: List[Dict]) -> str:
        """格式化对话历史为字符串"""
        if not history:
            return ""

        if isinstance(history, str):
            return history

        formatted = []
        for turn in history[-10:]:  # 只保留最近 10 轮
            if isinstance(turn, dict):
                role = turn.get('role', 'user').upper()
                utterance = turn.get('utterance', turn.get('text', ''))
                formatted.append(f"{role}: {utterance}")
            elif isinstance(turn, str):
                formatted.append(turn)

        return " [SEP] ".join(formatted)

    def _build_context_text(
        self,
        user_input: str,
        dialogue_history: List[Dict],
        last_action: Dict,
        last_feedback: str
    ) -> str:
        """构建 LLM 输入的上下文文本"""
        parts = []

        # 系统提示
        parts.append("You are an intelligent AI Assistant for task-oriented dialogues.")
        parts.append("Help users with restaurant, hotel, attraction, train, and taxi bookings.")
        parts.append("")

        # 对话历史
        if dialogue_history:
            parts.append("Dialogue History:")
            for turn in dialogue_history[-5:]:
                role = turn.get('role', 'user').title()
                utterance = turn.get('utterance', turn.get('text', ''))
                parts.append(f"{role}: {utterance}")
            parts.append("")

        # 当前用户输入
        parts.append(f"User: {user_input}")

        # 前一动作和反馈
        if last_action.get('action_type') not in ['NO_ACTION', None]:
            parts.append(f"\nLast Action: {last_action.get('action_type')}")
            if last_action.get('api_name'):
                parts.append(f"API: {last_action['api_name']}")
            if last_feedback != 'NO_FEEDBACK':
                parts.append(f"Result: {last_feedback}")

        parts.append("\nAssistant:")

        return "\n".join(parts)

    def get_trainable_parameters(self) -> List[nn.Parameter]:

        trainable_params = []

        # Meta-Network 参数
        trainable_params.extend(self.meta_net.parameters())

        # 提示生成器参数
        trainable_params.extend(self.prompt_generator.parameters())

        # 编码器中的可训练部分（不包括 Sentence-BERT）
        trainable_params.extend(self.encoder.action_embedder.parameters())
        trainable_params.extend(self.encoder.feedback_embedder.parameters())
        trainable_params.extend(self.encoder.user_projector.parameters())
        trainable_params.extend(self.encoder.history_projector.parameters())
        trainable_params.extend(self.encoder.action_projector.parameters())
        trainable_params.extend(self.encoder.feedback_projector.parameters())
        trainable_params.extend(self.encoder.fusion_layer.parameters())

        return trainable_params

    def freeze_llm_and_text_encoder(self):
        """冻结 LLM 和 Sentence-BERT 参数"""
        # Sentence-BERT 已经在 TextEncoder 中冻结
        # LLM 在 LocalLLMExecutor 中冻结
        pass

    def count_parameters(self) -> Dict[str, int]:
        """统计参数数量"""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)

        # 分模块统计
        encoder_params = sum(p.numel() for p in self.encoder.parameters())
        meta_net_params = sum(p.numel() for p in self.meta_net.parameters())
        prompt_params = sum(p.numel() for p in self.prompt_generator.parameters())

        return {
            'total': total,
            'trainable': trainable,
            'frozen': total - trainable,
            'encoder': encoder_params,
            'meta_net': meta_net_params,
            'prompt_generator': prompt_params
        }


class D2AutoTODForTraining(D2AutoTOD):


    def __init__(self, config: Dict[str, Any] = None, use_llm: bool = False):
        super().__init__(config, load_llm=use_llm)

        self.use_llm = use_llm
        meta_output_dim = self.config['meta_net']['output_dim']

        # API 动作分类头（辅助任务）
        self.action_classifier = nn.Sequential(
            nn.Linear(meta_output_dim, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, len(ACTION_VOCAB))
        )

        # 如果使用 LLM，需要将 prompt 投影到 LLM 维度
        if use_llm and self.llm_executor is not None:
            llm_hidden = self.llm_executor.get_hidden_size()
            prompt_dim = self.config['prompt']['prompt_dim']

            # Prompt -> LLM hidden 投影层
            self.prompt_to_llm = nn.Linear(prompt_dim, llm_hidden)
            nn.init.normal_(self.prompt_to_llm.weight, std=0.02)
        else:
            self.prompt_to_llm = None

        self._init_classifier()

    def _init_classifier(self):
        """初始化分类器"""
        for module in self.action_classifier.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:

        # 基础前向传播: Encoder -> Meta-Net -> Prompt Generator
        outputs = super().forward(batch)

        # 动作分类
        action_logits = self.action_classifier(outputs['gamma'])
        outputs['action_logits'] = action_logits

        # 如果使用 LLM 且提供了 input_ids，计算 LM Loss
        if self.use_llm and self.llm_executor is not None:
            if 'input_ids' in batch and batch['input_ids'] is not None:
                lm_outputs = self._forward_with_llm(batch, outputs['dynamic_prompt'])
                outputs['lm_loss'] = lm_outputs.get('loss')
                outputs['lm_logits'] = lm_outputs.get('logits')

        return outputs

    def _forward_with_llm(
        self,
        batch: Dict[str, Any],
        dynamic_prompt: torch.Tensor
    ) -> Dict[str, torch.Tensor]:

        input_ids = batch['input_ids']
        attention_mask = batch['attention_mask']
        labels = batch.get('labels', input_ids.clone())

        # 将 prompt 投影到 LLM 维度
        if self.prompt_to_llm is not None:
            prompt_embeddings = self.prompt_to_llm(dynamic_prompt)
        else:
            prompt_embeddings = dynamic_prompt

        # 通过 LLM 前向传播
        lm_outputs = self.llm_executor.forward_with_prompt_embeddings(
            input_ids=input_ids,
            attention_mask=attention_mask,
            prompt_embeddings=prompt_embeddings,
            labels=labels
        )

        return lm_outputs

    def get_trainable_parameters(self) -> List[nn.Parameter]:
        """获取可训练参数"""
        params = super().get_trainable_parameters()
        params.extend(self.action_classifier.parameters())

        if self.prompt_to_llm is not None:
            params.extend(self.prompt_to_llm.parameters())

        return params

    def enable_llm_training(self):
        if not self.use_llm:
            self.use_llm = True
            self._load_llm()

            if self.llm_executor is not None:
                llm_hidden = self.llm_executor.get_hidden_size()
                prompt_dim = self.config['prompt']['prompt_dim']
                self.prompt_to_llm = nn.Linear(prompt_dim, llm_hidden)
                nn.init.normal_(self.prompt_to_llm.weight, std=0.02)

    def generate_response(
        self,
        user_input: str,
        dialogue_history: List[Dict],
        last_action: Dict,
        last_feedback: str,
        max_new_tokens: int = None
    ) -> str:

        # 尝试使用 LLM 生成响应
        try:
            return super().generate_response(
                user_input, dialogue_history, last_action, last_feedback, max_new_tokens
            )
        except Exception as e:
            # LLM 加载或生成失败，使用 action classifier 作为后备
            pass

        # 使用 action classifier 进行预测
        batch = self._prepare_inference_batch(
            user_input, dialogue_history, last_action, last_feedback
        )

        with torch.no_grad():
            outputs = self.forward(batch)
            action_logits = outputs['action_logits']
            predicted_action_id = action_logits.argmax(dim=-1).item()

        # 将动作 ID 转换为动作类型
        predicted_action = ID_TO_ACTION.get(predicted_action_id, 'RESPONSE')

        # 根据预测的动作类型生成模板响应
        return self._generate_template_response(predicted_action, user_input)

    def _generate_template_response(self, action_type: str, user_input: str) -> str:
        # API 调用动作
        if action_type.startswith('query_'):
            domain = action_type.replace('query_', '')
            return f"Tool Name: {action_type}\nTool Input: {{}}"
        elif action_type.startswith('book_'):
            domain = action_type.replace('book_', '')
            return f"Tool Name: {action_type}\nTool Input: {{}}"
        elif action_type == 'API_CALL':
            return "Tool Name: query_restaurants\nTool Input: {}"
        # 对话响应动作
        elif action_type == 'RESPONSE':
            return "I'd be happy to help you. Could you please provide more details?"
        elif action_type == 'INFORM':
            return "Based on your request, I found some options for you."
        elif action_type == 'RECOMMEND':
            return "I would recommend checking out some of our popular options."
        elif action_type == 'REQUEST':
            return "Could you please provide more information?"
        elif action_type == 'CONFIRM':
            return "Let me confirm the details with you."
        elif action_type == 'GOODBYE':
            return "Thank you for using our service. Goodbye!"
        elif action_type == 'GREET':
            return "Hello! How can I assist you today?"
        elif action_type == 'NOOFFER':
            return "I'm sorry, but I couldn't find any results matching your criteria."
        else:
            return "I understand. How can I help you further?"


# 向后兼容的别名
LLMExecutor = LocalLLMExecutor

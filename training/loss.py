import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, List, Optional, Tuple

from config import ACTION_VOCAB, FEEDBACK_VOCAB, API_SCHEMAS


class ActionClassificationLoss(nn.Module):
    """
    API 动作分类损失

    预测下一步应该执行什么动作（API_CALL 或 RESPONSE）。
    """

    def __init__(self, num_classes: int = None, label_smoothing: float = 0.1):
        super().__init__()

        if num_classes is None:
            num_classes = len(ACTION_VOCAB)

        self.num_classes = num_classes
        self.criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        计算分类损失

        Args:
            logits: [batch, num_classes] 预测 logits
            targets: [batch] 目标类别索引

        Returns:
            loss: 标量损失
        """
        return self.criterion(logits, targets)


class ParameterPredictionLoss(nn.Module):


    def __init__(self, num_slots: int = 10, hidden_dim: int = 768):
        super().__init__()

        self.num_slots = num_slots

        # 槽位存在性预测
        self.slot_predictor = nn.Linear(hidden_dim, num_slots)

        # BCE loss for slot presence
        self.bce_loss = nn.BCEWithLogitsLoss()

    def forward(
        self,
        features: torch.Tensor,
        target_slots: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:

        slot_logits = self.slot_predictor(features)
        loss = self.bce_loss(slot_logits, target_slots.float())
        loss = loss.mean(dim=-1)

        if mask is not None:
            # 只对 API_CALL 样本计算
            loss = (loss * mask.float()).sum() / (mask.sum() + 1e-8)
        else:
            loss = loss.mean()

        return loss


class ResponseQualityLoss(nn.Module):


    def __init__(self, hidden_dim: int = 768):
        super().__init__()

        # 质量预测器
        self.quality_predictor = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.GELU(),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

        self.mse_loss = nn.MSELoss()

    def forward(
        self,
        features: torch.Tensor,
        quality_targets: torch.Tensor
    ) -> torch.Tensor:

        predicted_quality = self.quality_predictor(features).squeeze(-1)
        return self.mse_loss(predicted_quality, quality_targets)


class PromptRegularizationLoss(nn.Module):


    def __init__(self):
        super().__init__()

    def forward(
        self,
        dynamic_prompt: torch.Tensor,
        gamma: torch.Tensor,
        beta: torch.Tensor
    ) -> torch.Tensor:

        # 鼓励 gamma 接近 1，beta 接近 0（使调制适度）
        gamma_reg = F.mse_loss(gamma, torch.ones_like(gamma))
        beta_reg = F.mse_loss(beta, torch.zeros_like(beta))

        # 动态提示的范数正则化
        prompt_norm = torch.norm(dynamic_prompt, dim=-1).mean()

        return 0.1 * gamma_reg + 0.1 * beta_reg + 0.01 * prompt_norm


class MultiTaskLoss(nn.Module):
    """
    多任务损失函数

    整合所有子损失：
    1. API 动作分类 (λ_api)
    2. 参数预测 (λ_params)
    3. 响应质量 (λ_response)
    4. 正则化 (λ_reg)
    5. 语言模型损失 (λ_lm) - 论文核心
    """

    def __init__(self, config: Dict[str, Any] = None):
        super().__init__()

        if config is None:
            from config import CONFIG
            config = CONFIG

        training_config = config.get('training', {})

        # 损失权重
        self.lambda_api = training_config.get('lambda_api', 1.0)
        self.lambda_response = training_config.get('lambda_response', 1.0)
        self.lambda_params = training_config.get('lambda_params', 0.5)
        self.lambda_reg = training_config.get('lambda_reg', 0.1)
        self.lambda_lm = training_config.get('lambda_lm', 1.0)  # LM Loss 权重

        # 子损失模块
        self.action_loss = ActionClassificationLoss()
        self.response_loss = ResponseQualityLoss(config['meta_net']['output_dim'])
        self.reg_loss = PromptRegularizationLoss()

        slot_names = set()
        for schema in API_SCHEMAS.values():
            for param in schema.get('parameters', []):
                slot_names.add(param.lower())
            for param in schema.get('required', []):
                slot_names.add(param.lower())

        self.slot_list = sorted(slot_names)
        self.slot_index = {name: idx for idx, name in enumerate(self.slot_list)}
        self.param_loss = None
        if self.slot_list:
            self.param_loss = ParameterPredictionLoss(
                num_slots=len(self.slot_list),
                hidden_dim=config['meta_net']['output_dim']
            )

        # 动作分类器（如果模型没有）
        self.action_classifier = nn.Linear(
            config['meta_net']['output_dim'],
            len(ACTION_VOCAB)
        )

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: List[Dict[str, Any]]
    ) -> Dict[str, torch.Tensor]:

        batch_size = outputs['gamma'].size(0)
        device = outputs['gamma'].device

        # 准备目标
        action_targets = []
        quality_targets = []
        api_mask = []
        if self.param_loss is not None:
            target_slots = torch.zeros(
                batch_size, len(self.slot_list), dtype=torch.float, device=device
            )
        else:
            target_slots = None

        for target in targets:
            if isinstance(target, str):
                # 旧格式：纯文本目标
                action_targets.append(ACTION_VOCAB['RESPONSE'])
                quality_targets.append(0.8)
                api_mask.append(0)
            elif isinstance(target, dict):
                action_type = target.get('action_type', 'RESPONSE')

                if action_type == 'API_CALL':
                    api_name = target.get('api_name', 'RESPONSE')
                    action_id = ACTION_VOCAB.get(api_name, ACTION_VOCAB['RESPONSE'])
                    action_targets.append(action_id)
                    quality_targets.append(1.0)
                    api_mask.append(1)

                    if target_slots is not None:
                        params = target.get('parameters') or {}
                        for slot_name in params.keys():
                            slot_key = str(slot_name).lower()
                            if slot_key in self.slot_index:
                                idx = len(action_targets) - 1
                                target_slots[idx, self.slot_index[slot_key]] = 1
                else:
                    action_targets.append(ACTION_VOCAB['RESPONSE'])
                    quality_targets.append(0.8)
                    api_mask.append(0)
            else:
                action_targets.append(ACTION_VOCAB['RESPONSE'])
                quality_targets.append(0.5)
                api_mask.append(0)

        action_targets = torch.tensor(action_targets, dtype=torch.long, device=device)
        quality_targets = torch.tensor(quality_targets, dtype=torch.float, device=device)
        api_mask = torch.tensor(api_mask, dtype=torch.float, device=device)
        # 计算各项损失
        losses = {}

        # 1. 动作分类损失
        if 'action_logits' in outputs:
            action_logits = outputs['action_logits']
        else:
            action_logits = self.action_classifier(outputs['gamma'])

        losses['action_loss'] = self.action_loss(action_logits, action_targets)

        # 2. 响应质量损失
        losses['response_loss'] = self.response_loss(outputs['gamma'], quality_targets)

        # 3. 参数预测损失
        if self.param_loss is not None:
            losses['param_loss'] = self.param_loss(outputs['gamma'], target_slots, api_mask)
        else:
            losses['param_loss'] = torch.tensor(0.0, device=device)

        # 4. 正则化损失
        losses['reg_loss'] = self.reg_loss(
            outputs['dynamic_prompt'],
            outputs['gamma'],
            outputs['beta']
        )

        # 5. 语言模型损失（如果模型返回了 lm_loss）
        if 'lm_loss' in outputs and outputs['lm_loss'] is not None:
            losses['lm_loss'] = outputs['lm_loss']
        else:
            losses['lm_loss'] = torch.tensor(0.0, device=device)

        # 6. 总损失
        total_loss = (
            self.lambda_api * losses['action_loss'] +
            self.lambda_response * losses['response_loss'] +
            self.lambda_params * losses['param_loss'] +
            self.lambda_reg * losses['reg_loss']
        )

        # 如果有 LM Loss，加入总损失（论文核心损失）
        if 'lm_loss' in outputs and outputs['lm_loss'] is not None:
            total_loss = total_loss + self.lambda_lm * losses['lm_loss']

        losses['total_loss'] = total_loss

        # 额外指标
        with torch.no_grad():
            predictions = action_logits.argmax(dim=-1)
            accuracy = (predictions == action_targets).float().mean()
            losses['accuracy'] = accuracy

        return losses


class LanguageModelLoss(nn.Module):

    def __init__(self, ignore_index: int = -100):
        super().__init__()
        self.criterion = nn.CrossEntropyLoss(ignore_index=ignore_index)

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor
    ) -> torch.Tensor:

        # Shift for next token prediction
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        # Flatten
        loss = self.criterion(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1)
        )

        return loss


class ContrastiveLoss(nn.Module):

    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor
    ) -> torch.Tensor:

        # 归一化
        embeddings = F.normalize(embeddings, p=2, dim=-1)

        # 相似度矩阵
        sim_matrix = torch.matmul(embeddings, embeddings.T) / self.temperature

        # 创建标签掩码
        labels = labels.unsqueeze(0)
        mask = (labels == labels.T).float()

        # 移除对角线
        mask.fill_diagonal_(0)

        # InfoNCE loss
        exp_sim = torch.exp(sim_matrix)
        exp_sim.fill_diagonal_(0)

        pos_sum = (exp_sim * mask).sum(dim=1)
        neg_sum = exp_sim.sum(dim=1)

        loss = -torch.log(pos_sum / (neg_sum + 1e-8) + 1e-8).mean()

        return loss

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, List
from config import ACTION_VOCAB

class MultiTaskLoss(nn.Module):
    def __init__(self, config: Dict[str, Any] = None):
        super().__init__()
        if config is None:
            from config import CONFIG
            config = CONFIG

        # 从训练配置中获取权重参数
        training_config = config.get('training', {})
        self.lambda_api = training_config.get('lambda_api', 1.0)
        self.lambda_response = training_config.get('lambda_response', 1.0)
        
        self.action_classifier = nn.Linear(768, len(ACTION_VOCAB))
        self.response_quality_predictor = nn.Linear(768, 1)
        
        self.cross_entropy = nn.CrossEntropyLoss()
        self.mse_loss = nn.MSELoss()
    
    def forward(self, outputs: Dict[str, torch.Tensor], targets) -> torch.Tensor:
        dynamic_prompts = outputs['dynamic_prompt']
        batch_size = dynamic_prompts.size(0)

        # 处理不同类型的targets
        if isinstance(targets, list) and len(targets) > 0:
            if isinstance(targets[0], str):
                # 如果targets是字符串列表，使用简单损失
                return self._compute_simple_loss(outputs, targets)
            elif isinstance(targets[0], dict):
                # 如果targets是字典列表，使用复杂损失
                return self._compute_complex_loss(outputs, targets)

        # 默认情况
        return self._compute_simple_loss(outputs, targets)

    def _compute_simple_loss(self, outputs: Dict[str, torch.Tensor], targets: List[str]) -> torch.Tensor:
        """计算简单的响应质量损失"""
        dynamic_prompts = outputs['dynamic_prompt']

        # 简单的损失：基于动态提示的质量
        prompt_loss = torch.mean(torch.norm(dynamic_prompts, dim=-1))

        # 添加一些正则化
        if 'modulation_vector' in outputs:
            modulation_loss = torch.mean(torch.norm(outputs['modulation_vector'], dim=-1))
            total_loss = prompt_loss + 0.1 * modulation_loss
        else:
            total_loss = prompt_loss

        return total_loss

    def _compute_complex_loss(self, outputs: Dict[str, torch.Tensor], targets: List[Dict[str, Any]]) -> torch.Tensor:
        """计算复杂的多任务损失"""
        dynamic_prompts = outputs['dynamic_prompt']
        batch_size = dynamic_prompts.size(0)

        total_loss = 0.0
        api_loss = 0.0
        response_loss = 0.0

        action_targets = []
        response_quality_targets = []

        for i, target in enumerate(targets):
            action_type = target['action_type']
            
            if action_type == 'API_CALL':
                api_name = target.get('api_name', 'RESPONSE')
                action_id = ACTION_VOCAB.get(api_name, ACTION_VOCAB['RESPONSE'])
                action_targets.append(action_id)
                response_quality_targets.append(1.0)
            elif action_type == 'RESPONSE':
                action_targets.append(ACTION_VOCAB['RESPONSE'])
                response_quality_targets.append(0.8)
            else:
                action_targets.append(ACTION_VOCAB['RESPONSE'])
                response_quality_targets.append(0.5)

        if action_targets:
            action_logits = self.action_classifier(dynamic_prompts)
            action_targets_tensor = torch.tensor(action_targets, dtype=torch.long, device=dynamic_prompts.device)
            api_loss = self.cross_entropy(action_logits, action_targets_tensor)

        if response_quality_targets:
            quality_scores = self.response_quality_predictor(dynamic_prompts).squeeze(-1)
            quality_targets_tensor = torch.tensor(response_quality_targets, dtype=torch.float, device=dynamic_prompts.device)
            response_loss = self.mse_loss(quality_scores, quality_targets_tensor)

        total_loss = self.lambda_api * api_loss + self.lambda_response * response_loss

        return total_loss

class ProxyLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.action_embeddings = nn.Embedding(len(ACTION_VOCAB), 768)
        self.cosine_similarity = nn.CosineSimilarity(dim=-1)
    
    def forward(self, dynamic_prompt: torch.Tensor, target_actions: List[str]) -> torch.Tensor:
        batch_size = dynamic_prompt.size(0)
        similarities = []
        
        for i, action in enumerate(target_actions):
            action_id = ACTION_VOCAB.get(action, ACTION_VOCAB['RESPONSE'])
            action_embedding = self.action_embeddings(torch.tensor(action_id, device=dynamic_prompt.device))
            
            similarity = self.cosine_similarity(
                dynamic_prompt[i].unsqueeze(0), 
                action_embedding.unsqueeze(0)
            )
            similarities.append(similarity)
        
        similarities_tensor = torch.stack(similarities)
        loss = -similarities_tensor.mean()
        
        return loss

class ContrastiveLoss(nn.Module):
    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature
        self.cosine_similarity = nn.CosineSimilarity(dim=-1)
    
    def forward(self, dynamic_prompts: torch.Tensor, positive_actions: List[str], 
                negative_actions: List[List[str]]) -> torch.Tensor:
        batch_size = dynamic_prompts.size(0)
        losses = []
        
        action_embeddings = nn.Embedding(len(ACTION_VOCAB), 768).to(dynamic_prompts.device)
        
        for i in range(batch_size):
            prompt = dynamic_prompts[i]
            
            pos_action_id = ACTION_VOCAB.get(positive_actions[i], ACTION_VOCAB['RESPONSE'])
            pos_embedding = action_embeddings(torch.tensor(pos_action_id, device=dynamic_prompts.device))
            pos_sim = self.cosine_similarity(prompt.unsqueeze(0), pos_embedding.unsqueeze(0)) / self.temperature
            
            neg_sims = []
            for neg_action in negative_actions[i]:
                neg_action_id = ACTION_VOCAB.get(neg_action, ACTION_VOCAB['RESPONSE'])
                neg_embedding = action_embeddings(torch.tensor(neg_action_id, device=dynamic_prompts.device))
                neg_sim = self.cosine_similarity(prompt.unsqueeze(0), neg_embedding.unsqueeze(0)) / self.temperature
                neg_sims.append(neg_sim)
            
            if neg_sims:
                neg_sims_tensor = torch.stack(neg_sims)
                all_sims = torch.cat([pos_sim, neg_sims_tensor])
                loss = -torch.log_softmax(all_sims, dim=0)[0]
                losses.append(loss)
        
        if losses:
            return torch.stack(losses).mean()
        else:
            return torch.tensor(0.0, device=dynamic_prompts.device, requires_grad=True)

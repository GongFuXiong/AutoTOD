import os

# ============================================================================
# 模型配置
# ============================================================================

CONFIG = {
    # 文本编码器配置 (Sentence-BERT)
    'text_encoder': {
        'model_name': 'models/all-MiniLM-L6-v2',
        'embed_dim': 384,
        'freeze': True  # 冻结 Sentence-BERT 参数
    },

    # 类别嵌入配置
    'categorical_embedder': {
        'action_vocab_size': 23,
        'feedback_vocab_size': 15,
        'embed_dim': 64
    },

    # 解耦编码器配置
    'disentangled_encoder': {
        'dropout': 0.1,
        'use_layer_norm': True
    },

    # 对话元网络配置
    'meta_net': {
        'input_dim': 896,      # 384*2 + 64*2 = 896
        'hidden_dim': 512,
        'output_dim': 768,     # 输出维度，用于生成 gamma 和 beta
        'dropout': 0.1,
        'num_layers': 2        # 两层 MLP
    },

    # 动态提示配置
    'prompt': {
        'num_prompt_tokens': 16,    # 基础提示 token 数量
        'prompt_dim': 768,          # 与 meta_net.output_dim 一致
        'use_film_layer': True,
        'prompt_dropout': 0.1
    },

    # LLM 配置 (本地 Qwen 模型)
    'llm': {
        # 模型路径 - 本地 Qwen3-32B
        'model_path': 'models/Qwen3-32B',
        'model_name': 'Qwen/Qwen3-32B',  

        # 生成配置
        'max_new_tokens': 256,
        'temperature': 0.7,
        'top_p': 0.9,
        'do_sample': True,

        # 模型加载配置
        'torch_dtype': 'bfloat16',  # 使用 bf16 节省显存
        'device_map': 'auto',
        'trust_remote_code': True,

        # 冻结配置
        'freeze_backbone': True,    # 冻结 LLM backbone

    },

    # 训练配置
    'training': {
        'batch_size': 8,            # 根据显存调整
        'gradient_accumulation_steps': 4,  # 等效 batch_size = 32
        'learning_rate': 1e-4,
        'weight_decay': 0.01,
        'num_epochs': 10,
        'warmup_steps': 500,
        'max_grad_norm': 1.0,

        # Loss 权重
        'lambda_api': 1.0,          # API 分类 loss 权重
        'lambda_response': 1.0,     # 响应生成 loss 权重
        'lambda_params': 0.5,       # 参数预测 loss 权重

        # Early stopping
        'early_stopping_patience': 3,

        # 保存配置
        'save_steps': 500,
        'eval_steps': 100,
        'logging_steps': 50
    },

    # 数据配置
    'data': {
        # MultiWOZ 2.0 数据 (新格式)
        'train_data_path': 'data/train_data.json',
        'val_data_path': 'data/val_data.json',
        'test_data_path': 'data/test_data.json',
        # SGD 数据
        'sgd_train_path': 'data/sgd_train_data.json',
        'sgd_val_path': 'data/sgd_val_data.json',
        'sgd_test_path': 'data/sgd_test_data.json',
        # 数据库路径
        'mwoz_db_path': 'data/multiwoz_db',
        'max_dialogue_length': 512,
        'max_history_turns': 10
    },

    # 路径配置
    'paths': {
        'model_save_dir': 'checkpoints',
        'log_dir': 'logs',
        'result_dir': 'results'
    }
}


# ============================================================================
# 词汇表
# ============================================================================

ACTION_VOCAB = {
    # 查询 API
    'query_restaurants': 0,
    'query_hotels': 1,
    'query_attractions': 2,
    'query_trains': 3,

    # 预订 API
    'book_restaurant': 4,
    'book_hotel': 5,
    'book_train': 6,
    'book_taxi': 7,

    # 对话动作
    'RESPONSE': 8,
    'REQUEST': 9,
    'INFORM': 10,
    'RECOMMEND': 11,
    'CONFIRM': 12,
    'CLARIFY': 13,
    'OFFER': 14,
    'SELECT': 15,
    'NOOFFER': 16,
    'REQMORE': 17,
    'GOODBYE': 18,
    'GREET': 19,

    # 特殊动作
    'API_CALL': 20,
    'NO_ACTION': 21,
    'BOOKING': 22
}

FEEDBACK_VOCAB = {
    'SUCCESS': 0,
    'ERROR_API': 1,
    'ERROR_EMPTY_RESULT': 2,
    'ERROR_INVALID_PARAMS': 3,
    'ERROR_TIMEOUT': 4,
    'ERROR_NETWORK': 5,
    'PARTIAL_SUCCESS': 6,
    'NO_FEEDBACK': 7,
    'BOOKING_SUCCESS': 8,
    'BOOKING_FAILED': 9,
    'QUERY_SUCCESS': 10,
    'QUERY_FAILED': 11,
    'MULTIPLE_RESULTS': 12,
    'NEED_CLARIFICATION': 13,
    'DOMAIN_ERROR': 14
}

DOMAINS = ['hotel', 'restaurant', 'attraction', 'train', 'taxi']

# 反向映射
ID_TO_ACTION = {v: k for k, v in ACTION_VOCAB.items()}
ID_TO_FEEDBACK = {v: k for k, v in FEEDBACK_VOCAB.items()}


# ============================================================================
# API Schema 定义
# ============================================================================

API_SCHEMAS = {
    'query_restaurants': {
        'description': 'Search for restaurants based on criteria',
        'parameters': ['area', 'food', 'pricerange', 'name'],
        'required': []
    },
    'query_hotels': {
        'description': 'Search for hotels based on criteria',
        'parameters': ['area', 'type', 'parking', 'internet', 'stars', 'pricerange', 'name'],
        'required': []
    },
    'query_attractions': {
        'description': 'Search for attractions based on criteria',
        'parameters': ['area', 'type', 'name'],
        'required': []
    },
    'query_trains': {
        'description': 'Search for trains based on criteria',
        'parameters': ['departure', 'destination', 'day', 'leaveAt', 'arriveBy'],
        'required': ['departure', 'destination']
    },
    'book_restaurant': {
        'description': 'Make a restaurant reservation',
        'parameters': ['name', 'people', 'day', 'time'],
        'required': ['name', 'people', 'day', 'time']
    },
    'book_hotel': {
        'description': 'Book a hotel room',
        'parameters': ['name', 'people', 'day', 'stay'],
        'required': ['name', 'people', 'day', 'stay']
    },
    'book_train': {
        'description': 'Buy train tickets',
        'parameters': ['train_id', 'people'],
        'required': ['train_id', 'people']
    },
    'book_taxi': {
        'description': 'Book a taxi',
        'parameters': ['departure', 'destination', 'leaveAt', 'arriveBy'],
        'required': ['departure', 'destination']
    }
}

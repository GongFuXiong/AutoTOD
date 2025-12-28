# D²-AutoTOD

Disentangled Dynamic Prompting for Task-Oriented Dialogue Systems

## 项目结构

```
D2_AutoTOD/
├── config.py          # 配置文件
├── train.py           # 训练入口
├── api/               # MultiWOZ 数据库和 API 接口
├── data/              # 数据处理模块
├── evaluation/        # 评估模块
├── models/            # 模型组件
├── training/          # 训练器
├── scripts/           # 运行脚本
└── tests/             # 单元测试
```

## 环境准备

```bash
pip install torch transformers sentence-transformers
```

## 数据准备

### 方式一：预处理原始的 MultiWOZ 数据

```bash
python train.py --raw_data_path ../data/multiwoz/data.json --preprocess --preprocess_only
```

### 方式二：转换已有的格式数据

```bash
python train.py --convert_legacy
```

转换后的数据保存到了 `data/train_data.json`。

## 训练

  # 实验命令 （--use_llm）
  1. MultiWOZ 训练 --use_llm

  python scripts/train_multiwoz.py

  # 自定义参数
  python scripts/train_multiwoz.py --epochs 15 --batch_size 8 --learning_rate 1e-4 

  # 恢复训练
  python scripts/train_multiwoz.py --resume checkpoints/multiwoz/checkpoint_epoch5.pt

  2. MultiWOZ 评估

  python scripts/eval_multiwoz.py

  # 指定 ckpt
  python scripts/eval_multiwoz.py --checkpoint checkpoints/multiwoz/best_model.pt


  3. SGD 训练

  python scripts/train_sgd.py

  # 自定义参数
  python scripts/train_sgd.py --epochs 15 --batch_size 8

  # 恢复训练
  python scripts/train_sgd.py --resume checkpoints/sgd/checkpoint_epoch5.pt

  4. SGD 评估

  python scripts/eval_sgd.py

  # 指定 checkpoint
  python scripts/eval_sgd.py --checkpoint checkpoints/sgd/best_model.pt

  # 跨服务评估
  python scripts/eval_sgd.py --cross_domain

  输出目录结构

  checkpoints/
  ├── multiwoz/
  │   ├── best_model.pt
  │   └── checkpoint_epoch*.pt
  └── sgd/
      ├── best_model.pt
      └── checkpoint_epoch*.pt

  eval_results/
  ├── multiwoz/
  │   ├── eval_results_*.json
  │   └── multiwoz_cross_domain_*.json
  └── sgd/
      ├── eval_results_*.json
      └── sgd_cross_service_*.json

      

## 推理


### 代码调用

```python
from models import D2AutoTOD

# 加载模型
model = D2AutoTOD()
model.load_state_dict(torch.load('checkpoints/best_model.pt'))
model.eval()

# 推理
result = model.generate(
    user_utterance="I need a restaurant in the center",
    dialogue_history=[],
    last_action={'action_type': 'NO_ACTION', 'api_result': 'NO_FEEDBACK'}
)

print(result['action_type'])  # API_CALL 或 RESPONSE
print(result['response'])      # 生成的响应或 API 调用
```


```python
from evaluation import D2AutoTODEvaluator

evaluator = D2AutoTODEvaluator(model, test_dataloader)
results = evaluator.evaluate()

print(f"Action Accuracy: {results['action_accuracy']:.4f}")
print(f"Combined Score: {results['combined_score']:.4f}")
```

## 测试

### 运行单元测试

```bash
python -m pytest tests/ -v
```

### 测试单个组件

```bash
python -m pytest tests/test_components.py -v
```

## 配置说明

主要配置项在 `config.py` 


## 核心架构

```
User Utterance + History
         ↓
┌─────────────────────────┐
│ Disentangled Encoder    │  ← Sentence-BERT
│ (Semantic + Functional) │
└─────────────────────────┘
         ↓
┌─────────────────────────┐
│ Dialogue Meta-Network   │  ← 生成 FiLM 参数 (γ, β)
└─────────────────────────┘
         ↓
┌─────────────────────────┐
│ Dynamic Prompt Generator│  ← P = γ ⊙ P_base + β
└─────────────────────────┘
         ↓
┌─────────────────────────┐
│ Frozen LLM (Qwen)       │  ← Soft Prompt 注入
└─────────────────────────┘
         ↓
    Action / Response
```


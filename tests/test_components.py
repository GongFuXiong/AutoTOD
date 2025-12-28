#!/usr/bin/env python


import os
import sys
import unittest

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch


class TestDataSchema(unittest.TestCase):
    """测试数据结构"""

    def test_dialogue_sample_creation(self):
        """测试 DialogueSample 创建"""
        from data.schema import DialogueSample, DialogueTurn, SystemAction, GroundTruthAction

        sample = DialogueSample(
            dialogue_id="test_001",
            turn_id=0,
            user_utterance="I want to find a restaurant",
            dialogue_history=[
                DialogueTurn(role="user", utterance="Hello")
            ],
            last_action=SystemAction.no_action(),
            ground_truth_action=GroundTruthAction(
                action_type="API_CALL",
                api_name="query_restaurants"
            )
        )

        self.assertEqual(sample.dialogue_id, "test_001")
        self.assertEqual(sample.turn_id, 0)
        self.assertEqual(len(sample.dialogue_history), 1)

    def test_dialogue_sample_from_dict(self):
        """测试从字典创建 DialogueSample"""
        from data.schema import DialogueSample

        data = {
            "dialogue_id": "test_002",
            "turn_id": 1,
            "user_utterance": "I need a cheap restaurant",
            "dialogue_history": [
                {"role": "user", "utterance": "Hello"},
                {"role": "system", "utterance": "Hi, how can I help?"}
            ],
            "ground_truth_action": {
                "action_type": "API_CALL",
                "api_name": "query_restaurants",
                "parameters": {"pricerange": "cheap"}
            }
        }

        sample = DialogueSample.from_dict(data)

        self.assertEqual(sample.dialogue_id, "test_002")
        self.assertEqual(len(sample.dialogue_history), 2)
        self.assertEqual(sample.ground_truth_action.api_name, "query_restaurants")

    def test_sample_validation(self):
        """测试样本验证"""
        from data.schema import validate_sample

        # 有效样本
        valid_sample = {
            "dialogue_id": "test",
            "turn_id": 0,
            "user_utterance": "Hello",
            "ground_truth_action": {"action_type": "RESPONSE"}
        }
        errors = validate_sample(valid_sample)
        self.assertEqual(len(errors), 0)

        # 无效样本（缺少字段）
        invalid_sample = {"dialogue_id": "test"}
        errors = validate_sample(invalid_sample)
        self.assertGreater(len(errors), 0)


class TestEncoders(unittest.TestCase):
    """测试编码器"""

    def test_categorical_embedder(self):
        """测试类别嵌入器"""
        from models.encoders import CategoricalEmbedder

        embedder = CategoricalEmbedder(vocab_size=10, embed_dim=64)

        indices = torch.tensor([0, 1, 2, 3])
        embeddings = embedder(indices)

        self.assertEqual(embeddings.shape, (4, 64))

    def test_signal_projector(self):
        """测试信号投影层"""
        from models.encoders import SignalProjector

        projector = SignalProjector(
            input_dim=768,
            output_dim=256,
            dropout=0.1
        )

        x = torch.randn(4, 768)
        output = projector(x)

        self.assertEqual(output.shape, (4, 256))


class TestMetaNetwork(unittest.TestCase):
    """测试 Meta-Network"""

    def test_meta_net_forward(self):
        """测试 Meta-Network 前向传播"""
        from models.meta_net import DialogueMetaNet

        config = {
            'input_dim': 768,
            'hidden_dims': [512, 256],
            'output_dim': 768,
            'dropout': 0.1
        }

        meta_net = DialogueMetaNet(config)

        context = torch.randn(4, 768)
        gamma, beta = meta_net(context)

        self.assertEqual(gamma.shape, (4, 768))
        self.assertEqual(beta.shape, (4, 768))

        # gamma 应该在 0-2 范围内（sigmoid * 2）
        self.assertTrue((gamma >= 0).all() and (gamma <= 2).all())


class TestDynamicPrompt(unittest.TestCase):
    """测试动态提示生成"""

    def test_base_prompt_embeddings(self):
        """测试基础提示嵌入"""
        from models.prompts import BasePromptEmbeddings

        base_prompt = BasePromptEmbeddings(num_tokens=16, embed_dim=768)

        prompt = base_prompt(batch_size=4)

        self.assertEqual(prompt.shape, (4, 16, 768))

    def test_film_layer(self):
        """测试 FiLM 层"""
        from models.prompts import FiLMLayer

        film = FiLMLayer(feature_dim=768)

        base_features = torch.randn(4, 16, 768)
        gamma = torch.ones(4, 768)
        beta = torch.zeros(4, 768)

        modulated = film(base_features, gamma, beta)

        self.assertEqual(modulated.shape, (4, 16, 768))

    def test_dynamic_prompt_generator(self):
        """测试动态提示生成器"""
        from models.prompts import DynamicPromptGenerator

        config = {
            'num_prompt_tokens': 16,
            'prompt_dim': 768,
            'prompt_dropout': 0.1
        }

        generator = DynamicPromptGenerator(config)

        gamma = torch.randn(4, 768)
        beta = torch.randn(4, 768)

        prompt = generator(gamma, beta)

        self.assertEqual(prompt.shape, (4, 16, 768))


class TestLoss(unittest.TestCase):
    """测试损失函数"""

    def test_action_classification_loss(self):
        """测试动作分类损失"""
        from training.loss import ActionClassificationLoss

        criterion = ActionClassificationLoss(num_classes=10)

        logits = torch.randn(4, 10)
        targets = torch.randint(0, 10, (4,))

        loss = criterion(logits, targets)

        self.assertEqual(loss.dim(), 0)  # 标量
        self.assertTrue(loss.item() >= 0)

    def test_multi_task_loss(self):
        """测试多任务损失"""
        from training.loss import MultiTaskLoss
        from config import CONFIG

        criterion = MultiTaskLoss(CONFIG)

        outputs = {
            'gamma': torch.randn(4, 768),
            'beta': torch.randn(4, 768),
            'dynamic_prompt': torch.randn(4, 16, 768),
            'action_logits': torch.randn(4, 10)
        }

        targets = [
            {'action_type': 'API_CALL', 'api_name': 'query_restaurants'},
            {'action_type': 'RESPONSE', 'text': 'Hello'},
            {'action_type': 'API_CALL', 'api_name': 'book_restaurant'},
            {'action_type': 'RESPONSE', 'text': 'Goodbye'}
        ]

        losses = criterion(outputs, targets)

        self.assertIn('total_loss', losses)
        self.assertIn('action_loss', losses)
        self.assertIn('accuracy', losses)


class TestAPIExecutor(unittest.TestCase):
    """测试 API 执行器"""

    def test_simulated_executor(self):
        """测试模拟执行器"""
        from api.executor import SimulatedAPIExecutor

        executor = SimulatedAPIExecutor()

        # 测试查询
        result = executor.execute('query_restaurants', {'food': 'italian'})
        self.assertIn(result.feedback_type, ['QUERY_SUCCESS', 'MULTIPLE_RESULTS', 'ERROR_EMPTY_RESULT'])

        # 测试预订
        result = executor.execute('book_restaurant', {'name': 'Test', 'day': 'monday', 'time': '12:00', 'people': 2})
        self.assertIn(result.feedback_type, ['BOOKING_SUCCESS', 'BOOKING_FAILED'])

    def test_api_executor_from_action(self):
        """测试从动作执行 API"""
        from api.executor import SimulatedAPIExecutor

        executor = SimulatedAPIExecutor()

        action = {
            'action_type': 'API_CALL',
            'api_name': 'query_restaurants',
            'parameters': {'area': 'centre'}
        }

        result = executor.execute_from_action(action)

        self.assertTrue(hasattr(result, 'success'))
        self.assertTrue(hasattr(result, 'feedback_type'))


class TestMetrics(unittest.TestCase):
    """测试评估指标"""

    def test_task_success_metrics(self):
        """测试任务成功指标"""
        from evaluation.metrics import TaskSuccessMetrics

        metrics = TaskSuccessMetrics()

        predictions = [
            {'action_type': 'API_CALL', 'api_name': 'query_restaurants', 'parameters': {'food': 'italian'}},
            {'action_type': 'API_CALL', 'api_name': 'book_restaurant', 'parameters': {'name': 'Test'}},
        ]

        ground_truths = [
            {'action_type': 'API_CALL', 'api_name': 'query_restaurants', 'parameters': {'food': 'italian'}},
            {'action_type': 'API_CALL', 'api_name': 'book_restaurant', 'parameters': {'name': 'Test'}},
        ]

        inform_result = metrics.compute_inform_rate(predictions, ground_truths)
        success_result = metrics.compute_success_rate(predictions, ground_truths)

        self.assertGreaterEqual(inform_result.value, 0)
        self.assertLessEqual(inform_result.value, 1)
        self.assertGreaterEqual(success_result.value, 0)
        self.assertLessEqual(success_result.value, 1)

    def test_dialogue_quality_metrics(self):
        """测试对话质量指标"""
        from evaluation.metrics import DialogueQualityMetrics

        metrics = DialogueQualityMetrics()

        generated = ["I found a nice restaurant for you", "The booking is confirmed"]
        reference = ["I found a nice restaurant for you", "Your booking is confirmed"]

        bleu_result = metrics.compute_bleu_score(generated, reference)

        self.assertGreaterEqual(bleu_result.value, 0)
        self.assertLessEqual(bleu_result.value, 1)


class TestDatabase(unittest.TestCase):
    """测试数据库"""

    def test_database_query(self):
        """测试数据库查询"""
        from api.database import MultiWOZDatabase

        db = MultiWOZDatabase()

        # 查询餐厅
        results = db.query('restaurant', {'food': 'italian'})

        # 应该有结果（示例数据）
        self.assertIsInstance(results, list)

    def test_entity_matching(self):
        """测试实体匹配"""
        from api.database import Entity

        entity = Entity(
            id='test_1',
            domain='restaurant',
            name='Test Restaurant',
            attributes={'food': 'italian', 'pricerange': 'moderate', 'area': 'centre'}
        )

        # 精确匹配
        self.assertTrue(entity.matches({'food': 'italian'}))
        self.assertTrue(entity.matches({'pricerange': 'moderate'}))

        # 不匹配
        self.assertFalse(entity.matches({'food': 'chinese'}))


class TestEndToEnd(unittest.TestCase):
    """端到端测试"""

    def test_model_instantiation(self):
        """测试模型实例化（不加载 LLM）"""
        from models.d2_autotod import D2AutoTOD, D2AutoTODForTraining
        from config import CONFIG

        # D2AutoTOD (不加载 LLM)
        model = D2AutoTOD(CONFIG, load_llm=False)
        self.assertIsNotNone(model)

        # D2AutoTODForTraining
        training_model = D2AutoTODForTraining(CONFIG)
        self.assertIsNotNone(training_model)

        # 检查参数统计
        stats = training_model.count_parameters()
        self.assertIn('total', stats)
        self.assertIn('trainable', stats)

    def test_forward_pass(self):
        """测试前向传播"""
        from models.d2_autotod import D2AutoTODForTraining
        from config import CONFIG

        model = D2AutoTODForTraining(CONFIG)
        model.eval()

        batch = {
            'user_utterances': ['I want a restaurant'],
            'dialogue_histories': [''],
            'last_action_types': torch.tensor([0]),
            'last_feedbacks': torch.tensor([0])
        }

        with torch.no_grad():
            outputs = model(batch)

        self.assertIn('gamma', outputs)
        self.assertIn('beta', outputs)
        self.assertIn('dynamic_prompt', outputs)
        self.assertIn('action_logits', outputs)


def run_tests():
    """运行所有测试"""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # 添加所有测试类
    suite.addTests(loader.loadTestsFromTestCase(TestDataSchema))
    suite.addTests(loader.loadTestsFromTestCase(TestEncoders))
    suite.addTests(loader.loadTestsFromTestCase(TestMetaNetwork))
    suite.addTests(loader.loadTestsFromTestCase(TestDynamicPrompt))
    suite.addTests(loader.loadTestsFromTestCase(TestLoss))
    suite.addTests(loader.loadTestsFromTestCase(TestAPIExecutor))
    suite.addTests(loader.loadTestsFromTestCase(TestMetrics))
    suite.addTests(loader.loadTestsFromTestCase(TestDatabase))
    suite.addTests(loader.loadTestsFromTestCase(TestEndToEnd))

    # 运行测试
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    return result


if __name__ == "__main__":
    result = run_tests()

    # 返回状态码
    sys.exit(0 if result.wasSuccessful() else 1)

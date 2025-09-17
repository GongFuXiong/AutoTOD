import os

CONFIG = {
    'text_encoder': {
        'model_name': 'models/all-MiniLM-L6-v2',
        'embed_dim': 384
    },
    'categorical_embedder': {
        'action_vocab_size': 23,
        'feedback_vocab_size': 15,
        'embed_dim': 64
    },
    'meta_net': {
        'input_dim': 896,
        'hidden_dim': 512,
        'output_dim': 768,
        'dropout': 0.1
    },
    'prompt': {
        'base_prompt_dim': 768,
        'use_film_layer': True
    },
    'training': {
        'batch_size': 32,
        'learning_rate': 1e-4,
        'num_epochs': 50,
        'lambda_api': 1.0,
        'lambda_response': 1.0,
        'gradient_clip': 1.0
    },
    'llm': {
        'model_name': 'gpt-3.5-turbo',
        'temperature': 0,
        'max_tokens': 1000,
        'openrouter_api_key': os.environ.get('OPENROUTER_API_KEY', ''),
        'openrouter_base_url': 'https://openrouter.ai/api/v1'
    },
    'data': {
        'mwoz_data_path': 'data/autotod-data/mwoz/origin/data.json',
        'mwoz_db_path': 'data/autotod-data/mwoz/db/multiwoz.db',
        'sgd_data_dir': 'data/autotod-data/sgd/origin',
        'max_dialogue_length': 512,
        'max_history_turns': 10
    },
    'paths': {
        'model_save_dir': 'checkpoints',
        'log_dir': 'logs',
        'result_dir': 'results'
    }
}

ACTION_VOCAB = {

    'query_restaurants': 0,
    'query_hotels': 1,
    'query_attractions': 2,
    'query_trains': 3,


    'book_restaurant': 4,
    'book_hotel': 5,
    'book_train': 6,
    'book_taxi': 7,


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


    'MULTI_DOMAIN': 20,
    'DOMAIN_SWITCH': 21,
    'CROSS_REFERENCE': 22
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

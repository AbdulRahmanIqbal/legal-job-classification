"""
Configuration file for LegalScope project
"""

# Database Configuration
DB_CONFIG = {
    'host': 'localhost',
    'user': 'root',
    'password': '',
    'database': 'legal_scope'
}

# Model Configuration
RANDOM_STATE = 42
TEST_SIZE = 0.2
MAX_FEATURES = 5000
NGRAM_RANGE = (1, 2)

# Class Filtering
MIN_SAMPLES = 5  # Minimum samples per class
TOP_N_TITLES = None  # Set to None for all titles, or number like 50, 150

# Paths
DATA_RAW = 'data/raw'
DATA_PROCESSED = 'data/processed'
MODELS_DIR = 'models/saved_models'
RESULTS_PLOTS = 'results/plots'
RESULTS_METRICS = 'results/metrics'

# Model file paths
BEST_MODEL_PATH = 'models/saved_models/best_model.pkl'
PROCESSED_DATA_PATH = 'data/processed/processed_data.csv'
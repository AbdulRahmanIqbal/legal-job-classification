
import os
import pandas as pd

def create_directories():
    """Create project directories"""
    dirs = [
        'data/raw',
        'data/processed',
        'models/saved_models',
        'results/plots',
        'results/metrics',
        'logs'
    ]
    
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)
    
    print("✅ Directories created")

def load_processed_data(path='data/processed/processed_data.csv'):
    """Load processed data"""
    if os.path.exists(path):
        return pd.read_csv(path)
    else:
        print(f"❌ File not found: {path}")
        return None

def get_model_info(model_path='models/saved_models/best_model.pkl'):
    """Get information about saved model"""
    import pickle
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        return None
    
    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)
    
    print("📊 Model Information:")
    print("-" * 60)
    print(f"Model Type: {model_data.get('model_name', 'Unknown')}")
    print(f"Classes: {len(model_data['label_encoder'].classes_)}")
    print(f"Features: {len(model_data['vectorizer'].get_feature_names_out())}")
    print(f"F1-Score: {model_data.get('f1_score', 'N/A')}")
    
    return model_data

if __name__ == "__main__":
    create_directories()

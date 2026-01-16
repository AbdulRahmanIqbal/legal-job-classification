"""
Model Training Script
Trains multiple models and saves the best one
"""
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import pickle
from datetime import datetime
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from sklearn.utils.class_weight import compute_class_weight

from config import *
from data_loader import DataLoader
from preprocessor import TextPreprocessor
from feature_engineer import FeatureEngineer

class ModelTrainer:
    """Train and optimize ML models"""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.models = {}
        self.results = {}
        
    def initialize_models(self, n_classes):
        """Initialize models with class weights for imbalance"""
        print("\n🤖 Initializing models...")
        
        self.models = {
            'Logistic Regression': LogisticRegression(
                max_iter=1000,
                random_state=self.random_state,
                class_weight='balanced',  # Handle imbalance
                n_jobs=-1
            ),
            
            'SGD Classifier': SGDClassifier(
                loss='log_loss',
                max_iter=1000,
                random_state=self.random_state,
                class_weight='balanced',
                n_jobs=-1
            ),
            
            'Naive Bayes': MultinomialNB(),
            
            'Random Forest': RandomForestClassifier(
                n_estimators=100,
                random_state=self.random_state,
                class_weight='balanced',
                n_jobs=-1
            ),
            
            'SVM': SVC(
                kernel='linear',
                probability=True,
                random_state=self.random_state,
                class_weight='balanced'
            ),
            
            'XGBoost': XGBClassifier(
                n_estimators=100,
                random_state=self.random_state,
                n_jobs=-1,
                eval_metric='mlogloss',
                tree_method='hist',
                max_depth=6
            ),
            
            'Neural Network': MLPClassifier(
                hidden_layer_sizes=(128, 64, 32),
                max_iter=500,
                random_state=self.random_state,
                early_stopping=True
            )
        }
        
        print(f"✅ Initialized {len(self.models)} models")
    
    def train_all_models(self, X_train, X_test, y_train, y_test):
        """Train all models"""
        print("\n" + "="*80)
        print("🎯 TRAINING MODELS")
        print("="*80)
        
        for name, model in self.models.items():
            print(f"\n📌 {name}")
            print("-" * 40)
            
            try:
                start_time = datetime.now()
                model.fit(X_train, y_train)
                train_time = (datetime.now() - start_time).total_seconds()
                
                y_pred = model.predict(X_test)
                
                # Metrics
                accuracy = accuracy_score(y_test, y_pred)
                precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
                recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
                f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
                
                # Cross-validation
                try:
                    cv_scores = cross_val_score(model, X_train, y_train, cv=3, n_jobs=-1)
                    cv_mean = cv_scores.mean()
                except:
                    cv_mean = accuracy
                
                self.results[name] = {
                    'model': model,
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1_score': f1,
                    'cv_score': cv_mean,
                    'train_time': train_time,
                    'predictions': y_pred
                }
                
                print(f"Accuracy:  {accuracy:.4f}")
                print(f"Precision: {precision:.4f}")
                print(f"Recall:    {recall:.4f}")
                print(f"F1-Score:  {f1:.4f}")
                print(f"CV Score:  {cv_mean:.4f}")
                print(f"Time:      {train_time:.2f}s")
                
            except Exception as e:
                print(f"❌ Failed: {str(e)[:100]}")
    
    def optimize_best_model(self, X_train, y_train):
        """Hyperparameter tuning"""
        print("\n" + "="*80)
        print("🔍 HYPERPARAMETER OPTIMIZATION")
        print("="*80)
        
        best_model_name = max(self.results, key=lambda x: self.results[x]['f1_score'])
        print(f"\nBest base model: {best_model_name}")
        print(f"F1-Score: {self.results[best_model_name]['f1_score']:.4f}")
        
        param_grids = {
            'Random Forest': {
                'n_estimators': [100, 200],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5]
            },
            'XGBoost': {
                'n_estimators': [100, 200],
                'max_depth': [3, 5, 7],
                'learning_rate': [0.01, 0.1]
            }
        }
        
        if best_model_name in param_grids:
            print(f"\nOptimizing {best_model_name}...")
            
            grid_search = GridSearchCV(
                self.models[best_model_name],
                param_grids[best_model_name],
                cv=3,
                scoring='f1_weighted',
                n_jobs=-1,
                verbose=1
            )
            
            grid_search.fit(X_train, y_train)
            
            print(f"\n✅ Best parameters: {grid_search.best_params_}")
            print(f"Best CV F1-Score: {grid_search.best_score_:.4f}")
            
            return grid_search.best_estimator_, best_model_name
        
        return self.results[best_model_name]['model'], best_model_name


def main():
    """Main training pipeline"""
    print("="*80)
    print("🎯 LEGALSCOPE - MODEL TRAINING")
    print("="*80)
    
    # 1. Load Data
    loader = DataLoader(DB_CONFIG)
    df = loader.load_data()
    if df is None:
        return
    loader.explore_data(df)
    
    # 2. Preprocess
    preprocessor = TextPreprocessor()
    df_clean = preprocessor.preprocess_dataframe(df)
    df_clean.to_csv(PROCESSED_DATA_PATH, index=False)
    
    # 3. Filter classes
    print("\n🔍 Filtering classes...")
    title_counts = df_clean['title'].value_counts()
    
    # Remove rare classes
    valid_titles = title_counts[title_counts >= MIN_SAMPLES].index
    df_filtered = df_clean[df_clean['title'].isin(valid_titles)].copy()
    
    # Keep top N if specified
    if TOP_N_TITLES is not None:
        top_titles = title_counts.head(TOP_N_TITLES).index
        df_filtered = df_filtered[df_filtered['title'].isin(top_titles)].copy()
        print(f"Using top {TOP_N_TITLES} titles")
    
    print(f"Final samples: {len(df_filtered)}")
    print(f"Unique titles: {df_filtered['title'].nunique()}")
    
    # 4. Split data
    X = df_filtered['processed_description']
    y = df_filtered['title']
    
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
        )
        print("✅ Stratified split successful")
    except:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
        )
        print("⚠️  Regular split used")
    
    print(f"Train: {len(X_train)}, Test: {len(X_test)}")
    
    # 5. Feature Engineering
    feature_eng = FeatureEngineer(MAX_FEATURES, NGRAM_RANGE)
    X_train_tfidf, X_test_tfidf = feature_eng.create_tfidf_features(X_train, X_test)
    y_train_encoded, y_test_encoded = feature_eng.encode_labels(y_train, y_test)
    
    # 6. Train Models
    trainer = ModelTrainer(RANDOM_STATE)
    trainer.initialize_models(len(feature_eng.label_encoder.classes_))
    trainer.train_all_models(X_train_tfidf, X_test_tfidf, y_train_encoded, y_test_encoded)
    
    # 7. Optimize
    best_model, best_name = trainer.optimize_best_model(X_train_tfidf, y_train_encoded)
    
    # 8. Save best model
    model_data = {
        'model': best_model,
        'vectorizer': feature_eng.tfidf_vectorizer,
        'label_encoder': feature_eng.label_encoder,
        'model_name': best_name,
        'f1_score': trainer.results[best_name]['f1_score']
    }
    
    with open(BEST_MODEL_PATH, 'wb') as f:
        pickle.dump(model_data, f)
    
    print("\n" + "="*80)
    print("✅ TRAINING COMPLETE!")
    print("="*80)
    print(f"🏆 Best Model: {best_name}")
    print(f"📊 F1-Score: {trainer.results[best_name]['f1_score']:.4f}")
    print(f"💾 Saved to: {BEST_MODEL_PATH}")
    print("="*80)

if __name__ == "__main__":
    main()
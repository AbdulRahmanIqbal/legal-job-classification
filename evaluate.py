"""
Model Evaluation Module
Evaluate trained model and generate reports
"""
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (classification_report, confusion_matrix, 
                             accuracy_score, precision_score, recall_score, f1_score)
from sklearn.model_selection import train_test_split

from config import *
from feature_engineer import FeatureEngineer

class ModelEvaluator:
    """Evaluate model performance"""
    
    def __init__(self, model_path=BEST_MODEL_PATH):
        """Load model"""
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
        
        self.model = model_data['model']
        self.vectorizer = model_data['vectorizer']
        self.label_encoder = model_data['label_encoder']
        self.model_name = model_data.get('model_name', 'Best Model')
    
    def evaluate(self, X_test, y_test):
        """Evaluate model on test set"""
        print("="*80)
        print("📊 MODEL EVALUATION")
        print("="*80)
        
        # Transform features
        X_test_tfidf = self.vectorizer.transform(X_test)
        y_test_encoded = self.label_encoder.transform(y_test)
        
        # Predictions
        y_pred = self.model.predict(X_test_tfidf)
        
        # Metrics
        accuracy = accuracy_score(y_test_encoded, y_pred)
        precision = precision_score(y_test_encoded, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test_encoded, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test_encoded, y_pred, average='weighted', zero_division=0)
        
        print(f"\n🏆 Model: {self.model_name}")
        print("-" * 60)
        print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"Precision: {precision:.4f} ({precision*100:.2f}%)")
        print(f"Recall:    {recall:.4f} ({recall*100:.2f}%)")
        print(f"F1-Score:  {f1:.4f} ({f1*100:.2f}%)")
        
        # Classification report
        print("\n📋 CLASSIFICATION REPORT:")
        print("-" * 60)
        report = classification_report(
            y_test_encoded, y_pred,
            target_names=self.label_encoder.classes_,
            zero_division=0
        )
        print(report)
        
        # Save report
        with open(f'{RESULTS_METRICS}/classification_report.txt', 'w') as f:
            f.write(f"Model: {self.model_name}\n")
            f.write("="*60 + "\n\n")
            f.write(f"Accuracy:  {accuracy:.4f}\n")
            f.write(f"Precision: {precision:.4f}\n")
            f.write(f"Recall:    {recall:.4f}\n")
            f.write(f"F1-Score:  {f1:.4f}\n\n")
            f.write(report)
        
        print
        (f"\n✅ Saved: {RESULTS_METRICS}/classification_report.txt")
        

        # Confusion matrix
        self.plot_confusion_matrix(y_test_encoded, y_pred)
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        }

    def plot_confusion_matrix(self, y_true, y_pred, top_n=10):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        
        # Show top N classes only
        if len(self.label_encoder.classes_) > top_n:
            top_classes_idx = np.argsort(np.bincount(y_true))[-top_n:]
            mask = np.isin(y_true, top_classes_idx)
            cm = confusion_matrix(y_true[mask], y_pred[mask])
            labels = self.label_encoder.classes_[top_classes_idx]
        else:
            labels = self.label_encoder.classes_
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels)
        plt.title(f'Confusion Matrix - {self.model_name}', fontsize=14, fontweight='bold')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(f'{RESULTS_PLOTS}/confusion_matrix.png', dpi=300)
        print(f"✅ Saved: {RESULTS_PLOTS}/confusion_matrix.png")
        plt.close()

def main():
    """Evaluate saved model"""
    print("Loading processed data...")
    df = pd.read_csv(PROCESSED_DATA_PATH)
    # Filter same as training
    title_counts = df['title'].value_counts()
    valid_titles = title_counts[title_counts >= MIN_SAMPLES].index
    df_filtered = df[df['title'].isin(valid_titles)].copy()

    if TOP_N_TITLES is not None:
        top_titles = title_counts.head(TOP_N_TITLES).index
        df_filtered = df_filtered[df_filtered['title'].isin(top_titles)].copy()

    # Split
    X = df_filtered['processed_description']
    y = df_filtered['title']

    try:
        _, X_test, _, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
        )
    except:
        _, X_test, _, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
        )

    # Evaluate
    evaluator = ModelEvaluator()
    metrics = evaluator.evaluate(X_test, y_test)

    print("\n" + "="*80)
    print("✅ EVALUATION COMPLETE!")
    print("="*80)
    
if __name__ == "__main__":
    main()
        

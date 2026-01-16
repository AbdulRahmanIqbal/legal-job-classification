"""
Feature Engineering Module
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder

class FeatureEngineer:
    """Extract features from text"""
    
    def __init__(self, max_features=5000, ngram_range=(1, 2)):
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.tfidf_vectorizer = None
        self.label_encoder = None
        
    def create_tfidf_features(self, X_train, X_test):
        """Create TF-IDF features"""
        print("\n🔧 Creating TF-IDF features...")
        
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            min_df=2,
            max_df=0.95,
            sublinear_tf=True
        )
        
        X_train_tfidf = self.tfidf_vectorizer.fit_transform(X_train)
        X_test_tfidf = self.tfidf_vectorizer.transform(X_test)
        
        print(f"✅ TF-IDF Shape: {X_train_tfidf.shape}")
        return X_train_tfidf, X_test_tfidf
    
    def encode_labels(self, y_train, y_test):
        """Encode target labels"""
        print("Encoding labels...")
        
        self.label_encoder = LabelEncoder()
        y_train_encoded = self.label_encoder.fit_transform(y_train)
        y_test_encoded = self.label_encoder.transform(y_test)
        
        print(f"✅ Unique classes: {len(self.label_encoder.classes_)}")
        return y_train_encoded, y_test_encoded
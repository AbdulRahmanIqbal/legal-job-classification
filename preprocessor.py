"""
Text Preprocessing Module
"""
import re
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

class TextPreprocessor:
    """Clean and preprocess text data"""
    
    def __init__(self):
        # Download required NLTK data
        try:
            self.stop_words = set(stopwords.words('english'))
            self.lemmatizer = WordNetLemmatizer()
        except:
            nltk.download('stopwords')
            nltk.download('wordnet')
            nltk.download('omw-1.4')
            nltk.download('punkt')
            self.stop_words = set(stopwords.words('english'))
            self.lemmatizer = WordNetLemmatizer()
        
        # Add domain-specific stopwords
        self.stop_words.update({'will', 'shall', 'may', 'must', 'including'})
    
    def clean_text(self, text):
        """Clean individual text"""
        if pd.isna(text):
            return ""
        
        text = str(text).lower()
        text = re.sub(r'http\S+|www\S+|https\S+', '', text)  # Remove URLs
        text = re.sub(r'\S+@\S+', '', text)  # Remove emails
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)  # Remove special chars
        text = re.sub(r'\s+', ' ', text).strip()  # Remove extra spaces
        
        return text
    
    def tokenize_and_lemmatize(self, text):
        """Tokenize and lemmatize"""
        tokens = word_tokenize(text)
        tokens = [self.lemmatizer.lemmatize(word) for word in tokens 
                  if word not in self.stop_words and len(word) > 2]
        return ' '.join(tokens)
    
    def preprocess_dataframe(self, df):
        """Preprocess entire dataframe"""
        print("\n🧹 Preprocessing text data...")
        
        df_clean = df.copy()
        df_clean['description'] = df_clean['description'].fillna('')
        df_clean['title'] = df_clean['title'].fillna('Unknown')
        
        print("Cleaning...")
        df_clean['cleaned_description'] = df_clean['description'].apply(self.clean_text)
        
        print("Tokenizing and lemmatizing...")
        df_clean['processed_description'] = df_clean['cleaned_description'].apply(
            self.tokenize_and_lemmatize
        )
        
        # Remove empty descriptions
        df_clean = df_clean[df_clean['processed_description'].str.len() > 10].reset_index(drop=True)
        
        print(f"✅ Preprocessing complete: {df_clean.shape[0]} valid records")
        return df_clean

if __name__ == "__main__":
    from data_loader import DataLoader
    from config import DB_CONFIG, PROCESSED_DATA_PATH
    
    loader = DataLoader(DB_CONFIG)
    df = loader.load_data()
    
    if df is not None:
        preprocessor = TextPreprocessor()
        df_clean = preprocessor.preprocess_dataframe(df)
        df_clean.to_csv(PROCESSED_DATA_PATH, index=False)
        print(f"✅ Saved to: {PROCESSED_DATA_PATH}")
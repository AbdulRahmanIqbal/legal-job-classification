"""
Inference Module - Make predictions on new job descriptions
This is the main file for presentation demos!
"""
import pickle
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import nltk

class JobTitlePredictor:
    """Predict job titles from descriptions"""
    
    def __init__(self, model_path='models/saved_models/best_model-on-150.pkl'):
    # def __init__(self, model_path='models/saved_models/best_model.pkl'):
        """Load trained model"""
        print("Loading model...")
        
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
        
        self.model = model_data['model']
        self.vectorizer = model_data['vectorizer']
        self.label_encoder = model_data['label_encoder']
        self.model_name = model_data.get('model_name', 'Unknown')
        
        # Initialize preprocessor
        try:
            self.stop_words = set(stopwords.words('english'))
            self.lemmatizer = WordNetLemmatizer()
        except:
            nltk.download('stopwords')
            nltk.download('wordnet')
            nltk.download('punkt')
            self.stop_words = set(stopwords.words('english'))
            self.lemmatizer = WordNetLemmatizer()
        
        print(f"✅ Model loaded: {self.model_name}")
        print(f"✅ Classes: {len(self.label_encoder.classes_)}")
    
    def preprocess(self, text):
        """Preprocess input text"""
        # Clean
        text = str(text).lower()
        text = re.sub(r'http\S+|www\S+|https\S+', '', text)
        text = re.sub(r'\S+@\S+', '', text)
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Tokenize and lemmatize
        tokens = word_tokenize(text)
        tokens = [self.lemmatizer.lemmatize(word) for word in tokens 
                  if word not in self.stop_words and len(word) > 2]
        
        return ' '.join(tokens)
    
    def predict(self, description, top_n=3):
        """
        Predict job title from description
        
        Args:
            description (str): Job description text
            top_n (int): Number of top predictions to return
            
        Returns:
            dict: Prediction results with title and confidence
        """
        # Preprocess
        processed = self.preprocess(description)
        
        # Vectorize
        features = self.vectorizer.transform([processed])
        
        # Predict
        prediction = self.model.predict(features)[0]
        probabilities = self.model.predict_proba(features)[0]
        
        # Get title
        predicted_title = self.label_encoder.inverse_transform([prediction])[0]
        confidence = probabilities[prediction] * 100
        
        # Get top N predictions
        top_indices = probabilities.argsort()[-top_n:][::-1]
        top_predictions = []
        
        for idx in top_indices:
            title = self.label_encoder.inverse_transform([idx])[0]
            conf = probabilities[idx] * 100
            top_predictions.append({
                'title': title,
                'confidence': conf
            })
        
        return {
            'predicted_title': predicted_title,
            'confidence': confidence,
            'top_predictions': top_predictions
        }
    
    def predict_batch(self, descriptions):
        """Predict multiple descriptions"""
        results = []
        for desc in descriptions:
            results.append(self.predict(desc))
        return results


# ============================================================================
# DEMO & TESTING
# ============================================================================

def demo():
    """Demo function for presentation"""
    print("="*80)
    print("🎯 LEGALSCOPE - JOB TITLE PREDICTOR DEMO")
    print("="*80)
    print()
    
    # Load predictor
    predictor = JobTitlePredictor()
    print()
    
    # Test cases
    test_cases = [
        {
            'name': 'Residential Conveyancer',
            'description': """
            RESIDENTIAL CONVEYANCER, 2 + YEARS’ EXPERIENCE, LEICESTERSHIRE, CIRCA £32,000 DOE. This role provides an opportunity to become part of a dynamic and thriving team, working closely with clients in a fast-moving environment. JOB REF: 0232\n•The appointed conveyancer will be responsible for managing a caseload of Residential Conveyancing matters, encompassing freehold and leasehold sales and purchases, new builds, remortgages, shared ownership and transfer of equity.\n•Applications are open to qualified solicitors, legal executives or licenced conveyancers with 2 + years’ experience in a similar role and Post Completion experience.\n•The ideal candidate will have a genuine passion for this area of law, experience handling their own caseload of Residential Conveyancing matters, strong communication and organisation skills, and proficiency with the LEAP case management system.\n•Join a supportive work environment that offers a competitive salary and a comprehensive benefits package.\n•To apply contact Tatiana Sivakova at eNL on 0121 454 1004 or email tatiana.sivakova@enllegal.co.uk with your CV or simply call for a confidential discussion.\neNL will never share your CV with a third party without your express permission. As part of our candidate care process, we aim to respond to all applications in 7 days. If you have not been contacted within this timescale, your application has been unsuccessful on this occasion. Please note our advertisements use PQE/salary levels purely as a guide.\nAt eNL we value diversity and inclusion. We want to attract people at all levels and encourage applications from all suitably qualified candidates whatever your ethnicity, religion, age, physical or mental disability, sexual orientation, gender identity or any characteristics protected by law in the jurisdictions in which we operate.
            """
        },
        {
            'name': 'Paralegal',
            'description': """
            Looking for a Paralegal to support our litigation team. You will assist
            with case preparation, legal research, drafting court documents, and
            client correspondence. Ideal candidate has strong attention to detail
            and excellent communication skills.
            """
        },
        {
            'name': 'Legal Secretary',
            'description': """
            Busy law firm requires Legal Secretary for family law department.
            Duties include typing legal documents, managing diaries, file management,
            and client reception. Proficiency in MS Office essential. Experience
            in family law preferred but not essential.
            """
        }
    ]
    
    print("📋 TEST CASES:")
    print("="*80)
    
    for i, test in enumerate(test_cases, 1):
        print(f"\n{'='*80}")
        print(f"Test Case {i}: {test['name']}")
        print(f"{'='*80}")
        print(f"\nDescription (first 200 chars):")
        print(test['description'][:200].strip() + "...")
        
        # Make prediction
        result = predictor.predict(test['description'], top_n=3)
        
        print(f"\n🎯 PREDICTION RESULTS:")
        print("-" * 60)
        print(f"Predicted Title: {result['predicted_title']}")
        print(f"Confidence: {result['confidence']:.2f}%")
        
        print(f"\n📊 Top 3 Predictions:")
        for j, pred in enumerate(result['top_predictions'], 1):
            print(f"  {j}. {pred['title']:<40} {pred['confidence']:>6.2f}%")
        
        print()
    
    print("="*80)
    print("✅ DEMO COMPLETE!")
    print("="*80)


def interactive_mode():
    """Interactive prediction mode"""
    print("\n" + "="*80)
    print("🎯 INTERACTIVE MODE")
    print("="*80)
    print("Enter job descriptions to get predictions (type 'quit' to exit)")
    print()
    
    predictor = JobTitlePredictor()
    
    while True:
        print("\n" + "-"*80)
        description = input("\nEnter job description: ").strip()
        
        if description.lower() in ['quit', 'exit', 'q']:
            print("\n👋 Goodbye!")
            break
        
        if not description:
            print("⚠️  Please enter a description")
            continue
        
        result = predictor.predict(description, top_n=5)
        
        print(f"\n🎯 Predicted Title: {result['predicted_title']}")
        print(f"📊 Confidence: {result['confidence']:.2f}%")
        
        print(f"\nTop 5 Predictions:")
        for i, pred in enumerate(result['top_predictions'], 1):
            bar = '█' * int(pred['confidence'] / 2)
            print(f"  {i}. {pred['title']:<35} {bar} {pred['confidence']:.2f}%")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == '--interactive':
        interactive_mode()
    else:
        demo()
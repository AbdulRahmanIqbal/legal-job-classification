"""
Data Loading Module
"""
import pandas as pd
import mysql.connector

class DataLoader:
    """Load and explore data from MySQL database"""
    
    def __init__(self, db_config):
        self.db_config = db_config
        
    def load_data(self, table_name='jobs'):
        """Load data from MySQL"""
        print("📊 Loading data from database...")
        
        try:
            conn = mysql.connector.connect(**self.db_config)
            print("✅ MySQL Connection Successful!")
            
            query = f"SELECT id, title, description, location, company, salary FROM {table_name}"
            df = pd.read_sql(query, conn)
            conn.close()
            
            print(f"✅ Data Loaded: {df.shape[0]} records, {df.shape[1]} columns")
            return df
            
        except Exception as e:
            print(f"❌ Error: {e}")
            return None
    
    def explore_data(self, df):
        """Exploratory Data Analysis"""
        print("\n🔍 Data Exploration:")
        print("-" * 60)
        
        print(f"Total Records: {len(df):,}")
        print(f"Unique Titles: {df['title'].nunique()}")
        
        # Missing values
        missing = df.isnull().sum()
        if missing.sum() > 0:
            print(f"\nMissing Values:")
            print(missing[missing > 0])
        
        # Top titles
        print(f"\nTop 10 Titles:")
        print(df['title'].value_counts().head(10))
        
        return df

if __name__ == "__main__":
    from config import DB_CONFIG
    loader = DataLoader(DB_CONFIG)
    df = loader.load_data()
    if df is not None:
        loader.explore_data(df)
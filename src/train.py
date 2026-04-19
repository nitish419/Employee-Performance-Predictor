import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

def train_model():
    df = pd.read_csv('data/employee_data.csv')
    df_final = pd.get_dummies(df, columns=['Department'])
    
    X = df_final.drop('Target', axis=1)
    y = df_final['Target']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    
    model = RandomForestClassifier(n_estimators=100)
    model.fit(X_train, y_train)
    
    joblib.dump(model, 'models/performance_model.pkl')
    print("✅ Model trained and saved to models/performance_model.pkl")

if __name__ == "__main__":
    train_model()
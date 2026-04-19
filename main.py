import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib

# 1. SYNTHETIC DATA GENERATION
def generate_data(n=1000):
    np.random.seed(42)
    data = {
        'Employee_ID': range(1, n+1),
        'Age': np.random.randint(22, 60, n),
        'Department': np.random.choice(['IT', 'HR', 'Sales', 'Finance'], n),
        'Projects_Completed': np.random.randint(1, 15, n),
        'Monthly_Hours': np.random.randint(120, 250, n),
        'Years_at_Company': np.random.randint(1, 15, n),
        'Training_Hours': np.random.randint(10, 100, n),
        'Promotion_Last_5_Years': np.random.choice([0, 1], n)
    }
    df = pd.DataFrame(data)
    
    # Logic for Performance: Higher if more projects and hours
    # Target: 1 = High Performer, 0 = Average/Low
    df['Performance_Score'] = (df['Projects_Completed'] * 0.5 + 
                               df['Monthly_Hours'] * 0.02 + 
                               df['Training_Hours'] * 0.1)
    df['Target'] = (df['Performance_Score'] > df['Performance_Score'].median()).astype(int)
    return df

# 2. IMPLEMENTATION
print("🚀 Generating Synthetic HR Data...")
df = generate_data()

# Preprocessing: Convert Categorical to Dummies
df_final = pd.get_dummies(df, columns=['Department'], drop_first=True)

# Split Data
X = df_final.drop(['Employee_ID', 'Target', 'Performance_Score'], axis=1)
y = df_final['Target']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. MODEL BUILDING
print("🤖 Training Random Forest Model...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 4. EVALUATION
y_pred = model.predict(X_test)
print(f"\n✅ Model Accuracy: {accuracy_score(y_test, y_pred)*100:.2f}%")
print("\n📊 Classification Report:\n", classification_report(y_test, y_pred))

# 5. FEATURE IMPORTANCE (The 'Business Insight' part)
feat_importances = pd.Series(model.feature_importances_, index=X.columns)
feat_importances.nlargest(5).plot(kind='barh', color='teal')
plt.title('Top 5 Factors Influencing Performance')
plt.savefig('outputs/feature_importance.png')
print("\n📈 Insights saved to 'outputs/feature_importance.png'")

# 6. SAVE MODEL
joblib.dump(model, 'models/performance_model.pkl')
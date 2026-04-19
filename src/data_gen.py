import pandas as pd
import numpy as np

def generate_employee_data(n=1000):
    np.random.seed(42)
    data = {
        'Age': np.random.randint(22, 60, n),
        'Department': np.random.choice(['IT', 'HR', 'Sales', 'Finance'], n),
        'Projects_Completed': np.random.randint(1, 15, n),
        'Monthly_Hours': np.random.randint(120, 250, n),
        'Years_at_Company': np.random.randint(1, 15, n),
        'Training_Hours': np.random.randint(10, 100, n),
        'Promotion_Last_5_Years': np.random.choice([0, 1], n)
    }
    df = pd.DataFrame(data)
    # Logic for ground truth
    df['Score'] = (df['Projects_Completed'] * 0.5 + df['Monthly_Hours'] * 0.02)
    df['Target'] = (df['Score'] > df['Score'].median()).astype(int)
    df.drop('Score', axis=1).to_csv('data/employee_data.csv', index=False)
    print("✅ Data saved to data/employee_data.csv")

if __name__ == "__main__":
    generate_employee_data()
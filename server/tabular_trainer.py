import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
import os

def train_and_save_model():
    csv_path = '../models/tabular-dataset/datasets/insurance_claims.csv'
    df = pd.read_csv(csv_path)
    
    if 'fraud_reported' in df.columns:
        df['fraud_reported'] = df['fraud_reported'].map({'Y': 1, 'N': 0})
    
    cols_to_drop = ['policy_number', 'policy_bind_date', 'incident_date', 'incident_location', '_c39']
    df = df.drop(columns=[col for col in cols_to_drop if col in df.columns], errors='ignore')
    
    X = df.drop(columns=['fraud_reported'])
    y = df['fraud_reported']
    
    # Save a reference row (mode for all) before encoding
    reference_row = {}
    for col in X.columns:
        reference_row[col] = X[col].mode()[0]
            
    num_cols = X.select_dtypes(include=['int64', 'float64']).columns
    cat_cols = X.select_dtypes(exclude=['int64', 'float64']).columns
    
    if len(num_cols) > 0:
        imputer = SimpleImputer(strategy='median')
        X[num_cols] = imputer.fit_transform(X[num_cols])
        
    encoders = {}
    if len(cat_cols) > 0:
        cat_imputer = SimpleImputer(strategy='most_frequent')
        X[cat_cols] = cat_imputer.fit_transform(X[cat_cols])
        for col in cat_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            encoders[col] = le
            
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    
    os.makedirs('model_artifacts', exist_ok=True)
    joblib.dump(clf, 'model_artifacts/rf_model.pkl')
    joblib.dump(list(X.columns), 'model_artifacts/features.pkl')
    joblib.dump(encoders, 'model_artifacts/encoders.pkl')
    joblib.dump(reference_row, 'model_artifacts/reference_row.pkl')
    joblib.dump(list(num_cols), 'model_artifacts/num_cols.pkl')
    joblib.dump(list(cat_cols), 'model_artifacts/cat_cols.pkl')
    
    print("Model trained and saved successfully.")

if __name__ == '__main__':
    train_and_save_model()

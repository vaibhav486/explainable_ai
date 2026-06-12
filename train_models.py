import os
import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

# Define dataset top features as selected by SHAP in the notebooks
FEATURES_IOT23 = ['ts', 'duration', 'orig_pkts', 'conn_state_S0', 'Unnamed: 0', 'orig_ip_bytes', 'proto_tcp']
FEATURES_CTU13 = [
    'Flow IAT Min', 'Init Bwd Win Byts', 'Unnamed: 0', 'Pkt Len Std', 'Fwd Pkt Len Min',
    'Down/Up Ratio', 'Flow IAT Std', 'Flow Byts/s', 'Fwd Pkts/s', 'Bwd IAT Min',
    'Flow IAT Mean', 'Bwd Header Len', 'FIN Flag Cnt', 'Bwd Pkt Len Min',
    'Flow IAT Max', 'Flow Duration', 'Fwd Header Len', 'Fwd Pkt Len Max',
    'Pkt Len Max', 'Bwd IAT Tot'
]
FEATURES_CICIDS2017 = [
    'Destination Port', 'min_seg_size_forward', 'Init_Win_bytes_backward', 'Init_Win_bytes_forward',
    'Flow Duration', 'Fwd IAT Min', 'Bwd Packets/s', 'Flow IAT Min', 'PSH Flag Count',
    'Fwd Packet Length Max', 'Fwd Header Length', 'Flow Bytes/s', 'Bwd Packet Length Min',
    'Packet Length Mean', 'Bwd Packet Length Mean', 'Flow IAT Max', 'Total Fwd Packets',
    'Bwd Packet Length Std', 'Fwd IAT Max', 'Total Length of Fwd Packets'
]

# Standard target columns in each notebook
TARGET_IOT23 = 'label'
TARGET_CTU13 = 'Label'
TARGET_CICIDS2017 = 'Attack Type'

# Expected unique labels
LABELS_IOT23 = ['Benign', 'PartOfAHorizontalPortScan', 'DDoS', 'Botnet']
LABELS_CTU13 = ['Normal', 'Bot']
LABELS_CICIDS2017 = ['Normal Traffic', 'Port Scanning', 'Web Attacks', 'Brute Force', 'DDoS', 'Bots', 'DoS']

def find_csv_file(possible_names):
    """Scan current directory, parent directory and sibling folders for any matches of target CSV files."""
    paths_to_search = [
        '.',
        '..',
        'Code',
        '../Code',
        '../../',
        '../../../'
    ]
    for path in paths_to_search:
        if not os.path.exists(path):
            continue
        try:
            for item in os.listdir(path):
                if item.lower() in [name.lower() for name in possible_names]:
                    full_path = os.path.join(path, item)
                    print(f"Found dataset CSV at: {os.path.abspath(full_path)}")
                    return full_path
        except Exception:
            pass
    return None

def generate_synthetic_data(features, labels, size=10000):
    """Generate mock features representing typical distributions for network intrusion data."""
    np.random.seed(42)
    data = {}
    for col in features:
        # Check standard names to simulate realistic features
        if 'duration' in col.lower() or 'duration' in col:
            data[col] = np.random.exponential(scale=10.0, size=size)
        elif 'pkts' in col.lower() or 'packets' in col.lower():
            data[col] = np.random.poisson(lam=15, size=size)
        elif 'bytes' in col.lower() or 'byts' in col.lower():
            data[col] = np.random.lognormal(mean=8, sigma=2, size=size)
        elif 'port' in col.lower():
            data[col] = np.random.choice([80, 443, 22, 8080, 53, 123], size=size)
        elif 'state' in col.lower() or 'proto' in col.lower():
            data[col] = np.random.choice([0, 1], size=size, p=[0.7, 0.3])
        elif 'unnamed' in col.lower() or col == 'Unnamed: 0':
            data[col] = np.arange(size)
        elif col == 'ts':
            data[col] = 1.547e9 + np.random.uniform(0, 100000, size=size)
        else:
            data[col] = np.random.normal(loc=100, scale=50, size=size)
            
    df = pd.DataFrame(data)
    # Target label assignment correlation to features to make models learn something meaningful
    # If duration > 15 or packets > 30, classify more towards anomalies
    target_idx = np.zeros(size, dtype=int)
    for i in range(size):
        score = 0
        if 'duration' in data:
            score += int(data['duration'][i] > 15) * 2
        if 'orig_pkts' in data:
            score += int(data['orig_pkts'][i] > 20)
        target_idx[i] = int(score) % len(labels)
        
    df['target'] = [labels[idx] for idx in target_idx]
    return df

def train_and_save(dataset_name, features, labels, csv_names, target_col):
    print(f"\n==========================================")
    print(f"Processing dataset: {dataset_name}")
    print(f"==========================================")
    
    csv_path = find_csv_file(csv_names)
    if csv_path:
        try:
            # Load a subset of large CSVs to prevent RAM issues and slow training
            print(f"Loading real dataset from {csv_path} (reading max 50,000 rows)...")
            df = pd.read_csv(csv_path, nrows=50000)
            
            # Make sure target column exists
            possible_target_cols = [target_col, target_col.lower(), target_col.upper()]
            actual_target_col = None
            for p_col in possible_target_cols:
                if p_col in df.columns:
                    actual_target_col = p_col
                    break
            
            if not actual_target_col:
                raise ValueError(f"Target column '{target_col}' not found in CSV. Columns are: {list(df.columns)}")
                
            # Filter rows with NaNs in features or target
            df = df.dropna(subset=features + [actual_target_col])
            
            # Map target labels to encode
            le = LabelEncoder()
            df['target_encoded'] = le.fit_transform(df[actual_target_col].astype(str))
            labels_mapping = list(le.classes_)
            X = df[features]
            y = df['target_encoded']
            
        except Exception as e:
            print(f"Error loading real dataset: {e}. Falling back to synthetic generation...")
            df = generate_synthetic_data(features, labels)
            X = df[features]
            le = LabelEncoder()
            y = le.fit_transform(df['target'])
            labels_mapping = labels
    else:
        print("No local CSV file found. Generating synthetic demo dataset...")
        df = generate_synthetic_data(features, labels)
        X = df[features]
        le = LabelEncoder()
        y = le.fit_transform(df['target'])
        labels_mapping = labels

    # Check for non-numeric columns in features and encode them
    for col in X.columns:
        if X[col].dtype == object or X[col].dtype.name == 'category':
            print(f"Label encoding feature column: {col}")
            X_encoded = LabelEncoder().fit_transform(X[col].astype(str))
            X = X.copy()
            X[col] = X_encoded

    print("Splitting train/test split...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Fitting Scaler...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("Training XGBoost Classifier...")
    model = XGBClassifier(
        n_estimators=50,
        max_depth=5,
        learning_rate=0.1,
        random_state=42,
        eval_metric='mlogloss'
    )
    model.fit(X_train_scaled, y_train)
    
    train_acc = model.score(X_train_scaled, y_train)
    test_acc = model.score(X_test_scaled, y_test)
    print(f"Train Accuracy: {train_acc:.4f} | Test Accuracy: {test_acc:.4f}")
    
    # Save artifacts
    os.makedirs('models', exist_ok=True)
    model_file = f"models/model_{dataset_name.lower()}.pkl"
    scaler_file = f"models/scaler_{dataset_name.lower()}.pkl"
    bg_file = f"models/bg_train_{dataset_name.lower()}.pkl"
    
    joblib.dump(model, model_file)
    joblib.dump(scaler, scaler_file)
    
    # Save scaled training background values for initializing LIME tabular explainer
    joblib.dump(X_train_scaled[:200], bg_file)
    
    # Save a text file containing target label metadata
    metadata_file = f"models/labels_{dataset_name.lower()}.txt"
    with open(metadata_file, 'w') as f:
        f.write("\n".join(str(l) for l in labels_mapping))
        
    print(f"Saved: {model_file}")
    print(f"Saved: {scaler_file}")
    print(f"Saved: {bg_file}")
    print(f"Saved: {metadata_file}")

if __name__ == '__main__':
    # IoT-23 Dataset
    train_and_save(
        "iot23", 
        FEATURES_IOT23, 
        LABELS_IOT23, 
        ["iot23.csv", "iot23_sample.csv"], 
        TARGET_IOT23
    )
    
    # CTU-13 Dataset
    train_and_save(
        "ctu13", 
        FEATURES_CTU13, 
        LABELS_CTU13, 
        ["ctu-13.csv", "CTU-13.csv", "ctu_13.csv"], 
        TARGET_CTU13
    )
    
    # CICIDS2017 Dataset
    train_and_save(
        "cicids2017", 
        FEATURES_CICIDS2017, 
        LABELS_CICIDS2017, 
        ["cicids2017.csv", "CICIDS2017.csv", "cicids_2017.csv"], 
        TARGET_CICIDS2017
    )
    
    print("\nModel training execution completed successfully!")

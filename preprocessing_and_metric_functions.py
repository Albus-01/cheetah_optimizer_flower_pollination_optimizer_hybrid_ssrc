import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import numpy as np

def load_and_preprocess_data(file_path, device):
    df = pd.read_csv(file_path)
    
    df = df.drop_duplicates()
    df = df.dropna()

    # Handling Text and Categorical Attributes
    for col_name in df.columns:
        if df[col_name].dtypes == 'object':
            encoder = LabelEncoder()
            df[col_name] = df[col_name].astype(str)
            df[col_name] = encoder.fit_transform(df[col_name])

    X = df.drop(labels=['class'], axis=1)
    y = df[['class']]

    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X, y)

    X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.20, random_state=42)

    sc = StandardScaler()
    X_train_scaled = sc.fit_transform(X_train)
    X_test_scaled = sc.transform(X_test)

    # Convert to PyTorch tensors
    X_train_tensor = torch.from_numpy(X_train_scaled).float().to(device)
    y_train_tensor = torch.from_numpy(y_train.to_numpy()).long().to(device)
    X_test_tensor = torch.from_numpy(X_test_scaled).float().to(device)
    y_test_tensor = torch.from_numpy(y_test.to_numpy()).long().to(device)

    return X_train_tensor, X_test_tensor, y_train_tensor, y_test_tensor
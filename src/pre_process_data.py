import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils import resample


# This path is relative to my own PC. Make sure you replace it with yours.
dataset_root = r"D:\datasets\3w-dataset\afrniomelo\3w-dataset\versions\3\2.0.0"

df_list = []
rows_per_file = 500  

for folder in os.listdir(dataset_root):
    folder_path = os.path.join(dataset_root, folder)
    if os.path.isdir(folder_path):
        parquet_files = [f for f in os.listdir(folder_path) if f.endswith(".parquet")]
        for file in parquet_files:
            file_path = os.path.join(folder_path, file)
            try:
                df_chunk = pd.read_parquet(file_path)
                df_list.append(df_chunk.sample(n=min(rows_per_file, len(df_chunk)), random_state=42))
            except Exception as e:
                print(f"Skipping corrupted file: {file_path} ({e})")

df = pd.concat(df_list, ignore_index=True)

cols_to_drop = ['class', 'P-JUS-BS', 'P-MON-CKGL', 'P-MON-SDV-P', 'PT-P', 'QBS']
df = df.drop(columns=cols_to_drop, errors="ignore")

X = df.drop(columns=['state'])
y = df['state']
X = X.fillna(X.median())

df['state'] = y
df_majority = df[df['state'] == 0]
df_minority = df[df['state'] != 0]

df_majority_downsampled = resample(
    df_majority, replace=False, n_samples=len(df_minority), random_state=42
)

df_balanced = pd.concat([df_majority_downsampled, df_minority])
df_sample = df_balanced.sample(n=min(5000, len(df_balanced)), random_state=42)

X_balanced = df_sample.drop(columns=['state'])
y_balanced = df_sample['state']

X_train, X_test, y_train, y_test = train_test_split(
    X_balanced, y_balanced, test_size=0.2, random_state=42, stratify=y_balanced
)

state_map = {
    0: 'Normal',
    1: 'Abrupt Increase of BSW',
    2: 'Spurious Closure of DHSV',
    3: 'Severe Slugging',
    4: 'Flow Instability',
    5: 'Rapid Productivity Loss',
    6: 'Quick Restriction in PCK',
    7: 'Scaling in PCK',
    8: 'Hydrate in Production Line'
}


__all__ = ["X_train", "X_test", "y_train", "y_test"]

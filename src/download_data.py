import os
import kagglehub

dataset_slug = "afrniomelo/3w-dataset"
dataset_dir = os.path.join("data", "3w-dataset")

if not os.path.exists(dataset_dir):
    print("Dataset not found locally. Downloading...")
    path = kagglehub.dataset_download(dataset_slug, path=dataset_dir)
else:
    print(f"Using existing dataset at {dataset_dir}")
    path = dataset_dir

import os
import shutil
import random
from tqdm import tqdm

def split_dataset(source_dir, train_dir, val_dir, test_dir, split_ratio=(0.8, 0.1, 0.1)):
    """
    Splits the dataset into train, val, and test sets.
    
    Args:
        source_dir (str): Path to the original dataset with class subdirectories.
        train_dir (str): Path to save the training set.
        val_dir (str): Path to save the validation set.
        test_dir (str): Path to save the test set.
        split_ratio (tuple): Ratios for (train, val, test).
    """
    classes = [d for d in os.listdir(source_dir) if os.path.isdir(os.path.join(source_dir, d))]
    
    for cls in classes:
        print(f"Processing class: {cls}")
        cls_path = os.path.join(source_dir, cls)
        images = os.listdir(cls_path)
        random.shuffle(images)
        
        n_total = len(images)
        n_train = int(n_total * split_ratio[0])
        n_val = int(n_total * split_ratio[1])
        
        train_images = images[:n_train]
        val_images = images[n_train:n_train + n_val]
        test_images = images[n_train + n_val:]
        
        for img_list, target_dir in zip([train_images, val_images, test_images], [train_dir, val_dir, test_dir]):
            os.makedirs(os.path.join(target_dir, cls), exist_ok=True)
            for img in tqdm(img_list, desc=f"Copying to {os.path.basename(target_dir)}"):
                shutil.copy2(os.path.join(cls_path, img), os.path.join(target_dir, cls, img))

if __name__ == "__main__":
    SOURCE = "Dataset"
    TRAIN = "data/train"
    VAL = "data/val"
    TEST = "data/test"
    
    # Set seed for reproducibility
    random.seed(42)
    
    # Remove existing data split if any to avoid mixing
    if os.path.exists("data"):
        print("Cleaning up existing 'data' directory...")
        shutil.rmtree("data")
        
    split_dataset(SOURCE, TRAIN, VAL, TEST)
    print("Dataset split complete!")

import glob
import os
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

class BreastCancerDataset(Dataset):
    def __init__(self, root, mode, split=0.95, magnification=None):
        if mode not in {"train", "valid"}:
            raise ValueError("Mode must be either 'train' or 'valid'")
            
        self.positives = []
        self.negatives = []
        
        # Resolve path
        if not os.path.exists(root):
            # If the path doesn't exist, we will handle it gracefully for dry runs
            print(f"Warning: Dataset path '{root}' does not exist.")
            return

        # Find all image files recursively
        all_images = []
        for r, d, files in os.walk(root):
            for file in files:
                if file.lower().endswith((".png", ".jpg", ".jpeg")):
                    all_images.append(os.path.join(r, file))

        # Group images by patient to ensure clean patient-wise split (avoiding data leakage)
        # BreaKHis path contains subfolders and patient names like SOB_B_A-14-22545
        # Kaggle path is raw/<patient_id>/<0_or_1>/<image_name>.png
        patient_images = {} # patient_id -> list of (path, label, magnification)
        
        for path in all_images:
            normalized_path = path.replace("\\", "/")
            parts = normalized_path.split("/")
            
            # Determine class label (1.0 = positive/IDC/malignant, 0.0 = negative/benign)
            label = 0.0
            if "1.png" in parts[-1] or "/1/" in normalized_path.lower() or "malignant" in normalized_path.lower():
                label = 1.0
            
            # Identify magnification (specifically for BreaKHis e.g., 40X, 100X, 200X, 400X)
            img_mag = None
            for mag_opt in ["40X", "100X", "200X", "400X"]:
                if f"/{mag_opt}/" in f"/{normalized_path}/" or mag_opt.lower() in normalized_path.lower():
                    img_mag = mag_opt
                    break
            
            # Apply magnification filter if requested
            if magnification and img_mag and img_mag.lower() != magnification.lower():
                continue
                
            # Extract patient ID from path
            patient_id = "unknown"
            # Look for BreaKHis prefix
            for part in parts:
                if part.startswith("SOB_"):
                    patient_id = part
                    break
            if patient_id == "unknown":
                # Check for Kaggle structure: .../root/patient_id/...
                root_part = root.replace("\\", "/").split("/")[-1]
                if root_part in parts:
                    root_idx = parts.index(root_part)
                    if root_idx + 1 < len(parts):
                        patient_id = parts[root_idx + 1]
                else:
                    # Fallback to the grandparent directory name
                    if len(parts) >= 3:
                        patient_id = parts[-3]
                        
            if patient_id not in patient_images:
                patient_images[patient_id] = []
            patient_images[patient_id].append((path, label))
            
        # Perform patient-wise train/validation split
        patient_ids = sorted(list(patient_images.keys()))
        split_idx = int(split * len(patient_ids))
        
        selected_patients = patient_ids[:split_idx] if mode == "train" else patient_ids[split_idx:]
        
        for pid in selected_patients:
            for path, label in patient_images[pid]:
                if label == 1.0:
                    self.positives.append(path)
                else:
                    self.negatives.append(path)
                    
        # Apply data augmentations during training
        self.transforms = None
        if mode == "train":
            self.transforms = transforms.Compose(
                [transforms.RandomVerticalFlip(), transforms.RandomHorizontalFlip()]
            )
            
    @property
    def pos_weight(self):
        if len(self.positives) == 0:
            return 1.0
        return len(self.negatives) / len(self.positives)

    def __len__(self):
        return len(self.positives) + len(self.negatives)

    def __getitem__(self, i):
        if i < len(self.positives):
            label = 1.0
            image_path = self.positives[i]
        else:
            label = 0.0
            image_path = self.negatives[i - len(self.positives)]
            
        image = Image.open(image_path).convert("RGB")
        if self.transforms is not None:
            image = self.transforms(image)
        return image, label

def collate_fn(batch):
    """custom collate_fn to support PIL batch"""
    inputs = [item[0] for item in batch]
    labels = torch.tensor([item[1] for item in batch])
    return inputs, labels

def make_loaders(config):
    train_dataset = BreastCancerDataset(
        config.data_path, "train", config.split, magnification=getattr(config, "magnification", None)
    )
    valid_dataset = BreastCancerDataset(
        config.data_path, "valid", config.split, magnification=getattr(config, "magnification", None)
    )
    
    # Check if dataset is empty (e.g. during dry run or if files are not downloaded yet)
    if len(train_dataset) == 0:
        print("Warning: Training dataset is empty. Data loaders will return empty batches.")
        
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
        shuffle=True,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
        shuffle=False,
    )
    return train_loader, valid_loader

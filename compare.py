import os
import shutil
import numpy as np
import torch
import tensorflow as tf
from PIL import Image
from torch import nn

from config import Config
from data import make_loaders
from models import get_model_with_preprocessor
from tensorflow_models import TensorFlowBreastCancerPipeline
from utils import count_parameters

# Setup dummy dataset paths
DUMMY_DIR = "dummy_dataset"

def generate_dummy_dataset():
    """Generates a dummy multi-magnification dataset mimicking BreaKHis/Kaggle layouts."""
    print("Generating synthetic multi-magnification histopathology dataset...")
    if os.path.exists(DUMMY_DIR):
        shutil.rmtree(DUMMY_DIR)
        
    os.makedirs(DUMMY_DIR, exist_ok=True)
    
    # 1. Generate Kaggle structure: dummy_dataset/patient_<id>/<0_or_1>/*.png
    # Let's create 4 patients for Kaggle style
    for p_id in ["10253", "10254", "10255", "10256"]:
        for label in ["0", "1"]:
            dir_path = os.path.join(DUMMY_DIR, p_id, label)
            os.makedirs(dir_path, exist_ok=True)
            for i in range(3):
                img_path = os.path.join(dir_path, f"{p_id}_idx5_x50_y50_class{label}.png")
                # Create a 50x50 dummy image
                color = "green" if label == "0" else "red"
                Image.new("RGB", (50, 50), color=color).save(img_path)

    # 2. Generate BreaKHis structure: dummy_dataset/<benign/malignant>/SOB/<subclass>/<patient_id>/<magnification>/*.png
    # Let's create 2 benign and 2 malignant patients with magnification folders
    subfolders = [
        ("benign", "fibroadenoma", "SOB_B_F-14-21933", ["40X", "100X"]),
        ("malignant", "ductal_carcinoma", "SOB_M_MC-14-19979", ["200X", "400X"])
    ]
    for tumor_type, subclass, patient_id, magnifications in subfolders:
        for mag in magnifications:
            dir_path = os.path.join(DUMMY_DIR, tumor_type, "SOB", subclass, patient_id, mag)
            os.makedirs(dir_path, exist_ok=True)
            for i in range(2):
                img_path = os.path.join(dir_path, f"{patient_id}_{mag}_{i}.png")
                color = "blue" if tumor_type == "benign" else "magenta"
                Image.new("RGB", (224, 224), color=color).save(img_path)
                
    print(f"Synthetic dataset generated successfully at: {DUMMY_DIR}")

def test_pytorch_pipeline():
    """Tests PyTorch models (ResNet, ViT, Swin, CaiT) on synthetic data."""
    print("\n==================================================")
    print("Testing PyTorch Training Pipeline & Models")
    print("==================================================")
    
    # We will test ResNet-50, Swin, and ViT
    model_options = [
        ("ResNet-50 (CNN)", "microsoft/resnet-50"),
        ("Swin Transformer", "microsoft/swin-base-patch4-window7-224-in22k"),
        ("Vision Transformer (ViT)", "google/vit-base-patch16-224-in21k"),
        ("CaiT (Class-Attention)", "cait")
    ]
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Configure and create loaders
    config = Config(
        name="dry_run_pytorch",
        device=device,
        data_path=DUMMY_DIR,
        epochs=1,
        batch_size=2,
        num_workers=0
    )
    
    train_loader, valid_loader = make_loaders(config)
    print(f"Train batches: {len(train_loader)}, Validation batches: {len(valid_loader)}")
    
    # Get a single batch of data
    inputs, labels = next(iter(train_loader))
    labels = labels.to(device)
    
    comparison_results = []
    
    for name, model_id in model_options:
        print(f"\nTesting PyTorch Model: {name} ({model_id})")
        try:
            model, preprocessor = get_model_with_preprocessor(model_id, device=device)
            print(f"  Successfully loaded model. Parameters: {count_parameters(model):,}")
            
            # Preprocess inputs
            preprocessed_inputs = preprocessor(inputs, return_tensors="pt").to(device)
            
            # Forward pass
            outputs = model(**preprocessed_inputs)
            logits = outputs.logits.squeeze()
            
            # Loss calculation
            loss = nn.BCEWithLogitsLoss()(logits, labels.float())
            print(f"  Forward pass successful. Logits shape: {logits.shape}, Loss: {loss.item():.4f}")
            
            # Backward pass
            loss.backward()
            print("  Backward pass successful.")
            
            comparison_results.append({
                "Architecture": name,
                "Parameters": count_parameters(model),
                "Framework": "PyTorch",
                "Status": "Passed"
            })
        except Exception as e:
            print(f"  [ERROR] Failed to run PyTorch model {name}: {e}")
            comparison_results.append({
                "Architecture": name,
                "Parameters": "N/A",
                "Framework": "PyTorch",
                "Status": f"Failed: {e}"
            })
            
    return comparison_results

def test_tensorflow_pipeline():
    """Tests TensorFlow models (ResNet, ViT, Swin) on synthetic data."""
    print("\n==================================================")
    print("Testing TensorFlow Training Pipeline & Models")
    print("==================================================")
    
    model_options = [
        ("ResNet-50 (CNN)", "resnet"),
        ("Vision Transformer (ViT)", "vit"),
        ("Swin Transformer", "swin")
    ]
    
    pipeline = TensorFlowBreastCancerPipeline(data_path=DUMMY_DIR, batch_size=2)
    train_ds = pipeline.make_tf_dataset("train")
    
    comparison_results = []
    
    for name, model_id in model_options:
        print(f"\nTesting TensorFlow Model: {name} ({model_id})")
        try:
            model = pipeline.get_model(model_id)
            
            # Get a single batch
            images, labels = next(iter(train_ds))
            
            # Run inference
            outputs = model(images)
            logits = tf.squeeze(outputs)
                
            loss_fn = tf.keras.losses.BinaryCrossentropy(from_logits=True)
            loss = loss_fn(labels, logits)
            
            print(f"  Forward pass successful. Logits shape: {logits.shape}, Loss: {loss.numpy():.4f}")
            
            # Print parameter count estimation
            # Keras summary handles counting parameters
            param_count = model.count_params()
            print(f"  Successfully loaded model. Parameters: {param_count:,}")
            
            comparison_results.append({
                "Architecture": name,
                "Parameters": param_count,
                "Framework": "TensorFlow",
                "Status": "Passed"
            })
        except Exception as e:
            print(f"  [ERROR] Failed to run TensorFlow model {name}: {e}")
            comparison_results.append({
                "Architecture": name,
                "Parameters": "N/A",
                "Framework": "TensorFlow",
                "Status": f"Failed: {e}"
            })
            
    return comparison_results

def print_summary(pt_results, tf_results):
    """Prints a beautiful markdown-friendly summary table of the dry-run results."""
    print("\n==================================================")
    print("ARCHITECTURAL COMPARISON & VERIFICATION SUMMARY")
    print("==================================================")
    
    print("\n| Framework | Architecture | Parameters | Dry-Run Status |")
    print("|---|---|---|---|")
    
    for res in pt_results:
        params_str = f"{res['Parameters']:,}" if isinstance(res['Parameters'], int) else res['Parameters']
        print(f"| {res['Framework']} | {res['Architecture']} | {params_str} | {res['Status']} |")
        
    for res in tf_results:
        params_str = f"{res['Parameters']:,}" if isinstance(res['Parameters'], int) else res['Parameters']
        print(f"| {res['Framework']} | {res['Architecture']} | {params_str} | {res['Status']} |")

def cleanup():
    """Cleans up the synthetic dataset folder."""
    if os.path.exists(DUMMY_DIR):
        shutil.rmtree(DUMMY_DIR)
        print(f"\nCleaned up synthetic dataset directory: {DUMMY_DIR}")

def main():
    generate_dummy_dataset()
    
    pt_results, tf_results = [], []
    try:
        pt_results = test_pytorch_pipeline()
        tf_results = test_tensorflow_pipeline()
    finally:
        cleanup()
        
    print_summary(pt_results, tf_results)

if __name__ == "__main__":
    main()

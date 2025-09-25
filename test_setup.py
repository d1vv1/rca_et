"""
Test script to verify the Reading Comprehension Assessment via Eye-Tracking (RCA-ET) setup and basic functionality.
"""

import sys
import os
sys.path.append('src')

import torch
import numpy as np
from data_processing import PoTeCDataProcessor
from dataset import create_data_loaders
from models import create_model, count_parameters
from training import Trainer

def test_data_processing():
    """Test data processing pipeline."""
    print("Testing data processing...")
    
    data_dir = "data/reading_measures_merged"
    processor = PoTeCDataProcessor(data_dir)
    
    # Test loading a few files
    file_paths = processor.get_all_file_paths()[:5]  # Test with first 5 files
    print(f"Found {len(file_paths)} files to test")
    
    processed_data = []
    for file_path in file_paths:
        features = processor.extract_features_from_file(file_path)
        if features is not None:
            processed_data.append(features)
    
    print(f"Successfully processed {len(processed_data)} files")
    
    if processed_data:
        # Test normalization
        processed_data = processor.normalize_eye_gaze_features(processed_data)
        stats = processor.get_data_statistics(processed_data)
        print(f"Data statistics: {stats}")
        
        return processed_data
    
    return []

def test_dataset():
    """Test dataset creation and data loading."""
    print("\nTesting dataset creation...")
    
    # Get some test data
    processed_data = test_data_processing()
    if not processed_data:
        print("No data available for testing")
        return None, None, None
    
    # Create data loaders with small batch size
    train_loader, val_loader, test_loader = create_data_loaders(
        processed_data,
        batch_size=2,
        train_ratio=0.6,
        val_ratio=0.2,
        test_ratio=0.2,
        use_eye_gaze=True
    )
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    # Test a batch
    for batch in train_loader:
        print(f"Batch input_ids shape: {batch['input_ids'].shape}")
        print(f"Batch attention_mask shape: {batch['attention_mask'].shape}")
        print(f"Batch labels shape: {batch['labels'].shape}")
        if 'eye_gaze_features' in batch:
            print(f"Batch eye_gaze_features shape: {batch['eye_gaze_features'].shape}")
        break
    
    return train_loader, val_loader, test_loader

def test_models():
    """Test model creation and forward pass."""
    print("\nTesting model creation...")
    
    # Test multi-modal model
    multimodal_model = create_model("multimodal")
    print(f"Multi-modal model parameters: {count_parameters(multimodal_model):,}")
    
    # Test text-only model
    text_model = create_model("text_only")
    print(f"Text-only model parameters: {count_parameters(text_model):,}")
    
    # Test forward pass
    batch_size = 2
    seq_length = 10
    gaze_features = 5
    
    input_ids = torch.randint(0, 1000, (batch_size, seq_length))
    attention_mask = torch.ones(batch_size, seq_length)
    eye_gaze = torch.randn(batch_size, seq_length, gaze_features)
    
    # Test multi-modal forward pass
    with torch.no_grad():
        logits = multimodal_model(input_ids, attention_mask, eye_gaze)
        print(f"Multi-modal output shape: {logits.shape}")
    
    # Test text-only forward pass
    with torch.no_grad():
        logits = text_model(input_ids, attention_mask)
        print(f"Text-only output shape: {logits.shape}")
    
    return multimodal_model, text_model

def test_training():
    """Test training setup (without actual training)."""
    print("\nTesting training setup...")
    
    # Get data loaders
    train_loader, val_loader, test_loader = test_dataset()
    if train_loader is None:
        print("Cannot test training without data")
        return
    
    # Create model
    model = create_model("multimodal")
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device="cpu"
    )
    
    print("Trainer created successfully")
    
    # Test one training step
    model.train()
    for batch in train_loader:
        input_ids = batch['input_ids']
        attention_mask = batch['attention_mask']
        labels = batch['labels']
        eye_gaze = batch['eye_gaze_features']
        
        # Forward pass
        logits = model(input_ids, attention_mask, eye_gaze)
        loss = trainer.criterion(logits, labels)
        
        print(f"Training step successful - Loss: {loss.item():.4f}")
        break

def main():
    """Run all tests."""
    print("=" * 50)
    print("READING COMPREHENSION ASSESSMENT VIA EYE-TRACKING (RCA-ET) - SETUP TEST")
    print("=" * 50)
    
    try:
        # Test data processing
        test_data_processing()
        
        # Test dataset
        test_dataset()
        
        # Test models
        test_models()
        
        # Test training setup
        test_training()
        
        print("\n" + "=" * 50)
        print("ALL TESTS PASSED! Setup is working correctly.")
        print("=" * 50)
        
    except Exception as e:
        print(f"\nTest failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

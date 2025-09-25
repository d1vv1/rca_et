"""
PyTorch Dataset class for Reading Comprehension Assessment via Eye-Tracking (RCA-ET).
Handles text and eye-gaze data for training and evaluation.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import List, Dict, Tuple, Optional
from transformers import AutoTokenizer
import logging

logger = logging.getLogger(__name__)


class RCAETDataset(Dataset):
    """
    PyTorch Dataset for Reading Comprehension Assessment via Eye-Tracking.
    
    Each sample contains:
    - Text sequence (for BERT encoding)
    - Eye-gaze features (normalized numerical features)
    - Comprehension label (0 or 1)
    """
    
    def __init__(
        self, 
        data: List[Dict], 
        tokenizer_name: str = "bert-base-german-cased",
        max_length: int = 512,
        use_eye_gaze: bool = True
    ):
        """
        Initialize the dataset.
        
        Args:
            data: List of processed data dictionaries
            tokenizer_name: Name of the pre-trained tokenizer
            max_length: Maximum sequence length for tokenization
            use_eye_gaze: Whether to include eye-gaze features
        """
        self.data = data
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_length = max_length
        self.use_eye_gaze = use_eye_gaze
        
        # Filter out samples with invalid comprehension scores
        self.data = [sample for sample in self.data 
                    if not np.isnan(sample['comprehension_score'])]
        
        logger.info(f"Dataset initialized with {len(self.data)} valid samples")
        logger.info(f"Using eye-gaze features: {self.use_eye_gaze}")
        
    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single sample from the dataset.
        
        Args:
            idx: Index of the sample
            
        Returns:
            Dictionary containing:
            - input_ids: Tokenized text
            - attention_mask: Attention mask for BERT
            - eye_gaze_features: Eye-gaze metrics (if use_eye_gaze=True)
            - label: Comprehension label
        """
        sample = self.data[idx]

        # Find any non-string entries
        for i, t in enumerate(sample['text']):
            if not isinstance(t, str):
                print(f"Dataset index {idx}: non-string token at position {i}: {t!r} (type {type(t)})")
        
        # Tokenize text
        text = " ".join(sample['text'])
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        # Prepare output
        output = {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'label': torch.tensor(sample['label'], dtype=torch.long)
        }
        
        # Add eye-gaze features if requested
        if self.use_eye_gaze:
            eye_gaze = torch.tensor(
                sample['eye_gaze_features'], 
                dtype=torch.float32
            )
            output['eye_gaze_features'] = eye_gaze
        
        return output
    
    def get_class_weights(self) -> torch.Tensor:
        """
        Calculate class weights for handling class imbalance.
        
        Returns:
            Tensor with class weights
        """
        labels = [sample['label'] for sample in self.data]
        class_counts = np.bincount(labels)
        total_samples = len(labels)
        
        # Calculate weights (inverse frequency)
        weights = total_samples / (len(class_counts) * class_counts)
        
        logger.info(f"Class distribution: {class_counts}")
        logger.info(f"Class weights: {weights}")
        
        return torch.tensor(weights, dtype=torch.float32)


def create_data_loaders(
    data: List[Dict],
    tokenizer_name: str = "bert-base-german-cased",
    max_length: int = 512,
    batch_size: int = 16,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    use_eye_gaze: bool = True,
    random_seed: int = 42
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test data loaders.
    
    Args:
        data: List of processed data dictionaries
        tokenizer_name: Name of the pre-trained tokenizer
        max_length: Maximum sequence length for tokenization
        batch_size: Batch size for data loaders
        train_ratio: Ratio of data for training
        val_ratio: Ratio of data for validation
        test_ratio: Ratio of data for testing
        use_eye_gaze: Whether to include eye-gaze features
        random_seed: Random seed for reproducibility
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    # Set random seed for reproducibility
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    
    # Shuffle data
    indices = np.random.permutation(len(data))
    data = [data[i] for i in indices]
    
    # Split data
    train_size = int(len(data) * train_ratio)
    val_size = int(len(data) * val_ratio)
    
    train_data = data[:train_size]
    val_data = data[train_size:train_size + val_size]
    test_data = data[train_size + val_size:]
    
    logger.info(f"Data split - Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_data)}")
    
    # Create datasets
    train_dataset = RCAETDataset(
        train_data, tokenizer_name, max_length, use_eye_gaze
    )
    val_dataset = RCAETDataset(
        val_data, tokenizer_name, max_length, use_eye_gaze
    )
    test_dataset = RCAETDataset(
        test_data, tokenizer_name, max_length, use_eye_gaze
    )
    
    # Create data loaders with custom collate function
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=0,  # Set to 0 for compatibility
        collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn
    )
    
    return train_loader, val_loader, test_loader


def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """
    Custom collate function for handling variable-length sequences.
    
    Args:
        batch: List of samples from the dataset
        
    Returns:
        Batched tensors
    """
    # Stack tensors
    input_ids = torch.stack([item['input_ids'] for item in batch])
    attention_mask = torch.stack([item['attention_mask'] for item in batch])
    labels = torch.stack([item['label'] for item in batch])
    
    output = {
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'labels': labels
    }
    
    # Handle eye-gaze features if present
    if 'eye_gaze_features' in batch[0]:
        # Pad eye-gaze features to the same length
        max_length = max(item['eye_gaze_features'].shape[0] for item in batch)
        eye_gaze_list = []
        
        for item in batch:
            eye_gaze = item['eye_gaze_features']
            if eye_gaze.shape[0] < max_length:
                # Pad with zeros
                padding = torch.zeros(max_length - eye_gaze.shape[0], eye_gaze.shape[1])
                eye_gaze = torch.cat([eye_gaze, padding], dim=0)
            eye_gaze_list.append(eye_gaze)
        
        output['eye_gaze_features'] = torch.stack(eye_gaze_list)
    
    return output


def main():
    """Example usage of the dataset."""
    from data_processing import PoTeCDataProcessor
    
    # Load and process data
    data_dir = "/Users/divyanshu/Projects/rca_et/data/reading_measures_merged"
    processor = PoTeCDataProcessor(data_dir)
    features_list = processor.process_all_files()
    features_list = processor.normalize_eye_gaze_features(features_list)
    
    # Create data loaders
    train_loader, val_loader, test_loader = create_data_loaders(
        features_list,
        batch_size=4,
        use_eye_gaze=True
    )
    
    # Test the dataset
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    # Get a sample batch
    for batch in train_loader:
        print(f"Batch input_ids shape: {batch['input_ids'].shape}")
        print(f"Batch attention_mask shape: {batch['attention_mask'].shape}")
        print(f"Batch labels shape: {batch['labels'].shape}")
        if 'eye_gaze_features' in batch:
            print(f"Batch eye_gaze_features shape: {batch['eye_gaze_features'].shape}")
        break


if __name__ == "__main__":
    main()

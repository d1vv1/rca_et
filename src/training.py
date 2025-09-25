"""
Training and evaluation module for Reading Comprehension Assessment via Eye-Tracking (RCA-ET).
Includes training loops, evaluation metrics, and model comparison utilities.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from typing import Dict, List, Tuple, Optional
import logging
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger(__name__)


class Trainer:
    """
    Trainer class for Reading Comprehension Assessment via Eye-Tracking models.
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader,
        device: str = "cpu",
        learning_rate: float = 2e-5,
        weight_decay: float = 0.01,
        class_weights: Optional[torch.Tensor] = None
    ):
        """
        Initialize the trainer.
        
        Args:
            model: PyTorch model to train
            train_loader: Training data loader
            val_loader: Validation data loader
            test_loader: Test data loader
            device: Device to use for training
            learning_rate: Learning rate for optimizer
            weight_decay: Weight decay for optimizer
            class_weights: Class weights for handling imbalance
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.device = device
        
        # Loss function with class weights
        if class_weights is not None:
            class_weights = class_weights.to(device)
        self.criterion = nn.CrossEntropyLoss(weight=class_weights)
        
        # Optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=3
        )
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        self.best_val_loss = float('inf')
        self.best_model_state = None
        
    def train_epoch(self) -> Tuple[float, float]:
        """
        Train the model for one epoch.
        
        Returns:
            Tuple of (average_loss, accuracy)
        """
        self.model.train()
        total_loss = 0
        all_predictions = []
        all_labels = []
        
        progress_bar = tqdm(self.train_loader, desc="Training")
        
        for batch in progress_bar:
            # Move batch to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            if 'eye_gaze_features' in batch:
                eye_gaze = batch['eye_gaze_features'].to(self.device)
                logits = self.model(input_ids, attention_mask, eye_gaze)
            else:
                logits = self.model(input_ids, attention_mask)
            
            # Calculate loss
            loss = self.criterion(logits, labels)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            # Update parameters
            self.optimizer.step()
            
            # Statistics
            total_loss += loss.item()
            predictions = torch.argmax(logits, dim=1)
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            # Update progress bar
            progress_bar.set_postfix({'loss': loss.item()})
        
        # Calculate metrics
        avg_loss = total_loss / len(self.train_loader)
        accuracy = accuracy_score(all_labels, all_predictions)
        
        return avg_loss, accuracy
    
    def validate(self) -> Tuple[float, float, Dict]:
        """
        Validate the model.
        
        Returns:
            Tuple of (average_loss, accuracy, metrics_dict)
        """
        self.model.eval()
        total_loss = 0
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation"):
                # Move batch to device
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                # Forward pass
                if 'eye_gaze_features' in batch:
                    eye_gaze = batch['eye_gaze_features'].to(self.device)
                    logits = self.model(input_ids, attention_mask, eye_gaze)
                else:
                    logits = self.model(input_ids, attention_mask)
                
                # Calculate loss
                loss = self.criterion(logits, labels)
                total_loss += loss.item()
                
                # Predictions
                predictions = torch.argmax(logits, dim=1)
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # Calculate metrics
        avg_loss = total_loss / len(self.val_loader)
        accuracy = accuracy_score(all_labels, all_predictions)
        
        # Additional metrics
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels, all_predictions, average='weighted'
        )
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'confusion_matrix': confusion_matrix(all_labels, all_predictions)
        }
        
        return avg_loss, accuracy, metrics
    
    def train(self, num_epochs: int = 10, patience: int = 5) -> Dict:
        """
        Train the model for multiple epochs.
        
        Args:
            num_epochs: Number of epochs to train
            patience: Number of epochs to wait for improvement
            
        Returns:
            Training history dictionary
        """
        logger.info(f"Starting training for {num_epochs} epochs")
        
        epochs_without_improvement = 0
        
        for epoch in range(num_epochs):
            logger.info(f"Epoch {epoch + 1}/{num_epochs}")
            
            # Train
            train_loss, train_acc = self.train_epoch()
            
            # Validate
            val_loss, val_acc, val_metrics = self.validate()
            
            # Update learning rate
            self.scheduler.step(val_loss)
            
            # Store history
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accuracies.append(train_acc)
            self.val_accuracies.append(val_acc)
            
            # Log metrics
            logger.info(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            logger.info(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            logger.info(f"Val F1: {val_metrics['f1']:.4f}")
            
            # Save best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_model_state = self.model.state_dict().copy()
                epochs_without_improvement = 0
                logger.info("New best model saved!")
            else:
                epochs_without_improvement += 1
            
            # Early stopping
            if epochs_without_improvement >= patience:
                logger.info(f"Early stopping after {epoch + 1} epochs")
                break
        
        # Load best model
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
            logger.info("Loaded best model for evaluation")
        
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_accuracies': self.train_accuracies,
            'val_accuracies': self.val_accuracies
        }
    
    def evaluate(self) -> Dict:
        """
        Evaluate the model on the test set.
        
        Returns:
            Dictionary with evaluation metrics
        """
        logger.info("Evaluating on test set")
        
        self.model.eval()
        all_predictions = []
        all_labels = []
        all_probabilities = []
        
        with torch.no_grad():
            for batch in tqdm(self.test_loader, desc="Testing"):
                # Move batch to device
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                # Forward pass
                if 'eye_gaze_features' in batch:
                    eye_gaze = batch['eye_gaze_features'].to(self.device)
                    logits = self.model(input_ids, attention_mask, eye_gaze)
                else:
                    logits = self.model(input_ids, attention_mask)
                
                # Predictions
                probabilities = torch.softmax(logits, dim=1)
                predictions = torch.argmax(logits, dim=1)
                
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
        
        # Calculate metrics
        accuracy = accuracy_score(all_labels, all_predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels, all_predictions, average='weighted'
        )
        
        # Per-class metrics
        precision_per_class, recall_per_class, f1_per_class, _ = precision_recall_fscore_support(
            all_labels, all_predictions, average=None
        )
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'precision_per_class': precision_per_class,
            'recall_per_class': recall_per_class,
            'f1_per_class': f1_per_class,
            'confusion_matrix': confusion_matrix(all_labels, all_predictions),
            'predictions': all_predictions,
            'labels': all_labels,
            'probabilities': all_probabilities
        }
        
        logger.info(f"Test Accuracy: {accuracy:.4f}")
        logger.info(f"Test F1: {f1:.4f}")
        
        return metrics
    
    def plot_training_history(self, save_path: Optional[str] = None):
        """
        Plot training history.
        
        Args:
            save_path: Path to save the plot
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Loss plot
        ax1.plot(self.train_losses, label='Train Loss')
        ax1.plot(self.val_losses, label='Validation Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Accuracy plot
        ax2.plot(self.train_accuracies, label='Train Accuracy')
        ax2.plot(self.val_accuracies, label='Validation Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.set_title('Training and Validation Accuracy')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()


def compare_models(
    multimodal_results: Dict,
    text_only_results: Dict,
    save_path: Optional[str] = None
) -> Dict:
    """
    Compare multi-modal and text-only model results.
    
    Args:
        multimodal_results: Results from multi-modal model
        text_only_results: Results from text-only model
        save_path: Path to save comparison plot
        
    Returns:
        Comparison summary
    """
    comparison = {
        'multimodal': {
            'accuracy': multimodal_results['accuracy'],
            'f1': multimodal_results['f1'],
            'precision': multimodal_results['precision'],
            'recall': multimodal_results['recall']
        },
        'text_only': {
            'accuracy': text_only_results['accuracy'],
            'f1': text_only_results['f1'],
            'precision': text_only_results['precision'],
            'recall': text_only_results['recall']
        }
    }
    
    # Calculate improvements
    comparison['improvements'] = {
        'accuracy': multimodal_results['accuracy'] - text_only_results['accuracy'],
        'f1': multimodal_results['f1'] - text_only_results['f1'],
        'precision': multimodal_results['precision'] - text_only_results['precision'],
        'recall': multimodal_results['recall'] - text_only_results['recall']
    }
    
    # Print comparison
    print("Model Comparison:")
    print("=" * 50)
    print(f"{'Metric':<12} {'Multi-modal':<12} {'Text-only':<12} {'Improvement':<12}")
    print("-" * 50)
    
    for metric in ['accuracy', 'f1', 'precision', 'recall']:
        mm_val = comparison['multimodal'][metric]
        to_val = comparison['text_only'][metric]
        improvement = comparison['improvements'][metric]
        
        print(f"{metric.capitalize():<12} {mm_val:<12.4f} {to_val:<12.4f} {improvement:<12.4f}")
    
    # Plot comparison
    if save_path:
        fig, ax = plt.subplots(figsize=(10, 6))
        
        metrics = ['accuracy', 'f1', 'precision', 'recall']
        x = np.arange(len(metrics))
        width = 0.35
        
        multimodal_values = [comparison['multimodal'][m] for m in metrics]
        text_only_values = [comparison['text_only'][m] for m in metrics]
        
        ax.bar(x - width/2, multimodal_values, width, label='Multi-modal', alpha=0.8)
        ax.bar(x + width/2, text_only_values, width, label='Text-only', alpha=0.8)
        
        ax.set_xlabel('Metrics')
        ax.set_ylabel('Score')
        ax.set_title('Model Performance Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels([m.capitalize() for m in metrics])
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    return comparison


def main():
    """Example usage of the trainer."""
    from models import create_model
    from dataset import create_data_loaders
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
    
    # Train model
    history = trainer.train(num_epochs=2)
    
    # Evaluate model
    results = trainer.evaluate()
    
    print("Training completed!")
    print(f"Test Accuracy: {results['accuracy']:.4f}")
    print(f"Test F1: {results['f1']:.4f}")


if __name__ == "__main__":
    main()

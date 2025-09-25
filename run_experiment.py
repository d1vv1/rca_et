"""
Main experiment script for Reading Comprehension Assessment via Eye-Tracking (RCA-ET).
Runs the complete pipeline: data processing, model training, and evaluation.
"""

import os
import sys
import logging
import argparse
import json
from pathlib import Path
import torch
import numpy as np
from datetime import datetime

# Add src to path
sys.path.append('src')

from data_processing import PoTeCDataProcessor
from dataset import create_data_loaders
from models import create_model, count_parameters
from training import Trainer, compare_models

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('experiment.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def setup_experiment(args):
    """Set up experiment directory and configuration."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_dir = Path(f"experiments/exp_{timestamp}")
    experiment_dir.mkdir(parents=True, exist_ok=True)
    
    # Save configuration
    config = vars(args)
    config['timestamp'] = timestamp
    config['experiment_dir'] = str(experiment_dir)
    
    with open(experiment_dir / 'config.json', 'w') as f:
        json.dump(config, f, indent=2)
    
    logger.info(f"Experiment directory: {experiment_dir}")
    return experiment_dir, config


def load_and_process_data(data_dir, config):
    """Load and process the PoTeC dataset."""
    logger.info("Loading and processing data...")
    
    processor = PoTeCDataProcessor(data_dir)
    features_list = processor.process_all_files()
    
    # Get data statistics
    stats = processor.get_data_statistics(features_list)
    logger.info(f"Data statistics: {stats}")
    
    # Normalize eye-gaze features
    features_list = processor.normalize_eye_gaze_features(features_list)
    
    return features_list, stats


def train_model(model_type, features_list, config, experiment_dir):
    """Train a model and return results."""
    logger.info(f"Training {model_type} model...")
    
    # Create data loaders
    use_eye_gaze = (model_type == "multimodal")
    train_loader, val_loader, test_loader = create_data_loaders(
        features_list,
        tokenizer_name=config['tokenizer_name'],
        max_length=config['max_length'],
        batch_size=config['batch_size'],
        train_ratio=config['train_ratio'],
        val_ratio=config['val_ratio'],
        test_ratio=config['test_ratio'],
        use_eye_gaze=use_eye_gaze,
        random_seed=config['random_seed']
    )
    
    # Create model
    model = create_model(
        model_type=model_type,
        text_model_name=config['tokenizer_name'],
        gaze_input_dim=config['gaze_input_dim'],
        gaze_hidden_dims=config['gaze_hidden_dims'],
        fusion_hidden_dim=config['fusion_hidden_dim'],
        num_classes=config['num_classes'],
        freeze_bert=config['freeze_bert'],
        dropout_rate=config['dropout_rate']
    )
    
    logger.info(f"{model_type} model parameters: {count_parameters(model):,}")
    
    # Get class weights for handling imbalance
    train_dataset = train_loader.dataset
    class_weights = train_dataset.get_class_weights()
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=config['device'],
        learning_rate=config['learning_rate'],
        weight_decay=config['weight_decay'],
        class_weights=class_weights
    )
    
    # Train model
    history = trainer.train(
        num_epochs=config['num_epochs'],
        patience=config['patience']
    )
    
    # Evaluate model
    results = trainer.evaluate()
    
    # Save results
    results_file = experiment_dir / f"{model_type}_results.json"
    with open(results_file, 'w') as f:
        json.dump({
            'history': history,
            'test_results': results
        }, f, indent=2, default=str)
    
    # Plot training history
    plot_path = experiment_dir / f"{model_type}_training_history.png"
    trainer.plot_training_history(save_path=str(plot_path))
    
    return results, history


def main():
    """Main experiment function."""
    parser = argparse.ArgumentParser(description='Reading Comprehension Assessment via Eye-Tracking Experiment')
    
    # Data arguments
    parser.add_argument('--data_dir', type=str, 
                       default='data/reading_measures_merged',
                       help='Path to data directory')
    
    # Model arguments
    parser.add_argument('--tokenizer_name', type=str, 
                       default='bert-base-german-cased',
                       help='Pre-trained tokenizer name')
    parser.add_argument('--max_length', type=int, default=512,
                       help='Maximum sequence length')
    parser.add_argument('--gaze_input_dim', type=int, default=5,
                       help='Number of eye-gaze features')
    parser.add_argument('--gaze_hidden_dims', type=int, nargs='+', default=[64, 32],
                       help='Hidden dimensions for gaze encoder')
    parser.add_argument('--fusion_hidden_dim', type=int, default=128,
                       help='Hidden dimension for fusion layer')
    parser.add_argument('--num_classes', type=int, default=2,
                       help='Number of output classes')
    parser.add_argument('--freeze_bert', action='store_true',
                       help='Freeze BERT parameters')
    parser.add_argument('--dropout_rate', type=float, default=0.1,
                       help='Dropout rate')
    
    # Training arguments
    parser.add_argument('--batch_size', type=int, default=16,
                       help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=2e-5,
                       help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.01,
                       help='Weight decay')
    parser.add_argument('--num_epochs', type=int, default=10,
                       help='Number of training epochs')
    parser.add_argument('--patience', type=int, default=5,
                       help='Early stopping patience')
    
    # Data split arguments
    parser.add_argument('--train_ratio', type=float, default=0.7,
                       help='Training data ratio')
    parser.add_argument('--val_ratio', type=float, default=0.15,
                       help='Validation data ratio')
    parser.add_argument('--test_ratio', type=float, default=0.15,
                       help='Test data ratio')
    
    # Experiment arguments
    parser.add_argument('--random_seed', type=int, default=42,
                       help='Random seed for reproducibility')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (auto, cpu, cuda)')
    parser.add_argument('--skip_multimodal', action='store_true',
                       help='Skip multi-modal model training')
    parser.add_argument('--skip_text_only', action='store_true',
                       help='Skip text-only model training')
    
    args = parser.parse_args()
    
    # Set device
    if args.device == 'auto':
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f"Using device: {args.device}")
    
    # Set random seeds
    torch.manual_seed(args.random_seed)
    np.random.seed(args.random_seed)
    
    # Setup experiment
    experiment_dir, config = setup_experiment(args)
    
    try:
        # Load and process data
        features_list, data_stats = load_and_process_data(args.data_dir, config)
        
        # Save data statistics
        with open(experiment_dir / 'data_statistics.json', 'w') as f:
            json.dump(data_stats, f, indent=2, default=str)
        
        results = {}
        
        # Train multi-modal model
        if not args.skip_multimodal:
            logger.info("=" * 50)
            logger.info("TRAINING MULTI-MODAL MODEL")
            logger.info("=" * 50)
            
            multimodal_results, multimodal_history = train_model(
                "multimodal", features_list, config, experiment_dir
            )
            results['multimodal'] = multimodal_results
        
        # Train text-only baseline
        if not args.skip_text_only:
            logger.info("=" * 50)
            logger.info("TRAINING TEXT-ONLY BASELINE")
            logger.info("=" * 50)
            
            text_only_results, text_only_history = train_model(
                "text_only", features_list, config, experiment_dir
            )
            results['text_only'] = text_only_results
        
        # Compare models
        if not args.skip_multimodal and not args.skip_text_only:
            logger.info("=" * 50)
            logger.info("MODEL COMPARISON")
            logger.info("=" * 50)
            
            comparison = compare_models(
                results['multimodal'],
                results['text_only'],
                save_path=str(experiment_dir / 'model_comparison.png')
            )
            
            # Save comparison
            with open(experiment_dir / 'model_comparison.json', 'w') as f:
                json.dump(comparison, f, indent=2, default=str)
        
        # Save final results
        with open(experiment_dir / 'final_results.json', 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        logger.info("=" * 50)
        logger.info("EXPERIMENT COMPLETED SUCCESSFULLY")
        logger.info("=" * 50)
        logger.info(f"Results saved to: {experiment_dir}")
        
        # Print summary
        if 'multimodal' in results:
            logger.info(f"Multi-modal Test Accuracy: {results['multimodal']['accuracy']:.4f}")
            logger.info(f"Multi-modal Test F1: {results['multimodal']['f1']:.4f}")
        
        if 'text_only' in results:
            logger.info(f"Text-only Test Accuracy: {results['text_only']['accuracy']:.4f}")
            logger.info(f"Text-only Test F1: {results['text_only']['f1']:.4f}")
        
        if 'multimodal' in results and 'text_only' in results:
            improvement = results['multimodal']['accuracy'] - results['text_only']['accuracy']
            logger.info(f"Accuracy Improvement: {improvement:.4f}")
    
    except Exception as e:
        logger.error(f"Experiment failed: {e}")
        raise


if __name__ == "__main__":
    main()

"""
Multi-modal deep learning models for Reading Comprehension Assessment via Eye-Tracking (RCA-ET).
Includes both multi-modal and text-only baseline models.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoConfig
from typing import Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)


class TextEncoder(nn.Module):
    """
    Text encoder using pre-trained German BERT model.
    """
    
    def __init__(
        self, 
        model_name: str = "bert-base-german-cased",
        freeze_bert: bool = False,
        dropout_rate: float = 0.1
    ):
        """
        Initialize the text encoder.
        
        Args:
            model_name: Name of the pre-trained BERT model
            freeze_bert: Whether to freeze BERT parameters
            dropout_rate: Dropout rate for the output layer
        """
        super().__init__()
        
        self.bert = AutoModel.from_pretrained(model_name)
        self.config = AutoConfig.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout_rate)
        
        # Freeze BERT parameters if requested
        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False
            logger.info("BERT parameters frozen")
        
        # Output dimension
        self.output_dim = self.config.hidden_size
        
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the text encoder.
        
        Args:
            input_ids: Tokenized input text
            attention_mask: Attention mask for the input
            
        Returns:
            Text embeddings
        """
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        
        # Use [CLS] token representation
        pooled_output = outputs.pooler_output
        
        return self.dropout(pooled_output)


class GazeEncoder(nn.Module):
    """
    Eye-gaze encoder using feed-forward neural network.
    """
    
    def __init__(
        self, 
        input_dim: int = 5,  # FFD, FPRT, TFT, TFC, RRT
        hidden_dims: list = [64, 32],
        dropout_rate: float = 0.1
    ):
        """
        Initialize the gaze encoder.
        
        Args:
            input_dim: Number of eye-gaze features
            hidden_dims: List of hidden layer dimensions
            dropout_rate: Dropout rate
        """
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        
        # Build hidden layers
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            ])
            prev_dim = hidden_dim
        
        self.encoder = nn.Sequential(*layers)
        self.output_dim = hidden_dims[-1]
        
    def forward(self, eye_gaze_features: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the gaze encoder.
        
        Args:
            eye_gaze_features: Eye-gaze metrics tensor
            
        Returns:
            Gaze embeddings
        """
        # Handle variable-length sequences by using mean pooling
        if eye_gaze_features.dim() == 3:  # (batch_size, seq_len, features)
            # Mean pool over sequence length
            gaze_embeddings = torch.mean(eye_gaze_features, dim=1)
        else:  # (batch_size, features)
            gaze_embeddings = eye_gaze_features
            
        return self.encoder(gaze_embeddings)


class MultiModalClassifier(nn.Module):
    """
    Multi-modal classifier combining text and eye-gaze features.
    """
    
    def __init__(
        self,
        text_model_name: str = "bert-base-german-cased",
        gaze_input_dim: int = 5,
        gaze_hidden_dims: list = [64, 32],
        fusion_hidden_dim: int = 128,
        num_classes: int = 2,
        freeze_bert: bool = False,
        dropout_rate: float = 0.1
    ):
        """
        Initialize the multi-modal classifier.
        
        Args:
            text_model_name: Name of the pre-trained BERT model
            gaze_input_dim: Number of eye-gaze features
            gaze_hidden_dims: Hidden layer dimensions for gaze encoder
            fusion_hidden_dim: Hidden dimension for fusion layer
            num_classes: Number of output classes
            freeze_bert: Whether to freeze BERT parameters
            dropout_rate: Dropout rate
        """
        super().__init__()
        
        # Text encoder
        self.text_encoder = TextEncoder(
            model_name=text_model_name,
            freeze_bert=freeze_bert,
            dropout_rate=dropout_rate
        )
        
        # Gaze encoder
        self.gaze_encoder = GazeEncoder(
            input_dim=gaze_input_dim,
            hidden_dims=gaze_hidden_dims,
            dropout_rate=dropout_rate
        )
        
        # Fusion layer
        fusion_input_dim = self.text_encoder.output_dim + self.gaze_encoder.output_dim
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, fusion_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        # Classifier head
        self.classifier = nn.Linear(fusion_hidden_dim, num_classes)
        
        logger.info(f"Multi-modal model initialized:")
        logger.info(f"  Text encoder output dim: {self.text_encoder.output_dim}")
        logger.info(f"  Gaze encoder output dim: {self.gaze_encoder.output_dim}")
        logger.info(f"  Fusion input dim: {fusion_input_dim}")
        
    def forward(
        self, 
        input_ids: torch.Tensor, 
        attention_mask: torch.Tensor,
        eye_gaze_features: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass through the multi-modal classifier.
        
        Args:
            input_ids: Tokenized input text
            attention_mask: Attention mask for the input
            eye_gaze_features: Eye-gaze metrics
            
        Returns:
            Classification logits
        """
        # Encode text
        text_embeddings = self.text_encoder(input_ids, attention_mask)
        
        # Encode gaze
        gaze_embeddings = self.gaze_encoder(eye_gaze_features)
        
        # Fuse features
        fused_features = torch.cat([text_embeddings, gaze_embeddings], dim=1)
        fused_features = self.fusion(fused_features)
        
        # Classify
        logits = self.classifier(fused_features)
        
        return logits


class TextOnlyClassifier(nn.Module):
    """
    Text-only baseline classifier for comparison.
    """
    
    def __init__(
        self,
        text_model_name: str = "bert-base-german-cased",
        hidden_dim: int = 128,
        num_classes: int = 2,
        freeze_bert: bool = False,
        dropout_rate: float = 0.1
    ):
        """
        Initialize the text-only classifier.
        
        Args:
            text_model_name: Name of the pre-trained BERT model
            hidden_dim: Hidden dimension for the classifier
            num_classes: Number of output classes
            freeze_bert: Whether to freeze BERT parameters
            dropout_rate: Dropout rate
        """
        super().__init__()
        
        # Text encoder
        self.text_encoder = TextEncoder(
            model_name=text_model_name,
            freeze_bert=freeze_bert,
            dropout_rate=dropout_rate
        )
        
        # Classifier head
        self.classifier = nn.Sequential(
            nn.Linear(self.text_encoder.output_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, num_classes)
        )
        
        logger.info(f"Text-only model initialized:")
        logger.info(f"  Text encoder output dim: {self.text_encoder.output_dim}")
        
    def forward(
        self, 
        input_ids: torch.Tensor, 
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass through the text-only classifier.
        
        Args:
            input_ids: Tokenized input text
            attention_mask: Attention mask for the input
            
        Returns:
            Classification logits
        """
        # Encode text
        text_embeddings = self.text_encoder(input_ids, attention_mask)
        
        # Classify
        logits = self.classifier(text_embeddings)
        
        return logits


def create_model(
    model_type: str = "multimodal",
    **kwargs
) -> nn.Module:
    """
    Factory function to create models.
    
    Args:
        model_type: Type of model ("multimodal" or "text_only")
        **kwargs: Additional arguments for model initialization
        
    Returns:
        Initialized model
    """
    if model_type == "multimodal":
        return MultiModalClassifier(**kwargs)
    elif model_type == "text_only":
        return TextOnlyClassifier(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def count_parameters(model: nn.Module) -> int:
    """
    Count the number of trainable parameters in a model.
    
    Args:
        model: PyTorch model
        
    Returns:
        Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main():
    """Example usage of the models."""
    # Test multi-modal model
    print("Testing Multi-modal Model:")
    multimodal_model = create_model("multimodal")
    
    # Create dummy inputs
    batch_size = 2
    seq_length = 10
    gaze_features = 5
    
    input_ids = torch.randint(0, 1000, (batch_size, seq_length))
    attention_mask = torch.ones(batch_size, seq_length)
    eye_gaze = torch.randn(batch_size, seq_length, gaze_features)
    
    # Forward pass
    with torch.no_grad():
        logits = multimodal_model(input_ids, attention_mask, eye_gaze)
        print(f"Multi-modal output shape: {logits.shape}")
        print(f"Multi-modal parameters: {count_parameters(multimodal_model):,}")
    
    # Test text-only model
    print("\nTesting Text-only Model:")
    text_model = create_model("text_only")
    
    with torch.no_grad():
        logits = text_model(input_ids, attention_mask)
        print(f"Text-only output shape: {logits.shape}")
        print(f"Text-only parameters: {count_parameters(text_model):,}")


if __name__ == "__main__":
    main()

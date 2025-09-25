# Reading Comprehension Assessment via Eye-Tracking (RCA-ET)

> **Note**: This project is currently under work and is in active development.

A multi-modal deep learning framework that predicts a reader's comprehension level based on text and eye-gaze data from the PoTeC (German naturalistic eye-tracking-while-reading) corpus.

## Project Overview

This project implements a binary classification system that determines whether a reading session represents "high comprehension" (≥67% accuracy on comprehension questions) or "low comprehension" (<67% accuracy). The model combines:

1. **Text Encoder**: Pre-trained German BERT model (`bert-base-german-cased`) for linguistic features
2. **Gaze Encoder**: Feed-forward neural network for eye-gaze metrics (FFD, FPRT, TFT, TFC, RRT)
3. **Fusion Layer**: Combines text and gaze embeddings
4. **Classifier Head**: Final prediction layer

## Dataset

- **Source**: PoTeC (German naturalistic eye-tracking-while-reading corpus)
- **Format**: 900 TSV files, each representing one reading session
- **Features**: 
  - Text: Word sequences with linguistic annotations
  - Eye-gaze: 5 key metrics (FFD, FPRT, TFT, TFC, RRT)
  - Target: Mean accuracy on text comprehension questions (`mean_acc_tq`)

## Project Structure

```
rca_et/
├── data/
│   └── reading_measures_merged/     # 900 TSV files
├── src/
│   ├── __init__.py
│   ├── data_processing.py           # Data loading and preprocessing
│   ├── dataset.py                   # PyTorch Dataset class
│   ├── models.py                    # Model architectures
│   └── training.py                  # Training and evaluation
├── experiments/                     # Experiment results (created during training)
├── requirements.txt                 # Python dependencies
├── run_experiment.py               # Main experiment script
└── README.md                       # This file
```

## Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd rca_et
   ```

2. **Create and activate virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Quick Start

Run the complete experiment with default settings:

```bash
python run_experiment.py
```

This will:
- Load and preprocess all 900 TSV files
- Train both multi-modal and text-only models
- Compare their performance
- Save results to `experiments/exp_YYYYMMDD_HHMMSS/`

### Custom Configuration

```bash
python run_experiment.py \
    --batch_size 32 \
    --learning_rate 1e-5 \
    --num_epochs 20 \
    --device cuda \
    --freeze_bert
```

### Available Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--data_dir` | `data/reading_measures_merged` | Path to data directory |
| `--batch_size` | `16` | Training batch size |
| `--learning_rate` | `2e-5` | Learning rate |
| `--num_epochs` | `10` | Number of training epochs |
| `--device` | `auto` | Device (auto/cpu/cuda) |
| `--freeze_bert` | `False` | Freeze BERT parameters |
| `--skip_multimodal` | `False` | Skip multi-modal model |
| `--skip_text_only` | `False` | Skip text-only baseline |

## Model Architecture

### Multi-Modal Model

```
Text Input → BERT Encoder → Text Embeddings ┐
                                            ├→ Fusion Layer → Classifier → Output
Gaze Input → FFN Encoder → Gaze Embeddings  ┘
```

### Text-Only Baseline

```
Text Input → BERT Encoder → Classifier → Output
```

## Key Features

- **Multi-modal fusion**: Combines linguistic and eye-gaze features
- **Class imbalance handling**: Uses weighted loss function
- **Comprehensive evaluation**: Accuracy, F1, precision, recall, confusion matrix
- **Reproducible experiments**: Fixed random seeds and configuration saving
- **Visualization**: Training curves and model comparison plots
- **Early stopping**: Prevents overfitting with patience-based stopping

## Results

The experiment generates:

1. **Training History**: Loss and accuracy curves
2. **Test Results**: Comprehensive evaluation metrics
3. **Model Comparison**: Multi-modal vs text-only performance
4. **Configuration**: Complete experiment settings

Example output structure:
```
experiments/exp_20240101_120000/
├── config.json                    # Experiment configuration
├── data_statistics.json          # Dataset statistics
├── multimodal_results.json       # Multi-modal model results
├── text_only_results.json        # Text-only model results
├── model_comparison.json         # Performance comparison
├── multimodal_training_history.png
├── text_only_training_history.png
└── model_comparison.png
```

## Data Processing Pipeline

1. **File Loading**: Each TSV file represents one reading session
2. **Feature Extraction**: 
   - Text: Word sequences with BERT tokenization
   - Gaze: 5 eye-tracking metrics with normalization
3. **Label Creation**: Binary classification based on comprehension threshold (0.67)
4. **Data Splitting**: Train/validation/test split (70%/15%/15%)

## Model Training

- **Optimizer**: AdamW with weight decay
- **Loss Function**: CrossEntropyLoss with class weights
- **Scheduler**: ReduceLROnPlateau
- **Regularization**: Dropout and gradient clipping
- **Early Stopping**: Based on validation loss

## Evaluation Metrics

- **Accuracy**: Overall classification accuracy
- **F1-Score**: Weighted F1-score
- **Precision/Recall**: Per-class and weighted metrics
- **Confusion Matrix**: Detailed classification breakdown

## Customization

### Adding New Features

1. **Modify `data_processing.py`**: Add new feature extraction
2. **Update `models.py`**: Adjust model architecture
3. **Modify `dataset.py`**: Update data loading

### Changing Model Architecture

```python
# In models.py
class CustomGazeEncoder(nn.Module):
    def __init__(self, input_dim=5):
        super().__init__()
        # Your custom architecture
        
# Update model creation
model = create_model("multimodal", gaze_encoder=CustomGazeEncoder)
```

## Troubleshooting

### Common Issues

1. **CUDA out of memory**: Reduce batch size or use CPU
2. **NaN comprehension scores**: Check data preprocessing
3. **Poor performance**: Try different learning rates or model architecture

### Debug Mode

```bash
python run_experiment.py --batch_size 4 --num_epochs 2
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Citation

If you use this code in your research, please cite:

```bibtex
@software{rca_et,
  title={Reading Comprehension Assessment via Eye-Tracking: A Multi-modal Deep Learning Framework},
  author={Your Name},
  year={2024},
  url={https://github.com/div1/rca_et}
}
```

## Future Work: Regression Model Extension

### Planned Enhancement: Continuous Comprehension Score Prediction

The current framework implements binary classification (high/low comprehension). A natural extension is to develop a **regression model** that predicts continuous comprehension scores directly from eye-gaze patterns.

#### Proposed Regression Architecture

```
Text Input → BERT Encoder → Text Embeddings ┐
                                            ├→ Fusion Layer → Regression Head → Score [0,1]
Gaze Input → FFN Encoder → Gaze Embeddings  ┘
```

#### Implementation Roadmap

- [ ] **Data Preparation**: Modify preprocessing to use continuous `mean_acc_tq` scores as targets
- [ ] **Model Architecture**: Replace classification head with regression head (single output neuron)
- [ ] **Loss Function**: Implement Mean Squared Error (MSE) or Huber loss for regression
- [ ] **Evaluation Metrics**: Add RMSE, MAE, and R² for regression evaluation
- [ ] **Baseline Comparison**: Compare regression vs classification performance
- [ ] **Interpretability**: Analyze which eye-gaze patterns correlate with specific comprehension levels

#### Expected Benefits

- **Fine-grained Assessment**: Predict exact comprehension scores rather than binary categories
- **Educational Applications**: Enable adaptive learning systems that adjust content difficulty
- **Research Insights**: Understand continuous relationship between eye-movements and comprehension
- **Clinical Applications**: Support reading assessment in educational and clinical settings

#### Technical Considerations

- **Data Distribution**: Handle potential skewness in comprehension score distribution
- **Regularization**: Prevent overfitting with appropriate dropout and weight decay
- **Cross-validation**: Implement robust validation strategies for regression tasks
- **Calibration**: Ensure predicted scores align with actual comprehension levels

## Acknowledgments

- PoTeC dataset creators
- Hugging Face for pre-trained models
- PyTorch team for the deep learning framework

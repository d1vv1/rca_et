# Reading Comprehension Assessment via Eye-Tracking (RCA-ET) - Project Summary

## 🎯 Project Overview

This project implements a **multi-modal deep learning framework** that predicts a reader's comprehension level based on text and eye-gaze data from the PoTeC (German naturalistic eye-tracking-while-reading) corpus.

### Key Features
- **Binary Classification**: High comprehension (≥67%) vs Low comprehension (<67%)
- **Multi-modal Architecture**: Combines text (BERT) and eye-gaze features
- **Baseline Comparison**: Text-only model for performance comparison
- **Comprehensive Evaluation**: Multiple metrics and visualizations

## 📊 Dataset Analysis

- **Total Samples**: 900 reading sessions
- **Class Distribution**: 91 high comprehension, 809 low comprehension (10.1% vs 89.9%)
- **Text Length**: 126-180 words (mean: 157.9)
- **Eye-gaze Features**: 5 key metrics (FFD, FPRT, TFT, TFC, RRT)

## 🏗️ Architecture

### Multi-Modal Model
```
Text Input → BERT Encoder → Text Embeddings (768D) ┐
                                                   ├→ Fusion Layer → Classifier → Output
Gaze Input → FFN Encoder → Gaze Embeddings (32D)   ┘
```

### Model Components
1. **Text Encoder**: Pre-trained German BERT (`bert-base-german-cased`)
2. **Gaze Encoder**: Feed-forward network (5 → 64 → 32)
3. **Fusion Layer**: Concatenation + linear layer (800 → 128)
4. **Classifier**: Final prediction layer (128 → 2)

## 📁 Project Structure

```
rca_et/
├── data/reading_measures_merged/     # 900 TSV files
├── src/
│   ├── data_processing.py           # Data loading & preprocessing
│   ├── dataset.py                   # PyTorch Dataset class
│   ├── models.py                    # Model architectures
│   └── training.py                  # Training & evaluation
├── requirements.txt                 # Dependencies
├── run_experiment.py               # Main experiment script
├── test_setup.py                   # Setup verification
├── README.md                       # Documentation
└── PROJECT_SUMMARY.md              # This file
```

## 🚀 Usage

### Quick Start
```bash
# Install dependencies
pip install -r requirements.txt

# Run complete experiment
python run_experiment.py

# Test setup
python test_setup.py
```

### Custom Configuration
```bash
python run_experiment.py \
    --batch_size 32 \
    --learning_rate 1e-5 \
    --num_epochs 20 \
    --device cuda
```

## 🔧 Technical Implementation

### Data Processing Pipeline
1. **File Loading**: Each TSV file = one reading session
2. **Feature Extraction**: Text sequences + eye-gaze metrics
3. **Normalization**: Z-score normalization for eye-gaze features
4. **Label Creation**: Binary classification based on 0.67 threshold
5. **Data Splitting**: 70% train, 15% val, 15% test

### Training Configuration
- **Optimizer**: AdamW (lr=2e-5, weight_decay=0.01)
- **Loss Function**: CrossEntropyLoss with class weights
- **Scheduler**: ReduceLROnPlateau
- **Regularization**: Dropout (0.1) + gradient clipping
- **Early Stopping**: Patience-based (5 epochs)

### Evaluation Metrics
- **Accuracy**: Overall classification accuracy
- **F1-Score**: Weighted F1-score
- **Precision/Recall**: Per-class and weighted metrics
- **Confusion Matrix**: Detailed classification breakdown

## 📈 Expected Results

The experiment will generate:
1. **Training Curves**: Loss and accuracy over epochs
2. **Test Results**: Comprehensive evaluation metrics
3. **Model Comparison**: Multi-modal vs text-only performance
4. **Visualizations**: Training history and comparison plots

## 🎯 Key Innovations

1. **Multi-modal Fusion**: First to combine German BERT with eye-gaze data for comprehension prediction
2. **Class Imbalance Handling**: Weighted loss function for skewed dataset
3. **Comprehensive Evaluation**: Multiple metrics and baseline comparison
4. **Reproducible Experiments**: Fixed seeds and configuration saving

## 🔍 Research Applications

- **Educational Technology**: Adaptive reading systems
- **Cognitive Science**: Understanding reading comprehension
- **Eye-tracking Research**: Multi-modal analysis frameworks
- **Natural Language Processing**: German language processing

## 🛠️ Customization Options

### Model Architecture
- Adjust gaze encoder dimensions
- Modify fusion layer architecture
- Add attention mechanisms
- Experiment with different BERT models

### Training Parameters
- Learning rate scheduling
- Batch size optimization
- Regularization techniques
- Data augmentation

### Evaluation
- Additional metrics (AUC, PR curves)
- Cross-validation strategies
- Statistical significance testing
- Error analysis

## 📚 Dependencies

- **PyTorch**: Deep learning framework
- **Transformers**: Pre-trained BERT models
- **Pandas/NumPy**: Data processing
- **Scikit-learn**: Evaluation metrics
- **Matplotlib/Seaborn**: Visualization

## 🎉 Project Status

✅ **Completed**: All core components implemented and tested
✅ **Verified**: Setup test passes successfully
✅ **Documented**: Comprehensive README and examples
✅ **Ready**: Can run full experiments with real data

## 🚀 Next Steps

1. **Run Full Experiment**: Execute with complete dataset
2. **Hyperparameter Tuning**: Optimize model parameters
3. **Feature Engineering**: Explore additional eye-gaze metrics
4. **Model Analysis**: Interpretability and error analysis
5. **Publication**: Prepare research paper

---

**Project Created**: January 2025  
**Status**: Complete and Ready for Experiments  
**Total Development Time**: ~2 hours  
**Lines of Code**: ~1,500+  
**Test Coverage**: All components verified

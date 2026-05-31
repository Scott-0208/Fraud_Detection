# Fraud Detection

A fintech machine learning project for detecting fraudulent credit card transactions using multiple classification algorithms.

## Overview

This project implements and compares several machine learning approaches for credit card fraud detection, including:
- **Logistic Regression (LR)** - Classical baseline model
- **Support Vector Machine (SVC)** - Kernel-based classification
- **Random Forest (RF)** - Ensemble learning approach
- **Deep Neural Network (DNN)** - Neural network with PyTorch

The pipeline includes data loading, train-test splitting, hyperparameter tuning via GridSearchCV, and comprehensive performance metrics.

## Project Structure

```
Fraud_Detection/
├── scripts/
│   ├── main.py          # Entry point for training and testing
│   ├── train_test.py    # Training and testing utilities
│   ├── dnn.py           # Deep Neural Network implementation
│
├── requirements.txt     # Python dependencies
└── README.md           # This file
```

## Features

### Data Pipeline
- **Data Loading**: Loads credit card dataset with stratified train-test split (80/20)
- **Feature Engineering**: Removes non-predictive columns (id, target column)
- **Train/Test Split**: Stratified split to maintain class distribution

### Classical ML Models (train_test.py)
All classical models use a scikit-learn pipeline with StandardScaler and GridSearchCV for hyperparameter tuning.

#### Logistic Regression
- **Parameters**: Regularization constant (C) tuned via log-scale grid
- **Optimization**: liblinear solver with balanced class weights
- **CV Strategy**: 5-fold StratifiedKFold

#### Support Vector Machine (SVC)
- **Kernel**: RBF (Radial Basis Function)
- **Parameters**: C regularization parameter
- **Probability**: Enabled for confidence scores

#### Random Forest
- **Estimators**: 50-100 trees
- **Max Depth**: 10-20 levels
- **Class Weighting**: Balanced to handle imbalanced data

### Deep Neural Network (dnn.py)

#### Model Architecture
- **Input Layer**: Variable size (number of features)
- **Hidden Layers**: Configurable (default: 64, 32 units)
- **Activation**: ReLU on hidden layers
- **Output Layer**: Single neuron with sigmoid for binary classification
- **Loss Function**: BCEWithLogitsLoss (Binary Cross-Entropy)

#### Training Features
- **Optimizer**: Adam with configurable learning rate (default: 1e-4)
- **Early Stopping**: Monitors validation loss with patience parameter (default: 15 epochs)
- **Device Support**: Automatic GPU/CPU detection
- **Visualization**: Generates loss and accuracy curves during training

#### Model Checkpointing
- Saves best model state based on validation loss
- Generates training history with loss and accuracy metrics
- Saves visualization plots (loss and accuracy curves)

## Installation

### Prerequisites
- Python 3.8+ (3.9 or 3.10 recommended)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/Scott-0208/Fraud_Detection.git
cd Fraud_Detection
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Training a Model

Train using the default Logistic Regression method:
```bash
python scripts/main.py
```

Train using a specific method:
```bash
python scripts/main.py --method dnn
python scripts/main.py --method rf
python scripts/main.py --method svc
```

Supported methods: `lr`, `dnn`, `rf`, `svc`

### Output

The training process:
1. Logs progress to both console and `training.log` file
2. Saves trained model to `./saved_models/` directory
   - Classical models: `{method}_model_{timestamp}.joblib`
   - DNN models: `dnn_model_{timestamp}.pt`
3. Tests the model on the held-out test set
4. Saves evaluation metrics to `{model_name}_metrics_{timestamp}.json`
5. For DNN: Generates loss and accuracy curve visualizations

### Model Evaluation

Testing evaluates the model using the following metrics:
- **Accuracy**: Overall correctness
- **Precision**: True positives / (true positives + false positives)
- **Recall**: True positives / (true positives + false negatives)
- **F1 Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Breakdown of classification results
- **Classification Report**: Per-class metrics

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| numpy | >=1.23.0 | Numerical computing |
| pandas | >=1.5.0 | Data manipulation |
| scikit-learn | >=1.1.0 | Classical ML models |
| joblib | >=1.2.0 | Model serialization |
| torch | >=2.0.0 | Deep learning framework |
| matplotlib | | Visualization |

### Optional (Development)
- jupyter - Interactive notebooks
- ipython - Enhanced Python shell
- pytest - Testing framework

## Key Implementation Details

### Hyperparameter Tuning
- Uses GridSearchCV with stratified 5-fold cross-validation
- Classical models: Optimizes F1 score
- Default parameters tuned for credit card fraud detection

### Class Imbalance Handling
- Stratified train-test split maintains class distribution
- Logistic Regression and Random Forest use `class_weight='balanced'`
- Early stopping and validation monitoring for DNN

### Model Persistence
- Classical models: Saved with scikit-learn's joblib format
- DNN: Saved as PyTorch checkpoint with model state dictionary
- Metrics: JSON format for easy analysis

### Logging
- Dual logging to console and `training.log` file
- Timestamped messages with severity levels
- Progress tracking during DNN training per epoch

## File Formats

### Input Data
- CSV format with columns: `id`, `Class` (target), and feature columns
- Expected path: `./Data/hw1_creditcard_dataset.csv`

### Saved Models
- Classical: `.joblib` (Python object serialization)
- DNN: `.pt` (PyTorch checkpoint)

### Metrics
- `.json` format with accuracy, precision, recall, F1, confusion matrix, and classification report

## Future Enhancements

- Additional ensemble methods (Gradient Boosting, XGBoost)
- Feature engineering and selection utilities
- Hyperparameter optimization with Bayesian methods
- Model explainability (SHAP, feature importance)
- Cross-validation visualization tools

## License

[Add your license information here]

## Author

Scott-0208

## Contact

For questions or issues, please open a GitHub issue in the repository.

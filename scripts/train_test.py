"""Training and testing utilities for classical ML and DNN methods.

Exposed functions:
- `train(method, X_train, y_train, model_dir='./saved_models')`
- `test(X_test, y_test, model_dir='./saved_models')`

Supported `method` values: 'lr', 'svc', 'rf', 'dnn'.
"""
import os
import glob
import joblib
import json
from datetime import datetime

import numpy as np
import pandas as pd

from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

try:
    from dnn import train_dnn, load_dnn
except Exception:
    train_dnn = None
    load_dnn = None


def _ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def _timestamp():
    return datetime.now().strftime('%Y%m%d_%H%M%S')


def train(method, X_train, y_train, model_dir='./saved_models'):
    """Train a model given `method` and save the trained model to `model_dir`.

    Returns the saved model path.
    """
    _ensure_dir(model_dir)

    method = method.lower()
    if method == 'dnn':
        if train_dnn is None:
            raise RuntimeError('dnn.train_dnn is not available; ensure dnn.py is present')
        
        # Split data for validation
        X_train_dnn, X_val_dnn, y_train_dnn, y_val_dnn = train_test_split(
            X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
        )

        model_path = os.path.join(model_dir, f'dnn_model_{_timestamp()}.pt')
        train_dnn(X_train_dnn, y_train_dnn, X_val_dnn, y_val_dnn,save_path=model_path)
        return model_path

    # classical models: use scaler + model pipeline and GridSearchCV
    if method == 'lr':
        base = LogisticRegression(max_iter=1000, class_weight='balanced', solver='liblinear')
        param_grid = {'model__C': np.logspace(-3, 3, 7)}#, 1, 10[0.01, 0.1]
        pipeline = Pipeline([('scaler', StandardScaler()), ('model', base)])
    elif method == 'svc':
        base = SVC(probability=True)
        param_grid = {'model__C': [0.01], 'model__kernel': ['rbf']}#, 1, 10, 'linear'
        pipeline = Pipeline([('scaler', StandardScaler()), ('model', base)])
    elif method == 'rf':
        base = RandomForestClassifier(n_estimators=100, class_weight='balanced')
        param_grid = {'model__n_estimators': [50, 100], 'model__max_depth': [10, 20]}#, 200
        pipeline = Pipeline([('model', base)])#[('scaler', StandardScaler()), 
    else:
        raise ValueError(f'Unknown method: {method}')

    # pipeline = Pipeline([('scaler', StandardScaler()), ('model', base)])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    gs = GridSearchCV(pipeline, param_grid=param_grid, cv=cv, scoring='f1', n_jobs=4)
    gs.fit(X_train, y_train.values.ravel() if isinstance(y_train, pd.DataFrame) else y_train)

    best = gs.best_estimator_
    fname = os.path.join(model_dir, f'{method}_model_{_timestamp()}.joblib')
    joblib.dump({'model': best, 'best_params': gs.best_params_, 'cv_results': gs.cv_results_}, fname)
    return fname


def _find_latest_model(model_dir, pattern='*_model_*.joblib'):
    files = glob.glob(os.path.join(model_dir, pattern))
    if not files:
        return None
    files.sort(key=os.path.getmtime, reverse=True)
    return files[0]


def test(X_test, y_test, model_dir='./saved_models', model_path=None):
    """Load the most recent model (or provided `model_path`), predict on X_test and print/save metrics.

    Returns a dict with computed metrics and path to the model used.
    """
    if model_path is None:
        # prefer joblib files first, else look for DNN .pt
        model_path = _find_latest_model(model_dir)
        if model_path is None:
            # try for dnn
            pt_files = glob.glob(os.path.join(model_dir, '*.pt'))
            if pt_files:
                pt_files.sort(key=os.path.getmtime, reverse=True)
                model_path = pt_files[0]

    if model_path is None:
        raise FileNotFoundError('No saved model found in ' + model_dir)

    metrics = {}
    if model_path.endswith('.pt'):
        if load_dnn is None:
            raise RuntimeError('dnn.load_dnn is not available')
        model = load_dnn(model_path)
        y_pred = model.predict(X_test)
    else:
        payload = joblib.load(model_path)
        model = payload['model'] if isinstance(payload, dict) and 'model' in payload else payload
        y_pred = model.predict(X_test)

    y_true = y_test.values.ravel() if isinstance(y_test, pd.DataFrame) else y_test

    metrics['accuracy'] = float(accuracy_score(y_true, y_pred))
    metrics['precision'] = float(precision_score(y_true, y_pred, zero_division=0))
    metrics['recall'] = float(recall_score(y_true, y_pred, zero_division=0))
    metrics['f1'] = float(f1_score(y_true, y_pred, zero_division=0))
    metrics['classification_report'] = classification_report(y_true, y_pred, output_dict=True)
    metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred).tolist()

    # save metrics alongside model
    base = os.path.splitext(os.path.basename(model_path))[0]
    metrics_path = os.path.join(model_dir, f'{base}_metrics_{_timestamp()}.json')
    with open(metrics_path, 'w') as fh:
        json.dump(metrics, fh, indent=2)

    return {'model_path': model_path, 'metrics': metrics, 'metrics_path': metrics_path}

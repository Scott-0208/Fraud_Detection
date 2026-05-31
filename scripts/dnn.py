import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import logging

class DNNModel(nn.Module):
    def __init__(self, input_dim, hidden_dims=(64, 32)):
        super().__init__()
        layers = []
        last = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(last, h))
            layers.append(nn.ReLU())
            last = h
        layers.append(nn.Linear(last, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _to_tensor_dataset(X, y):
    if isinstance(X, pd.DataFrame):
        X = X.values.astype('float32')
    if isinstance(y, pd.DataFrame) or isinstance(y, pd.Series):
        y = y.values.ravel().astype('float32')
    X_t = torch.from_numpy(X)
    y_t = torch.from_numpy(y)
    return TensorDataset(X_t, y_t)


def train_dnn(X_train, y_train, X_val, y_val, save_path, epochs=100, batch_size=256, lr=1e-4, patience=15, early_stopping=True, device=None):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f'Using {device} for training DNN')
    # print(f'Using {device} for training DNN')

    train_ds = _to_tensor_dataset(X_train, y_train)
    val_ds = _to_tensor_dataset(X_val, y_val)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    input_dim = X_train.shape[1]
    model = DNNModel(input_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()

    best_val_loss = float('inf')
    epochs_no_improve = 0
    best_model_state = None
    history = {'train_loss': [], 'val_loss': [],
                'train_acc': [], 'val_acc': []}

    for epoch in range(1, epochs + 1):
        model.train()
        total_train_loss = 0.0
        total_train_correct = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device).float(), yb.to(device).float()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_train_loss += loss.item() * xb.size(0)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            total_train_correct += (preds == yb).sum().item()
        avg_train_loss = total_train_loss / len(train_ds)
        train_acc = total_train_correct / len(train_ds)
        history['train_loss'].append(avg_train_loss)
        history['train_acc'].append(train_acc)
        # print(f'Epoch {epoch}/{epochs} loss={avg:.4f}')

        model.eval()
        total_val_loss = 0.0
        total_val_correct = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device).float(), yb.to(device).float()
                logits = model(xb)
                loss = loss_fn(logits, yb)
                total_val_loss += loss.item() * xb.size(0)
                preds = (torch.sigmoid(logits) >= 0.5).float()
                total_val_correct += (preds == yb).sum().item()
        avg_val_loss = total_val_loss / len(val_ds)
        val_acc = total_val_correct / len(val_ds)
        history['val_loss'].append(avg_val_loss)
        history['val_acc'].append(val_acc)

        logging.info(
            f'Epoch {epoch}/{epochs} '
            f'train_loss={avg_train_loss:.4f} train_acc={train_acc:.4f} '
            f'val_loss={avg_val_loss:.4f} val_acc={val_acc:.4f}'
        )

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_no_improve = 0
            best_model_state = model.state_dict()
        else:
            epochs_no_improve += 1
        
        if early_stopping and epochs_no_improve >= patience:
            logging.info(f'Early stopping at epoch {epoch} with best val_loss={best_val_loss:.4f}')
            break

    if best_model_state:
        model.load_state_dict(best_model_state)
    
    _ensure_dir_for_file(save_path)
    torch.save({'model_state_dict': model.state_dict()}, save_path)

    # Plot and save the loss curve
    plot_path = os.path.splitext(save_path)[0] + '_loss_curve.png'
    plt.figure()
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Validation loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('DNN Training and Validation Loss')
    plt.savefig(plot_path)
    plt.close()
    logging.info(f'Loss curve saved to {plot_path}')

    acc_plot_path = os.path.splitext(save_path)[0] + '_accuracy_curve.png'
    plt.figure()
    plt.plot(history['train_acc'], label='Train Accuracy')
    plt.plot(history['val_acc'], label='Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    # plt.ylim(0.0, 1.0)
    plt.legend()
    plt.title('DNN Training and Validation Accuracy')
    plt.savefig(acc_plot_path)
    plt.close()
    logging.info(f'Accuracy curve saved to {acc_plot_path}')

    return history

def _ensure_dir_for_file(path):
    d = os.path.dirname(path)
    if d: 
        os.makedirs(d, exist_ok=True)

class DNNWrapper:
    def __init__(self, model):
        self.model = model
        self.device = next(model.parameters()).device
        self.model.eval()

    def predict(self, X):
        if isinstance(X, pd.DataFrame):
            X = X.values.astype('float32')
        X_t = torch.from_numpy(X).to(self.device).float()
        with torch.no_grad():
            logits = self.model(X_t)
            probs = torch.sigmoid(logits).cpu().numpy()
            preds = (probs >= 0.5).astype(int)
            return preds


def load_dnn(path, device=None):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(path, map_location=device)
    # assume input dim not saved; user should use same feature set
    # We'll create a small wrapper: user must ensure model architecture matches
    # For simple case, try to infer input dim from first Linear layer weights
    state = checkpoint.get('model_state_dict', checkpoint)
    # find input dimension
    # first_linear = None
    first_linear_weight = next((p for name, p in state.items() if 'net.0.weight' in name), None)
    # for k in state.keys():
    #     if k.endswith('.weight'):
    #         first_linear = state[k]
    #         break
    if first_linear_weight is None:
        raise RuntimeError('Cannot infer model input dimension from state dict')
    # in_features = state[list(state.keys())[0]].shape[1]
    in_features = first_linear_weight.shape[1]
    model = DNNModel(in_features)
    model.load_state_dict(state)
    model.to(device)
    return DNNWrapper(model)

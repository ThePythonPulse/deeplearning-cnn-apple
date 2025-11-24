"""
Stock Price Direction Prediction Using CNN
UCB AI Foundations - Deep Learning Project
Author: Adam Sorenson
Date: November 2025

This script implements a 1D CNN for binary classification of stock price direction.
It tests three activation functions (ReLU, Tanh, Sigmoid) and two optimizers (Adam, SGD).

GPU Support: Optimized for NVIDIA RTX 5090 with PyTorch 2.7
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# PyTorch
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset

# Sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Stock data
import yfinance as yf

# Set seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

print("="*80)
print("STOCK PRICE DIRECTION PREDICTION USING CNN (PyTorch)")
print("="*80)
print(f"PyTorch Version: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU Device: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    print(f"CUDA Version: {torch.version.cuda}")
    device = torch.device('cuda')
else:
    print("WARNING: CUDA not available! Using CPU instead.")
    device = torch.device('cpu')

print(f"Device being used: {device}")

# ============================================================================
# 1. DATA COLLECTION
# ============================================================================
print("\n" + "="*80)
print("1. DOWNLOADING STOCK DATA")
print("="*80)

ticker = 'AAPL'
start_date = '2015-01-01'
end_date = '2025-11-23'

df = yf.download(ticker, start=start_date, end=end_date, progress=False)
print(f"Downloaded {len(df)} days of {ticker} data")
print(f"Date range: {df.index.min()} to {df.index.max()}")

# ============================================================================
# 2. FEATURE ENGINEERING
# ============================================================================
print("\n" + "="*80)
print("2. FEATURE ENGINEERING")
print("="*80)

def calculate_rsi(data, window=14):
    delta = data.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def calculate_macd(data, fast=12, slow=26, signal=9):
    ema_fast = data.ewm(span=fast, adjust=False).mean()
    ema_slow = data.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    macd_signal = macd.ewm(span=signal, adjust=False).mean()
    return macd, macd_signal, macd - macd_signal

data = df.copy()

# Technical indicators
data['Returns'] = data['Close'].pct_change()
data['SMA_5'] = data['Close'].rolling(window=5).mean()
data['SMA_10'] = data['Close'].rolling(window=10).mean()
data['SMA_20'] = data['Close'].rolling(window=20).mean()
data['SMA_50'] = data['Close'].rolling(window=50).mean()
data['EMA_5'] = data['Close'].ewm(span=5, adjust=False).mean()
data['EMA_10'] = data['Close'].ewm(span=10, adjust=False).mean()
data['EMA_20'] = data['Close'].ewm(span=20, adjust=False).mean()
data['RSI'] = calculate_rsi(data['Close'])
data['MACD'], data['MACD_Signal'], data['MACD_Hist'] = calculate_macd(data['Close'])
data['Momentum_5'] = data['Close'] - data['Close'].shift(5)
data['Momentum_10'] = data['Close'] - data['Close'].shift(10)
data['Volume_SMA_5'] = data['Volume'].rolling(window=5).mean()
data['Volume_SMA_10'] = data['Volume'].rolling(window=10).mean()
data['High_Low_Range'] = data['High'] - data['Low']
data['Close_Open_Range'] = data['Close'] - data['Open']

# Target: 1 if price goes up tomorrow, 0 if down
data['Target'] = (data['Close'].shift(-1) > data['Close']).astype(int)

# Clean data
data_clean = data.dropna()
print(f"Features created: {len(data.columns)}")
print(f"Clean data shape: {data_clean.shape}")

# ============================================================================
# 3. DATA PREPARATION
# ============================================================================
print("\n" + "="*80)
print("3. DATA PREPARATION")
print("="*80)

feature_columns = [
    'Returns', 'SMA_5', 'SMA_10', 'SMA_20', 'SMA_50',
    'EMA_5', 'EMA_10', 'EMA_20', 'RSI', 'MACD', 'MACD_Signal',
    'MACD_Hist', 'Momentum_5', 'Momentum_10',
    'Volume_SMA_5', 'Volume_SMA_10', 'High_Low_Range', 'Close_Open_Range'
]

def create_sequences(data, features, target, sequence_length=20):
    X, y = [], []
    feature_data = data[features].values
    target_data = data[target].values
    
    for i in range(sequence_length, len(feature_data)):
        X.append(feature_data[i-sequence_length:i])
        y.append(target_data[i])
    
    return np.array(X), np.array(y)

SEQUENCE_LENGTH = 20
X, y = create_sequences(data_clean, feature_columns, 'Target', SEQUENCE_LENGTH)

print(f"Sequence shape: {X.shape}")
print(f"Target shape: {y.shape}")

# Train-test split (chronological)
split_idx = int(len(X) * 0.8)
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

# Normalize
n_samples_train, n_timesteps, n_features = X_train.shape
n_samples_test = X_test.shape[0]

X_train_reshaped = X_train.reshape(-1, n_features)
X_test_reshaped = X_test.reshape(-1, n_features)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_reshaped).reshape(n_samples_train, n_timesteps, n_features)
X_test_scaled = scaler.transform(X_test_reshaped).reshape(n_samples_test, n_timesteps, n_features)

# Convert to PyTorch tensors and move to GPU
X_train_tensor = torch.FloatTensor(X_train_scaled).to(device)
y_train_tensor = torch.FloatTensor(y_train).to(device)
X_test_tensor = torch.FloatTensor(X_test_scaled).to(device)
y_test_tensor = torch.FloatTensor(y_test).to(device)

print("Data normalized and moved to GPU successfully")
print(f"X_train device: {X_train_tensor.device}")
print(f"y_train device: {y_train_tensor.device}")

# Create DataLoaders for efficient GPU training
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# ============================================================================
# 4. CNN MODEL DEFINITION (PyTorch)
# ============================================================================

class StockCNN(nn.Module):
    def __init__(self, input_channels, sequence_length, activation='relu'):
        super(StockCNN, self).__init__()
        
        # Select activation function
        if activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'tanh':
            self.activation = nn.Tanh()
        elif activation == 'sigmoid':
            self.activation = nn.Sigmoid()
        else:
            self.activation = nn.ReLU()
        
        # First Convolutional Block
        self.conv1 = nn.Conv1d(in_channels=input_channels, out_channels=64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.pool1 = nn.MaxPool1d(kernel_size=2)
        
        # Second Convolutional Block
        self.conv2 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(128)
        self.pool2 = nn.MaxPool1d(kernel_size=2)
        
        # Third Convolutional Block
        self.conv3 = nn.Conv1d(in_channels=128, out_channels=64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(64)
        
        # Calculate size after convolutions and pooling
        self.flat_size = 64 * (sequence_length // 4)  # Two pooling layers with size 2
        
        # Fully Connected Layers
        self.fc1 = nn.Linear(self.flat_size, 100)
        self.dropout1 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(100, 50)
        self.dropout2 = nn.Dropout(0.3)
        self.fc3 = nn.Linear(50, 1)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # Input shape: (batch, sequence, features)
        # Conv1D expects: (batch, channels, sequence)
        x = x.transpose(1, 2)
        
        # First Conv Block
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.activation(x)
        x = self.pool1(x)
        
        # Second Conv Block
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.activation(x)
        x = self.pool2(x)
        
        # Third Conv Block
        x = self.conv3(x)
        x = self.bn3(x)
        x = self.activation(x)
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # Fully Connected Layers
        x = self.fc1(x)
        x = self.activation(x)
        x = self.dropout1(x)
        
        x = self.fc2(x)
        x = self.activation(x)
        x = self.dropout2(x)
        
        x = self.fc3(x)
        x = self.sigmoid(x)
        
        return x

# ============================================================================
# 5. TRAINING FUNCTION
# ============================================================================

def train_model(model, train_loader, criterion, optimizer, epochs=50, patience=10):
    """Train the model with early stopping"""
    model.train()
    best_loss = float('inf')
    patience_counter = 0
    history = {'loss': [], 'accuracy': []}
    
    for epoch in range(epochs):
        epoch_loss = 0.0
        correct = 0
        total = 0
        
        for batch_X, batch_y in train_loader:
            # Forward pass
            outputs = model(batch_X).squeeze()
            loss = criterion(outputs, batch_y)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Statistics
            epoch_loss += loss.item()
            predicted = (outputs > 0.5).float()
            correct += (predicted == batch_y).sum().item()
            total += batch_y.size(0)
        
        avg_loss = epoch_loss / len(train_loader)
        accuracy = correct / total
        history['loss'].append(avg_loss)
        history['accuracy'].append(accuracy)
        
        if (epoch + 1) % 5 == 0:
            print(f"Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}, Accuracy: {accuracy:.4f}")
        
        # Early stopping
        if avg_loss < best_loss:
            best_loss = avg_loss
            patience_counter = 0
            best_model_state = model.state_dict()
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                model.load_state_dict(best_model_state)
                break
    
    return history

def evaluate_model(model, X, y):
    """Evaluate model and return metrics"""
    model.eval()
    with torch.no_grad():
        outputs = model(X).squeeze()
        predictions = (outputs > 0.5).float()
        
        # Move to CPU for sklearn metrics
        y_true = y.cpu().numpy()
        y_pred = predictions.cpu().numpy()
        y_prob = outputs.cpu().numpy()
        
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)
        auc = roc_auc_score(y_true, y_prob)
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'auc': auc,
            'predictions': y_pred,
            'probabilities': y_prob
        }

# ============================================================================
# 6. TRAINING EXPERIMENTS
# ============================================================================
EPOCHS = 50
PATIENCE = 10
criterion = nn.BCELoss()

results = {}

# Experiment 1: ReLU
print("\n" + "="*80)
print("EXPERIMENT 1: ReLU Activation")
print("="*80)
model_relu = StockCNN(n_features, SEQUENCE_LENGTH, activation='relu').to(device)
optimizer_relu = optim.Adam(model_relu.parameters(), lr=0.001)
print(f"Model moved to: {next(model_relu.parameters()).device}")
print(f"Total parameters: {sum(p.numel() for p in model_relu.parameters()):,}")
history_relu = train_model(model_relu, train_loader, criterion, optimizer_relu, EPOCHS, PATIENCE)
results['ReLU'] = evaluate_model(model_relu, X_test_tensor, y_test_tensor)
results['ReLU']['history'] = history_relu
print(f"Test Accuracy: {results['ReLU']['accuracy']:.4f}, F1: {results['ReLU']['f1']:.4f}")

# Experiment 2: Tanh
print("\n" + "="*80)
print("EXPERIMENT 2: Tanh Activation")
print("="*80)
model_tanh = StockCNN(n_features, SEQUENCE_LENGTH, activation='tanh').to(device)
optimizer_tanh = optim.Adam(model_tanh.parameters(), lr=0.001)
history_tanh = train_model(model_tanh, train_loader, criterion, optimizer_tanh, EPOCHS, PATIENCE)
results['Tanh'] = evaluate_model(model_tanh, X_test_tensor, y_test_tensor)
results['Tanh']['history'] = history_tanh
print(f"Test Accuracy: {results['Tanh']['accuracy']:.4f}, F1: {results['Tanh']['f1']:.4f}")

# Experiment 3: Sigmoid
print("\n" + "="*80)
print("EXPERIMENT 3: Sigmoid Activation")
print("="*80)
model_sigmoid = StockCNN(n_features, SEQUENCE_LENGTH, activation='sigmoid').to(device)
optimizer_sigmoid = optim.Adam(model_sigmoid.parameters(), lr=0.001)
history_sigmoid = train_model(model_sigmoid, train_loader, criterion, optimizer_sigmoid, EPOCHS, PATIENCE)
results['Sigmoid'] = evaluate_model(model_sigmoid, X_test_tensor, y_test_tensor)
results['Sigmoid']['history'] = history_sigmoid
print(f"Test Accuracy: {results['Sigmoid']['accuracy']:.4f}, F1: {results['Sigmoid']['f1']:.4f}")

# Experiment 4: SGD Optimizer
print("\n" + "="*80)
print("EXPERIMENT 4: SGD Optimizer (ReLU)")
print("="*80)
model_sgd = StockCNN(n_features, SEQUENCE_LENGTH, activation='relu').to(device)
optimizer_sgd = optim.SGD(model_sgd.parameters(), lr=0.01, momentum=0.9)
history_sgd = train_model(model_sgd, train_loader, criterion, optimizer_sgd, EPOCHS, PATIENCE)
results['SGD'] = evaluate_model(model_sgd, X_test_tensor, y_test_tensor)
results['SGD']['history'] = history_sgd
print(f"Test Accuracy: {results['SGD']['accuracy']:.4f}, F1: {results['SGD']['f1']:.4f}")

# ============================================================================
# 7. RESULTS COMPARISON
# ============================================================================
print("\n" + "="*80)
print("FINAL RESULTS COMPARISON")
print("="*80)

comparison_df = pd.DataFrame({
    'Model': list(results.keys()),
    'Accuracy': [results[k]['accuracy'] for k in results.keys()],
    'Precision': [results[k]['precision'] for k in results.keys()],
    'Recall': [results[k]['recall'] for k in results.keys()],
    'F1-Score': [results[k]['f1'] for k in results.keys()],
    'AUC-ROC': [results[k]['auc'] for k in results.keys()]
})

print(comparison_df.to_string(index=False))

best_model = comparison_df.loc[comparison_df['F1-Score'].idxmax(), 'Model']
best_f1 = comparison_df['F1-Score'].max()
print(f"\nBest Model: {best_model} (F1-Score: {best_f1:.4f})")

# Save results
comparison_df.to_csv('/home/claude/cnn_results_pytorch.csv', index=False)
print("\nResults saved to: /home/claude/cnn_results_pytorch.csv")

# GPU Memory Summary
if torch.cuda.is_available():
    print(f"\nGPU Memory Usage:")
    print(f"  Allocated: {torch.cuda.memory_allocated(0) / 1024**3:.2f} GB")
    print(f"  Cached: {torch.cuda.memory_reserved(0) / 1024**3:.2f} GB")

print("\n" + "="*80)
print("PROJECT COMPLETE!")
print("="*80)
print(f"All models trained on: {device}")

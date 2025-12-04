"""
Modern Deep Learning for CDU Soft Sensor: PyTorch Implementation
Architecture: Temporal Transformer with Multi-Head Attention
- Self-attention for feature interactions
- Temporal encoding for time-series patterns
- Multi-task learning for 9 quality parameters
- PyTorch Lightning for training
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 1. DATA LOADING AND PREPROCESSING
# ============================================================================

def load_and_prepare_data(filepath= "D:/Projects/soft_sensors_CDU/datasets/cleaned_CDU_full_dataset.csv"):
    """Load and prepare CDU dataset"""
    
    # Load data
    df = pd.read_csv(filepath)
    #df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # Define target columns (9 quality parameters)
    target_columns = [
        'lt_naphtha_rvp',
        'lt_naphtha_c5_plus', 
        'lt_naphtha_fbp',
        'hv_naphtha_ron',
        'hv_naphtha_sulfur',
        'kerosene_flash_point',
        'kerosene_smoke_point',
        'diesel_cetane_index',
        'diesel_sulfur'
    ]
    
    # Define feature columns (all except timestamp and targets)
    feature_columns = [col for col in df.columns 
                      if col not in target_columns + ['timestamp']]
    
    print(f"Features: {len(feature_columns)}")
    print(f"Targets: {len(target_columns)}")
    print(f"Total samples: {len(df)}")
    
    return df, feature_columns, target_columns


def create_sequences(X, y, sequence_length=24):
    """Create sequences for temporal learning"""
    """"X is the feature_columns, y is the target variable"""
    """This is needed for the transformer training. although sequences are trained all in parallel, it still needs to be created"""
    X_seq, y_seq = [], []
    
    for i in range(len(X) - sequence_length):
        X_seq.append(X[i:i+sequence_length])
        y_seq.append(y[i+sequence_length])
    
    return np.array(X_seq), np.array(y_seq)


class CDUDataset(Dataset):
    """PyTorch Dataset for CDU time-series data"""
    
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]



# 2. POSITIONAL ENCODING - needed to denote the position of each tokens as transformer is processing in parallel. positioning becomes vital for semantic meaning and self attention mechanism 

class PositionalEncoding(nn.Module):
    """Positional encoding for time-series data"""
    
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)  #creates 2D tensor to store positional encodings
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)   #Each  row represents a position index 
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model)) # Creates the frequency scaling factors for even dimensions.
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]



# 3. MULTI-HEAD ATTENTION

class MultiHeadAttention(nn.Module):
    """Multi-head self-attention mechanism"""
    
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        self.W_q = nn.Linear(d_model, d_model)  #queries
        self.W_k = nn.Linear(d_model, d_model)  #keys
        self.W_v = nn.Linear(d_model, d_model)  #values
        self.W_o = nn.Linear(d_model, d_model)  # combining all attention head
        
        self.dropout = nn.Dropout(dropout)
    
    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.d_k)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        output = torch.matmul(attention_weights, V)
        return output, attention_weights
    
    def split_heads(self, x, batch_size):
        x = x.view(batch_size, -1, self.num_heads, self.d_k)
        return x.transpose(1, 2)
    
    def forward(self, x, mask=None):
        batch_size = x.size(0)
        
        Q = self.split_heads(self.W_q(x), batch_size)
        K = self.split_heads(self.W_k(x), batch_size)
        V = self.split_heads(self.W_v(x), batch_size)
        
        attn_output, attention_weights = self.scaled_dot_product_attention(Q, K, V, mask)
        
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, -1, self.d_model)
        
        output = self.W_o(attn_output)
        return output, attention_weights


# ============================================================================
# 4. TRANSFORMER BLOCK
# ============================================================================

class TransformerBlock(nn.Module):
    """Transformer encoder block"""
    
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        
        self.attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, mask=None):
        # Multi-head attention with residual connection
        attn_output, _ = self.attention(x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # Feed-forward with residual connection
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        
        return x


# ============================================================================
# 5. TEMPORAL TRANSFORMER MODEL
# ============================================================================

class TemporalTransformer(nn.Module):
    """
    Temporal Transformer for multi-output prediction
    
    Parameters:
    -----------
    n_features : int
        Number of input features
    n_targets : int
        Number of output targets (9 quality parameters)
    d_model : int
        Model dimension
    num_heads : int
        Number of attention heads
    num_layers : int
        Number of transformer blocks
    d_ff : int
        Feed-forward dimension
    dropout : float
        Dropout rate
    """
    
    def __init__(
        self,
        n_features,
        n_targets,
        d_model=128,
        num_heads=8,
        num_layers=4,
        d_ff=256,
        dropout=0.2,
        max_len=5000
    ):
        super().__init__()
        
        self.d_model = d_model
        
        # Input projection
        self.input_projection = nn.Linear(n_features, d_model)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, max_len)
        
        # Transformer blocks
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
        # Output layers
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(d_model, 128)
        self.fc2 = nn.Linear(128, 64)
        self.output = nn.Linear(64, n_targets)
    
    def forward(self, x):
        # x shape: (batch, seq_len, n_features)
        
        # Project input to d_model dimensions
        x = self.input_projection(x)
        
        # Add positional encoding
        x = self.pos_encoder(x)
        
        # Pass through transformer blocks
        for transformer_block in self.transformer_blocks:
            x = transformer_block(x)
        
        # Global average pooling
        x = x.mean(dim=1)
        
        # Output layers
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.output(x)
        
        return x


# ============================================================================
# 6. BIDIRECTIONAL LSTM WITH ATTENTION
# ============================================================================

class LSTMAttention(nn.Module):
    """Bidirectional LSTM with attention mechanism"""
    
    def __init__(
        self,
        n_features,
        n_targets,
        hidden_size=128,
        num_layers=2,
        dropout=0.2
    ):
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            n_features,
            hidden_size,
            num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1)
        )
        
        # Output layers
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_size * 2, 128)
        self.fc2 = nn.Linear(128, 64)
        self.output = nn.Linear(64, n_targets)
    
    def forward(self, x):
        # LSTM
        lstm_out, _ = self.lstm(x)
        
        # Attention
        attention_weights = self.attention(lstm_out)
        attention_weights = F.softmax(attention_weights, dim=1)
        
        # Apply attention
        context = torch.sum(attention_weights * lstm_out, dim=1)
        
        # Output layers
        x = F.relu(self.fc1(context))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.output(x)
        
        return x


# ============================================================================
# 7. CNN-TRANSFORMER HYBRID
# ============================================================================

class CNNTransformer(nn.Module):
    """CNN-Transformer hybrid model"""
    
    def __init__(
        self,
        n_features,
        n_targets,
        conv_filters=[64, 128],
        kernel_size=3,
        d_model=128,
        num_heads=8,
        num_transformer_blocks=2,
        d_ff=256,
        dropout=0.2
    ):
        super().__init__()
        
        # 1D Convolutional layers
        conv_layers = []
        in_channels = n_features
        
        for out_channels in conv_filters:
            conv_layers.extend([
                nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size//2),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            in_channels = out_channels
        
        self.conv_layers = nn.Sequential(*conv_layers)
        
        # Project to d_model
        self.projection = nn.Linear(conv_filters[-1], d_model)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model)
        
        # Transformer blocks
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_transformer_blocks)
        ])
        
        # Output layers
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(d_model, 128)
        self.fc2 = nn.Linear(128, 64)
        self.output = nn.Linear(64, n_targets)
    
    def forward(self, x):
        # x shape: (batch, seq_len, n_features)
        
        # Conv1D expects (batch, channels, seq_len)
        x = x.transpose(1, 2)
        x = self.conv_layers(x)
        x = x.transpose(1, 2)
        
        # Project to d_model
        x = self.projection(x)
        
        # Add positional encoding
        x = self.pos_encoder(x)
        
        # Transformer blocks
        for transformer_block in self.transformer_blocks:
            x = transformer_block(x)
        
        # Global average pooling
        x = x.mean(dim=1)
        
        # Output layers
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.output(x)
        
        return x


# ============================================================================
# 8. TRAINING UTILITIES
# ============================================================================

class EarlyStopping:
    """Early stopping to prevent overfitting"""
    
    def __init__(self, patience=20, min_delta=0, verbose=True):
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.best_model = None
    
    def __call__(self, val_loss, model):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.best_model = model.state_dict()
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter}/{self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.best_model = model.state_dict()
            self.counter = 0
        
        return self.early_stop


def calculate_metrics(y_true, y_pred):
    """Calculate evaluation metrics"""
    
    mse = np.mean((y_true - y_pred) ** 2, axis=0)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_true - y_pred), axis=0)
    
    # R² score
    ss_res = np.sum((y_true - y_pred) ** 2, axis=0)
    ss_tot = np.sum((y_true - np.mean(y_true, axis=0)) ** 2, axis=0)
    r2 = 1 - (ss_res / ss_tot)
    
    # MAPE
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8)), axis=0) * 100
    
    return {
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'mape': mape
    }


# ============================================================================
# 9. TRAINING FUNCTION
# ============================================================================

def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    
    for X_batch, y_batch in train_loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(train_loader)


def validate(model, val_loader, criterion, device):
    """Validate model"""
    model.eval()
    total_loss = 0
    
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            
            total_loss += loss.item()
    
    return total_loss / len(val_loader)


# ============================================================================
# 10. MAIN TRAINING PIPELINE
# ============================================================================

def train_model(
    model_type='transformer',
    sequence_length=24,
    batch_size=32,
    epochs=200,
    learning_rate=0.001,
    device='cuda' if torch.cuda.is_available() else 'cpu'
):
    """Main training pipeline"""
    
    print(f"Using device: {device}")
    
    # Load data
    df, feature_columns, target_columns = load_and_prepare_data()
    
    # Prepare features and targets
    X = df[feature_columns].values
    y = df[target_columns].values
    
    print(f"\nOriginal shapes - X: {X.shape}, y: {y.shape}")
    
    # Normalize
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    
    X_scaled = scaler_X.fit_transform(X)
    y_scaled = scaler_y.fit_transform(y)
    
    # Create sequences
    X_seq, y_seq = create_sequences(X_scaled, y_scaled, sequence_length)
    
    print(f"Sequence shapes - X: {X_seq.shape}, y: {y_seq.shape}")
    
    # Train/val/test split (70/15/15)
    X_temp, X_test, y_temp, y_test = train_test_split(
        X_seq, y_seq, test_size=0.15, shuffle=False
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.176, shuffle=False
    )
    
    print(f"\nSplit sizes:")
    print(f"Train: {X_train.shape}")
    print(f"Val: {X_val.shape}")
    print(f"Test: {X_test.shape}")
    
    # Create datasets and dataloaders
    train_dataset = CDUDataset(X_train, y_train)
    val_dataset = CDUDataset(X_val, y_val)
    test_dataset = CDUDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Build model
    n_features = X_seq.shape[2]
    n_targets = y_seq.shape[1]
    
    if model_type == 'transformer':
        model = TemporalTransformer(
            n_features=n_features,
            n_targets=n_targets,
            d_model=128,
            num_heads=8,
            num_layers=4,
            d_ff=256,
            dropout=0.2
        )
    elif model_type == 'lstm_attention':
        model = LSTMAttention(
            n_features=n_features,
            n_targets=n_targets,
            hidden_size=128,
            num_layers=2,
            dropout=0.2
        )
    elif model_type == 'cnn_transformer':
        model = CNNTransformer(
            n_features=n_features,
            n_targets=n_targets,
            conv_filters=[64, 128],
            kernel_size=3,
            d_model=128,
            num_heads=8,
            num_transformer_blocks=2,
            d_ff=256,
            dropout=0.2
        )
    
    model = model.to(device)
    
    # Print model summary
    print(f"\n{'='*70}")
    print(f"MODEL: {model_type.upper()}")
    print(f"{'='*70}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10)
    
    # Early stopping
    early_stopping = EarlyStopping(patience=50, verbose=True)
    
    # Training history
    history = {
        'train_loss': [],
        'val_loss': []
    }
    
    # Training loop
    print(f"\n{'='*70}")
    print("TRAINING")
    print(f"{'='*70}")
    
    for epoch in range(epochs):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss = validate(model, val_loader, criterion, device)
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        
        scheduler.step(val_loss)
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{epochs}] - Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
        
        # Early stopping
        if early_stopping(val_loss, model):
            print(f"\nEarly stopping triggered at epoch {epoch+1}")
            break
    
    # Load best model
    model.load_state_dict(early_stopping.best_model)
    
    # Evaluate on test set
    print(f"\n{'='*70}")
    print("EVALUATION ON TEST SET")
    print(f"{'='*70}")
    
    model.eval()
    y_pred_list = []
    y_true_list = []
    
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)
            outputs = model(X_batch)
            y_pred_list.append(outputs.cpu().numpy())
            y_true_list.append(y_batch.numpy())
    
    y_pred_scaled = np.vstack(y_pred_list)
    y_true_scaled = np.vstack(y_true_list)
    
    # Inverse transform
    y_pred = scaler_y.inverse_transform(y_pred_scaled)
    y_true = scaler_y.inverse_transform(y_true_scaled)
    
    # Calculate metrics
    metrics = calculate_metrics(y_true, y_pred)
    
    # Print results
    print("\nTarget-wise Performance:")
    print(f"{'Target':<30} | {'RMSE':>8} | {'MAE':>8} | {'R²':>6} | {'MAPE':>8}")
    print("-" * 70)
    
    results = []
    for i, target in enumerate(target_columns):
        print(f"{target:<30} | {metrics['rmse'][i]:8.4f} | {metrics['mae'][i]:8.4f} | "
              f"{metrics['r2'][i]:6.4f} | {metrics['mape'][i]:7.2f}%")
        
        results.append({
            'Target': target,
            'RMSE': metrics['rmse'][i],
            'MAE': metrics['mae'][i],
            'R²': metrics['r2'][i],
            'MAPE': metrics['mape'][i]
        })
    
    # Average metrics
    print("-" * 70)
    print(f"{'AVERAGE':<30} | {metrics['rmse'].mean():8.4f} | {metrics['mae'].mean():8.4f} | "
          f"{metrics['r2'].mean():6.4f} | {metrics['mape'].mean():7.2f}%")
    
    results_df = pd.DataFrame(results)
    results_df.to_csv(f'results_{model_type}_pytorch.csv', index=False)
    
    # Save model
    torch.save({
        'model_state_dict': model.state_dict(),
        'scaler_X': scaler_X,
        'scaler_y': scaler_y,
        'model_config': {
            'model_type': model_type,
            'n_features': n_features,
            'n_targets': n_targets,
            'sequence_length': sequence_length
        }
    }, f'cdu_{model_type}_pytorch.pth')
    
    print(f"\nModel saved to: cdu_{model_type}_pytorch.pth")
    print(f"Results saved to: results_{model_type}_pytorch.csv")
    
    return model, history, scaler_X, scaler_y, results_df, y_true, y_pred


# ============================================================================
# 11. INFERENCE FUNCTION
# ============================================================================

def predict_quality(model, scaler_X, scaler_y, recent_data, sequence_length=24, device='cpu'):
    """
    Make real-time quality predictions
    
    Parameters:
    -----------
    model : nn.Module
        Trained PyTorch model
    scaler_X : StandardScaler
        Fitted scaler for features
    scaler_y : StandardScaler
        Fitted scaler for targets
    recent_data : pd.DataFrame
        Recent process data (last 24 hours)
    sequence_length : int
        Sequence length used in training
    device : str
        Device to run inference on
    
    Returns:
    --------
    predictions : dict
        Predicted quality parameters
    """
    
    target_columns = [
        'lt_naphtha_rvp', 'lt_naphtha_c5_plus', 'lt_naphtha_fbp',
        'hv_naphtha_ron', 'hv_naphtha_sulfur',
        'kerosene_flash_point', 'kerosene_smoke_point',
        'diesel_cetane_index', 'diesel_sulfur'
    ]
    
    feature_columns = [col for col in recent_data.columns 
                      if col not in target_columns + ['timestamp']]
    
    # Prepare input
    X = recent_data[feature_columns].values[-sequence_length:]
    X_scaled = scaler_X.transform(X)
    X_tensor = torch.FloatTensor(X_scaled).unsqueeze(0).to(device)
    
    # Predict
    model.eval()
    with torch.no_grad():
        y_pred_scaled = model(X_tensor).cpu().numpy()
    
    y_pred = scaler_y.inverse_transform(y_pred_scaled)[0]
    
    # Create predictions dictionary
    predictions = {target: pred for target, pred in zip(target_columns, y_pred)}
    
    return predictions


# ============================================================================
# 12. VISUALIZATION
# ============================================================================

def plot_training_history(history, model_name='model'):
    """Plot training history"""
    
    plt.figure(figsize=(10, 5))
    
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MSE)')
    plt.title(f'{model_name.upper()} - Training History')
    plt.legend()
    plt.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{model_name}_training_history.png', dpi=300, bbox_inches='tight')
    plt.close()


def plot_predictions(y_true, y_pred, target_names, model_name='model'):
    """Plot predicted vs actual for each target"""
    
    n_targets = len(target_names)
    n_cols = 3
    n_rows = (n_targets + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
    axes = axes.flatten()
    
    for i, target in enumerate(target_names):
        ax = axes[i]
        
        ax.scatter(y_true[:, i], y_pred[:, i], alpha=0.5, s=10)
        
        # Perfect prediction line
        min_val = min(y_true[:, i].min(), y_pred[:, i].min())
        max_val = max(y_true[:, i].max(), y_pred[:, i].max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect')
        
        # R² score
        ss_res = np.sum((y_true[:, i] - y_pred[:, i]) ** 2)
        ss_tot = np.sum((y_true[:, i] - np.mean(y_true[:, i])) ** 2)
        r2 = 1 - (ss_res / ss_tot)
        
        ax.set_xlabel('Actual')
        ax.set_ylabel('Predicted')
        ax.set_title(f'{target}\nR² = {r2:.4f}')
        ax.legend()
        ax.grid(alpha=0.3)
    
    # Hide unused subplots
    for i in range(n_targets, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig(f'{model_name}_predictions.png', dpi=300, bbox_inches='tight')
    plt.close()


# ============================================================================
# 13. MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Train Transformer model
    print("="*70)
    print("TRAINING TEMPORAL TRANSFORMER MODEL (PyTorch)")
    print("="*70)
    
    model, history, scaler_X, scaler_y, results, y_true, y_pred = train_model(
        model_type='transformer',
        sequence_length=24,
        batch_size=32,
        epochs=450,
        learning_rate=0.001
    )
    
    # Plot results
    plot_training_history(history, model_name='transformer_pytorch')
    
    # Get target names
    _, _, target_columns = load_and_prepare_data()
    plot_predictions(y_true, y_pred, target_columns, model_name='transformer_pytorch')
    
    print("\n" + "="*70)
    print("TRAINING COMPLETE!")
    print("="*70)
    
    # Example inference
    print("\n" + "="*70)
    print("EXAMPLE INFERENCE")
    print("="*70)
    
    df, feature_columns, target_columns = load_and_prepare_data()
    recent_data = df.tail(24)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    predictions = predict_quality(model, scaler_X, scaler_y, recent_data, sequence_length=24, device=device)
    
    print("\nPredicted Quality Parameters:")
    for target, value in predictions.items():
        print(f"{target:<30s}: {value:.4f}")
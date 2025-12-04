
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

torch.manual_seed(42)
np.random.seed(42)


def load_and_prepare_data(filepath="D:/Projects/soft_sensors_CDU/datasets/cleaned_CDU_full_dataset_1.csv"):
    df = pd.read_csv(filepath)
    df['timestamp'] = pd.to_datetime(df['timestamp'])  #converts format to pandas datetime object
    
    target_columns = [
        'lt_naphtha_rvp',
        'lt_naphtha_c5_plus', 
        'hv_naphtha_ron',
        'hv_naphtha_sulfur',
        'kerosene_smoke_point',
        'diesel_cetane_index',
        'diesel_sulfur'
    ]
    
    # check missing targets
    missing_targets = [t for t in target_columns if t not in df.columns]
    if missing_targets:
        raise ValueError(f"Missing target columns: {missing_targets}")
    
    # Use original features only (no engineering)
    feature_columns = [col for col in df.columns 
                      if col not in target_columns + ['timestamp']]
    
    print(f"Features: {len(feature_columns)}")
    print(f"Targets: {len(target_columns)}")
    
    return df, feature_columns, target_columns


def create_sequences(X, y, sequence_length=24):
    """Create sequences for temporal learning"""
    X_seq, y_seq = [], []
    
    for i in range(len(X) - sequence_length):
        X_seq.append(X[i:i+sequence_length])
        y_seq.append(y[i+sequence_length])
    
    return np.array(X_seq), np.array(y_seq)


class CDUDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# 2. BASE MODELS

class DeepLSTM(nn.Module):
    def __init__(self, n_features, n_targets, hidden_sizes=[256, 128, 64], dropout=0.3):
        super().__init__()
        
        self.lstm_layers = nn.ModuleList() #creating multiple LSTM layers dynamically 
        input_size = n_features
        
        for hidden_size in hidden_sizes:
            self.lstm_layers.append(
                nn.LSTM(input_size, hidden_size, batch_first=True, bidirectional=True)
            )
            input_size = hidden_size * 2
        
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_sizes[-1] * 2, 256)
        self.bn1 = nn.BatchNorm1d(256)   # batch normalisation applied over 1D feature vector
        self.fc2 = nn.Linear(256, 128)  
        self.bn2 = nn.BatchNorm1d(128)
        self.fc3 = nn.Linear(128, n_targets)
    
    def forward(self, x):
        for lstm in self.lstm_layers:
            x, _ = lstm(x)
            x = self.dropout(x)
        
        x = x[:, -1, :]
        x = F.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = F.relu(self.bn2(self.fc2(x)))
        x = self.dropout(x)
        return self.fc3(x)


class DeepCNN(nn.Module):
    def __init__(self, n_features, n_targets, filters=[128, 256, 256, 128], dropout=0.3):
        super().__init__()
        
        layers = []
        in_channels = n_features
        
        for out_channels in filters:
            layers.extend([
                nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            in_channels = out_channels
        
        self.conv_network = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc1 = nn.Linear(filters[-1], 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, n_targets)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.conv_network(x)
        x = self.pool(x).squeeze(-1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        return self.fc3(x)


class GRUAttention(nn.Module):
    def __init__(self, n_features, n_targets, hidden_size=256, num_layers=3, dropout=0.3):
        super().__init__()
        
        self.gru = nn.GRU(n_features, hidden_size, num_layers,
                         batch_first=True, bidirectional=True, dropout=dropout)
        self.attention = nn.Linear(hidden_size * 2, 1)
        self.layer_norm = nn.LayerNorm(hidden_size * 2)
        
        self.fc1 = nn.Linear(hidden_size * 2, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, n_targets)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        gru_out, _ = self.gru(x)
        attn_weights = torch.softmax(self.attention(gru_out), dim=1)
        context = torch.sum(attn_weights * gru_out, dim=1)
        context = self.layer_norm(context)
        
        x = F.relu(self.fc1(context))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        return self.fc3(x)


class TCN(nn.Module):
    def __init__(self, n_features, n_targets, num_channels=[128, 256, 256, 128], dropout=0.3):
        super().__init__()
        
        layers = []
        for i in range(len(num_channels)):
            dilation = 2 ** i
            in_ch = n_features if i == 0 else num_channels[i-1]
            out_ch = num_channels[i]
            
            layers.extend([
                nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=dilation, dilation=dilation),
                nn.BatchNorm1d(out_ch),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
        
        self.network = nn.Sequential(*layers)
        self.fc1 = nn.Linear(num_channels[-1], 128)
        self.fc2 = nn.Linear(128, n_targets)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.network(x)
        x = x.mean(dim=2)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


class WideDeepModel(nn.Module):
    def __init__(self, n_features, n_targets, deep_layers=[512, 256, 128], dropout=0.3):
        super().__init__()
        
        self.wide = nn.Linear(n_features, n_targets)
        
        deep = []
        in_size = n_features
        for hidden in deep_layers:
            deep.extend([
                nn.Linear(in_size, hidden),
                nn.BatchNorm1d(hidden),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            in_size = hidden
        
        self.deep = nn.Sequential(*deep)
        self.deep_out = nn.Linear(deep_layers[-1], n_targets)
        self.combiner = nn.Linear(n_targets * 2, n_targets)
    
    def forward(self, x):
        x_flat = x[:, -1, :]
        wide_out = self.wide(x_flat)
        deep_out = self.deep_out(self.deep(x_flat))
        combined = torch.cat([wide_out, deep_out], dim=1)
        return self.combiner(combined)


# ============================================================================
# 3. META-LEARNER
# ============================================================================

class MetaLearner(nn.Module):
    def __init__(self, n_base_models, n_targets, hidden_size=128):
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(n_base_models * n_targets, hidden_size),
            nn.BatchNorm1d(hidden_size),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.BatchNorm1d(hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size // 2, n_targets)
        )
    
    def forward(self, base_predictions):
        x = torch.cat(base_predictions, dim=1)
        return self.network(x)


# ============================================================================
# 4. ENSEMBLE MANAGER
# ============================================================================

class DeepEnsemble:
    def __init__(self, n_features, n_targets, device='cpu'):
        self.n_features = n_features
        self.n_targets = n_targets
        self.device = device
        
        self.base_models = {
            'deep_lstm': DeepLSTM(n_features, n_targets).to(device),
            'deep_cnn': DeepCNN(n_features, n_targets).to(device),
            'gru_attention': GRUAttention(n_features, n_targets).to(device),
            'tcn': TCN(n_features, n_targets).to(device),
            'wide_deep': WideDeepModel(n_features, n_targets).to(device)
        }
        
        self.meta_learner = MetaLearner(len(self.base_models), n_targets).to(device)
        self.ensemble_weights = nn.Parameter(torch.ones(len(self.base_models)) / len(self.base_models)).to(device)    #making optimizer to update them, they will learnt the best weighting between each models
        
        print(f"\nInitialized ensemble with {len(self.base_models)} base models:")
        for name, model in self.base_models.items():
            params = sum(p.numel() for p in model.parameters())
            print(f"  ✓ {name:<15}: {params:>10,} parameters")
    
    def get_all_parameters(self):
        params = []
        for model in self.base_models.values():
            params.extend(list(model.parameters()))
        params.extend(list(self.meta_learner.parameters()))
        params.append(self.ensemble_weights)
        return params


# ============================================================================
# 5. TRAINING FUNCTIONS
# ============================================================================

def train_epoch(ensemble, loader, criterion, optimizer, device):
    for model in ensemble.base_models.values():
        model.train()
    ensemble.meta_learner.train()
    
    total_loss = 0   #initializing loss at 0
    for X, y in loader:   # Each iteration, X = batch of inputs, y = batch of targets
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()  #clearing gradient from previous batch
        
        base_preds = [model(X) for model in ensemble.base_models.values()]  # heres the base_preds for each model based on ensemble weight
        stacked = ensemble.meta_learner(base_preds)   # meta model (a neural network) that learns to combine base model outputs -- using stacking method
        
        weights = F.softmax(ensemble.ensemble_weights, dim=0) #transform each weight into probablities - all weights add up to 1 
        weighted = sum(w * p for w, p in zip(weights, base_preds))
        
        final = (stacked + weighted) / 2
        loss = criterion(final, y)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ensemble.get_all_parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(loader)


def validate(ensemble, loader, criterion, device):
    for model in ensemble.base_models.values():
        model.eval()
    ensemble.meta_learner.eval()
    
    total_loss = 0
    all_preds, all_targets = [], []
    
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            
            base_preds = [model(X) for model in ensemble.base_models.values()]
            stacked = ensemble.meta_learner(base_preds)
            
            weights = F.softmax(ensemble.ensemble_weights, dim=0)
            weighted = sum(w * p for w, p in zip(weights, base_preds))
            
            final = (stacked + weighted) / 2
            loss = criterion(final, y)
            
            total_loss += loss.item()
            all_preds.append(final.cpu().numpy())
            all_targets.append(y.cpu().numpy())
    
    return total_loss / len(loader), np.vstack(all_preds), np.vstack(all_targets)


def calculate_metrics(y_true, y_pred):
    mse = np.mean((y_true - y_pred) ** 2, axis=0)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_true - y_pred), axis=0)
    
    ss_res = np.sum((y_true - y_pred) ** 2, axis=0)
    ss_tot = np.sum((y_true - np.mean(y_true, axis=0)) ** 2, axis=0)
    r2 = 1 - (ss_res / ss_tot)
    
    mape = np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + 1e-8)), axis=0) * 100
    
    return {'mse': mse, 'rmse': rmse, 'mae': mae, 'r2': r2, 'mape': mape}



# 6. MAIN TRAINING

def train_ensemble():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n{'='*70}")
    print("CDU ENSEMBLE DEEP LEARNING")
    print(f"{'='*70}")
    print(f"Device: {device}")
    
    # Load data
    df, feature_columns, target_columns = load_and_prepare_data()
    
    X = df[feature_columns].values
    y = df[target_columns].values
    
    print(f"\nData shapes: X={X.shape}, y={y.shape}")
    
    # Scale
    scaler_X = RobustScaler()
    scaler_y = StandardScaler()
    X_scaled = scaler_X.fit_transform(X)
    y_scaled = scaler_y.fit_transform(y)
    
    # Create sequences
    sequence_length = 24
    X_seq, y_seq = create_sequences(X_scaled, y_scaled, sequence_length)
    print(f"Sequences: X={X_seq.shape}, y={y_seq.shape}")
    
    # Split
    X_temp, X_test, y_temp, y_test = train_test_split(X_seq, y_seq, test_size=0.15, shuffle=False)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.176, shuffle=False)
    
    print(f"\nSplits: Train={X_train.shape[0]}, Val={X_val.shape[0]}, Test={X_test.shape[0]}")
    
    # Dataloaders
    train_loader = DataLoader(CDUDataset(X_train, y_train), batch_size=64, shuffle=True)
    val_loader = DataLoader(CDUDataset(X_val, y_val), batch_size=64, shuffle=False)
    test_loader = DataLoader(CDUDataset(X_test, y_test), batch_size=64, shuffle=False)
    
    # Initialize ensemble
    ensemble = DeepEnsemble(X_seq.shape[2], y_seq.shape[1], device)
    
    # Optimizer
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(ensemble.get_all_parameters(), lr=0.0005, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor=0.5, patience=15)
    
    # Training
    print(f"\n{'='*70}")
    print("TRAINING")
    print(f"{'='*70}")
    
    best_val_loss = float('inf')
    patience_counter = 0
    patience = 30
    
    for epoch in range(300):
        train_loss = train_epoch(ensemble, train_loader, criterion, optimizer, device)
        val_loss, val_preds, val_targets = validate(ensemble, val_loader, criterion, device)
        
        val_metrics = calculate_metrics(val_targets, val_preds)
        avg_r2 = val_metrics['r2'].mean()
        
        scheduler.step(val_loss)
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1:3d} | Train: {train_loss:.6f} | Val: {val_loss:.6f} | R²: {avg_r2:.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = {
                'base_models': {name: model.state_dict() for name, model in ensemble.base_models.items()},
                'meta_learner': ensemble.meta_learner.state_dict(),
                'weights': ensemble.ensemble_weights.data
            }
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break
    
    # Load best
    for name, state in best_state['base_models'].items():
        ensemble.base_models[name].load_state_dict(state)
    ensemble.meta_learner.load_state_dict(best_state['meta_learner'])
    ensemble.ensemble_weights.data = best_state['weights']
    
    # Test
    print(f"\n{'='*70}")
    print("TEST SET EVALUATION")
    print(f"{'='*70}")
    
    _, test_preds_scaled, test_targets_scaled = validate(ensemble, test_loader, criterion, device)
    
    test_preds = scaler_y.inverse_transform(test_preds_scaled)
    test_targets = scaler_y.inverse_transform(test_targets_scaled)
    
    metrics = calculate_metrics(test_targets, test_preds)
    
    print(f"\n{'Target':<30} | {'RMSE':>8} | {'MAE':>8} | {'R²':>7} | {'MAPE%':>7}")
    print("-" * 70)
    
    results = []
    for i, target in enumerate(target_columns):
        print(f"{target:<30} | {metrics['rmse'][i]:8.4f} | {metrics['mae'][i]:8.4f} | "
              f"{metrics['r2'][i]:7.4f} | {metrics['mape'][i]:7.2f}")
        results.append({
            'Target': target,
            'RMSE': metrics['rmse'][i],
            'MAE': metrics['mae'][i],
            'R²': metrics['r2'][i],
            'MAPE': metrics['mape'][i]
        })
    
    print("-" * 70)
    print(f"{'AVERAGE':<30} | {metrics['rmse'].mean():8.4f} | {metrics['mae'].mean():8.4f} | "
          f"{metrics['r2'].mean():7.4f} | {metrics['mape'].mean():7.2f}")
    
    results_df = pd.DataFrame(results)
    results_df.to_csv('D:/Projects/soft_sensors_CDU/datasets/results.csv', index=False)
    
    # Save
    torch.save({
        'base_models': {name: model.state_dict() for name, model in ensemble.base_models.items()},
        'meta_learner': ensemble.meta_learner.state_dict(),
        'ensemble_weights': ensemble.ensemble_weights.data,
        'scaler_X': scaler_X,
        'scaler_y': scaler_y,
        'feature_columns': feature_columns,
        'target_columns': target_columns,
        'sequence_length': sequence_length
    }, 'D:/Projects/soft_sensors_CDU/models/cdu_ensemble_final.pth')
    
    print(f"\n  'D:/Projects/soft_sensors_CDU/models/cdu_ensemble_final.pth")
    print(f"✓ Results saved to: D:/Projects/soft_sensors_CDU/datasets/results.csv",)
    
    # Ensemble weights
    print(f"\n{'='*70}")
    print("LEARNED ENSEMBLE WEIGHTS")
    print(f"{'='*70}")
    weights = F.softmax(ensemble.ensemble_weights, dim=0).cpu().detach().numpy()
    for name, weight in zip(ensemble.base_models.keys(), weights):
        print(f"  {name:<15}: {weight:.4f}")
    
    return ensemble, results_df


if __name__ == "__main__":
    ensemble, results = train_ensemble()
    
    print(f"\n{'='*70}")
    print("✓ TRAINING COMPLETE!")
    print(f"{'='*70}")
    print(f"\nFinal Average R² Score: {results['R²'].mean():.4f}")
    print(f"Best Target: {results.loc[results['R²'].idxmax(), 'Target']} (R²={results['R²'].max():.4f})")
    print(f"Worst Target: {results.loc[results['R²'].idxmin(), 'Target']} (R²={results['R²'].min():.4f})")
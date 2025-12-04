
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler, RobustScaler


class DeepLSTM(nn.Module):
    def __init__(self, n_features, n_targets, hidden_sizes=[256, 128, 64], dropout=0.3):
        super().__init__()
        
        self.lstm_layers = nn.ModuleList()
        input_size = n_features
        
        for hidden_size in hidden_sizes:
            self.lstm_layers.append(
                nn.LSTM(input_size, hidden_size, batch_first=True, bidirectional=True)
            )
            input_size = hidden_size * 2
        
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_sizes[-1] * 2, 256)
        self.bn1 = nn.BatchNorm1d(256)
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
# LOAD TRAINED MODEL
# ============================================================================

def load_trained_model(model_path="D:\Projects\soft_sensors_CDU\models\cdu_ensemble_final.pth", device='cpu'):
    """Load the trained ensemble model"""
    
    print("="*70)
    print("LOADING TRAINED MODEL")
    print("="*70)
    
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    # Get configuration
    n_features = len(checkpoint['feature_columns'])
    n_targets = len(checkpoint['target_columns'])
    sequence_length = checkpoint['sequence_length']
    
    print(f"\nModel Configuration:")
    print(f"  Features: {n_features}")
    print(f"  Targets: {n_targets}")
    print(f"  Sequence Length: {sequence_length}")
    
    # Rebuild models
    base_models = {
        'deep_lstm': DeepLSTM(n_features, n_targets).to(device),
        'deep_cnn': DeepCNN(n_features, n_targets).to(device),
        'gru_attention': GRUAttention(n_features, n_targets).to(device),
        'tcn': TCN(n_features, n_targets).to(device),
        'wide_deep': WideDeepModel(n_features, n_targets).to(device)
    }
    
    # Load weights
    for name, model in base_models.items():
        model.load_state_dict(checkpoint['base_models'][name])
        model.eval()
    
    # Load meta-learner
    meta_learner = MetaLearner(len(base_models), n_targets).to(device)
    meta_learner.load_state_dict(checkpoint['meta_learner'])
    meta_learner.eval()
    
    # Load ensemble weights
    ensemble_weights = checkpoint['ensemble_weights'].to(device)
    
    # Load scalers
    scaler_X = checkpoint['scaler_X']
    scaler_y = checkpoint['scaler_y']
    
    # Get column names
    feature_columns = checkpoint['feature_columns']
    target_columns = checkpoint['target_columns']
    
    print(f"\n✓ Model loaded successfully!")
    print(f"\nTarget Variables:")
    for i, target in enumerate(target_columns, 1):
        print(f"  {i}. {target}")
    
    # Show ensemble weights
    print(f"\nEnsemble Weights:")
    weights = F.softmax(ensemble_weights, dim=0).cpu().numpy()
    for name, weight in zip(base_models.keys(), weights):
        print(f"  {name:<15}: {weight:.4f}")
    
    return {
        'base_models': base_models,
        'meta_learner': meta_learner,
        'ensemble_weights': ensemble_weights,
        'scaler_X': scaler_X,
        'scaler_y': scaler_y,
        'feature_columns': feature_columns,
        'target_columns': target_columns,
        'sequence_length': sequence_length,
        'device': device
    }


# ============================================================================
# INFERENCE FUNCTION
# ============================================================================

def predict(model_dict, recent_data):
    """
    Make predictions using the ensemble model
    
    Parameters:
    -----------
    model_dict : dict
        Dictionary containing loaded model and scalers
    recent_data : pd.DataFrame
        Recent process data (last sequence_length timesteps)
        Must contain all feature columns
    
    Returns:
    --------
    predictions : dict
        Dictionary of predicted quality parameters
    """
    
    device = model_dict['device']
    sequence_length = model_dict['sequence_length']
    feature_columns = model_dict['feature_columns']
    target_columns = model_dict['target_columns']
    
    # Prepare input
    if len(recent_data) < sequence_length:
        raise ValueError(f"Need at least {sequence_length} timesteps, got {len(recent_data)}")
    
    # Get last sequence_length rows
    X = recent_data[feature_columns].values[-sequence_length:]
    
    # Scale input
    X_scaled = model_dict['scaler_X'].transform(X)
    X_tensor = torch.FloatTensor(X_scaled).unsqueeze(0).to(device)  # Add batch dimension
    
    # Get predictions from all base models
    with torch.no_grad():
        base_predictions = []
        for model in model_dict['base_models'].values():
            pred = model(X_tensor)
            base_predictions.append(pred)
        
        # Stacking prediction
        stacked_pred = model_dict['meta_learner'](base_predictions)
        
        # Weighted averaging
        weights = F.softmax(model_dict['ensemble_weights'], dim=0)
        weighted_pred = sum(w * p for w, p in zip(weights, base_predictions))
        
        # Final prediction (average of both)
        final_pred_scaled = ((stacked_pred + weighted_pred) / 2).cpu().numpy()
    
    # Inverse transform
    final_pred = model_dict['scaler_y'].inverse_transform(final_pred_scaled)[0]
    
    # Create predictions dictionary
    predictions = {target: float(pred) for target, pred in zip(target_columns, final_pred)}
    
    return predictions


# ============================================================================
# TEST ON DATASET
# ============================================================================

def test_on_dataset(
    model_path="D:/Projects/soft_sensors_CDU/models/cdu_ensemble_final.pth",
    data_path="D:/Projects/soft_sensors_CDU/datasets/cleaned_CDU_full_dataset_1.csv",
    n_samples=10
):
    """Test the model on random samples from the dataset"""
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Load model
    model_dict = load_trained_model(model_path, device)
    
    # Load data
    print(f"\n{'='*70}")
    print("LOADING TEST DATA")
    print(f"{'='*70}")
    
    df = pd.read_csv(data_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    sequence_length = model_dict['sequence_length']
    target_columns = model_dict['target_columns']
    
    print(f"Dataset size: {len(df)} timesteps")
    print(f"Testing on {n_samples} random samples\n")
    
    # Randomly select samples (ensuring enough history)
    valid_indices = range(sequence_length, len(df))
    test_indices = np.random.choice(valid_indices, size=min(n_samples, len(valid_indices)), replace=False)
    
    # Test predictions
    print(f"{'='*70}")
    print("INFERENCE RESULTS")
    print(f"{'='*70}\n")
    
    results = []
    
    for idx in test_indices:
        # Get recent data (sequence_length timesteps before idx)
        recent_data = df.iloc[idx-sequence_length:idx]
        
        # Make prediction
        predictions = predict(model_dict, recent_data)
        
        # Get actual values
        actual_values = df.iloc[idx][target_columns].to_dict()
        
        # Calculate errors
        errors = {target: abs(predictions[target] - actual_values[target]) 
                 for target in target_columns}
        
        # Store results
        results.append({
            'timestamp': df.iloc[idx]['timestamp'],
            'predictions': predictions,
            'actual': actual_values,
            'errors': errors
        })
        
        # Print results
        print(f"Sample {len(results)} - Timestamp: {df.iloc[idx]['timestamp']}")
        print("-" * 70)
        print(f"{'Target':<30} | {'Predicted':>10} | {'Actual':>10} | {'Error':>10}")
        print("-" * 70)
        
        for target in target_columns:
            pred = predictions[target]
            actual = actual_values[target]
            error = errors[target]
            error_pct = (error / abs(actual)) * 100 if actual != 0 else 0
            
            print(f"{target:<30} | {pred:>10.4f} | {actual:>10.4f} | {error:>10.4f} ({error_pct:>5.2f}%)")
        
        print("\n")
    
    # Summary statistics
    print(f"{'='*70}")
    print("SUMMARY STATISTICS")
    print(f"{'='*70}\n")
    
    for target in target_columns:
        all_errors = [r['errors'][target] for r in results]
        all_actuals = [r['actual'][target] for r in results]
        
        mean_error = np.mean(all_errors)
        mean_actual = np.mean(all_actuals)
        mape = np.mean([e / abs(a) * 100 for e, a in zip(all_errors, all_actuals) if a != 0])
        
        print(f"{target:<30}: MAE={mean_error:>8.4f}, MAPE={mape:>6.2f}%")
    
    return results


# ============================================================================
# SINGLE PREDICTION EXAMPLE
# ============================================================================

def predict_single_example(
    model_path="D:/Projects/soft_sensors_CDU/models/cdu_ensemble_final.pth",
    data_path= "D:/Projects/soft_sensors_CDU/datasets/cleaned_CDU_full_dataset_1.csv"
):
    """Make a single prediction on the most recent data"""
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Load model
    model_dict = load_trained_model(model_path, device)
    
    # Load data
    df = pd.read_csv(data_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    sequence_length = model_dict['sequence_length']
    
    # Get most recent data
    recent_data = df.tail(sequence_length)
    
    print(f"\n{'='*70}")
    print("SINGLE PREDICTION - MOST RECENT DATA")
    print(f"{'='*70}")
    print(f"\nUsing data from: {recent_data.iloc[0]['timestamp']} to {recent_data.iloc[-1]['timestamp']}")
    
    # Make prediction
    predictions = predict(model_dict, recent_data)
    
    print(f"\nPredicted Quality Parameters:")
    print("-" * 70)
    for target, value in predictions.items():
        print(f"{target:<30}: {value:>10.4f}")
    
    return predictions


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    
    print("\n" + "="*70)
    print("CDU ENSEMBLE MODEL - INFERENCE TESTING")
    print("="*70 + "\n")
    
    # Test 1: Multiple random samples
    print("TEST 1: Testing on 10 random samples from dataset\n")
    results = test_on_dataset(n_samples=10)
    
    # Test 2: Single prediction on most recent data
    print("\n" + "="*70)
    print("TEST 2: Single prediction on most recent data\n")
    prediction = predict_single_example()
    
    print("\n" + "="*70)
    print("✓ INFERENCE TESTING COMPLETE!")
    print("="*70)
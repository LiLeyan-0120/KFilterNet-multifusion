import torch
import torch.nn as nn
from typing import Optional, Tuple

class MLP(nn.Module):
    """M l p."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int=3, dropout: float=0.1):
        super(MLP, self).__init__()
        layers = []
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout))
        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

class NoiseNetwork(nn.Module):
    """Noise network."""

    def __init__(self, input_dim: int, state_dim: int, hidden_dim: int=128, num_layers: int=3, dropout: float=0.1):
        super(NoiseNetwork, self).__init__()
        self.state_dim = state_dim
        self.network = MLP(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=state_dim, num_layers=num_layers, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward."""
        log_noise = self.network(x)
        noise = torch.nn.functional.softplus(log_noise)
        noise = torch.clamp(noise, min=0.0001, max=100.0)
        return noise

class StateTransitionNetwork(nn.Module):
    """State transition network."""

    def __init__(self, input_dim: int, state_dim: int, hidden_dim: int=128, num_layers: int=3, dropout: float=0.1):
        super(StateTransitionNetwork, self).__init__()
        self.state_dim = state_dim
        self.network = MLP(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=state_dim * state_dim, num_layers=num_layers, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward."""
        batch_size, seq_len = (x.shape[0], x.shape[1])
        delta_F_flat = self.network(x)
        F = delta_F_flat.view(batch_size, seq_len, self.state_dim, self.state_dim)
        F = self._enforce_stability(F)
        return F

    def _enforce_stability(self, F: torch.Tensor, epsilon: float=1e-06) -> torch.Tensor:
        """Enforce stability."""
        batch_size, seq_len = (F.shape[0], F.shape[1])
        if torch.isinf(F).any() or torch.isnan(F).any():
            print('Warning: state transition matrix F contains inf or NaN; falling back to identity.')
            eye = torch.eye(self.state_dim, device=F.device, dtype=F.dtype)
            return eye.unsqueeze(0).unsqueeze(0).expand(batch_size, seq_len, -1, -1)
        F_stable = F.clone()
        for i in range(batch_size):
            for j in range(seq_len):
                try:
                    eigenvalues = torch.linalg.eigvals(F[i, j])
                    if torch.isinf(eigenvalues).any() or torch.isnan(eigenvalues).any():
                        print(f'Warning: eigenvalue computation produced inf or NaN (batch={i}, seq={j}).')
                        F_stable[i, j] = torch.eye(self.state_dim, device=F.device, dtype=F.dtype)
                        continue
                    max_eigenvalue = torch.max(torch.abs(eigenvalues))
                    if max_eigenvalue > 1 - epsilon:
                        scaling_factor = (1 - epsilon) / (max_eigenvalue + epsilon)
                        F_stable[i, j] = F[i, j] * scaling_factor
                except RuntimeError as e:
                    print(f'Warning: eigenvalue computation failed (batch={i}, seq={j}): {e}')
                    F_stable[i, j] = torch.eye(self.state_dim, device=F.device, dtype=F.dtype)
        return F_stable

class KalmanGainNetwork(nn.Module):
    """Kalman gain network."""

    def __init__(self, input_dim: int, state_dim: int, obs_dim: int, hidden_dim: int=128, num_layers: int=3, dropout: float=0.1):
        super(KalmanGainNetwork, self).__init__()
        self.state_dim = state_dim
        self.obs_dim = obs_dim
        self.network = MLP(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=state_dim * obs_dim, num_layers=num_layers, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward."""
        batch_size, seq_len = (x.shape[0], x.shape[1])
        K_flat = self.network(x)
        K = K_flat.view(batch_size, seq_len, self.state_dim, self.obs_dim)
        return K

class ObservationMatrixNetwork(nn.Module):
    """Observation matrix network."""

    def __init__(self, input_dim: int, state_dim: int, obs_dim: int, hidden_dim: int=128, num_layers: int=3, dropout: float=0.1):
        super(ObservationMatrixNetwork, self).__init__()
        self.state_dim = state_dim
        self.obs_dim = obs_dim
        self.network = MLP(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=obs_dim * state_dim, num_layers=num_layers, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward."""
        batch_size, seq_len = (x.shape[0], x.shape[1])
        delta_H_flat = self.network(x)
        H = delta_H_flat.view(batch_size, seq_len, self.obs_dim, self.state_dim)
        return H

class HistoryEncoder(nn.Module):
    """History encoder."""

    def __init__(self, state_dim: int, obs_dim: int, hidden_dim: int=128, num_layers: int=2, dropout: float=0.1):
        super(HistoryEncoder, self).__init__()
        self.gru = nn.GRU(input_size=obs_dim, hidden_size=hidden_dim, num_layers=num_layers, dropout=dropout if num_layers > 1 else 0, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, observations: torch.Tensor, lengths: Optional[torch.Tensor]=None) -> torch.Tensor:
        """Forward."""
        _, hidden = self.gru(observations)
        encoded = hidden[-1]
        encoded = self.dropout(encoded)
        return encoded

class CovarianceNetwork(nn.Module):
    """Covariance network."""

    def __init__(self, input_dim: int, state_dim: int, hidden_dim: int=128, num_layers: int=3, dropout: float=0.1):
        super(CovarianceNetwork, self).__init__()
        self.state_dim = state_dim
        self.network = MLP(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=state_dim + state_dim * (state_dim - 1) // 2, num_layers=num_layers, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward."""
        batch_size = x.shape[0]
        output = self.network(x)
        diag = output[:, :self.state_dim]
        corr_coeffs = output[:, self.state_dim:]
        cov_matrix = torch.zeros(batch_size, self.state_dim, self.state_dim, device=x.device)
        diag = torch.clamp(diag, min=-5, max=5)
        cov_matrix[:, torch.arange(self.state_dim), torch.arange(self.state_dim)] = torch.nn.functional.softplus(diag)
        if self.state_dim > 1:
            triu_indices = torch.triu_indices(self.state_dim, self.state_dim, offset=1)
            corr_coeffs = torch.clamp(corr_coeffs, min=-10, max=10)
            cov_matrix[:, triu_indices[0], triu_indices[1]] = corr_coeffs
            cov_matrix[:, triu_indices[1], triu_indices[0]] = corr_coeffs
        cov_matrix = self._ensure_positive_definite(cov_matrix)
        return cov_matrix

    def _ensure_positive_definite(self, cov_matrix: torch.Tensor, epsilon: float=0.0001) -> torch.Tensor:
        """Ensure positive definite."""
        eye = torch.eye(self.state_dim, device=cov_matrix.device).unsqueeze(0)
        cov_matrix = cov_matrix + epsilon * eye
        cov_matrix = torch.clamp(cov_matrix, min=-1000, max=1000)
        return cov_matrix

class InitialStateComputer(nn.Module):
    """Initial state computer."""

    def __init__(self, state_dim: int, obs_dim: int, dt: float=0.1):
        super(InitialStateComputer, self).__init__()
        self.state_dim = state_dim
        self.obs_dim = obs_dim
        self.dt = dt

    def forward(self, initial_obs_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward."""
        batch_size = initial_obs_seq.shape[0]
        num_obs = initial_obs_seq.shape[1]
        positions = initial_obs_seq[:, :, :3]
        t = torch.arange(num_obs, device=initial_obs_seq.device).float() * self.dt
        A = torch.stack([torch.ones(num_obs, device=initial_obs_seq.device), t, 0.5 * t ** 2], dim=1)
        ATA = A.T @ A
        ATA_inv = torch.inverse(ATA)
        state = torch.zeros(batch_size, self.state_dim, device=initial_obs_seq.device)
        for b in range(batch_size):
            for dim in range(3):
                y = positions[b, :, dim]
                params = ATA_inv @ (A.T @ y)
                state[b, dim] = params[0]
                state[b, dim + 3] = params[1]
                state[b, dim + 6] = params[2]
        fitted_positions = torch.zeros_like(positions)
        for b in range(batch_size):
            for dim in range(3):
                p0 = state[b, dim]
                v0 = state[b, dim + 3]
                a0 = state[b, dim + 6]
                fitted_positions[b, :, dim] = p0 + v0 * t + 0.5 * a0 * t ** 2
        residuals = positions - fitted_positions
        residual_var = torch.var(residuals, dim=1)
        cov_diag = torch.ones(batch_size, self.state_dim, device=initial_obs_seq.device)
        cov_diag[:, 0:3] = residual_var
        cov_diag[:, 3:6] = residual_var / self.dt ** 2
        cov_diag[:, 6:9] = residual_var / (0.25 * self.dt ** 4)
        min_cov = 0.0001
        cov_diag = torch.clamp(cov_diag, min=min_cov)
        cov = torch.diag_embed(cov_diag)
        return (state, cov)

class MultiHeadHistoryEncoder(nn.Module):
    """Multi head history encoder."""

    def __init__(self, state_dim: int, obs_dim: int, max_sensors: int, hidden_dim: int, num_layers: int=2, dropout: float=0.1):
        super().__init__()
        self.state_dim = state_dim
        self.obs_dim = obs_dim
        self.max_sensors = max_sensors
        self.hidden_dim = hidden_dim
        self.shared_gru = nn.GRU(input_size=obs_dim, hidden_size=hidden_dim, num_layers=num_layers, dropout=dropout if num_layers > 1 else 0, bidirectional=False, batch_first=True)
        self.shared_mlp_head = MLP(input_dim=hidden_dim, hidden_dim=hidden_dim, output_dim=hidden_dim, num_layers=2, dropout=dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, observations: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Forward."""
        batch_size, seq_len, max_sensors, obs_dim = observations.shape
        encoded_features = torch.zeros(batch_size, seq_len, max_sensors, self.hidden_dim, device=observations.device)
        for s in range(max_sensors):
            obs_s = observations[:, :, s, :]
            mask_s = mask[:, :, s]
            masked_obs = obs_s * mask_s.unsqueeze(-1)
            h0 = torch.zeros(self.shared_gru.num_layers, batch_size, self.hidden_dim, device=observations.device)
            gru_output, _ = self.shared_gru(masked_obs, h0)
            mlp_output = self.shared_mlp_head(gru_output)
            encoded_features[:, :, s, :] = mlp_output
        return encoded_features

class MultiHeadNoisePredictor(nn.Module):
    """Multi head noise predictor."""

    def __init__(self, hidden_dim: int, output_dim: int, max_sensors: int, num_layers: int=3, dropout: float=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.max_sensors = max_sensors
        self.shared_mlp = MLP(input_dim=hidden_dim, hidden_dim=hidden_dim, output_dim=output_dim, num_layers=num_layers, dropout=dropout)

    def forward(self, sensor_features: torch.Tensor) -> torch.Tensor:
        """Forward."""
        batch_size, seq_len, max_sensors, hidden_dim = sensor_features.shape
        flattened_features = sensor_features.view(-1, hidden_dim)
        predictions = self.shared_mlp(flattened_features)
        noise_predictions = predictions.view(batch_size, seq_len, max_sensors, self.output_dim)
        return noise_predictions

class MultiHeadKalmanGainPredictor(nn.Module):
    """Multi head kalman gain predictor."""

    def __init__(self, hidden_dim: int, state_dim: int, obs_dim: int, max_sensors: int, num_layers: int=3, dropout: float=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.state_dim = state_dim
        self.obs_dim = obs_dim
        self.max_sensors = max_sensors
        self.shared_mlp = MLP(input_dim=hidden_dim, hidden_dim=hidden_dim, output_dim=state_dim * obs_dim, num_layers=num_layers, dropout=dropout)
        self.layer_norm = nn.LayerNorm(state_dim * obs_dim)

    def forward(self, sensor_features: torch.Tensor) -> torch.Tensor:
        """Forward."""
        batch_size, seq_len, max_sensors, hidden_dim = sensor_features.shape
        flattened_features = sensor_features.view(-1, hidden_dim)
        predictions = self.shared_mlp(flattened_features)
        predictions = self.layer_norm(predictions)
        K_predictions = predictions.view(batch_size, seq_len, max_sensors, self.state_dim, self.obs_dim)
        return K_predictions

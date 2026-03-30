import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict, Any
import logging
from enum import Enum
from .components.kalman_components import NoiseNetwork, StateTransitionNetwork, KalmanGainNetwork, ObservationMatrixNetwork, CovarianceNetwork, MLP, InitialStateComputer
logger = logging.getLogger(__name__)

class ModuleType(Enum):
    """Supported module implementation types."""
    LEARNABLE = 'learnable'
    FIXED = 'fixed'
    SEMI_FIXED = 'semi_fixed'
    HYBRID = 'hybrid'

class MultiHeadFeatureProcessor(nn.Module):
    """Multi head feature processor."""

    def __init__(self, feature_dim: int, hidden_dim: int, max_sensors: int, num_layers: int=2, dropout: float=0.1):
        super().__init__()
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.max_sensors = max_sensors
        self.shared_mlp = nn.Sequential(nn.Linear(feature_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout))

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Forward."""
        batch_size, max_sensors, feature_dim = features.shape
        flattened_features = features.reshape(-1, feature_dim)
        flattened_mask = mask.reshape(-1)
        processed = self.shared_mlp(flattened_features)
        processed = processed * flattened_mask.unsqueeze(-1)
        processed_features = processed.reshape(batch_size, max_sensors, self.hidden_dim)
        return processed_features

class MultiHeadNoisePredictor(nn.Module):
    """Multi head noise predictor."""

    def __init__(self, hidden_dim: int, output_dim: int, max_sensors: int, num_layers: int=3, dropout: float=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.max_sensors = max_sensors
        self.shared_mlp = MLP(input_dim=hidden_dim, hidden_dim=hidden_dim, output_dim=output_dim, num_layers=num_layers, dropout=dropout)

    def forward(self, sensor_features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Forward."""
        batch_size, max_sensors, hidden_dim = sensor_features.shape
        flattened_features = sensor_features.reshape(-1, hidden_dim)
        flattened_mask = mask.reshape(-1)
        predictions = self.shared_mlp(flattened_features)
        predictions = predictions * flattened_mask.unsqueeze(-1)
        noise_predictions = predictions.reshape(batch_size, max_sensors, self.output_dim)
        return noise_predictions

class KFilterNet_multifusion_stepInput(nn.Module):
    """Step-input multi-sensor Kalman filtering network."""

    def __init__(self, config):
        super(KFilterNet_multifusion_stepInput, self).__init__()
        self.config = config
        self.state_dim = config.model.state_dim
        self.obs_dim = config.model.obs_dim
        self.hidden_dim = config.model.hidden_dim
        self.max_sensors = getattr(config.data, 'max_sensors', 4)
        self.H_type = getattr(config.model, 'H_type', ModuleType.FIXED.value)
        self.K_type = getattr(config.model, 'K_type', ModuleType.LEARNABLE.value)
        self.F_type = getattr(config.model, 'F_type', ModuleType.LEARNABLE.value)
        self.Q_type = getattr(config.model, 'Q_type', ModuleType.LEARNABLE.value)
        self.R_type = getattr(config.model, 'R_type', ModuleType.LEARNABLE.value)
        self.init_type = getattr(config.model, 'init_type', ModuleType.LEARNABLE.value)
        self.feature_dim = self.obs_dim + self.obs_dim + self.state_dim
        self.multi_head_feature_processor = MultiHeadFeatureProcessor(feature_dim=self.feature_dim, hidden_dim=self.hidden_dim, max_sensors=self.max_sensors, num_layers=self.config.model.num_layers, dropout=self.config.model.dropout)
        self._init_H_module()
        self._init_K_module()
        self._init_F_module()
        self._init_Q_module()
        self._init_R_module()
        self._init_initial_module()
        self._print_config()

    def _init_H_module(self):
        """Init h module."""
        if self.H_type == ModuleType.FIXED.value:
            self.register_buffer('H_base', self._create_fixed_observation_matrix())
            self.H_net = None
        else:
            self.register_buffer('H_base', self._create_fixed_observation_matrix())
            self.H_net = None

    def _init_K_module(self):
        """Init k module."""
        if self.K_type == ModuleType.LEARNABLE.value:
            self.multi_head_K_predictor = MultiHeadNoisePredictor(hidden_dim=self.hidden_dim, output_dim=self.state_dim * self.obs_dim, max_sensors=self.max_sensors, num_layers=self.config.model.num_layers, dropout=self.config.model.dropout)
            self.use_learned_K = True
        else:
            self.multi_head_K_predictor = None
            self.use_learned_K = False

    def _init_F_module(self):
        """Init f module."""
        if self.F_type == ModuleType.LEARNABLE.value:
            self.F_net = StateTransitionNetwork(input_dim=self.hidden_dim, state_dim=self.state_dim, hidden_dim=self.hidden_dim, num_layers=self.config.model.num_layers, dropout=self.config.model.dropout)
            self.F_base = None
        elif self.F_type == ModuleType.FIXED.value:
            self.register_buffer('F_base', self._create_fixed_transition_matrix())
            self.F_net = None
        else:
            self.register_buffer('F_base', self._create_fixed_transition_matrix())
            self.F_net = StateTransitionNetwork(input_dim=self.hidden_dim, state_dim=self.state_dim, hidden_dim=self.hidden_dim, num_layers=2, dropout=self.config.model.dropout)

    def _init_Q_module(self):
        """Init q module."""
        if self.Q_type == ModuleType.LEARNABLE.value:
            self.Q_net = NoiseNetwork(input_dim=self.hidden_dim, state_dim=self.state_dim, hidden_dim=self.hidden_dim, num_layers=self.config.model.num_layers, dropout=self.config.model.dropout)
            self.Q_fixed = None
        elif self.Q_type == ModuleType.FIXED.value:
            self.Q_net = None
            self.register_buffer('Q_fixed', torch.eye(self.state_dim) * 0.1)
        else:
            self.register_buffer('Q_fixed', torch.eye(self.state_dim) * 0.1)
            self.Q_net = NoiseNetwork(input_dim=self.hidden_dim, state_dim=self.state_dim, hidden_dim=self.hidden_dim, num_layers=3, dropout=self.config.model.dropout)

    def _init_R_module(self):
        """Init r module."""
        if self.R_type == ModuleType.LEARNABLE.value:
            self.multi_head_R_predictor = MultiHeadNoisePredictor(hidden_dim=self.hidden_dim, output_dim=self.obs_dim, max_sensors=self.max_sensors, num_layers=self.config.model.num_layers, dropout=self.config.model.dropout)
            self.R_fixed = None
        elif self.R_type == ModuleType.FIXED.value:
            self.multi_head_R_predictor = None
            self.register_buffer('R_fixed', torch.eye(self.obs_dim) * 0.5)
        else:
            self.register_buffer('R_fixed', torch.eye(self.obs_dim) * 0.5)
            self.multi_head_R_predictor = MultiHeadNoisePredictor(hidden_dim=self.hidden_dim, output_dim=self.obs_dim, max_sensors=self.max_sensors, num_layers=3, dropout=self.config.model.dropout)

    def _init_initial_module(self):
        """Init initial module."""
        if self.init_type == ModuleType.LEARNABLE.value:
            self.initial_state_net = MLP(input_dim=self.obs_dim, hidden_dim=self.hidden_dim, output_dim=self.state_dim, num_layers=2, dropout=self.config.model.dropout)
            self.initial_cov_net = CovarianceNetwork(input_dim=self.obs_dim, state_dim=self.state_dim, hidden_dim=self.hidden_dim, num_layers=2, dropout=self.config.model.dropout)
            self.initial_state_computer = None
        else:
            self.initial_state_net = None
            self.initial_cov_net = None
            self.initial_state_computer = InitialStateComputer(state_dim=self.state_dim, obs_dim=self.obs_dim, dt=0.1)

    def _print_config(self):
        """Print the active model configuration."""
        print('\n' + '=' * 50)
        print('KFilterNet_multifusion_stepInput configuration:')
        print('=' * 50)
        print(f'  State dimension: {self.state_dim}')
        print(f'  Observation dimension: {self.obs_dim}')
        print(f'  Hidden dimension: {self.hidden_dim}')
        print(f'  Max sensors: {self.max_sensors}')
        print(f'  Feature dimension: {self.feature_dim}')
        print(f'  K module type: {self.K_type}')
        print(f'  H module type: {self.H_type}')
        print(f'  F module type: {self.F_type}')
        print(f'  Q module type: {self.Q_type}')
        print(f'  R module type: {self.R_type}')
        print(f'  Initial state type: {self.init_type}')
        print('=' * 50 + '\n')

    def _create_fixed_observation_matrix(self):
        """Create fixed observation matrix."""
        H = torch.zeros(self.obs_dim, self.state_dim)
        H[0:3, 0:3] = torch.eye(3)
        return H

    def _create_fixed_transition_matrix(self):
        """Create fixed transition matrix."""
        F = torch.eye(self.state_dim)
        dt = self.config.data.dt
        F[0:3, 3:6] = torch.eye(3) * dt
        F[0:3, 6:9] = 0.5 * torch.eye(3) * dt ** 2
        F[3:6, 6:9] = torch.eye(3) * dt
        return F

    def forward(self, observations: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """Forward."""
        batch_size, seq_len, max_sensors, obs_dim = observations.shape
        state_pred, cov_pred = self._compute_initial_state(observations, mask)
        states = torch.zeros(batch_size, seq_len, self.state_dim, device=observations.device)
        covariances = torch.zeros(batch_size, seq_len, self.state_dim, self.state_dim, device=observations.device)
        K_actual = torch.zeros(batch_size, seq_len, max_sensors, self.state_dim, self.obs_dim, device=observations.device)
        prior_states = torch.zeros(batch_size, seq_len, self.state_dim, device=observations.device)
        posterior_states = torch.zeros(batch_size, seq_len, self.state_dim, device=observations.device)
        predicted_obs = torch.zeros(batch_size, seq_len, max_sensors, self.obs_dim, device=observations.device)
        H_all = torch.zeros(batch_size, seq_len, self.obs_dim, self.state_dim, device=observations.device)
        F_all = torch.zeros(batch_size, seq_len, self.state_dim, self.state_dim, device=observations.device)
        Q_all = torch.zeros(batch_size, seq_len, self.state_dim, self.state_dim, device=observations.device)
        R_all = torch.zeros(batch_size, seq_len, max_sensors, self.obs_dim, self.obs_dim, device=observations.device)
        prev_obs = self._get_first_valid_obs(observations, mask)
        H_t = self.H_base.unsqueeze(0).expand(batch_size, -1, -1)
        for t in range(seq_len):
            obs_t = observations[:, t]
            mask_t = mask[:, t]
            pred_obs_t = torch.bmm(H_t, state_pred.unsqueeze(2)).squeeze(2)
            predicted_obs[:, t] = pred_obs_t.unsqueeze(1).expand(-1, max_sensors, -1)
            sensor_features = self._compute_multi_head_features(obs_t, prev_obs, pred_obs_t, state_pred, states, t, batch_size, mask_t)
            processed_features = self.multi_head_feature_processor(sensor_features, mask_t)
            fused_features = self._compute_fused_features(processed_features, mask_t)
            H_t = self._predict_H(batch_size)
            H_all[:, t] = H_t
            F_t = self._predict_F(fused_features, batch_size)
            F_all[:, t] = F_t
            Q_t = self._predict_Q(fused_features, batch_size)
            Q_all[:, t] = Q_t
            R_t = self._predict_R_multihead(processed_features, mask_t, batch_size)
            R_all[:, t] = R_t
            if self.use_learned_K:
                K_t = self._predict_K_multihead(processed_features, mask_t, batch_size)
            else:
                K_t = None
            updated_state, updated_cov, K_t_actual = self._multi_sensor_update(obs_t, mask_t, state_pred, cov_pred, H_t, R_t, K_t)
            states[:, t] = updated_state
            covariances[:, t] = updated_cov
            prior_states[:, t] = state_pred
            posterior_states[:, t] = updated_state
            K_actual[:, t] = K_t_actual
            state_pred = torch.bmm(F_t, updated_state.unsqueeze(2)).squeeze(2)
            cov_pred = torch.bmm(torch.bmm(F_t, updated_cov), F_t.transpose(1, 2)) + Q_t
            prev_obs = self._fuse_observations(obs_t, mask_t)
        info = {'kalman_gains': K_actual, 'observation_matrices': H_all, 'transition_matrices': F_all, 'process_noise': Q_all, 'observation_noise': R_all, 'prior_states': prior_states, 'posterior_states': posterior_states, 'predicted_obs': predicted_obs}
        return (states, covariances, info)

    def _get_first_valid_obs(self, observations: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Get first valid obs."""
        batch_size, seq_len, max_sensors, obs_dim = observations.shape
        first_obs = torch.zeros(batch_size, max_sensors, obs_dim, device=observations.device)
        for b in range(batch_size):
            for t in range(seq_len):
                valid_sensors = torch.where(mask[b, t] > 0)[0]
                if len(valid_sensors) > 0:
                    first_obs[b] = observations[b, t]
                    break
        return first_obs

    def _fuse_observations(self, obs_t: torch.Tensor, mask_t: torch.Tensor) -> torch.Tensor:
        """Fuse observations."""
        batch_size, max_sensors, obs_dim = obs_t.shape
        masked_obs = obs_t * mask_t.unsqueeze(-1)
        obs_norms = torch.norm(masked_obs, p=2, dim=-1, keepdim=True)
        obs_norms = obs_norms * mask_t.unsqueeze(-1)
        total_weights = obs_norms.sum(dim=1, keepdim=True)
        total_weights = torch.clamp(total_weights, min=1e-06)
        weighted_obs = masked_obs * obs_norms
        summed_obs = weighted_obs.sum(dim=1)
        fused_obs = summed_obs / total_weights.squeeze(1)
        return fused_obs.unsqueeze(1).expand(-1, max_sensors, -1)

    def _compute_multi_head_features(self, obs_t: torch.Tensor, prev_obs: torch.Tensor, pred_obs_t: torch.Tensor, state_pred: torch.Tensor, states: torch.Tensor, t: int, batch_size: int, mask_t: torch.Tensor) -> torch.Tensor:
        """Compute multi head features."""
        max_sensors = obs_t.shape[1]
        f1 = obs_t - prev_obs
        pred_obs_t_expanded = pred_obs_t.unsqueeze(1).expand(-1, max_sensors, -1)
        f2 = obs_t - pred_obs_t_expanded
        if t == 0:
            f4 = torch.zeros(batch_size, self.state_dim, device=obs_t.device)
        else:
            f4 = states[:, t - 1] - state_pred
        f4_expanded = f4.unsqueeze(1).expand(-1, max_sensors, -1)
        features = torch.cat([f1, f2, f4_expanded], dim=-1)
        features = features * mask_t.unsqueeze(-1)
        return features

    def _compute_fused_features(self, sensor_features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Compute fused features."""
        batch_size, max_sensors, hidden_dim = sensor_features.shape
        masked_features = sensor_features * mask.unsqueeze(-1)
        feature_norms = torch.norm(masked_features, p=2, dim=-1, keepdim=True)
        feature_norms = feature_norms * mask.unsqueeze(-1)
        total_weights = feature_norms.sum(dim=1, keepdim=True)
        total_weights = torch.clamp(total_weights, min=1e-06)
        weighted_features = masked_features * feature_norms
        summed_features = weighted_features.sum(dim=1)
        fused_features = summed_features / total_weights.squeeze(1)
        return fused_features

    def _predict_H(self, batch_size: int) -> torch.Tensor:
        """Predict h."""
        return self.H_base.unsqueeze(0).expand(batch_size, -1, -1)

    def _predict_K_multihead(self, sensor_features: torch.Tensor, mask: torch.Tensor, batch_size: int) -> torch.Tensor:
        """Predict k multihead."""
        K_flat = self.multi_head_K_predictor(sensor_features, mask)
        K_all = K_flat.view(batch_size, self.max_sensors, self.state_dim, self.obs_dim)
        return K_all

    def _predict_F(self, fused_features: torch.Tensor, batch_size: int) -> torch.Tensor:
        """Predict f."""
        if self.F_type == ModuleType.LEARNABLE.value:
            fused_features = fused_features.unsqueeze(1)
            return self.F_net(fused_features).squeeze(1)
        elif self.F_type == ModuleType.FIXED.value:
            return self.F_base.unsqueeze(0).expand(batch_size, -1, -1)
        else:
            fused_features = fused_features.unsqueeze(1)
            F_delta = self.F_net(fused_features).squeeze(1)
            F_base = self.F_base.unsqueeze(0).expand(batch_size, -1, -1)
            return F_base + F_delta

    def _predict_Q(self, fused_features: torch.Tensor, batch_size: int) -> torch.Tensor:
        """Predict q."""
        if self.Q_type == ModuleType.LEARNABLE.value:
            fused_features = fused_features.unsqueeze(1)
            Q_diag = self.Q_net(fused_features).squeeze(1)
            return torch.diag_embed(Q_diag)
        elif self.Q_type == ModuleType.FIXED.value:
            return self.Q_fixed.unsqueeze(0).expand(batch_size, -1, -1)
        else:
            Q_base = self.Q_fixed.unsqueeze(0).expand(batch_size, -1, -1)
            fused_features = fused_features.unsqueeze(1)
            Q_residual_diag = self.Q_net(fused_features).squeeze(1)
            Q_residual = torch.diag_embed(Q_residual_diag)
            return Q_base + Q_residual

    def _predict_R_multihead(self, sensor_features: torch.Tensor, mask: torch.Tensor, batch_size: int) -> torch.Tensor:
        """Predict r multihead."""
        if self.R_type == ModuleType.LEARNABLE.value:
            R_diag = self.multi_head_R_predictor(sensor_features, mask)
            R_diag = F.softplus(R_diag) + 1e-06
            return torch.diag_embed(R_diag)
        elif self.R_type == ModuleType.FIXED.value:
            return self.R_fixed.unsqueeze(0).unsqueeze(0).expand(batch_size, self.max_sensors, -1, -1)
        else:
            R_base = self.R_fixed.unsqueeze(0).unsqueeze(0).expand(batch_size, self.max_sensors, -1, -1)
            R_residual_diag = self.multi_head_R_predictor(sensor_features, mask)
            R_residual_diag = F.softplus(R_residual_diag) + 1e-06
            R_residual = torch.diag_embed(R_residual_diag)
            return R_base + R_residual

    def _compute_initial_state(self, observations: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute initial state."""
        if self.init_type == ModuleType.LEARNABLE.value:
            batch_size = observations.shape[0]
            initial_obs = []
            for b in range(batch_size):
                for t in range(observations.shape[1]):
                    valid_sensors = torch.where(mask[b, t] > 0)[0]
                    if len(valid_sensors) > 0:
                        sensor_idx = valid_sensors[0]
                        initial_obs.append(observations[b, t, sensor_idx])
                        break
                else:
                    initial_obs.append(torch.zeros(self.obs_dim, device=observations.device))
            initial_obs = torch.stack(initial_obs)
            state_pred = self.initial_state_net(initial_obs)
            cov_pred = self.initial_cov_net(initial_obs)
            return (state_pred, cov_pred)
        else:
            batch_size = observations.shape[0]
            initial_obs_seq = []
            for b in range(batch_size):
                obs_seq = []
                for t in range(min(5, observations.shape[1])):
                    valid_sensors = torch.where(mask[b, t] > 0)[0]
                    if len(valid_sensors) > 0:
                        sensor_idx = valid_sensors[0]
                        obs_seq.append(observations[b, t, sensor_idx])
                    else:
                        obs_seq.append(torch.zeros(self.obs_dim, device=observations.device))
                if len(obs_seq) > 0:
                    last_valid = obs_seq[-1]
                    while len(obs_seq) < 5:
                        obs_seq.append(last_valid.clone())
                else:
                    while len(obs_seq) < 5:
                        obs_seq.append(torch.zeros(self.obs_dim, device=observations.device))
                initial_obs_seq.append(torch.stack(obs_seq))
            initial_obs_seq = torch.stack(initial_obs_seq)
            return self.initial_state_computer(initial_obs_seq)

    def _multi_sensor_update(self, obs_t: torch.Tensor, mask_t: torch.Tensor, state_pred: torch.Tensor, cov_pred: torch.Tensor, H_t: torch.Tensor, R_t: torch.Tensor, K_t: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Multi sensor update."""
        batch_size, max_sensors, obs_dim = obs_t.shape
        updated_state = state_pred.clone()
        updated_cov = cov_pred.clone()
        K_actual = torch.zeros(batch_size, max_sensors, self.state_dim, self.obs_dim, device=obs_t.device)
        for s in range(max_sensors):
            valid_mask = mask_t[:, s] > 0
            if torch.any(valid_mask):
                state_s = updated_state[valid_mask]
                cov_s = updated_cov[valid_mask]
                if K_t is not None:
                    K_s = K_t[valid_mask, s]
                else:
                    R_s = R_t[valid_mask, s]
                    K_s = self._compute_kalman_gain(cov_s, H_t[valid_mask], R_s)
                innovation = obs_t[valid_mask, s].unsqueeze(2) - torch.bmm(H_t[valid_mask], state_s.unsqueeze(2))
                state_update = state_s + torch.bmm(K_s, innovation).squeeze(2)
                I_KH = torch.eye(self.state_dim, device=obs_t.device).unsqueeze(0) - torch.bmm(K_s, H_t[valid_mask])
                cov_update = torch.bmm(I_KH, cov_s)
                updated_state[valid_mask] = state_update
                updated_cov[valid_mask] = cov_update
                K_actual[valid_mask, s] = K_s
        return (updated_state, updated_cov, K_actual)

    def _compute_kalman_gain(self, cov_pred: torch.Tensor, H_t: torch.Tensor, R_t: torch.Tensor) -> torch.Tensor:
        """Compute kalman gain."""
        HPHR = torch.bmm(torch.bmm(H_t, cov_pred), H_t.transpose(1, 2)) + R_t
        epsilon = 0.0001
        HPHR_reg = HPHR + epsilon * torch.eye(self.obs_dim, device=H_t.device).unsqueeze(0)
        try:
            K_t = torch.linalg.solve(HPHR_reg.transpose(-2, -1), torch.bmm(cov_pred, H_t.transpose(1, 2)).transpose(-2, -1)).transpose(-2, -1)
        except:
            K_t = torch.bmm(torch.bmm(cov_pred, H_t.transpose(1, 2)), torch.linalg.pinv(HPHR_reg))
        return K_t

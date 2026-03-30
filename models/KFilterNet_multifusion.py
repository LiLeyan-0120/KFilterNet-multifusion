import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict, Any
import logging
from enum import Enum
from .components.kalman_components import NoiseNetwork, MultiHeadNoisePredictor, StateTransitionNetwork, MultiHeadKalmanGainPredictor, ObservationMatrixNetwork, MultiHeadHistoryEncoder, CovarianceNetwork, MLP, InitialStateComputer
logger = logging.getLogger(__name__)

class ModuleType(Enum):
    """Supported module implementation types."""
    LEARNABLE = 'learnable'
    FIXED = 'fixed'
    SEMI_FIXED = 'semi_fixed'
    HYBRID = 'hybrid'

class KFilterNet_multifusion(nn.Module):
    """Multi-sensor Kalman filtering network."""

    def __init__(self, config):
        super(KFilterNet_multifusion, self).__init__()
        self.config = config
        self.state_dim = config.model.state_dim
        self.obs_dim = config.model.obs_dim
        self.hidden_dim = config.model.hidden_dim
        self.max_sensors = getattr(config.data, 'max_sensors', 4)
        self.H_type = getattr(config.model, 'H_type', ModuleType.FIXED.value)
        self.K_type = getattr(config.model, 'K_type', ModuleType.FIXED.value)
        self.F_type = getattr(config.model, 'F_type', ModuleType.FIXED.value)
        self.Q_type = getattr(config.model, 'Q_type', ModuleType.LEARNABLE.value)
        self.R_type = getattr(config.model, 'R_type', ModuleType.LEARNABLE.value)
        self.init_type = getattr(config.model, 'init_type', ModuleType.FIXED.value)
        self.history_encoder = MultiHeadHistoryEncoder(state_dim=self.state_dim, obs_dim=self.obs_dim, max_sensors=self.max_sensors, hidden_dim=self.hidden_dim, num_layers=2, dropout=self.config.model.dropout)
        self._init_H_module()
        self._init_K_module()
        self._init_F_module()
        self._init_Q_module()
        self._init_R_module()
        self._init_initial_module()
        self._print_config()

    def _init_H_module(self):
        """Init h module."""
        if self.H_type == ModuleType.LEARNABLE.value:
            self.H_net = ObservationMatrixNetwork(input_dim=self.hidden_dim, state_dim=self.state_dim, obs_dim=self.obs_dim, hidden_dim=self.hidden_dim, num_layers=self.config.model.num_layers, dropout=self.config.model.dropout)
            self.H_base = None
        elif self.H_type == ModuleType.FIXED.value:
            self.register_buffer('H_base', self._create_fixed_observation_matrix())
            self.H_net = None
        elif self.H_type == ModuleType.SEMI_FIXED.value:
            self.register_buffer('H_base', self._create_fixed_observation_matrix())
            self.H_net = nn.Linear(self.hidden_dim, self.obs_dim * self.state_dim)
        else:
            self.H_net = ObservationMatrixNetwork(input_dim=self.hidden_dim, state_dim=self.state_dim, obs_dim=self.obs_dim, hidden_dim=self.hidden_dim, num_layers=self.config.model.num_layers, dropout=self.config.model.dropout)
            self.H_base = None

    def _init_K_module(self):
        """Init k module."""
        if self.K_type == ModuleType.LEARNABLE.value:
            self.multi_head_K_predictor = MultiHeadKalmanGainPredictor(hidden_dim=self.hidden_dim, state_dim=self.state_dim, obs_dim=self.obs_dim, max_sensors=self.max_sensors, num_layers=self.config.model.num_layers, dropout=self.config.model.dropout)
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
        print('KFilterNet_multifusion configuration:')
        print('=' * 50)
        print(f'  State dimension: {self.state_dim}')
        print(f'  Observation dimension: {self.obs_dim}')
        print(f'  Hidden dimension: {self.hidden_dim}')
        print(f'  Max sensors: {self.max_sensors}')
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
        sensor_features = self.history_encoder(observations, mask)
        R_all = self._predict_R_multihead(sensor_features, batch_size, seq_len)
        fused_features = self._compute_fused_features(sensor_features, R_all)
        H_all = self._predict_H(fused_features, batch_size, seq_len)
        F_all = self._predict_F(fused_features, batch_size, seq_len)
        Q_all = self._predict_Q(fused_features, batch_size, seq_len)
        state_pred, cov_pred = self._compute_initial_state(observations, mask)
        if self.use_learned_K:
            K_all = self._predict_K_multihead(sensor_features, batch_size, seq_len)
        else:
            K_all = None
        states, covariances, K_actual = self._multi_sensor_kalman_filter(observations, mask, state_pred, cov_pred, H_all, F_all, Q_all, R_all, K_all)
        info = {'kalman_gains': K_actual, 'observation_matrices': H_all, 'transition_matrices': F_all, 'process_noise': Q_all, 'observation_noise': R_all, 'sensor_features': sensor_features, 'fused_features': fused_features}
        return (states, covariances, info)

    def _compute_fused_features(self, sensor_features: torch.Tensor, R_all: torch.Tensor) -> torch.Tensor:
        """Compute fused features."""
        batch_size, seq_len, max_sensors, hidden_dim = sensor_features.shape
        R_diagonal = torch.diagonal(R_all, dim1=-2, dim2=-1)
        R_trace = R_diagonal.sum(-1)
        uncertainty = F.softplus(R_trace) + 1e-06
        information_weights = 1.0 / uncertainty
        total_weights = information_weights.sum(dim=-1, keepdim=True) + 1e-06
        normalized_weights = information_weights / total_weights
        weighted_features = sensor_features * normalized_weights.unsqueeze(-1)
        fused_features = weighted_features.sum(dim=2)
        return fused_features

    def _predict_H(self, fused_features: torch.Tensor, batch_size: int, seq_len: int) -> torch.Tensor:
        """Predict h."""
        if self.H_type == ModuleType.LEARNABLE.value:
            return self.H_net(fused_features)
        elif self.H_type == ModuleType.FIXED.value:
            return self.H_base.unsqueeze(0).unsqueeze(0).expand(batch_size, seq_len, -1, -1)
        elif self.H_type == ModuleType.SEMI_FIXED.value:
            H_delta = self.H_net(fused_features).view(batch_size, seq_len, self.obs_dim, self.state_dim)
            H_base = self.H_base.unsqueeze(0).unsqueeze(0).expand(batch_size, seq_len, -1, -1)
            return H_base + H_delta
        else:
            return self.H_net(fused_features)

    def _predict_K_multihead(self, sensor_features: torch.Tensor, batch_size: int, seq_len: int) -> torch.Tensor:
        """Predict k multihead."""
        K_all = self.multi_head_K_predictor(sensor_features)
        return K_all

    def _predict_F(self, fused_features: torch.Tensor, batch_size: int, seq_len: int) -> torch.Tensor:
        """Predict f."""
        if self.F_type == ModuleType.LEARNABLE.value:
            return self.F_net(fused_features)
        elif self.F_type == ModuleType.FIXED.value:
            return self.F_base.unsqueeze(0).unsqueeze(0).expand(batch_size, seq_len, -1, -1)
        else:
            F_delta = self.F_net(fused_features)
            F_base = self.F_base.unsqueeze(0).unsqueeze(0).expand(batch_size, seq_len, -1, -1)
            return F_base + F_delta

    def _predict_Q(self, fused_features: torch.Tensor, batch_size: int, seq_len: int) -> torch.Tensor:
        """Predict q."""
        if self.Q_type == ModuleType.LEARNABLE.value:
            Q_diag = self.Q_net(fused_features)
            return torch.diag_embed(Q_diag)
        elif self.Q_type == ModuleType.FIXED.value:
            return self.Q_fixed.unsqueeze(0).unsqueeze(0).expand(batch_size, seq_len, -1, -1)
        else:
            Q_base = self.Q_fixed.unsqueeze(0).unsqueeze(0).expand(batch_size, seq_len, -1, -1)
            Q_residual_diag = self.Q_net(fused_features)
            Q_residual = torch.diag_embed(Q_residual_diag)
            return Q_base + Q_residual

    def _predict_R_multihead(self, sensor_features: torch.Tensor, batch_size: int, seq_len: int) -> torch.Tensor:
        """Predict r multihead."""
        if self.R_type == ModuleType.LEARNABLE.value:
            R_diag = self.multi_head_R_predictor(sensor_features)
            R_diag = F.softplus(R_diag) + 1e-06
            return torch.diag_embed(R_diag)
        elif self.R_type == ModuleType.FIXED.value:
            return self.R_fixed.unsqueeze(0).unsqueeze(0).unsqueeze(0).expand(batch_size, seq_len, self.max_sensors, -1, -1)
        else:
            R_base = self.R_fixed.unsqueeze(0).unsqueeze(0).unsqueeze(0).expand(batch_size, seq_len, self.max_sensors, -1, -1)
            R_residual_diag = self.multi_head_R_predictor(sensor_features)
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

    def _multi_sensor_kalman_filter(self, observations: torch.Tensor, mask: torch.Tensor, state_pred: torch.Tensor, cov_pred: torch.Tensor, H_all: torch.Tensor, F_all: torch.Tensor, Q_all: torch.Tensor, R_all: torch.Tensor, K_all: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Multi sensor kalman filter."""
        batch_size, seq_len, max_sensors, obs_dim = observations.shape
        states = torch.zeros(batch_size, seq_len, self.state_dim, device=observations.device)
        covariances = torch.zeros(batch_size, seq_len, self.state_dim, self.state_dim, device=observations.device)
        K_actual = torch.zeros(batch_size, seq_len, max_sensors, self.state_dim, self.obs_dim, device=observations.device)
        current_state = state_pred
        current_cov = cov_pred
        for t in range(seq_len):
            obs_t = observations[:, t]
            mask_t = mask[:, t]
            H_t = H_all[:, t]
            F_t = F_all[:, t]
            Q_t = Q_all[:, t]
            updated_state = current_state.clone()
            updated_cov = current_cov.clone()
            for s in range(max_sensors):
                valid_mask = mask_t[:, s] > 0
                if torch.any(valid_mask):
                    state_s = updated_state[valid_mask]
                    cov_s = updated_cov[valid_mask]
                    obs_s = obs_t[valid_mask, s]
                    H_s = H_t[valid_mask]
                    if K_all is not None:
                        K_s = K_all[valid_mask, t, s]
                    else:
                        R_s = R_all[valid_mask, t, s]
                        K_s = self._compute_kalman_gain(cov_s, H_s, R_s)
                    innovation = obs_s.unsqueeze(2) - torch.bmm(H_s, state_s.unsqueeze(2))
                    state_update = state_s + torch.bmm(K_s, innovation).squeeze(2)
                    I_KH = torch.eye(self.state_dim, device=observations.device).unsqueeze(0) - torch.bmm(K_s, H_s)
                    I_KH_T = I_KH.transpose(1, 2)
                    term1 = torch.bmm(torch.bmm(I_KH, cov_s), I_KH_T)
                    term2 = torch.bmm(torch.bmm(K_s, R_all[valid_mask, t, s]), K_s.transpose(1, 2))
                    cov_update = term1 + term2
                    updated_state[valid_mask] = state_update
                    updated_cov[valid_mask] = cov_update
                    K_actual[valid_mask, t, s] = K_s
            states[:, t] = updated_state
            covariances[:, t] = updated_cov
            current_state = torch.bmm(F_t, updated_state.unsqueeze(2)).squeeze(2)
            current_cov = torch.bmm(torch.bmm(F_t, updated_cov), F_t.transpose(1, 2)) + Q_t
        return (states, covariances, K_actual)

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

#!/usr/bin/env python3

"""Configuration helpers for training and data generation."""
import os
import yaml
from typing import Any, Dict, Optional
from dataclasses import dataclass, field
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.constants import DEFAULT_DT, DEFAULT_SEQUENCE_LENGTH, GRAVITY, DEFAULT_VELOCITY_MIN, DEFAULT_VELOCITY_MAX, DEFAULT_ACCELERATION, IMPULSE_PROBABILITY, IMPULSE_MAGNITUDE_RANGE, NOISE_CORRELATION_COEFFICIENT

@dataclass
class DataConfig:
    """Data config."""
    force_regenerate: bool = False
    sequence_length: int = DEFAULT_SEQUENCE_LENGTH
    dt: float = DEFAULT_DT
    train_samples: int = 7000
    val_samples: int = 1000
    test_samples: int = 2000
    dataset_name: str = 'multi_complex_noise'
    motion_modes: list = None
    process_noise_range: list = field(default_factory=lambda: [0.05, 1.0])
    enable_impulse_noise: bool = True
    impulse_probability: float = IMPULSE_PROBABILITY
    impulse_magnitude_range: tuple = IMPULSE_MAGNITUDE_RANGE
    enable_correlated_noise: bool = True
    noise_correlation_coeff: float = NOISE_CORRELATION_COEFFICIENT
    sensor_observation_noise_ranges: list = field(default_factory=lambda: [[0.5, 1.5], [0.8, 2.5], [1.5, 3.5], [2.5, 5.0]])
    sensor_noise_scale_range: list = field(default_factory=lambda: [0.8, 1.2])
    max_acceleration: float = DEFAULT_ACCELERATION
    max_velocity: float = DEFAULT_VELOCITY_MAX
    min_velocity: float = DEFAULT_VELOCITY_MIN
    gravity: float = GRAVITY
    sensor_reliability_range: tuple = (0.8, 1.0)
    max_sensors: int = 4
    min_sensors: int = 1
    sensor_dropout_prob: float = 0.1
    enable_data_augmentation: bool = False
    data_dir: str = 'data/raw'
    processed_dir: str = 'data/processed'

    def __post_init__(self):
        """Apply dataset-specific defaults after initialization."""
        all_motion_modes = ['constant_velocity', 'constant_acceleration', 'coordinated_turn', 'maneuvering', 'weaving', 'vertical_maneuver', 'loop']
        if self.motion_modes is None:
            if self.dataset_name == 'multi_ca_only':
                self.motion_modes = ['constant_acceleration']
            else:
                self.motion_modes = all_motion_modes
        if self.dataset_name == 'multi_fixed_noise':
            self.enable_impulse_noise = False
            self.enable_correlated_noise = False
            self.process_noise_range = [0.1, 0.1]
            self.sensor_observation_noise_ranges = [[1.0, 1.0], [1.5, 1.5], [2.0, 2.0], [2.5, 2.5]]
        elif self.dataset_name == 'multi_ca_only':
            pass
        else:
            pass

@dataclass
class ModelConfig:
    """Model config."""
    model_type: str = 'KFilterNet_multifusion'
    hidden_dim: int = 128
    num_layers: int = 3
    dropout: float = 0.1
    state_dim: int = 9
    obs_dim: int = 3
    H_type: str = 'fixed'
    K_type: str = 'fixed'
    F_type: str = 'fixed'
    Q_type: str = 'learnable'
    R_type: str = 'learnable'
    init_type: str = 'fixed'

@dataclass
class TrainingConfig:
    """Training config."""
    batch_size: int = 16
    epochs: int = 100
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    loss_weights: Dict[str, float] = field(default_factory=lambda: {'position': 1.0, 'F': 1, 'H': 1, 'Q': 0.1, 'R': 0.5})
    optimizer: str = 'adamw'
    scheduler: str = 'cosine'
    early_stopping_patience: int = 10
    early_stopping_min_delta: float = 0.0001
    gradient_clip_norm: float = 1.0
    device: str = 'cpu'
    log_interval: int = 50
    save_interval: int = 50
    output_dir: str = 'outputs'

class Config:
    """Config."""

    def __init__(self, config_path: Optional[str]=None):
        """Init."""
        self.data = DataConfig()
        self.model = ModelConfig()
        self.training = TrainingConfig()
        if config_path and os.path.exists(config_path):
            self.load_yaml(config_path)

    def load_yaml(self, config_path: str):
        """Load yaml."""
        with open(config_path, 'r', encoding='utf-8') as f:
            config_dict = yaml.safe_load(f)
        if 'data' in config_dict:
            self._update_dataclass(self.data, config_dict['data'])
        if 'model' in config_dict:
            self._update_dataclass(self.model, config_dict['model'])
        if 'training' in config_dict:
            self._update_dataclass(self.training, config_dict['training'])

    def save_yaml(self, config_path: str):
        """Save yaml."""
        config_dict = {'data': self._dataclass_to_dict(self.data), 'model': self._dataclass_to_dict(self.model), 'training': self._dataclass_to_dict(self.training)}
        os.makedirs(os.path.dirname(config_path), exist_ok=True)
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(config_dict, f, default_flow_style=False, allow_unicode=True, indent=2)

    def _update_dataclass(self, dataclass_obj: Any, config_dict: Dict[str, Any]):
        """Update dataclass."""
        for key, value in config_dict.items():
            if hasattr(dataclass_obj, key):
                setattr(dataclass_obj, key, value)

    def _dataclass_to_dict(self, dataclass_obj: Any) -> Dict[str, Any]:
        """Dataclass to dict."""
        if hasattr(dataclass_obj, '__dict__'):
            return {k: v for k, v in dataclass_obj.__dict__.items() if not k.startswith('_')}
        return {}

    def copy(self) -> 'Config':
        """Copy."""
        new_config = Config()
        new_config.data = self._copy_dataclass(self.data)
        new_config.model = self._copy_dataclass(self.model)
        new_config.training = self._copy_dataclass(self.training)
        return new_config

    def _copy_dataclass(self, dataclass_obj: Any) -> Any:
        """Copy dataclass."""
        if hasattr(dataclass_obj, '__dict__'):
            new_obj = type(dataclass_obj)()
            for key, value in dataclass_obj.__dict__.items():
                if not key.startswith('_'):
                    setattr(new_obj, key, value)
            return new_obj
        return dataclass_obj

    def print_config(self):
        """Print config."""
        print('=' * 80)
        print('Configuration')
        print('=' * 80)
        print(f'Data Configuration:')
        print(f'  Max Sensors: {self.data.max_sensors}')
        print(f'  Min Sensors: {self.data.min_sensors}')
        print(f'  Sensor Dropout Prob: {self.data.sensor_dropout_prob}')
        print(f'  Data Augmentation: {self.data.enable_data_augmentation}')
        print(f'  Train Samples: {self.data.train_samples}')
        print(f'  Val Samples: {self.data.val_samples}')
        print(f'  Test Samples: {self.data.test_samples}')
        print(f'\nModel Configuration:')
        print(f'  Model Type: {self.model.model_type}')
        print(f'  Hidden Dim: {self.model.hidden_dim}')
        print(f'  Num Layers: {self.model.num_layers}')
        print(f'  Dropout: {self.model.dropout}')
        print(f'\nTraining Configuration:')
        print(f'  Batch Size: {self.training.batch_size}')
        print(f'  Epochs: {self.training.epochs}')
        print(f'  Learning Rate: {self.training.learning_rate}')
        print(f'  Device: {self.training.device}')
        print(f'  Output Dir: {self.training.output_dir}')
        print('=' * 80)
default_config = Config()
default_config_path = os.path.join(os.path.dirname(__file__), 'config.yaml')
if os.path.exists(default_config_path):
    default_config.load_yaml(default_config_path)

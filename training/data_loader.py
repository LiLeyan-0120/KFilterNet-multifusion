import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import List, Tuple, Optional
import logging
from utils.data_generator import TrajectorySample
logger = logging.getLogger(__name__)

class MultiSensorTrackDataset(Dataset):
    """Dataset wrapper for multi-sensor trajectory samples."""

    def __init__(self, samples: List[TrajectorySample], config, enable_augmentation: bool=False):
        self.samples = samples
        self.config = config
        self.enable_augmentation = enable_augmentation
        self.sensor_dropout_prob = getattr(config.data, 'sensor_dropout_prob', 0.2)
        self.max_sensors = getattr(config.data, 'max_sensors', 4)
        self.min_sensors = getattr(config.data, 'min_sensors', 1)
        logger.info(f'MultiSensorTrackDataset initialized with {len(samples)} samples')
        logger.info(f'Data augmentation: {self.enable_augmentation}')
        logger.info(f'Sensor dropout prob: {self.sensor_dropout_prob}')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        states = torch.FloatTensor(sample.states)
        observations = torch.FloatTensor(sample.observations)
        mask = torch.FloatTensor(sample.mask) if sample.mask is not None else None
        F_matrices = torch.FloatTensor(sample.F_matrices) if sample.F_matrices is not None else None
        H_matrices = torch.FloatTensor(sample.H_matrices) if sample.H_matrices is not None else None
        Q_matrices = torch.FloatTensor(sample.Q_matrices) if sample.Q_matrices is not None else None
        R_matrices = torch.FloatTensor(sample.R_matrices) if sample.R_matrices is not None else None
        if len(observations.shape) == 2:
            T, obs_dim = observations.shape
            observations = observations.unsqueeze(1).expand(-1, self.max_sensors, -1)
            mask = torch.zeros(T, self.max_sensors)
            mask[:, 0] = 1.0
        if self.enable_augmentation:
            observations, mask = self._apply_sensor_dropout(observations, mask)
        return (observations, mask, states, F_matrices, H_matrices, Q_matrices, R_matrices)

    def _apply_sensor_dropout(self, observations: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply sensor dropout."""
        T, S_max, obs_dim = observations.shape
        augmented_mask = mask.clone()
        augmented_observations = observations.clone()
        for t in range(T):
            valid_sensors = torch.where(augmented_mask[t] > 0)[0]
            if len(valid_sensors) <= self.min_sensors:
                continue
            num_to_mask = max(0, int(len(valid_sensors) * self.sensor_dropout_prob))
            if num_to_mask > 0:
                max_maskable = len(valid_sensors) - self.min_sensors
                num_to_mask = min(num_to_mask, max_maskable)
                if num_to_mask > 0:
                    mask_indices = np.random.choice(valid_sensors.cpu().numpy(), size=num_to_mask, replace=False)
                    for idx in mask_indices:
                        augmented_mask[t, idx] = 0
                        augmented_observations[t, idx] = 0
        return (augmented_observations, augmented_mask)

    def get_data_loader(self, batch_size: int, shuffle: bool=True, num_workers: int=0):
        """Get data loader."""
        return DataLoader(self, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, drop_last=True)

    def get_sensor_statistics(self) -> dict:
        """Get sensor statistics."""
        total_time_steps = 0
        sensor_usage_counts = np.zeros(self.max_sensors)
        multi_sensor_time_steps = 0
        for sample in self.samples:
            if sample.mask is not None:
                T = sample.mask.shape[0]
                total_time_steps += T
                for s in range(self.max_sensors):
                    sensor_usage_counts[s] += np.sum(sample.mask[:, s])
                active_sensors_per_step = np.sum(sample.mask, axis=1)
                multi_sensor_time_steps += np.sum(active_sensors_per_step > 1)
        stats = {'total_time_steps': total_time_steps, 'sensor_usage_counts': sensor_usage_counts.tolist(), 'sensor_usage_ratios': (sensor_usage_counts / total_time_steps).tolist(), 'multi_sensor_ratio': multi_sensor_time_steps / total_time_steps if total_time_steps > 0 else 0}
        return stats

def create_multi_sensor_data_loaders(config, force_regenerate: bool=False, data_augmentation: bool=False) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create multi sensor data loaders."""
    from utils.data_generator import TrajectoryGenerator
    generator = TrajectoryGenerator(config.data)
    train_samples, val_samples, test_samples = generator.generate_all_datasets(force_regenerate=force_regenerate)
    train_dataset = MultiSensorTrackDataset(train_samples, config, enable_augmentation=data_augmentation)
    val_dataset = MultiSensorTrackDataset(val_samples, config, enable_augmentation=False)
    test_dataset = MultiSensorTrackDataset(test_samples, config, enable_augmentation=False)
    num_workers = 4 if config.training.device == 'cuda' and torch.cuda.is_available() else 0
    train_loader = train_dataset.get_data_loader(batch_size=config.training.batch_size, shuffle=True, num_workers=num_workers)
    val_loader = val_dataset.get_data_loader(batch_size=config.training.batch_size, shuffle=False, num_workers=num_workers)
    test_loader = test_dataset.get_data_loader(batch_size=config.training.batch_size, shuffle=False, num_workers=num_workers)
    logger.info('=' * 60)
    logger.info('Multi-Sensor Dataset Statistics:')
    logger.info('=' * 60)
    train_stats = train_dataset.get_sensor_statistics()
    logger.info(f'Training set:')
    logger.info(f'  Total samples: {len(train_samples)}')
    logger.info(f"  Total time steps: {train_stats['total_time_steps']}")
    logger.info(f"  Sensor usage ratios: {[f'{r:.3f}' for r in train_stats['sensor_usage_ratios']]}")
    logger.info(f"  Multi-sensor ratio: {train_stats['multi_sensor_ratio']:.3f}")
    val_stats = val_dataset.get_sensor_statistics()
    logger.info(f'Validation set:')
    logger.info(f'  Total samples: {len(val_samples)}')
    logger.info(f"  Total time steps: {val_stats['total_time_steps']}")
    logger.info(f"  Sensor usage ratios: {[f'{r:.3f}' for r in val_stats['sensor_usage_ratios']]}")
    logger.info(f"  Multi-sensor ratio: {val_stats['multi_sensor_ratio']:.3f}")
    test_stats = test_dataset.get_sensor_statistics()
    logger.info(f'Test set:')
    logger.info(f'  Total samples: {len(test_samples)}')
    logger.info(f"  Total time steps: {test_stats['total_time_steps']}")
    logger.info(f"  Sensor usage ratios: {[f'{r:.3f}' for r in test_stats['sensor_usage_ratios']]}")
    logger.info(f"  Multi-sensor ratio: {test_stats['multi_sensor_ratio']:.3f}")
    logger.info('=' * 60)
    return (train_loader, val_loader, test_loader)

class MultiSensorDataCollator:
    """Multi sensor data collator."""

    def __init__(self, pad_value: float=0.0):
        self.pad_value = pad_value

    def __call__(self, batch):
        """Process a batch and return the transformed result."""
        observations_list, mask_list, states_list = zip(*batch)
        max_seq_len = max((obs.shape[0] for obs in observations_list))
        batch_size = len(batch)
        max_sensors = observations_list[0].shape[1]
        obs_dim = observations_list[0].shape[2]
        state_dim = states_list[0].shape[1]
        padded_observations = torch.full((batch_size, max_seq_len, max_sensors, obs_dim), self.pad_value, dtype=torch.float32)
        padded_mask = torch.zeros((batch_size, max_seq_len, max_sensors), dtype=torch.float32)
        padded_states = torch.full((batch_size, max_seq_len, state_dim), self.pad_value, dtype=torch.float32)
        for i, (obs, mask, states) in enumerate(batch):
            seq_len = obs.shape[0]
            padded_observations[i, :seq_len] = obs
            padded_mask[i, :seq_len] = mask
            padded_states[i, :seq_len] = states
        seq_lengths = torch.tensor([obs.shape[0] for obs in observations_list], dtype=torch.long)
        return {'observations': padded_observations, 'mask': padded_mask, 'states': padded_states, 'seq_lengths': seq_lengths}

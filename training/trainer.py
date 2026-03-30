import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import os
import json
import time
from typing import Dict, List, Tuple, Optional
import logging
from tqdm import tqdm
import matplotlib.pyplot as plt
logger = logging.getLogger(__name__)

class MultiSensorTrainer:
    """Trainer for multi-sensor Kalman filtering models."""

    def __init__(self, config, model, device='cpu'):
        self.config = config
        self.model = model.to(device)
        self.device = device
        self.epochs = config.training.epochs
        self.learning_rate = config.training.learning_rate
        self.weight_decay = config.training.weight_decay
        self.batch_size = config.training.batch_size
        self.early_stopping_patience = config.training.early_stopping_patience
        self.early_stopping_min_delta = config.training.early_stopping_min_delta
        self.gradient_clip_norm = config.training.gradient_clip_norm
        self.log_interval = config.training.log_interval
        self.save_interval = config.training.save_interval
        self.output_dir = config.training.output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self._init_optimizer()
        self._init_scheduler()
        self.criterion = self._init_criterion()
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.train_history = {'total_loss': [], 'position_loss': [], 'F_loss': [], 'H_loss': [], 'Q_loss': [], 'R_loss': []}
        self.val_history = {'total_loss': [], 'position_loss': [], 'F_loss': [], 'H_loss': [], 'Q_loss': [], 'R_loss': []}
        self.best_model_path = os.path.join(self.output_dir, 'best_model.pth')
        self.last_model_path = os.path.join(self.output_dir, 'last_model.pth')
        logger.info(f'MultiSensorTrainer initialized:')
        logger.info(f'  Device: {device}')
        logger.info(f'  Epochs: {self.epochs}')
        logger.info(f'  Learning rate: {self.learning_rate}')
        logger.info(f'  Batch size: {self.batch_size}')
        logger.info(f'  Output dir: {self.output_dir}')

    def _init_optimizer(self):
        """Init optimizer."""
        optimizer_name = self.config.training.optimizer.lower()
        if optimizer_name == 'adam':
            self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        elif optimizer_name == 'adamw':
            self.optimizer = optim.AdamW(self.model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        elif optimizer_name == 'sgd':
            self.optimizer = optim.SGD(self.model.parameters(), lr=self.learning_rate, momentum=0.9, weight_decay=self.weight_decay)
        else:
            raise ValueError(f'Unknown optimizer: {optimizer_name}')

    def _init_scheduler(self):
        """Init scheduler."""
        scheduler_name = self.config.training.scheduler.lower()
        if scheduler_name == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=self.epochs)
        elif scheduler_name == 'step':
            self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=self.epochs // 3, gamma=0.1)
        elif scheduler_name == 'plateau':
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode='min', patience=5, factor=0.5)
        else:
            self.scheduler = None

    def _init_criterion(self):
        """Init criterion."""
        self.mse_criterion = nn.MSELoss()
        self.loss_weights = self.config.training.loss_weights
        return self.mse_criterion

    def compute_loss(self, pred_states: torch.Tensor, true_states: torch.Tensor, mask: torch.Tensor, info: Dict[str, torch.Tensor], true_F: torch.Tensor=None, true_H: torch.Tensor=None, true_Q: torch.Tensor=None, true_R: torch.Tensor=None) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute loss."""
        time_mask = mask.sum(dim=-1) > 0
        position_loss = self.mse_criterion(pred_states[:, :, :3] * time_mask.unsqueeze(-1), true_states[:, :, :3] * time_mask.unsqueeze(-1))
        total_loss = position_loss
        loss_dict = {'total_loss': total_loss.item(), 'position_loss': position_loss.item()}
        loss_dict['total_loss'] = total_loss.item()
        return (total_loss, loss_dict)

    def train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """Train epoch."""
        self.model.train()
        total_losses = []
        position_losses = []
        F_losses = []
        H_losses = []
        Q_losses = []
        R_losses = []
        pbar = tqdm(train_loader, desc=f'Epoch {self.current_epoch + 1}/{self.epochs}')
        for batch_idx, batch_data in enumerate(pbar):
            observations, mask, states, true_F, true_H, true_Q, true_R = batch_data
            observations = observations.to(self.device)
            mask = mask.to(self.device)
            states = states.to(self.device)
            if true_F is not None:
                true_F = true_F.to(self.device)
            if true_H is not None:
                true_H = true_H.to(self.device)
            if true_Q is not None:
                true_Q = true_Q.to(self.device)
            if true_R is not None:
                true_R = true_R.to(self.device)
            pred_states, pred_covariances, info = self.model(observations, mask)
            loss, loss_dict = self.compute_loss(pred_states, states, mask, info, true_F, true_H, true_Q, true_R)
            self.optimizer.zero_grad()
            loss.backward()
            if self.gradient_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip_norm)
            self.optimizer.step()
            total_losses.append(loss_dict['total_loss'])
            position_losses.append(loss_dict['position_loss'])
            if 'F_loss' in loss_dict:
                F_losses.append(loss_dict['F_loss'])
            if 'H_loss' in loss_dict:
                H_losses.append(loss_dict['H_loss'])
            if 'Q_loss' in loss_dict:
                Q_losses.append(loss_dict['Q_loss'])
            if 'R_loss' in loss_dict:
                R_losses.append(loss_dict['R_loss'])
            postfix_dict = {'Loss': f"{loss_dict['total_loss']:.4f}", 'Pos': f"{loss_dict['position_loss']:.4f}"}
            if F_losses:
                postfix_dict['F'] = f'{np.mean(F_losses):.4f}'
            if H_losses:
                postfix_dict['H'] = f'{np.mean(H_losses):.4f}'
            if Q_losses:
                postfix_dict['Q'] = f'{np.mean(Q_losses):.4f}'
            if R_losses:
                postfix_dict['R'] = f'{np.mean(R_losses):.4f}'
            pbar.set_postfix(postfix_dict)
        avg_losses = {'total_loss': np.mean(total_losses), 'position_loss': np.mean(position_losses)}
        if F_losses:
            avg_losses['F_loss'] = np.mean(F_losses)
        if H_losses:
            avg_losses['H_loss'] = np.mean(H_losses)
        if Q_losses:
            avg_losses['Q_loss'] = np.mean(Q_losses)
        if R_losses:
            avg_losses['R_loss'] = np.mean(R_losses)
        return avg_losses

    def validate_epoch(self, val_loader: DataLoader) -> Dict[str, float]:
        """Validate epoch."""
        self.model.eval()
        total_losses = []
        position_losses = []
        F_losses = []
        H_losses = []
        Q_losses = []
        R_losses = []
        with torch.no_grad():
            pbar = tqdm(val_loader, desc='Validation')
            for batch_data in pbar:
                if len(batch_data) == 3:
                    observations, mask, states = batch_data
                    true_F, true_H, true_Q, true_R = (None, None, None, None)
                else:
                    observations, mask, states, true_F, true_H, true_Q, true_R = batch_data
                observations = observations.to(self.device)
                mask = mask.to(self.device)
                states = states.to(self.device)
                if true_F is not None:
                    true_F = true_F.to(self.device)
                if true_H is not None:
                    true_H = true_H.to(self.device)
                if true_Q is not None:
                    true_Q = true_Q.to(self.device)
                if true_R is not None:
                    true_R = true_R.to(self.device)
                pred_states, pred_covariances, info = self.model(observations, mask)
                loss, loss_dict = self.compute_loss(pred_states, states, mask, info, true_F, true_H, true_Q, true_R)
                total_losses.append(loss_dict['total_loss'])
                position_losses.append(loss_dict['position_loss'])
                if 'F_loss' in loss_dict:
                    F_losses.append(loss_dict['F_loss'])
                if 'H_loss' in loss_dict:
                    H_losses.append(loss_dict['H_loss'])
                if 'Q_loss' in loss_dict:
                    Q_losses.append(loss_dict['Q_loss'])
                if 'R_loss' in loss_dict:
                    R_losses.append(loss_dict['R_loss'])
                postfix_dict = {'Loss': f"{loss_dict['total_loss']:.4f}", 'Pos': f"{loss_dict['position_loss']:.4f}"}
                if F_losses:
                    postfix_dict['F'] = f'{np.mean(F_losses):.4f}'
                if H_losses:
                    postfix_dict['H'] = f'{np.mean(H_losses):.4f}'
                if Q_losses:
                    postfix_dict['Q'] = f'{np.mean(Q_losses):.4f}'
                if R_losses:
                    postfix_dict['R'] = f'{np.mean(R_losses):.4f}'
                pbar.set_postfix(postfix_dict)
        avg_losses = {'total_loss': np.mean(total_losses), 'position_loss': np.mean(position_losses)}
        if F_losses:
            avg_losses['F_loss'] = np.mean(F_losses)
        if H_losses:
            avg_losses['H_loss'] = np.mean(H_losses)
        if Q_losses:
            avg_losses['Q_loss'] = np.mean(Q_losses)
        if R_losses:
            avg_losses['R_loss'] = np.mean(R_losses)
        return avg_losses

    def train(self, train_loader: DataLoader, val_loader: DataLoader) -> Tuple[Dict, Dict]:
        """Train."""
        logger.info('Starting training...')
        best_val_loss = float('inf')
        patience_counter = 0
        for epoch in range(self.epochs):
            self.current_epoch = epoch
            train_losses = self.train_epoch(train_loader)
            val_losses = self.validate_epoch(val_loader)
            if self.scheduler:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_losses['total_loss'])
                else:
                    self.scheduler.step()
            for key in train_losses:
                self.train_history[key].append(train_losses[key])
                self.val_history[key].append(val_losses[key])
            logger.info(f'Epoch {epoch + 1}/{self.epochs} completed:')
            train_loss_str = f"  Train - Total: {train_losses['total_loss']:.4f}, Pos: {train_losses['position_loss']:.4f}"
            if 'F_loss' in train_losses:
                train_loss_str += f", F: {train_losses['F_loss']:.4f}"
            if 'H_loss' in train_losses:
                train_loss_str += f", H: {train_losses['H_loss']:.4f}"
            if 'Q_loss' in train_losses:
                train_loss_str += f", Q: {train_losses['Q_loss']:.4f}"
            if 'R_loss' in train_losses:
                train_loss_str += f", R: {train_losses['R_loss']:.4f}"
            logger.info(train_loss_str)
            val_loss_str = f"  Val   - Total: {val_losses['total_loss']:.4f}, Pos: {val_losses['position_loss']:.4f}"
            if 'F_loss' in val_losses:
                val_loss_str += f", F: {val_losses['F_loss']:.4f}"
            if 'H_loss' in val_losses:
                val_loss_str += f", H: {val_losses['H_loss']:.4f}"
            if 'Q_loss' in val_losses:
                val_loss_str += f", Q: {val_losses['Q_loss']:.4f}"
            if 'R_loss' in val_losses:
                val_loss_str += f", R: {val_losses['R_loss']:.4f}"
            logger.info(val_loss_str)
            logger.info(f"  Learning rate: {self.optimizer.param_groups[0]['lr']:.6f}")
            if val_losses['total_loss'] < best_val_loss - self.early_stopping_min_delta:
                best_val_loss = val_losses['total_loss']
                patience_counter = 0
                self.save_checkpoint(is_best=True)
                logger.info(f'New best model saved with val loss: {best_val_loss:.4f}')
            else:
                patience_counter += 1
            if (epoch + 1) % self.save_interval == 0:
                self.save_checkpoint(is_best=False)
            if patience_counter >= self.early_stopping_patience:
                logger.info(f'Early stopping triggered after {epoch + 1} epochs')
                break
        self.load_checkpoint(self.best_model_path)
        logger.info('Training completed!')
        return (self.train_history, self.val_history)

    def save_checkpoint(self, is_best: bool=False):
        """Save checkpoint."""
        checkpoint = {'epoch': self.current_epoch, 'model_state_dict': self.model.state_dict(), 'optimizer_state_dict': self.optimizer.state_dict(), 'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None, 'best_val_loss': self.best_val_loss, 'train_history': self.train_history, 'val_history': self.val_history, 'config': self.config}
        if is_best:
            torch.save(checkpoint, self.best_model_path)
        else:
            torch.save(checkpoint, self.last_model_path)

    def load_checkpoint(self, checkpoint_path: str):
        """Load checkpoint."""
        if not os.path.exists(checkpoint_path):
            logger.warning(f'Checkpoint not found: {checkpoint_path}')
            return
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if self.scheduler and checkpoint['scheduler_state_dict']:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']
        self.train_history = checkpoint['train_history']
        self.val_history = checkpoint['val_history']
        logger.info(f'Checkpoint loaded from {checkpoint_path}')

    def evaluate(self, test_loader: DataLoader) -> Dict[str, float]:
        """Evaluate."""
        logger.info('Evaluating model on test set...')
        self.model.eval()
        total_losses = []
        position_losses = []
        F_losses = []
        H_losses = []
        Q_losses = []
        R_losses = []
        sensor_robustness_results = {}
        with torch.no_grad():
            pbar = tqdm(test_loader, desc='Testing')
            for batch_data in pbar:
                if len(batch_data) == 3:
                    observations, mask, states = batch_data
                    true_F, true_H, true_Q, true_R = (None, None, None, None)
                else:
                    observations, mask, states, true_F, true_H, true_Q, true_R = batch_data
                observations = observations.to(self.device)
                mask = mask.to(self.device)
                states = states.to(self.device)
                if true_F is not None:
                    true_F = true_F.to(self.device)
                if true_H is not None:
                    true_H = true_H.to(self.device)
                if true_Q is not None:
                    true_Q = true_Q.to(self.device)
                if true_R is not None:
                    true_R = true_R.to(self.device)
                pred_states, pred_covariances, info = self.model(observations, mask)
                loss, loss_dict = self.compute_loss(pred_states, states, mask, info, true_F, true_H, true_Q, true_R)
                total_losses.append(loss_dict['total_loss'])
                position_losses.append(loss_dict['position_loss'])
                if 'F_loss' in loss_dict:
                    F_losses.append(loss_dict['F_loss'])
                if 'H_loss' in loss_dict:
                    H_losses.append(loss_dict['H_loss'])
                if 'Q_loss' in loss_dict:
                    Q_losses.append(loss_dict['Q_loss'])
                if 'R_loss' in loss_dict:
                    R_losses.append(loss_dict['R_loss'])
                postfix_dict = {'Loss': f"{loss_dict['total_loss']:.4f}", 'Pos': f"{loss_dict['position_loss']:.4f}"}
                if F_losses:
                    postfix_dict['F'] = f'{np.mean(F_losses):.4f}'
                if H_losses:
                    postfix_dict['H'] = f'{np.mean(H_losses):.4f}'
                if Q_losses:
                    postfix_dict['Q'] = f'{np.mean(Q_losses):.4f}'
                if R_losses:
                    postfix_dict['R'] = f'{np.mean(R_losses):.4f}'
                pbar.set_postfix(postfix_dict)
        avg_losses = {'total_loss': np.mean(total_losses), 'position_loss': np.mean(position_losses)}
        if F_losses:
            avg_losses['F_loss'] = np.mean(F_losses)
        if H_losses:
            avg_losses['H_loss'] = np.mean(H_losses)
        if Q_losses:
            avg_losses['Q_loss'] = np.mean(Q_losses)
        if R_losses:
            avg_losses['R_loss'] = np.mean(R_losses)
        if sensor_robustness_results:
            robustness_summary = {}
            for scenario, losses in sensor_robustness_results.items():
                robustness_summary[scenario] = np.mean(losses)
            avg_losses['sensor_robustness'] = robustness_summary
        logger.info(f'Test results:')
        test_loss_str = f"  Total: {avg_losses['total_loss']:.4f}, Pos: {avg_losses['position_loss']:.4f}"
        if 'F_loss' in avg_losses:
            test_loss_str += f", F: {avg_losses['F_loss']:.4f}"
        if 'H_loss' in avg_losses:
            test_loss_str += f", H: {avg_losses['H_loss']:.4f}"
        if 'Q_loss' in avg_losses:
            test_loss_str += f", Q: {avg_losses['Q_loss']:.4f}"
        if 'R_loss' in avg_losses:
            test_loss_str += f", R: {avg_losses['R_loss']:.4f}"
        logger.info(test_loss_str)
        if 'sensor_robustness' in avg_losses:
            logger.info('Sensor Robustness Results:')
            for scenario, loss in avg_losses['sensor_robustness'].items():
                logger.info(f'  {scenario}: {loss:.4f}')
        return avg_losses

    def evaluate_test_rmse(self, test_loader: DataLoader) -> Dict[str, float]:
        """
        Evaluate RMSE on test set (matching single project methodology)

        Returns:
            Dictionary containing RMSE metrics:
            - rmse_total: Overall 3D position RMSE
            - rmse_x, rmse_y, rmse_z: Per-axis RMSE
            - final_rmse: RMSE at final timestep (convergence)
            - rmse_per_timestep: List of RMSE values per timestep
        """
        from sklearn.metrics import mean_squared_error
        import matplotlib
        matplotlib.use('Agg')
        logger.info('Evaluating RMSE on test set...')
        self.model.eval()
        all_predictions = []
        all_targets = []
        with torch.no_grad():
            pbar = tqdm(test_loader, desc='RMSE Evaluation')
            for batch_data in pbar:
                if len(batch_data) == 3:
                    observations, mask, states = batch_data
                else:
                    observations, mask, states, _, _, _, _ = batch_data
                observations = observations.to(self.device)
                mask = mask.to(self.device)
                states = states.to(self.device)
                pred_states, pred_covariances, info = self.model(observations, mask)
                all_predictions.append(pred_states[:, :, :3].cpu().numpy())
                all_targets.append(states[:, :, :3].cpu().numpy())
        all_predictions = np.concatenate(all_predictions, axis=0)
        all_targets = np.concatenate(all_targets, axis=0)
        pred_flat = all_predictions.reshape(-1, 3)
        target_flat = all_targets.reshape(-1, 3)
        rmse_x = np.sqrt(mean_squared_error(target_flat[:, 0], pred_flat[:, 0]))
        rmse_y = np.sqrt(mean_squared_error(target_flat[:, 1], pred_flat[:, 1]))
        rmse_z = np.sqrt(mean_squared_error(target_flat[:, 2], pred_flat[:, 2]))
        rmse_total = np.sqrt(mean_squared_error(target_flat, pred_flat))
        rmse_per_timestep = []
        for t in range(all_predictions.shape[1]):
            rmse_t = np.sqrt(mean_squared_error(all_targets[:, t, :], all_predictions[:, t, :]))
            rmse_per_timestep.append(rmse_t)
        result = {'rmse_total': rmse_total, 'rmse_x': rmse_x, 'rmse_y': rmse_y, 'rmse_z': rmse_z, 'rmse_per_timestep': rmse_per_timestep, 'final_rmse': rmse_per_timestep[-1] if rmse_per_timestep else rmse_total}
        logger.info(f'RMSE Results:')
        logger.info(f'  Total RMSE: {rmse_total:.6f}')
        logger.info(f'  X RMSE: {rmse_x:.6f}')
        logger.info(f'  Y RMSE: {rmse_y:.6f}')
        logger.info(f'  Z RMSE: {rmse_z:.6f}')
        logger.info(f"  Final RMSE: {result['final_rmse']:.6f}")
        return result

    def _test_sensor_robustness(self, observations: torch.Tensor, mask: torch.Tensor, states: torch.Tensor, batch_idx: int, results: Dict):
        """Test sensor robustness."""
        scenarios = {'single_sensor_0': self._create_single_sensor_mask(mask, 0), 'single_sensor_1': self._create_single_sensor_mask(mask, 1), 'two_sensors_01': self._create_multi_sensor_mask(mask, [0, 1]), 'two_sensors_23': self._create_multi_sensor_mask(mask, [2, 3]), 'random_dropout_50': self._create_random_dropout_mask(mask, 0.5)}
        for scenario_name, test_mask in scenarios.items():
            if test_mask is not None:
                pred_states, _, _ = self.model(observations, test_mask)
                loss, loss_dict = self.compute_loss(pred_states, states, test_mask)
                if scenario_name not in results:
                    results[scenario_name] = []
                results[scenario_name].append(loss_dict['total_loss'])

    def _create_single_sensor_mask(self, original_mask: torch.Tensor, sensor_idx: int) -> torch.Tensor:
        """Create single sensor mask."""
        test_mask = torch.zeros_like(original_mask)
        test_mask[:, :, sensor_idx] = original_mask[:, :, sensor_idx]
        return test_mask

    def _create_multi_sensor_mask(self, original_mask: torch.Tensor, sensor_indices: List[int]) -> torch.Tensor:
        """Create multi sensor mask."""
        test_mask = torch.zeros_like(original_mask)
        for idx in sensor_indices:
            if idx < original_mask.shape[-1]:
                test_mask[:, :, idx] = original_mask[:, :, idx]
        return test_mask

    def _create_random_dropout_mask(self, original_mask: torch.Tensor, dropout_prob: float) -> torch.Tensor:
        """Create random dropout mask."""
        test_mask = original_mask.clone()
        batch_size, seq_len, max_sensors = test_mask.shape
        for b in range(batch_size):
            for t in range(seq_len):
                active_sensors = torch.where(test_mask[b, t] > 0)[0]
                if len(active_sensors) > 1:
                    num_to_drop = max(1, int(len(active_sensors) * dropout_prob))
                    drop_indices = np.random.choice(active_sensors.cpu().numpy(), size=num_to_drop, replace=False)
                    test_mask[b, t, drop_indices] = 0
        return test_mask

    def plot_training_history(self, save_path: Optional[str]=None):
        """Plot training history."""
        has_extra_losses = any((key in self.train_history for key in ['F_loss', 'H_loss', 'Q_loss', 'R_loss']))
        if has_extra_losses:
            fig, axes = plt.subplots(3, 2, figsize=(15, 12))
            axes[0, 0].plot(self.train_history['total_loss'], label='Train')
            axes[0, 0].plot(self.val_history['total_loss'], label='Validation')
            axes[0, 0].set_title('Total Loss')
            axes[0, 0].set_xlabel('Epoch')
            axes[0, 0].set_ylabel('Loss')
            axes[0, 0].legend()
            axes[0, 0].grid(True)
            axes[0, 1].plot(self.train_history['position_loss'], label='Train')
            axes[0, 1].plot(self.val_history['position_loss'], label='Validation')
            axes[0, 1].set_title('Position Loss')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Loss')
            axes[0, 1].legend()
            axes[0, 1].grid(True)
            if 'F_loss' in self.train_history:
                axes[1, 0].plot(self.train_history['F_loss'], label='Train')
                axes[1, 0].plot(self.val_history['F_loss'], label='Validation')
                axes[1, 0].set_title('F Matrix Loss')
                axes[1, 0].set_xlabel('Epoch')
                axes[1, 0].set_ylabel('Loss')
                axes[1, 0].legend()
                axes[1, 0].grid(True)
            else:
                axes[1, 0].text(0.5, 0.5, 'F Loss Not Available', ha='center', va='center', transform=axes[1, 0].transAxes)
                axes[1, 0].set_title('F Matrix Loss')
            if 'H_loss' in self.train_history:
                axes[1, 1].plot(self.train_history['H_loss'], label='Train')
                axes[1, 1].plot(self.val_history['H_loss'], label='Validation')
                axes[1, 1].set_title('H Matrix Loss')
                axes[1, 1].set_xlabel('Epoch')
                axes[1, 1].set_ylabel('Loss')
                axes[1, 1].legend()
                axes[1, 1].grid(True)
            else:
                axes[1, 1].text(0.5, 0.5, 'H Loss Not Available', ha='center', va='center', transform=axes[1, 1].transAxes)
                axes[1, 1].set_title('H Matrix Loss')
            if 'Q_loss' in self.train_history:
                axes[2, 0].plot(self.train_history['Q_loss'], label='Train')
                axes[2, 0].plot(self.val_history['Q_loss'], label='Validation')
                axes[2, 0].set_title('Q Matrix Loss')
                axes[2, 0].set_xlabel('Epoch')
                axes[2, 0].set_ylabel('Loss')
                axes[2, 0].legend()
                axes[2, 0].grid(True)
            else:
                axes[2, 0].text(0.5, 0.5, 'Q Loss Not Available', ha='center', va='center', transform=axes[2, 0].transAxes)
                axes[2, 0].set_title('Q Matrix Loss')
            if 'R_loss' in self.train_history:
                axes[2, 1].plot(self.train_history['R_loss'], label='Train')
                axes[2, 1].plot(self.val_history['R_loss'], label='Validation')
                axes[2, 1].set_title('R Matrix Loss')
                axes[2, 1].set_xlabel('Epoch')
                axes[2, 1].set_ylabel('Loss')
                axes[2, 1].legend()
                axes[2, 1].grid(True)
            else:
                axes[2, 1].text(0.5, 0.5, 'R Loss Not Available', ha='center', va='center', transform=axes[2, 1].transAxes)
                axes[2, 1].set_title('R Matrix Loss')
            plt.tight_layout()
        else:
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            axes[0, 0].plot(self.train_history['total_loss'], label='Train')
            axes[0, 0].plot(self.val_history['total_loss'], label='Validation')
            axes[0, 0].set_title('Total Loss')
            axes[0, 0].set_xlabel('Epoch')
            axes[0, 0].set_ylabel('Loss')
            axes[0, 0].legend()
            axes[0, 0].grid(True)
            axes[0, 1].plot(self.train_history['position_loss'], label='Train')
            axes[0, 1].plot(self.val_history['position_loss'], label='Validation')
            axes[0, 1].set_title('Position Loss')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Loss')
            axes[0, 1].legend()
            axes[0, 1].grid(True)
            axes[1, 0].plot(self.train_history['position_loss'], label='Train')
            axes[1, 0].plot(self.val_history['position_loss'], label='Validation')
            axes[1, 0].set_title('Position Loss (Detail)')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Loss')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
            if self.scheduler:
                lrs = [self.optimizer.param_groups[0]['lr'] for _ in range(len(self.train_history['total_loss']))]
                axes[1, 1].plot(lrs)
                axes[1, 1].set_title('Learning Rate')
                axes[1, 1].set_xlabel('Epoch')
                axes[1, 1].set_ylabel('Learning Rate')
                axes[1, 1].grid(True)
            plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f'Training history plot saved to {save_path}')
        else:
            plt.show()
        return fig

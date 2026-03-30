import matplotlib.pyplot as plt
import numpy as np
import torch
from typing import List, Dict, Optional
import os
from mpl_toolkits.mplot3d import Axes3D

def visualize_trajectory_comparison(results: List[Dict], save_path: str=None):
    """Visualize trajectory comparison."""
    num_samples = len(results)
    fig = plt.figure(figsize=(20, 6 * num_samples))
    for idx, result in enumerate(results):
        observations = result['observations']
        states_pred = result['states_pred']
        states_true = result['states_true']
        ax1 = fig.add_subplot(num_samples, 3, idx * 3 + 1, projection='3d')
        ax2 = fig.add_subplot(num_samples, 3, idx * 3 + 2)
        ax3 = fig.add_subplot(num_samples, 3, idx * 3 + 3)
        ax1.plot(states_true[:, 0], states_true[:, 1], states_true[:, 2], 'g-', label='True', linewidth=2, alpha=0.8)
        ax1.plot(states_pred[:, 0], states_pred[:, 1], states_pred[:, 2], 'b--', label='Predicted', linewidth=2, alpha=0.8)
        ax1.plot(observations[:, 0], observations[:, 1], observations[:, 2], 'r.', label='Observations', alpha=0.6, markersize=4)
        ax1.set_xlabel('X (m)')
        ax1.set_ylabel('Y (m)')
        ax1.set_zlabel('Z (m)')
        ax1.set_title(f'Sample {idx + 1}: 3D Trajectory')
        ax1.legend()
        ax1.grid(True)
        time = np.arange(len(states_true))
        pos_error = np.linalg.norm(states_pred[:, :3] - states_true[:, :3], axis=1)
        ax2.plot(time, pos_error, 'b-', linewidth=2)
        ax2.set_xlabel('Time Step')
        ax2.set_ylabel('Position Error (m)')
        ax2.set_title(f'Sample {idx + 1}: Position Error')
        ax2.grid(True)
        vel_error = np.linalg.norm(states_pred[:, 3:6] - states_true[:, 3:6], axis=1)
        ax3.plot(time, vel_error, 'r-', linewidth=2)
        ax3.set_xlabel('Time Step')
        ax3.set_ylabel('Velocity Error (m/s)')
        ax3.set_title(f'Sample {idx + 1}: Velocity Error')
        ax3.grid(True)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f'Trajectory comparison saved to {save_path}')
    return fig

def visualize_training_results(train_history: Dict, val_history: Dict, save_dir: str):
    """Visualize training results."""
    os.makedirs(save_dir, exist_ok=True)
    loss_names = ['loss', 'state_loss', 'covariance_loss', 'kalman_constraint_loss']
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    for idx, loss_name in enumerate(loss_names):
        if idx >= len(axes):
            break
        ax = axes[idx]
        if loss_name in train_history and train_history[loss_name]:
            ax.plot(train_history[loss_name], label='Train', alpha=0.8)
        if loss_name in val_history and val_history[loss_name]:
            ax.plot(val_history[loss_name], label='Val', alpha=0.8)
        ax.set_title(loss_name.replace('_', ' ').title())
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.legend()
        ax.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_curves.png'), dpi=300, bbox_inches='tight')
    plt.close()
    if 'learning_rate' in train_history:
        plt.figure(figsize=(8, 6))
        plt.plot(train_history['learning_rate'], 'b-', linewidth=2)
        plt.title('Learning Rate Schedule')
        plt.xlabel('Epoch')
        plt.ylabel('Learning Rate')
        plt.grid(True)
        plt.savefig(os.path.join(save_dir, 'learning_rate.png'), dpi=300, bbox_inches='tight')
        plt.close()

def visualize_kalman_gains(kalman_gains: np.ndarray, save_path: str=None):
    """Visualize kalman gains."""
    T, state_dim, obs_dim = kalman_gains.shape
    fig, axes = plt.subplots(state_dim, obs_dim, figsize=(4 * obs_dim, 3 * state_dim))
    if state_dim == 1 and obs_dim == 1:
        axes = np.array([[axes]])
    elif state_dim == 1:
        axes = axes.reshape(1, -1)
    elif obs_dim == 1:
        axes = axes.reshape(-1, 1)
    time = np.arange(T)
    for i in range(state_dim):
        for j in range(obs_dim):
            ax = axes[i, j]
            ax.plot(time, kalman_gains[:, i, j], 'b-', linewidth=2)
            ax.set_title(f'K[{i},{j}]')
            ax.set_xlabel('Time Step')
            ax.set_ylabel('Gain Value')
            ax.grid(True)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f'Kalman gains visualization saved to {save_path}')
    return fig

def visualize_covariance_matrices(covariances: np.ndarray, save_path: str=None, max_plots: int=5):
    """Visualize covariance matrices."""
    T, state_dim, _ = covariances.shape
    plot_indices = np.linspace(0, T - 1, min(max_plots, T), dtype=int)
    fig, axes = plt.subplots(1, len(plot_indices), figsize=(4 * len(plot_indices), 4))
    if len(plot_indices) == 1:
        axes = [axes]
    for idx, t in enumerate(plot_indices):
        ax = axes[idx]
        im = ax.imshow(covariances[t], cmap='hot', interpolation='nearest')
        ax.set_title(f'Covariance at t={t}')
        plt.colorbar(im, ax=ax)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f'Covariance matrices visualization saved to {save_path}')
    return fig

def visualize_noise_levels(process_noise: np.ndarray, observation_noise: np.ndarray, save_path: str=None):
    """Visualize noise levels."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    time = np.arange(len(process_noise))
    for i in range(process_noise.shape[1]):
        ax1.plot(time, process_noise[:, i], label=f'Dim {i}', alpha=0.8)
    ax1.set_title('Process Noise Levels')
    ax1.set_xlabel('Time Step')
    ax1.set_ylabel('Noise Level')
    ax1.legend()
    ax1.grid(True)
    for i in range(observation_noise.shape[1]):
        ax2.plot(time, observation_noise[:, i], label=f'Dim {i}', alpha=0.8)
    ax2.set_title('Observation Noise Levels')
    ax2.set_xlabel('Time Step')
    ax2.set_ylabel('Noise Level')
    ax2.legend()
    ax2.grid(True)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f'Noise levels visualization saved to {save_path}')
    return fig

def visualize_state_components(states_true: np.ndarray, states_pred: np.ndarray, save_path: str=None):
    """Visualize state components."""
    T, state_dim = states_true.shape
    state_names = ['X', 'Y', 'Z', 'Vx', 'Vy', 'Vz', 'Ax', 'Ay', 'Az']
    state_names = state_names[:state_dim]
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    axes = axes.flatten()
    time = np.arange(T)
    for i in range(min(state_dim, 9)):
        ax = axes[i]
        ax.plot(time, states_true[:, i], 'g-', label='True', linewidth=2, alpha=0.8)
        ax.plot(time, states_pred[:, i], 'b--', label='Predicted', linewidth=2, alpha=0.8)
        ax.set_title(f'State: {state_names[i]}')
        ax.set_xlabel('Time Step')
        ax.set_ylabel('Value')
        ax.legend()
        ax.grid(True)
    for i in range(state_dim, 9):
        axes[i].set_visible(False)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f'State components visualization saved to {save_path}')
    return fig

def create_summary_plot(results: List[Dict], train_history: Dict, val_history: Dict, save_dir: str):
    """Create summary plot."""
    os.makedirs(save_dir, exist_ok=True)
    visualize_training_results(train_history, val_history, save_dir)
    if results:
        visualize_trajectory_comparison(results, save_path=os.path.join(save_dir, 'trajectory_comparison.png'))
        if 'info' in results[0] and 'kalman_gains' in results[0]['info']:
            kalman_gains = results[0]['info']['kalman_gains'][0]
            visualize_kalman_gains(kalman_gains, save_path=os.path.join(save_dir, 'kalman_gains.png'))
        if 'covariances' in results[0]:
            covariances = results[0]['covariances']
            visualize_covariance_matrices(covariances, save_path=os.path.join(save_dir, 'covariance_matrices.png'))
        visualize_state_components(results[0]['states_true'], results[0]['states_pred'], save_path=os.path.join(save_dir, 'state_components.png'))

def plot_error_distribution(errors: np.ndarray, save_path: str=None):
    """Plot error distribution."""
    plt.figure(figsize=(10, 6))
    plt.subplot(1, 2, 1)
    plt.hist(errors, bins=50, alpha=0.7, color='blue', edgecolor='black')
    plt.title('Error Distribution')
    plt.xlabel('Error')
    plt.ylabel('Frequency')
    plt.grid(True)
    plt.subplot(1, 2, 2)
    sorted_errors = np.sort(errors)
    cumulative = np.arange(1, len(sorted_errors) + 1) / len(sorted_errors)
    plt.plot(sorted_errors, cumulative, 'b-', linewidth=2)
    plt.title('Cumulative Error Distribution')
    plt.xlabel('Error')
    plt.ylabel('Cumulative Probability')
    plt.grid(True)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f'Error distribution saved to {save_path}')
    return plt.gcf()

def visualize_multi_sensor_observations(observations: np.ndarray, true_states: np.ndarray, mask: np.ndarray, save_path: str=None):
    """Visualize multi sensor observations."""
    T, max_sensors, obs_dim = observations.shape
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    sensor_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    sensor_labels = [f'Sensor {i + 1}' for i in range(max_sensors)]
    ax = axes[0, 0]
    ax.plot(true_states[:, 0], true_states[:, 1], 'k-', linewidth=2, label='True Trajectory', alpha=0.8)
    for s in range(max_sensors):
        mask_s = mask[:, s] > 0
        if np.any(mask_s):
            ax.plot(observations[mask_s, s, 0], observations[mask_s, s, 1], 'o', color=sensor_colors[s], markersize=4, alpha=0.6, label=sensor_labels[s], markeredgecolor='white', markeredgewidth=0.5)
    ax.set_xlabel('X (m)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Y (m)', fontsize=11, fontweight='bold')
    ax.set_title('(a) Multi-Sensor Observations (X-Y Plane)', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax = axes[0, 1]
    ax.plot(true_states[:, 0], true_states[:, 2], 'k-', linewidth=2, label='True Trajectory', alpha=0.8)
    for s in range(max_sensors):
        mask_s = mask[:, s] > 0
        if np.any(mask_s):
            ax.plot(observations[mask_s, s, 0], observations[mask_s, s, 2], 'o', color=sensor_colors[s], markersize=4, alpha=0.6, label=sensor_labels[s], markeredgecolor='white', markeredgewidth=0.5)
    ax.set_xlabel('X (m)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Z (m)', fontsize=11, fontweight='bold')
    ax.set_title('(b) Multi-Sensor Observations (X-Z Plane)', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax = axes[1, 0]
    time_steps = np.arange(T)
    for s in range(max_sensors):
        ax.plot(time_steps, mask[:, s], 'o-', color=sensor_colors[s], markersize=3, linewidth=1.5, label=sensor_labels[s])
    ax.set_xlabel('Time Step', fontsize=11, fontweight='bold')
    ax.set_ylabel('Sensor Availability', fontsize=11, fontweight='bold')
    ax.set_title('(c) Sensor Availability Over Time', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.1, 1.1)
    ax = axes[1, 1]
    sensor_noise_std = []
    for s in range(max_sensors):
        mask_s = mask[:, s] > 0
        if np.any(mask_s):
            noise = observations[mask_s, s] - true_states[mask_s, :3]
            noise_std = np.linalg.norm(noise, axis=1).std()
            sensor_noise_std.append((s, noise_std))
        else:
            sensor_noise_std.append((s, 0))
    sensor_noise_std.sort(key=lambda x: x[0])
    if sensor_noise_std:
        indices = [x[0] for x in sensor_noise_std]
        stds = [x[1] for x in sensor_noise_std]
        colors_stds = [sensor_colors[idx] for idx in indices]
        bar = ax.bar(indices, stds, color=colors_stds, alpha=0.8, edgecolor='black', linewidth=1.5)
        for rect, std_val in zip(bar, stds):
            ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + max(stds) * 0.01, f'{std_val:.2f}', ha='center', va='bottom', fontsize=10)
        ax.set_xlabel('Sensor Index', fontsize=11, fontweight='bold')
        ax.set_ylabel('Noise STD (m)', fontsize=11, fontweight='bold')
        ax.set_title('(d) Per-Sensor Observation Noise Level', fontsize=12, fontweight='bold')
        ax.set_xticks(indices)
        ax.set_xticklabels([f'S{i + 1}' for i in indices])
        ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f'Multi-sensor observations visualization saved to {save_path}')
    return fig

def visualize_sensor_dropout_impact(results_per_dropout: Dict[float, Dict], save_path: str=None):
    """Visualize sensor dropout impact."""
    dropout_rates = sorted(results_per_dropout.keys())
    if not dropout_rates:
        print('No dropout results to visualize')
        return None
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    rmses = [results_per_dropout[rate]['rmse'] for rate in dropout_rates]
    stds = [results_per_dropout[rate]['std'] for rate in dropout_rates]
    ax1 = axes[0]
    ax1.plot(dropout_rates, rmses, 'o-', color='#4472C4', linewidth=2, markersize=8)
    ax1.fill_between(dropout_rates, np.array(rmses) - np.array(stds), np.array(rmses) + np.array(stds), alpha=0.2, color='#4472C4')
    ax1.set_xlabel('Sensor Dropout Rate', fontsize=12, fontweight='bold')
    ax1.set_ylabel('RMSE (m)', fontsize=12, fontweight='bold')
    ax1.set_title('(a) Performance vs Sensor Dropout Rate', fontsize=13, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    if len(rmses) > 0:
        baseline_rmse = rmses[0]
        for rate, rmse in zip(dropout_rates[1:], rmses[1:]):
            pct_increase = (rmse - baseline_rmse) / baseline_rmse * 100
            ax1.text(rate, rmse + max(rmses) * 0.02, f'+{pct_increase:.1f}%', ha='center', va='bottom', fontsize=9, color='red', fontweight='bold')
    ax2 = axes[1]
    ax2.plot(dropout_rates, stds, 's-', color='#ED7D31', linewidth=2, markersize=8)
    ax2.fill_between(dropout_rates, [0] * len(dropout_rates), stds, alpha=0.2, color='#ED7D31')
    ax2.set_xlabel('Sensor Dropout Rate', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Standard Deviation (m)', fontsize=12, fontweight='bold')
    ax2.set_title('(b) Estimation Uncertainty vs Sensor Dropout Rate', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f'Sensor dropout impact visualization saved to {save_path}')
    return fig

def visualize_sensor_contributions(per_sensor_errors: Dict[int, float], per_sensor_weights: Dict[int, float]=None, save_path: str=None):
    """Visualize sensor contributions."""
    sensor_indices = sorted(per_sensor_errors.keys())
    sensor_labels = [f'Sensor {idx + 1}' for idx in sensor_indices]
    sensor_errors = [per_sensor_errors[idx] for idx in sensor_indices]
    sensor_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'][:len(sensor_indices)]
    if per_sensor_weights is not None:
        weights = [per_sensor_weights[idx] for idx in sensor_indices]
        fig = plt.figure(figsize=(12, 5))
        ax1 = plt.subplot(1, 2, 1)
        bars1 = ax1.bar(sensor_indices, sensor_errors, color=sensor_colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        for bar, err in zip(bars1, sensor_errors):
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(sensor_errors) * 0.01, f'{err:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        ax1.set_xlabel('Sensor Index', fontsize=11, fontweight='bold')
        ax1.set_ylabel('RMSE Contribution (m)', fontsize=11, fontweight='bold')
        ax1.set_title('(a) Per-Sensor Error Contribution', fontsize=12, fontweight='bold')
        ax1.set_xticks(sensor_indices)
        ax1.set_xticklabels(sensor_labels, fontsize=10)
        ax1.grid(True, alpha=0.3, axis='y')
        ax2 = plt.subplot(1, 2, 2)
        bars2 = ax2.bar(sensor_indices, weights, color=sensor_colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        for bar, w in zip(bars2, weights):
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(weights) * 0.01, f'{w:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        ax2.set_xlabel('Sensor Index', fontsize=11, fontweight='bold')
        ax2.set_ylabel('Information Weight', fontsize=11, fontweight='bold')
        ax2.set_title('(b) Per-Sensor Information Weight', fontsize=12, fontweight='bold')
        ax2.set_xticks(sensor_indices)
        ax2.set_xticklabels(sensor_labels, fontsize=10)
        ax2.grid(True, alpha=0.3, axis='y')
    else:
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
        bars = ax.bar(sensor_indices, sensor_errors, color=sensor_colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        for bar, err in zip(bars, sensor_errors):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(sensor_errors) * 0.01, f'{err:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        ax.set_xlabel('Sensor Index', fontsize=12, fontweight='bold')
        ax.set_ylabel('RMSE Contribution (m)', fontsize=12, fontweight='bold')
        ax.set_title('Per-Sensor Error Contribution', fontsize=13, fontweight='bold')
        ax.set_xticks(sensor_indices)
        ax.set_xticklabels(sensor_labels, fontsize=11)
        ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f'Sensor contributions visualization saved to {save_path}')
    return fig

def test_multi_sensor_visualization():
    """Test multi sensor visualization."""
    T = 100
    max_sensors = 4
    state_dim = 9
    obs_dim = 3
    true_states = np.random.randn(T, state_dim) * 100
    observations = np.zeros((T, max_sensors, obs_dim))
    mask = np.ones((T, max_sensors))
    for s in range(max_sensors):
        noise_level = 1.0 + s * 0.5
        observations[:, s, :] = true_states[:, :3] + np.random.randn(T, obs_dim) * noise_level
        drop_prob = 0.05 + s * 0.02
        mask[:, s] = (np.random.rand(T) > drop_prob).astype(float)
        obs_noise = np.random.randn(T, obs_dim) * noise_level
        observations[:, s, :] = true_states[:, :3] + obs_noise
    os.makedirs('outputs/test_multi_sensor_visualization', exist_ok=True)
    visualize_multi_sensor_observations(observations, true_states, mask, save_path='outputs/test_multi_sensor_visualization/multi_sensor_observations.png')
    results_per_dropout = {0.0: {'rmse': 2.5, 'std': 0.3}, 0.1: {'rmse': 2.7, 'std': 0.35}, 0.2: {'rmse': 3.0, 'std': 0.42}, 0.3: {'rmse': 3.5, 'std': 0.5}, 0.5: {'rmse': 4.5, 'std': 0.7}}
    visualize_sensor_dropout_impact(results_per_dropout, save_path='outputs/test_multi_sensor_visualization/sensor_dropout_impact.png')
    per_sensor_errors = {0: 1.2, 1: 1.5, 2: 2.0, 3: 2.8}
    per_sensor_weights = {0: 0.35, 1: 0.28, 2: 0.22, 3: 0.15}
    visualize_sensor_contributions(per_sensor_errors, per_sensor_weights, save_path='outputs/test_multi_sensor_visualization/sensor_contributions.png')
    print('Multi-sensor visualization test completed')

def test_visualization():
    """Test visualization."""
    T, state_dim, obs_dim = (50, 9, 3)
    results = [{'observations': np.random.randn(T, obs_dim), 'states_pred': np.random.randn(T, state_dim), 'states_true': np.random.randn(T, state_dim), 'covariances': np.random.randn(T, state_dim, state_dim), 'info': {'kalman_gains': np.random.randn(1, T, state_dim, obs_dim)}}]
    train_history = {'loss': [0.5, 0.4, 0.3, 0.25, 0.2], 'state_loss': [0.3, 0.25, 0.2, 0.18, 0.15], 'covariance_loss': [0.2, 0.15, 0.1, 0.07, 0.05]}
    val_history = {'loss': [0.6, 0.5, 0.4, 0.35, 0.3], 'state_loss': [0.35, 0.3, 0.25, 0.22, 0.2], 'covariance_loss': [0.25, 0.2, 0.15, 0.13, 0.1]}
    os.makedirs('outputs/test_visualization', exist_ok=True)
    visualize_trajectory_comparison(results, save_path='outputs/test_visualization/trajectory_comparison.png')
    visualize_training_results(train_history, val_history, 'outputs/test_visualization')
    visualize_kalman_gains(results[0]['info']['kalman_gains'][0], save_path='outputs/test_visualization/kalman_gains.png')
    visualize_covariance_matrices(results[0]['covariances'], save_path='outputs/test_visualization/covariance_matrices.png')
    visualize_state_components(results[0]['states_true'], results[0]['states_pred'], save_path='outputs/test_visualization/state_components.png')
    errors = np.random.randn(1000)
    plot_error_distribution(errors, save_path='outputs/test_visualization/error_distribution.png')
    print('Visualization test completed')
if __name__ == '__main__':
    test_visualization()

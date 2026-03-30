import numpy as np
import torch
from typing import Tuple, List, Optional, Dict, Any
import os
import sys
import pickle
from dataclasses import dataclass, field
import matplotlib.pyplot as plt
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.constants import GRAVITY, DEFAULT_VELOCITY_MIN, DEFAULT_VELOCITY_MAX, IMPULSE_PROBABILITY, IMPULSE_MAGNITUDE_RANGE, NOISE_CORRELATION_COEFFICIENT
from utils.logger import get_logger
logger = get_logger(__name__)

class MotionMode:
    """Motion mode."""
    CONSTANT_VELOCITY = 0
    CONSTANT_ACCELERATION = 1
    COORDINATED_TURN = 2
    WEAVING = 3
    VERTICAL_MANEUVER = 4
    LOOP = 5
    ZOOM_CLIMB = 6
    DIVE_ATTACK = 7

@dataclass
class TrajectorySample:
    """Container for a generated trajectory sample."""
    states: np.ndarray
    observations: np.ndarray
    motion_type: str
    mask: np.ndarray = None
    dt: float = 0.1
    metadata: Dict[str, Any] = field(default_factory=dict)
    F_matrices: np.ndarray = None
    H_matrices: np.ndarray = None
    Q_matrices: np.ndarray = None
    R_matrices: np.ndarray = None

    def to_tensor(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """To tensor."""
        states_tensor = torch.FloatTensor(self.states)
        obs_tensor = torch.FloatTensor(self.observations)
        mask_tensor = torch.FloatTensor(self.mask) if self.mask is not None else None
        return (states_tensor, obs_tensor, mask_tensor)

class TrajectoryGenerator:
    """Synthetic multi-sensor trajectory generator."""

    def __init__(self, config):
        self.config = config
        self.state_dim = 9
        self.obs_dim = 3
        self.dt = config.dt if hasattr(config, 'dt') else 0.1
        self.max_acceleration = config.max_acceleration
        self.max_velocity = config.max_velocity
        self.min_velocity = getattr(config, 'min_velocity', DEFAULT_VELOCITY_MIN)
        self.gravity = getattr(config, 'gravity', GRAVITY)
        self._max_sensors = getattr(config, 'max_sensors', 4)
        self._reset_noise_state()

    def _reset_noise_state(self):
        """Reset noise state for new trajectory generation"""
        self._prev_obs_noise = [np.zeros(3) for _ in range(self._max_sensors)]
        self._prev_process_noise = np.zeros(self.state_dim)

    def _generate_impulse_noise(self, base_noise: np.ndarray, noise_std: float) -> np.ndarray:
        """
        Generate impulse noise (electronic warfare interference)

        Args:
            base_noise: Base Gaussian noise
            noise_std: Standard deviation of base noise

        Returns:
            Noise with potential impulse added
        """
        enable_impulse = getattr(self.config, 'enable_impulse_noise', True)
        if not enable_impulse:
            return base_noise
        impulse_prob = getattr(self.config, 'impulse_probability', IMPULSE_PROBABILITY)
        if np.random.random() < impulse_prob:
            impulse_range = getattr(self.config, 'impulse_magnitude_range', IMPULSE_MAGNITUDE_RANGE)
            impulse_magnitude = np.random.uniform(impulse_range[0], impulse_range[1])
            impulse_direction = np.random.randn(len(base_noise))
            impulse_direction = impulse_direction / np.linalg.norm(impulse_direction)
            impulse = impulse_direction * impulse_magnitude * noise_std
            return base_noise + impulse
        return base_noise

    def _generate_correlated_noise(self, base_noise: np.ndarray, prev_noise: np.ndarray) -> np.ndarray:
        """
        Generate correlated noise using first-order Markov process

        Args:
            base_noise: Current white noise sample
            prev_noise: Previous noise sample

        Returns:
            Correlated noise
        """
        enable_corr = getattr(self.config, 'enable_correlated_noise', True)
        if not enable_corr:
            return base_noise
        rho = getattr(self.config, 'noise_correlation_coeff', NOISE_CORRELATION_COEFFICIENT)
        correlated_noise = rho * prev_noise + np.sqrt(1 - rho ** 2) * base_noise
        return correlated_noise

    def _generate_observation_noise_per_sensor(self, sensor_idx: int, observation_noise_std: float) -> np.ndarray:
        """
        Generate observation noise for specific sensor with impulse and correlation

        Args:
            sensor_idx: Sensor index
            observation_noise_std: Standard deviation of observation noise

        Returns:
            Observation noise vector
        """
        base_noise = np.random.normal(0, observation_noise_std, 3)
        noise_with_impulse = self._generate_impulse_noise(base_noise, observation_noise_std)
        correlated_noise = self._generate_correlated_noise(noise_with_impulse, self._prev_obs_noise[sensor_idx])
        self._prev_obs_noise[sensor_idx] = correlated_noise.copy()
        return correlated_noise

    def _build_state_transition_matrix(self, motion_mode: int, **kwargs) -> np.ndarray:
        """Build state transition matrix."""
        F = np.eye(self.state_dim)
        if motion_mode == MotionMode.CONSTANT_VELOCITY:
            F[0:3, 3:6] = np.eye(3) * self.dt
        elif motion_mode == MotionMode.CONSTANT_ACCELERATION:
            F[0:3, 3:6] = np.eye(3) * self.dt
            F[0:3, 6:9] = 0.5 * np.eye(3) * self.dt ** 2
            F[3:6, 6:9] = np.eye(3) * self.dt
        elif motion_mode == MotionMode.COORDINATED_TURN:
            turn_rate = kwargs.get('turn_rate', 0.0)
            if abs(turn_rate) < 1e-06:
                F[0:3, 3:6] = np.eye(3) * self.dt
            else:
                omega = turn_rate
                sin_omega_dt = np.sin(omega * self.dt)
                cos_omega_dt = np.cos(omega * self.dt)
                F[0, 0] = 1.0
                F[0, 1] = sin_omega_dt / omega
                F[0, 3] = (1 - cos_omega_dt) / omega
                F[0, 4] = sin_omega_dt / omega
                F[1, 0] = -sin_omega_dt / omega
                F[1, 1] = 1.0
                F[1, 3] = -sin_omega_dt / omega
                F[1, 4] = (1 - cos_omega_dt) / omega
                F[3, 0] = 0.0
                F[3, 1] = -omega * sin_omega_dt
                F[3, 3] = cos_omega_dt
                F[3, 4] = sin_omega_dt
                F[4, 0] = omega * sin_omega_dt
                F[4, 1] = 0.0
                F[4, 3] = -sin_omega_dt
                F[4, 4] = cos_omega_dt
                F[2, 5] = self.dt
        return F

    def _build_process_noise_matrix(self, motion_mode: MotionMode, process_noise: float) -> np.ndarray:
        """Build process noise matrix."""
        Q = np.zeros((self.state_dim, self.state_dim))
        q = process_noise
        if motion_mode == MotionMode.CONSTANT_VELOCITY:
            Q[0:3, 0:3] = q * np.eye(3) * self.dt
            Q[3:6, 3:6] = q * np.eye(3) * self.dt * 0.1
            Q[6:9, 6:9] = q * np.eye(3) * self.dt * 0.01
        elif motion_mode == MotionMode.CONSTANT_ACCELERATION:
            Q[0:3, 0:3] = q * np.eye(3) * self.dt
            Q[3:6, 3:6] = q * np.eye(3) * self.dt * 0.2
            Q[6:9, 6:9] = q * np.eye(3) * self.dt * 0.1
        elif motion_mode == MotionMode.COORDINATED_TURN:
            Q[0:3, 0:3] = q * np.eye(3) * self.dt
            Q[3:6, 3:6] = q * np.eye(3) * self.dt * 0.1
            Q[6:9, 6:9] = q * np.eye(3) * self.dt * 0.01
        elif motion_mode == MotionMode.WEAVING:
            Q[0:3, 0:3] = q * np.eye(3) * self.dt
            Q[3:6, 3:6] = q * np.eye(3) * self.dt * 0.15
            Q[6:9, 6:9] = q * np.eye(3) * self.dt * 0.02
        elif motion_mode == MotionMode.VERTICAL_MANEUVER:
            Q[0:3, 0:3] = q * np.eye(3) * self.dt
            Q[2, 2] = q * self.dt * 1.5
            Q[3:6, 3:6] = q * np.eye(3) * self.dt * 0.2
            Q[5, 5] = q * self.dt * 0.3
            Q[6:9, 6:9] = q * np.eye(3) * self.dt * 0.1
            Q[8, 8] = q * self.dt * 0.15
        elif motion_mode == MotionMode.LOOP:
            Q[0:3, 0:3] = q * np.eye(3) * self.dt
            Q[3:6, 3:6] = q * np.eye(3) * self.dt * 0.15
            Q[6:9, 6:9] = q * np.eye(3) * self.dt * 0.03
        elif motion_mode == MotionMode.ZOOM_CLIMB:
            Q[0:3, 0:3] = q * np.eye(3) * self.dt
            Q[2, 2] = q * self.dt * 2.0
            Q[3:6, 3:6] = q * np.eye(3) * self.dt * 0.25
            Q[5, 5] = q * self.dt * 0.4
            Q[6:9, 6:9] = q * np.eye(3) * self.dt * 0.12
            Q[8, 8] = q * self.dt * 0.18
        elif motion_mode == MotionMode.DIVE_ATTACK:
            Q[0:3, 0:3] = q * np.eye(3) * self.dt
            Q[2, 2] = q * self.dt * 2.0
            Q[3:6, 3:6] = q * np.eye(3) * self.dt * 0.25
            Q[5, 5] = q * self.dt * 0.4
            Q[6:9, 6:9] = q * np.eye(3) * self.dt * 0.12
            Q[8, 8] = q * self.dt * 0.18
        return Q

    def _build_observation_matrix(self) -> np.ndarray:
        """Build observation matrix."""
        H = np.zeros((self.obs_dim, self.state_dim))
        H[0:3, 0:3] = np.eye(3)
        return H

    def _build_observation_noise_matrix(self, observation_noise: float) -> np.ndarray:
        """Build observation noise matrix."""
        R = np.eye(self.obs_dim) * observation_noise ** 2
        return R

    def _apply_kinematic_constraints(self, state: np.ndarray) -> np.ndarray:
        """Apply kinematic constraints."""
        velocity = state[3:6]
        speed = np.linalg.norm(velocity)
        if speed > self.max_velocity:
            state[3:6] = velocity * self.max_velocity / speed
        acceleration = state[6:9]
        acc_norm = np.linalg.norm(acceleration)
        if acc_norm > self.max_acceleration:
            state[6:9] = acceleration * self.max_acceleration / acc_norm
        return state

    def _generate_initial_state(self, motion_type: str) -> np.ndarray:
        """Generate initial state."""
        initial_pos = np.random.uniform(-1000, 1000, 3)
        min_flight_speed = self.min_velocity
        if motion_type == 'constant_velocity':
            speed = np.random.uniform(self.max_velocity * 0.4, self.max_velocity * 0.8)
            direction = np.random.randn(3)
            direction = direction / np.linalg.norm(direction)
            initial_vel = speed * direction
            initial_acc = np.zeros(3)
        elif motion_type == 'constant_acceleration':
            speed = np.random.uniform(min_flight_speed, self.max_velocity * 0.7)
            direction = np.random.randn(3)
            direction = direction / np.linalg.norm(direction)
            initial_vel = speed * direction
            acc_magnitude = np.random.uniform(self.max_acceleration * 0.1, self.max_acceleration * 0.3)
            acc_direction = np.random.randn(3)
            acc_direction = acc_direction / np.linalg.norm(acc_direction)
            initial_acc = acc_magnitude * acc_direction
        elif motion_type == 'coordinated_turn':
            speed = np.random.uniform(self.max_velocity * 0.5, self.max_velocity * 0.8)
            horizontal_direction = np.random.randn(2)
            horizontal_direction = horizontal_direction / np.linalg.norm(horizontal_direction)
            initial_vel = np.array([speed * horizontal_direction[0], speed * horizontal_direction[1], np.random.uniform(-speed * 0.05, speed * 0.05)])
            initial_acc = np.zeros(3)
        elif motion_type == 'maneuvering':
            speed = np.random.uniform(min_flight_speed, self.max_velocity * 0.6)
            direction = np.random.randn(3)
            direction = direction / np.linalg.norm(direction)
            initial_vel = speed * direction
            acc_magnitude = np.random.uniform(self.max_acceleration * 0.1, self.max_acceleration * 0.2)
            acc_direction = np.random.randn(3)
            acc_direction = acc_direction / np.linalg.norm(acc_direction)
            initial_acc = acc_magnitude * acc_direction
        else:
            speed = np.random.uniform(min_flight_speed, self.max_velocity * 0.5)
            direction = np.random.randn(3)
            direction = direction / np.linalg.norm(direction)
            initial_vel = speed * direction
            initial_acc = np.random.uniform(-self.max_acceleration * 0.05, self.max_acceleration * 0.05, 3)
        return np.concatenate([initial_pos, initial_vel, initial_acc])

    def generate_constant_velocity(self, initial_state: np.ndarray, duration: float, process_noise: float, sensor_observation_noises: List[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Generate constant velocity."""
        T = int(duration / self.dt)
        self._reset_noise_state()
        max_sensors = len(sensor_observation_noises)
        states = np.zeros((T, self.state_dim))
        observations = np.zeros((T, max_sensors, self.obs_dim))
        mask = np.zeros((T, max_sensors), dtype=bool)
        F_matrices = np.zeros((T, self.state_dim, self.state_dim))
        Q_matrices = np.zeros((T, self.state_dim, self.state_dim))
        H_matrices = np.zeros((T, self.obs_dim, self.state_dim))
        R_matrices = np.zeros((T, max_sensors, self.obs_dim, self.obs_dim))
        F = self._build_state_transition_matrix(MotionMode.CONSTANT_VELOCITY)
        Q = self._build_process_noise_matrix(MotionMode.CONSTANT_VELOCITY, process_noise)
        H = self._build_observation_matrix()
        R_sensors = [self._build_observation_noise_matrix(noise) for noise in sensor_observation_noises]
        sensor_reliability_range = getattr(self.config, 'sensor_reliability_range', [0.8, 1.0])
        sensor_reliabilities = [np.random.uniform(sensor_reliability_range[0], sensor_reliability_range[1]) for _ in range(max_sensors)]
        current_state = initial_state.copy()
        for t in range(T):
            F_matrices[t] = F
            Q_matrices[t] = Q
            H_matrices[t] = H
            for s in range(max_sensors):
                R_matrices[t, s] = R_sensors[s]
            current_state = F @ current_state
            current_state = self._apply_kinematic_constraints(current_state)
            process_noise_vec = np.random.multivariate_normal(np.zeros(self.state_dim), Q)
            current_state += process_noise_vec
            current_state[6:9] = 0.0
            states[t] = current_state
            true_pos = current_state[0:3]
            min_active = getattr(self.config, 'min_sensors', 1)
            num_active = np.random.randint(min_active, max_sensors + 1)
            active_sensors = np.random.choice(max_sensors, num_active, replace=False)
            for sensor_idx in active_sensors:
                if np.random.random() < sensor_reliabilities[sensor_idx]:
                    obs_noise = self._generate_observation_noise_per_sensor(sensor_idx, sensor_observation_noises[sensor_idx])
                    observations[t, sensor_idx] = true_pos + obs_noise
                    mask[t, sensor_idx] = True
        return (states, observations, mask, F_matrices, Q_matrices, H_matrices, R_matrices)

    def generate_constant_acceleration(self, initial_state: np.ndarray, acceleration: np.ndarray, duration: float, process_noise: float, sensor_observation_noises: List[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Generate constant acceleration."""
        T = int(duration / self.dt)
        self._reset_noise_state()
        max_sensors = len(sensor_observation_noises)
        states = np.zeros((T, self.state_dim))
        observations = np.zeros((T, max_sensors, self.obs_dim))
        mask = np.zeros((T, max_sensors), dtype=bool)
        F_matrices = np.zeros((T, self.state_dim, self.state_dim))
        Q_matrices = np.zeros((T, self.state_dim, self.state_dim))
        H_matrices = np.zeros((T, self.obs_dim, self.state_dim))
        R_matrices = np.zeros((T, max_sensors, self.obs_dim, self.obs_dim))
        F = self._build_state_transition_matrix(MotionMode.CONSTANT_ACCELERATION)
        Q = self._build_process_noise_matrix(MotionMode.CONSTANT_ACCELERATION, process_noise)
        H = self._build_observation_matrix()
        R_sensors = [self._build_observation_noise_matrix(noise) for noise in sensor_observation_noises]
        sensor_reliability_range = getattr(self.config, 'sensor_reliability_range', [0.8, 1.0])
        sensor_reliabilities = [np.random.uniform(sensor_reliability_range[0], sensor_reliability_range[1]) for _ in range(max_sensors)]
        current_state = initial_state.copy()
        current_state[6:9] = acceleration
        for t in range(T):
            F_matrices[t] = F
            Q_matrices[t] = Q
            H_matrices[t] = H
            for s in range(max_sensors):
                R_matrices[t, s] = R_sensors[s]
            current_state = F @ current_state
            current_state = self._apply_kinematic_constraints(current_state)
            process_noise_vec = np.random.multivariate_normal(np.zeros(self.state_dim), Q)
            current_state += process_noise_vec
            current_state[6:9] = acceleration
            states[t] = current_state
            true_pos = current_state[0:3]
            min_active = getattr(self.config, 'min_sensors', 1)
            num_active = np.random.randint(min_active, max_sensors + 1)
            active_sensors = np.random.choice(max_sensors, num_active, replace=False)
            for sensor_idx in active_sensors:
                if np.random.random() < sensor_reliabilities[sensor_idx]:
                    obs_noise = self._generate_observation_noise_per_sensor(sensor_idx, sensor_observation_noises[sensor_idx])
                    observations[t, sensor_idx] = true_pos + obs_noise
                    mask[t, sensor_idx] = True
        return (states, observations, mask, F_matrices, Q_matrices, H_matrices, R_matrices)

    def generate_coordinated_turn(self, initial_state: np.ndarray, duration: float, process_noise: float, sensor_observation_noises: List[float], turn_rate: float=None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Generate coordinated turn."""
        T = int(duration / self.dt)
        self._reset_noise_state()
        max_sensors = len(sensor_observation_noises)
        states = np.zeros((T, self.state_dim))
        observations = np.zeros((T, max_sensors, self.obs_dim))
        mask = np.zeros((T, max_sensors), dtype=bool)
        F_matrices = np.zeros((T, self.state_dim, self.state_dim))
        Q_matrices = np.zeros((T, self.state_dim, self.state_dim))
        H_matrices = np.zeros((T, self.obs_dim, self.state_dim))
        R_matrices = np.zeros((T, max_sensors, self.obs_dim, self.obs_dim))
        if turn_rate is None:
            max_turn_rate = np.deg2rad(30)
            turn_rate = np.random.uniform(-max_turn_rate, max_turn_rate)
        current_state = initial_state.copy()
        F = self._build_state_transition_matrix(MotionMode.COORDINATED_TURN, turn_rate=turn_rate)
        Q = self._build_process_noise_matrix(MotionMode.COORDINATED_TURN, process_noise)
        H = self._build_observation_matrix()
        R_sensors = [self._build_observation_noise_matrix(noise) for noise in sensor_observation_noises]
        sensor_reliability_range = getattr(self.config, 'sensor_reliability_range', [0.8, 1.0])
        sensor_reliabilities = [np.random.uniform(sensor_reliability_range[0], sensor_reliability_range[1]) for _ in range(max_sensors)]
        for t in range(T):
            F_matrices[t] = F
            Q_matrices[t] = Q
            H_matrices[t] = H
            for s in range(max_sensors):
                R_matrices[t, s] = R_sensors[s]
            current_state = F @ current_state
            current_state = self._apply_kinematic_constraints(current_state)
            process_noise_vec = np.random.multivariate_normal(np.zeros(self.state_dim), Q)
            current_state += process_noise_vec
            vel = current_state[3:6]
            speed = np.linalg.norm(vel)
            if speed > 1e-06:
                heading = np.arctan2(vel[1], vel[0])
                current_state[6] = -speed * turn_rate * np.sin(heading)
                current_state[7] = speed * turn_rate * np.cos(heading)
                current_state[8] = 0.0
            else:
                current_state[6:9] = 0.0
            states[t] = current_state
            true_pos = current_state[0:3]
            min_active = getattr(self.config, 'min_sensors', 1)
            num_active = np.random.randint(min_active, max_sensors + 1)
            active_sensors = np.random.choice(max_sensors, num_active, replace=False)
            for sensor_idx in active_sensors:
                if np.random.random() < sensor_reliabilities[sensor_idx]:
                    obs_noise = self._generate_observation_noise_per_sensor(sensor_idx, sensor_observation_noises[sensor_idx])
                    observations[t, sensor_idx] = true_pos + obs_noise
                    mask[t, sensor_idx] = True
        return (states, observations, mask, F_matrices, Q_matrices, H_matrices, R_matrices)

    def generate_maneuvering(self, initial_state: np.ndarray, duration: float, process_noise: float, sensor_observation_noises: List[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Generate maneuvering."""
        T = int(duration / self.dt)
        self._reset_noise_state()
        max_sensors = len(sensor_observation_noises)
        states = np.zeros((T, self.state_dim))
        observations = np.zeros((T, max_sensors, self.obs_dim))
        mask = np.zeros((T, max_sensors), dtype=bool)
        F_matrices = np.zeros((T, self.state_dim, self.state_dim))
        Q_matrices = np.zeros((T, self.state_dim, self.state_dim))
        H_matrices = np.zeros((T, self.obs_dim, self.state_dim))
        R_matrices = np.zeros((T, max_sensors, self.obs_dim, self.obs_dim))
        H = self._build_observation_matrix()
        R_sensors = [self._build_observation_noise_matrix(noise) for noise in sensor_observation_noises]
        sensor_reliability_range = getattr(self.config, 'sensor_reliability_range', [0.8, 1.0])
        sensor_reliabilities = [np.random.uniform(sensor_reliability_range[0], sensor_reliability_range[1]) for _ in range(max_sensors)]
        transition_matrix = np.array([[0.7, 0.2, 0.1], [0.3, 0.5, 0.2], [0.2, 0.3, 0.5]])
        current_state = initial_state.copy()
        current_mode = np.random.choice(3)
        current_acceleration = None
        current_turn_rate = None
        if current_mode == MotionMode.CONSTANT_ACCELERATION:
            acc_magnitude = np.random.uniform(self.max_acceleration * 0.1, self.max_acceleration * 0.3)
            acc_direction = np.random.randn(3)
            acc_direction = acc_direction / np.linalg.norm(acc_direction)
            current_acceleration = acc_magnitude * acc_direction
        elif current_mode == MotionMode.COORDINATED_TURN:
            max_turn_rate = np.deg2rad(30)
            current_turn_rate = np.random.uniform(-max_turn_rate, max_turn_rate)
        min_mode_duration = int(1.0 / self.dt)
        mode_duration = 0
        for t in range(T):
            states[t] = current_state
            true_pos = current_state[0:3]
            min_active = getattr(self.config, 'min_sensors', 1)
            num_active = np.random.randint(min_active, max_sensors + 1)
            active_sensors = np.random.choice(max_sensors, num_active, replace=False)
            for sensor_idx in active_sensors:
                if np.random.random() < sensor_reliabilities[sensor_idx]:
                    obs_noise = self._generate_observation_noise_per_sensor(sensor_idx, sensor_observation_noises[sensor_idx])
                    observations[t, sensor_idx] = true_pos + obs_noise
                    mask[t, sensor_idx] = True
            if mode_duration >= min_mode_duration:
                if np.random.random() < 0.6:
                    rand_val = np.random.random()
                    cumulative_prob = 0.0
                    for next_mode in range(3):
                        cumulative_prob += transition_matrix[current_mode, next_mode]
                        if rand_val < cumulative_prob:
                            if next_mode != current_mode:
                                current_mode = next_mode
                                mode_duration = 0
                                if next_mode == MotionMode.CONSTANT_ACCELERATION:
                                    acc_magnitude = np.random.uniform(self.max_acceleration * 0.1, self.max_acceleration * 0.3)
                                    acc_direction = np.random.randn(3)
                                    acc_direction = acc_direction / np.linalg.norm(acc_direction)
                                    current_acceleration = acc_magnitude * acc_direction
                                elif next_mode == MotionMode.COORDINATED_TURN:
                                    max_turn_rate = np.deg2rad(30)
                                    current_turn_rate = np.random.uniform(-max_turn_rate, max_turn_rate)
                            break
                mode_duration += 1
            else:
                mode_duration += 1
            if current_mode == MotionMode.CONSTANT_VELOCITY:
                F = self._build_state_transition_matrix(MotionMode.CONSTANT_VELOCITY)
                Q = self._build_process_noise_matrix(MotionMode.CONSTANT_VELOCITY, process_noise)
                current_state = F @ current_state
                current_state = self._apply_kinematic_constraints(current_state)
                process_noise_vec = np.random.multivariate_normal(np.zeros(self.state_dim), Q)
                current_state += process_noise_vec
                current_state[6:9] = 0.0
            elif current_mode == MotionMode.CONSTANT_ACCELERATION:
                F = self._build_state_transition_matrix(MotionMode.CONSTANT_ACCELERATION)
                Q = self._build_process_noise_matrix(MotionMode.CONSTANT_ACCELERATION, process_noise)
                current_state = F @ current_state
                current_state = self._apply_kinematic_constraints(current_state)
                process_noise_vec = np.random.multivariate_normal(np.zeros(self.state_dim), Q)
                current_state += process_noise_vec
                current_state[6:9] = current_acceleration
            elif current_mode == MotionMode.COORDINATED_TURN:
                F = self._build_state_transition_matrix(MotionMode.COORDINATED_TURN, turn_rate=current_turn_rate)
                Q = self._build_process_noise_matrix(MotionMode.COORDINATED_TURN, process_noise)
                pos = current_state[0:3].copy()
                vel = current_state[3:6].copy()
                speed = np.linalg.norm(vel)
                if speed > 1e-06:
                    heading = np.arctan2(vel[1], vel[0])
                    new_heading = heading + current_turn_rate * self.dt
                    new_vel_x = speed * np.cos(new_heading)
                    new_vel_y = speed * np.sin(new_heading)
                    new_vel_z = vel[2]
                    new_pos_x = pos[0] + new_vel_x * self.dt
                    new_pos_y = pos[1] + new_vel_y * self.dt
                    new_pos_z = pos[2] + new_vel_z * self.dt
                    current_state[0] = new_pos_x
                    current_state[1] = new_pos_y
                    current_state[2] = new_pos_z
                    current_state[3] = new_vel_x
                    current_state[4] = new_vel_y
                    current_state[5] = new_vel_z
                    current_state[6] = -speed * current_turn_rate * np.sin(new_heading)
                    current_state[7] = speed * current_turn_rate * np.cos(new_heading)
                    current_state[8] = 0.0
                else:
                    current_state[0:3] += vel * self.dt
                    current_state[6:9] = 0.0
                current_state = self._apply_kinematic_constraints(current_state)
                process_noise_vec = np.random.multivariate_normal(np.zeros(self.state_dim), Q)
                current_state += process_noise_vec
                vel = current_state[3:6]
                speed = np.linalg.norm(vel)
                if speed > 1e-06:
                    heading = np.arctan2(vel[1], vel[0])
                    current_state[6] = -speed * current_turn_rate * np.sin(heading)
                    current_state[7] = speed * current_turn_rate * np.cos(heading)
                    current_state[8] = 0.0
            F_matrices[t] = F
            Q_matrices[t] = Q
            H_matrices[t] = H
            for s in range(max_sensors):
                R_matrices[t, s] = R_sensors[s]
        return (states, observations, mask, F_matrices, Q_matrices, H_matrices, R_matrices)

    def generate_weaving(self, initial_state: np.ndarray, duration: float, process_noise: float, sensor_observation_noises: List[float], frequency: float=None, amplitude: float=None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Generate weaving."""
        T = int(duration / self.dt)
        max_sensors = len(sensor_observation_noises)
        states = np.zeros((T, self.state_dim))
        observations = np.zeros((T, max_sensors, self.obs_dim))
        mask = np.zeros((T, max_sensors), dtype=bool)
        self._reset_noise_state()
        F_matrices = np.zeros((T, self.state_dim, self.state_dim))
        Q_matrices = np.zeros((T, self.state_dim, self.state_dim))
        H_matrices = np.zeros((T, self.obs_dim, self.state_dim))
        R_matrices = np.zeros((T, max_sensors, self.obs_dim, self.obs_dim))
        H = self._build_observation_matrix()
        R_sensors = [self._build_observation_noise_matrix(noise) for noise in sensor_observation_noises]
        sensor_reliability_range = getattr(self.config, 'sensor_reliability_range', [0.8, 1.0])
        sensor_reliabilities = [np.random.uniform(sensor_reliability_range[0], sensor_reliability_range[1]) for _ in range(max_sensors)]
        if frequency is None:
            frequency = np.random.uniform(0.2, 0.5)
        if amplitude is None:
            amplitude = np.random.uniform(0.3, 0.6)
        current_state = initial_state.copy()
        for t in range(T):
            pos = current_state[0:3].copy()
            vel = current_state[3:6].copy()
            speed = np.linalg.norm(vel)
            if speed > 1e-06:
                current_time = t * self.dt
                turn_rate = amplitude * np.sin(2 * np.pi * frequency * current_time)
                heading = np.arctan2(vel[1], vel[0])
                new_heading = heading + turn_rate * self.dt
                new_vel_x = speed * np.cos(new_heading)
                new_vel_y = speed * np.sin(new_heading)
                new_vel_z = vel[2]
                new_pos_x = pos[0] + new_vel_x * self.dt
                new_pos_y = pos[1] + new_vel_y * self.dt
                new_pos_z = pos[2] + new_vel_z * self.dt
                current_state[0] = new_pos_x
                current_state[1] = new_pos_y
                current_state[2] = new_pos_z
                current_state[3] = new_vel_x
                current_state[4] = new_vel_y
                current_state[5] = new_vel_z
                centripetal_acc_x = -speed * turn_rate * np.sin(new_heading)
                centripetal_acc_y = speed * turn_rate * np.cos(new_heading)
                centripetal_acc_z = 0.0
                current_state[6] = centripetal_acc_x
                current_state[7] = centripetal_acc_y
                current_state[8] = centripetal_acc_z
            else:
                current_state[0:3] += vel * self.dt
                current_state[6:9] = 0.0
            current_state = self._apply_kinematic_constraints(current_state)
            Q = self._build_process_noise_matrix(MotionMode.WEAVING, process_noise)
            process_noise_vec = np.random.multivariate_normal(np.zeros(self.state_dim), Q)
            current_state += process_noise_vec
            states[t] = current_state
            F = self._build_state_transition_matrix(MotionMode.CONSTANT_VELOCITY)
            F_matrices[t] = F
            Q_matrices[t] = Q
            H_matrices[t] = H
            for s in range(max_sensors):
                R_matrices[t, s] = R_sensors[s]
            true_pos = current_state[0:3]
            min_active = getattr(self.config, 'min_sensors', 1)
            num_active = np.random.randint(min_active, max_sensors + 1)
            active_sensors = np.random.choice(max_sensors, num_active, replace=False)
            for sensor_idx in active_sensors:
                if np.random.random() < sensor_reliabilities[sensor_idx]:
                    obs_noise = self._generate_observation_noise_per_sensor(sensor_idx, sensor_observation_noises[sensor_idx])
                    observations[t, sensor_idx] = true_pos + obs_noise
                    mask[t, sensor_idx] = True
        return (states, observations, mask, F_matrices, Q_matrices, H_matrices, R_matrices)

    def generate_vertical_maneuver(self, initial_state: np.ndarray, duration: float, process_noise: float, sensor_observation_noises: List[float], angle: float=None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Generate vertical maneuver."""
        T = int(duration / self.dt)
        max_sensors = len(sensor_observation_noises)
        states = np.zeros((T, self.state_dim))
        observations = np.zeros((T, max_sensors, self.obs_dim))
        mask = np.zeros((T, max_sensors), dtype=bool)
        self._reset_noise_state()
        F_matrices = np.zeros((T, self.state_dim, self.state_dim))
        Q_matrices = np.zeros((T, self.state_dim, self.state_dim))
        H_matrices = np.zeros((T, self.obs_dim, self.state_dim))
        R_matrices = np.zeros((T, max_sensors, self.obs_dim, self.obs_dim))
        H = self._build_observation_matrix()
        R_sensors = [self._build_observation_noise_matrix(noise) for noise in sensor_observation_noises]
        sensor_reliability_range = getattr(self.config, 'sensor_reliability_range', [0.8, 1.0])
        sensor_reliabilities = [np.random.uniform(sensor_reliability_range[0], sensor_reliability_range[1]) for _ in range(max_sensors)]
        if angle is None:
            if np.random.random() < 0.5:
                angle = np.random.uniform(30, 80)
            else:
                angle = -np.random.uniform(30, 60)
        angle_rad = np.deg2rad(abs(angle))
        g = self.gravity
        max_turn_accel = self.max_acceleration * 0.8
        current_state = initial_state.copy()
        for t in range(T):
            vel = current_state[3:6].copy()
            speed = np.linalg.norm(vel)
            if speed > 1e-06:
                horizontal_speed = speed * np.cos(angle_rad)
                vertical_speed = speed * np.sin(angle_rad)
                if angle > 0:
                    gravity_compensation = g
                else:
                    gravity_compensation = -g
                horizontal_dir = vel[0:2] / np.linalg.norm(vel[0:2])
                desired_vel = np.array([horizontal_speed * horizontal_dir[0], horizontal_speed * horizontal_dir[1], vertical_speed if angle > 0 else -vertical_speed])
                required_acc = (desired_vel - vel) / self.dt
                required_acc_norm = np.linalg.norm(required_acc)
                if required_acc_norm > max_turn_accel:
                    required_acc = required_acc * max_turn_accel / required_acc_norm
                desired_acc = required_acc.copy()
                desired_acc[2] += gravity_compensation
                new_vel = vel + desired_acc * self.dt
                new_pos = current_state[0:3] + new_vel * self.dt
                current_state[0:3] = new_pos
                current_state[3:6] = new_vel
                current_state[6:9] = desired_acc
            else:
                current_state[0:3] += vel * self.dt
                current_state[6:9] = np.array([0, 0, g])
            current_state = self._apply_kinematic_constraints(current_state)
            Q = self._build_process_noise_matrix(MotionMode.VERTICAL_MANEUVER, process_noise)
            process_noise_vec = np.random.multivariate_normal(np.zeros(self.state_dim), Q)
            current_state += process_noise_vec
            states[t] = current_state
            F = self._build_state_transition_matrix(MotionMode.CONSTANT_VELOCITY)
            F_matrices[t] = F
            Q_matrices[t] = Q
            H_matrices[t] = H
            for s in range(max_sensors):
                R_matrices[t, s] = R_sensors[s]
            true_pos = current_state[0:3]
            min_active = getattr(self.config, 'min_sensors', 1)
            num_active = np.random.randint(min_active, max_sensors + 1)
            active_sensors = np.random.choice(max_sensors, num_active, replace=False)
            for sensor_idx in active_sensors:
                if np.random.random() < sensor_reliabilities[sensor_idx]:
                    obs_noise = self._generate_observation_noise_per_sensor(sensor_idx, sensor_observation_noises[sensor_idx])
                    observations[t, sensor_idx] = true_pos + obs_noise
                    mask[t, sensor_idx] = True
        return (states, observations, mask, F_matrices, Q_matrices, H_matrices, R_matrices)

    def generate_loop(self, initial_state: np.ndarray, duration: float, process_noise: float, sensor_observation_noises: List[float], loop_radius: float=None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Generate loop."""
        T = int(duration / self.dt)
        max_sensors = len(sensor_observation_noises)
        states = np.zeros((T, self.state_dim))
        observations = np.zeros((T, max_sensors, self.obs_dim))
        mask = np.zeros((T, max_sensors), dtype=bool)
        self._reset_noise_state()
        F_matrices = np.zeros((T, self.state_dim, self.state_dim))
        Q_matrices = np.zeros((T, self.state_dim, self.state_dim))
        H_matrices = np.zeros((T, self.obs_dim, self.state_dim))
        R_matrices = np.zeros((T, max_sensors, self.obs_dim, self.obs_dim))
        H = self._build_observation_matrix()
        R_sensors = [self._build_observation_noise_matrix(noise) for noise in sensor_observation_noises]
        sensor_reliability_range = getattr(self.config, 'sensor_reliability_range', [0.8, 1.0])
        sensor_reliabilities = [np.random.uniform(sensor_reliability_range[0], sensor_reliability_range[1]) for _ in range(max_sensors)]
        if loop_radius is None:
            loop_radius = np.random.uniform(500, 1000)
        g = self.gravity
        current_state = initial_state.copy()
        initial_speed = np.linalg.norm(current_state[3:6])
        initial_heading = np.arctan2(current_state[4], current_state[3])
        turn_rate = initial_speed / loop_radius
        loop_phase = 0.0
        initial_pos = current_state[0:3].copy()
        for t in range(T):
            loop_phase += turn_rate * self.dt
            height_change = loop_radius * (1 - np.cos(loop_phase))
            current_speed = np.sqrt(max(initial_speed ** 2 - 2 * g * height_change, 1.0))
            loop_x = loop_radius * np.sin(loop_phase)
            loop_z = loop_radius * (1 - np.cos(loop_phase))
            cos_heading = np.cos(initial_heading)
            sin_heading = np.sin(initial_heading)
            current_state[0] = initial_pos[0] + loop_x * cos_heading
            current_state[1] = initial_pos[1] + loop_x * sin_heading
            current_state[2] = initial_pos[2] + loop_z
            vel_x = current_speed * np.cos(loop_phase) * cos_heading
            vel_y = current_speed * np.cos(loop_phase) * sin_heading
            vel_z = current_speed * np.sin(loop_phase)
            current_state[3] = vel_x
            current_state[4] = vel_y
            current_state[5] = vel_z
            centripetal_acc_mag = current_speed ** 2 / loop_radius
            acc_x = -centripetal_acc_mag * np.sin(loop_phase) * cos_heading
            acc_y = -centripetal_acc_mag * np.sin(loop_phase) * sin_heading
            acc_z = centripetal_acc_mag * np.cos(loop_phase)
            acc_z -= g
            current_state[6] = acc_x
            current_state[7] = acc_y
            current_state[8] = acc_z
            current_state = self._apply_kinematic_constraints(current_state)
            Q = self._build_process_noise_matrix(MotionMode.LOOP, process_noise)
            process_noise_vec = np.random.multivariate_normal(np.zeros(self.state_dim), Q)
            current_state += process_noise_vec
            states[t] = current_state
            F = self._build_state_transition_matrix(MotionMode.CONSTANT_VELOCITY)
            F_matrices[t] = F
            Q_matrices[t] = Q
            H_matrices[t] = H
            for s in range(max_sensors):
                R_matrices[t, s] = R_sensors[s]
            true_pos = current_state[0:3]
            min_active = getattr(self.config, 'min_sensors', 1)
            num_active = np.random.randint(min_active, max_sensors + 1)
            active_sensors = np.random.choice(max_sensors, num_active, replace=False)
            for sensor_idx in active_sensors:
                if np.random.random() < sensor_reliabilities[sensor_idx]:
                    obs_noise = self._generate_observation_noise_per_sensor(sensor_idx, sensor_observation_noises[sensor_idx])
                    observations[t, sensor_idx] = true_pos + obs_noise
                    mask[t, sensor_idx] = True
        return (states, observations, mask, F_matrices, Q_matrices, H_matrices, R_matrices)

    def generate_zoom_climb(self, initial_state: np.ndarray, duration: float, process_noise: float, sensor_observation_noises: List[float], climb_angle: float=None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Generate zoom climb."""
        T = int(duration / self.dt)
        max_sensors = len(sensor_observation_noises)
        states = np.zeros((T, self.state_dim))
        observations = np.zeros((T, max_sensors, self.obs_dim))
        mask = np.zeros((T, max_sensors), dtype=bool)
        self._reset_noise_state()
        F_matrices = np.zeros((T, self.state_dim, self.state_dim))
        Q_matrices = np.zeros((T, self.state_dim, self.state_dim))
        H_matrices = np.zeros((T, self.obs_dim, self.state_dim))
        R_matrices = np.zeros((T, max_sensors, self.obs_dim, self.obs_dim))
        H = self._build_observation_matrix()
        R_sensors = [self._build_observation_noise_matrix(noise) for noise in sensor_observation_noises]
        sensor_reliability_range = getattr(self.config, 'sensor_reliability_range', [0.8, 1.0])
        sensor_reliabilities = [np.random.uniform(sensor_reliability_range[0], sensor_reliability_range[1]) for _ in range(max_sensors)]
        if climb_angle is None:
            climb_angle = np.random.uniform(60, 80)
        climb_angle_rad = np.deg2rad(climb_angle)
        g = self.gravity
        max_turn_accel = self.max_acceleration * 0.8
        current_state = initial_state.copy()
        for t in range(T):
            vel = current_state[3:6].copy()
            speed = np.linalg.norm(vel)
            if speed > 1e-06:
                horizontal_speed = speed * np.cos(climb_angle_rad)
                vertical_speed = speed * np.sin(climb_angle_rad)
                horizontal_dir = vel[0:2] / np.linalg.norm(vel[0:2])
                desired_vel = np.array([horizontal_speed * horizontal_dir[0], horizontal_speed * horizontal_dir[1], vertical_speed])
                required_acc = (desired_vel - vel) / self.dt
                required_acc_norm = np.linalg.norm(required_acc)
                if required_acc_norm > max_turn_accel:
                    required_acc = required_acc * max_turn_accel / required_acc_norm
                desired_acc = required_acc.copy()
                desired_acc[2] += g
                current_state[0:3] += desired_vel * self.dt
                current_state[3:6] = desired_vel
                current_state[6:9] = desired_acc
            else:
                current_state[0:3] += vel * self.dt
                current_state[6:9] = np.array([0, 0, g])
            current_state = self._apply_kinematic_constraints(current_state)
            Q = self._build_process_noise_matrix(MotionMode.ZOOM_CLIMB, process_noise)
            process_noise_vec = np.random.multivariate_normal(np.zeros(self.state_dim), Q)
            current_state += process_noise_vec
            states[t] = current_state
            F = self._build_state_transition_matrix(MotionMode.CONSTANT_VELOCITY)
            F_matrices[t] = F
            Q_matrices[t] = Q
            H_matrices[t] = H
            for s in range(max_sensors):
                R_matrices[t, s] = R_sensors[s]
            true_pos = current_state[0:3]
            min_active = getattr(self.config, 'min_sensors', 1)
            num_active = np.random.randint(min_active, max_sensors + 1)
            active_sensors = np.random.choice(max_sensors, num_active, replace=False)
            for sensor_idx in active_sensors:
                if np.random.random() < sensor_reliabilities[sensor_idx]:
                    obs_noise = self._generate_observation_noise_per_sensor(sensor_idx, sensor_observation_noises[sensor_idx])
                    observations[t, sensor_idx] = true_pos + obs_noise
                    mask[t, sensor_idx] = True
        return (states, observations, mask, F_matrices, Q_matrices, H_matrices, R_matrices)

    def generate_dive_attack(self, initial_state: np.ndarray, duration: float, process_noise: float, sensor_observation_noises: List[float], dive_angle: float=None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Generate dive attack."""
        T = int(duration / self.dt)
        max_sensors = len(sensor_observation_noises)
        states = np.zeros((T, self.state_dim))
        observations = np.zeros((T, max_sensors, self.obs_dim))
        mask = np.zeros((T, max_sensors), dtype=bool)
        self._reset_noise_state()
        F_matrices = np.zeros((T, self.state_dim, self.state_dim))
        Q_matrices = np.zeros((T, self.state_dim, self.state_dim))
        H_matrices = np.zeros((T, self.obs_dim, self.state_dim))
        R_matrices = np.zeros((T, max_sensors, self.obs_dim, self.obs_dim))
        H = self._build_observation_matrix()
        R_sensors = [self._build_observation_noise_matrix(noise) for noise in sensor_observation_noises]
        sensor_reliability_range = getattr(self.config, 'sensor_reliability_range', [0.8, 1.0])
        sensor_reliabilities = [np.random.uniform(sensor_reliability_range[0], sensor_reliability_range[1]) for _ in range(max_sensors)]
        if dive_angle is None:
            dive_angle = np.random.uniform(30, 60)
        dive_angle_rad = np.deg2rad(dive_angle)
        g = self.gravity
        max_turn_accel = self.max_acceleration * 0.8
        current_state = initial_state.copy()
        for t in range(T):
            vel = current_state[3:6].copy()
            speed = np.linalg.norm(vel)
            if speed > 1e-06:
                horizontal_speed = speed * np.cos(dive_angle_rad)
                vertical_speed = speed * np.sin(dive_angle_rad)
                horizontal_dir = vel[0:2] / np.linalg.norm(vel[0:2])
                desired_vel = np.array([horizontal_speed * horizontal_dir[0], horizontal_speed * horizontal_dir[1], -vertical_speed])
                required_acc = (desired_vel - vel) / self.dt
                required_acc_norm = np.linalg.norm(required_acc)
                if required_acc_norm > max_turn_accel:
                    required_acc = required_acc * max_turn_accel / required_acc_norm
                desired_acc = required_acc.copy()
                desired_acc[2] -= g
                current_state[0:3] += desired_vel * self.dt
                current_state[3:6] = desired_vel
                current_state[6:9] = desired_acc
            else:
                current_state[0:3] += vel * self.dt
                current_state[6:9] = np.array([0, 0, -g])
            current_state = self._apply_kinematic_constraints(current_state)
            Q = self._build_process_noise_matrix(MotionMode.DIVE_ATTACK, process_noise)
            process_noise_vec = np.random.multivariate_normal(np.zeros(self.state_dim), Q)
            current_state += process_noise_vec
            states[t] = current_state
            F = self._build_state_transition_matrix(MotionMode.CONSTANT_VELOCITY)
            F_matrices[t] = F
            Q_matrices[t] = Q
            H_matrices[t] = H
            for s in range(max_sensors):
                R_matrices[t, s] = R_sensors[s]
            true_pos = current_state[0:3]
            min_active = getattr(self.config, 'min_sensors', 1)
            num_active = np.random.randint(min_active, max_sensors + 1)
            active_sensors = np.random.choice(max_sensors, num_active, replace=False)
            for sensor_idx in active_sensors:
                if np.random.random() < sensor_reliabilities[sensor_idx]:
                    obs_noise = self._generate_observation_noise_per_sensor(sensor_idx, sensor_observation_noises[sensor_idx])
                    observations[t, sensor_idx] = true_pos + obs_noise
                    mask[t, sensor_idx] = True
        return (states, observations, mask, F_matrices, Q_matrices, H_matrices, R_matrices)

    def generate_sample(self, motion_type: str=None, process_noise: float=None, duration: float=None) -> TrajectorySample:
        """Generate sample."""
        if motion_type is None:
            motion_type = np.random.choice(self.config.motion_modes)
        if process_noise is None:
            process_noise = np.random.uniform(self.config.process_noise_range[0], self.config.process_noise_range[1])
        sensor_noise_ranges = getattr(self.config, 'sensor_observation_noise_ranges', [[0.5, 2.0]])
        max_sensors = len(sensor_noise_ranges)
        sensor_observation_noises = []
        for i in range(max_sensors):
            noise = np.random.uniform(sensor_noise_ranges[i][0], sensor_noise_ranges[i][1])
            sensor_observation_noises.append(noise)
        if duration is None:
            duration = self.config.sequence_length * self.dt
        initial_state = self._generate_initial_state(motion_type)
        if motion_type == 'constant_velocity':
            states, observations, mask, F_matrices, Q_matrices, H_matrices, R_matrices = self.generate_constant_velocity(initial_state, duration, process_noise, sensor_observation_noises)
        elif motion_type == 'constant_acceleration':
            acceleration = initial_state[6:9]
            states, observations, mask, F_matrices, Q_matrices, H_matrices, R_matrices = self.generate_constant_acceleration(initial_state, acceleration, duration, process_noise, sensor_observation_noises)
        elif motion_type == 'maneuvering':
            states, observations, mask, F_matrices, Q_matrices, H_matrices, R_matrices = self.generate_maneuvering(initial_state, duration, process_noise, sensor_observation_noises)
        elif motion_type == 'coordinated_turn':
            turn_rate = np.random.uniform(np.deg2rad(-30), np.deg2rad(30))
            states, observations, mask, F_matrices, Q_matrices, H_matrices, R_matrices = self.generate_coordinated_turn(initial_state, duration, process_noise, sensor_observation_noises, turn_rate)
        elif motion_type == 'weaving':
            frequency = np.random.uniform(0.2, 0.5)
            amplitude = np.random.uniform(0.3, 0.6)
            states, observations, mask, F_matrices, Q_matrices, H_matrices, R_matrices = self.generate_weaving(initial_state, duration, process_noise, sensor_observation_noises, frequency, amplitude)
        elif motion_type == 'vertical_maneuver':
            if np.random.random() < 0.5:
                angle = np.random.uniform(30, 80)
            else:
                angle = -np.random.uniform(30, 60)
            states, observations, mask, F_matrices, Q_matrices, H_matrices, R_matrices = self.generate_vertical_maneuver(initial_state, duration, process_noise, sensor_observation_noises, angle)
        elif motion_type == 'loop':
            loop_radius = np.random.uniform(500, 1000)
            states, observations, mask, F_matrices, Q_matrices, H_matrices, R_matrices = self.generate_loop(initial_state, duration, process_noise, sensor_observation_noises, loop_radius)
        elif motion_type == 'zoom_climb':
            climb_angle = np.random.uniform(60, 80)
            states, observations, mask, F_matrices, Q_matrices, H_matrices, R_matrices = self.generate_zoom_climb(initial_state, duration, process_noise, sensor_observation_noises, climb_angle)
        elif motion_type == 'dive_attack':
            dive_angle = np.random.uniform(30, 60)
            states, observations, mask, F_matrices, Q_matrices, H_matrices, R_matrices = self.generate_dive_attack(initial_state, duration, process_noise, sensor_observation_noises, dive_angle)
        else:
            raise ValueError(f'Unknown motion type: {motion_type}')
        sample = TrajectorySample(states=states, observations=observations, mask=mask, motion_type=motion_type, dt=self.dt, F_matrices=F_matrices, H_matrices=H_matrices, Q_matrices=Q_matrices, R_matrices=R_matrices)
        return sample

    def generate_dataset(self, num_samples: int, split: str='train') -> List[TrajectorySample]:
        """Generate dataset."""
        dataset = []
        logger.info(f'Generating {split} dataset with {num_samples} samples...')
        for i in range(num_samples):
            if i % 100 == 0:
                logger.info(f'  Progress: {i}/{num_samples}')
            sample = self.generate_sample()
            dataset.append(sample)
        logger.info(f'Generated {len(dataset)} samples for {split} dataset')
        return dataset

    def save_dataset(self, dataset: List[TrajectorySample], split: str='train'):
        """Save dataset."""
        base_dir = self.config.data_dir
        if hasattr(self.config, 'dataset_name'):
            data_dir = os.path.join(base_dir, self.config.dataset_name)
        else:
            data_dir = base_dir
        os.makedirs(data_dir, exist_ok=True)
        file_path = os.path.join(data_dir, f'{split}_dataset.pkl')
        with open(file_path, 'wb') as f:
            pickle.dump(dataset, f)
        logger.info(f'Dataset saved to {file_path}')

    def load_dataset(self, split: str='train') -> Optional[List[TrajectorySample]]:
        """Load dataset."""
        base_dir = self.config.data_dir
        if hasattr(self.config, 'dataset_name'):
            data_dir = os.path.join(base_dir, self.config.dataset_name)
        else:
            data_dir = base_dir
        file_path = os.path.join(data_dir, f'{split}_dataset.pkl')
        if not os.path.exists(file_path):
            return None
        with open(file_path, 'rb') as f:
            dataset = pickle.load(f)
        logger.info(f'Dataset loaded from {file_path}')
        return dataset

    def generate_all_datasets(self, force_regenerate: bool=False):
        """Generate all datasets."""
        if not force_regenerate:
            train_data = self.load_dataset('train')
            val_data = self.load_dataset('val')
            test_data = self.load_dataset('test')
            if train_data is not None and val_data is not None and (test_data is not None):
                logger.info('Datasets already exist. Skipping generation.')
                return (train_data, val_data, test_data)
        train_data = self.generate_dataset(self.config.train_samples, 'train')
        val_data = self.generate_dataset(self.config.val_samples, 'val')
        test_data = self.generate_dataset(self.config.test_samples, 'test')
        self.save_dataset(train_data, 'train')
        self.save_dataset(val_data, 'val')
        self.save_dataset(test_data, 'test')
        return (train_data, val_data, test_data)

def visualize_multiple_trajectories(samples: List[TrajectorySample], save_path: str=None):
    """Visualize multiple trajectories."""
    motion_types = ['constant_velocity', 'constant_acceleration', 'coordinated_turn', 'maneuvering', 'weaving', 'vertical_maneuver', 'loop', 'zoom_climb', 'dive_attack']
    fig, axes = plt.subplots(4, 3, figsize=(24, 20))
    fig.suptitle('Trajectory Samples - All Motion Types', fontsize=16)
    axes_flat = axes.flatten()
    for i, motion_type in enumerate(motion_types):
        type_samples = [s for s in samples if s.motion_type == motion_type]
        if not type_samples:
            logger.warning(f'No samples found for motion type: {motion_type}')
            continue
        trajectory_sample = type_samples[0]
        ax = axes_flat[i]
        is_multi_sensor = len(trajectory_sample.observations.shape) == 3
        ax.plot(trajectory_sample.states[:, 0], trajectory_sample.states[:, 1], 'b-', label='True trajectory', linewidth=2)
        if is_multi_sensor:
            num_sensors = trajectory_sample.observations.shape[1]
            colors = ['r', 'g', 'orange', 'purple', 'brown', 'pink']
            for s in range(min(num_sensors, 4)):
                if trajectory_sample.mask is not None:
                    valid_mask = trajectory_sample.mask[:, s]
                    ax.scatter(trajectory_sample.observations[valid_mask, s, 0], trajectory_sample.observations[valid_mask, s, 1], c=colors[s], s=10, alpha=0.6, label=f'Sensor {s}')
                else:
                    ax.scatter(trajectory_sample.observations[:, s, 0], trajectory_sample.observations[:, s, 1], c=colors[s], s=10, alpha=0.6, label=f'Sensor {s}')
        else:
            ax.plot(trajectory_sample.observations[:, 0], trajectory_sample.observations[:, 1], 'r.', label='Observations', alpha=0.6, markersize=3)
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_title(f"{motion_type.replace('_', ' ').title()}\nTime Steps: {len(trajectory_sample.states)}")
        ax.legend()
        ax.grid(True)
        ax.axis('equal')
    for i in range(len(motion_types), len(axes_flat)):
        axes_flat[i].axis('off')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f'Multiple trajectories visualization saved to {save_path}')
    return fig
if __name__ == '__main__':
    from training.config import default_config
    generator = TrajectoryGenerator(default_config.data)
    motion_types = ['constant_velocity', 'constant_acceleration', 'coordinated_turn', 'maneuvering', 'weaving', 'vertical_maneuver', 'loop', 'zoom_climb', 'dive_attack']
    all_samples = []
    logger.info('Generating trajectory samples for visualization...')
    for motion_type in motion_types:
        logger.info(f'  Generating {motion_type} sample...')
        trajectory_sample = generator.generate_sample(motion_type=motion_type)
        all_samples.append(trajectory_sample)
        logger.info(f'    Generated: {len(trajectory_sample.states)} time steps')
    visualize_multiple_trajectories(all_samples, 'all_trajectory_types.png')

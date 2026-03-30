import numpy as np

class BaselineKalmanFilter:
    """Standard Kalman Filter"""

    def __init__(self, state_dim=9, obs_dim=3, dt=0.02):
        self.state_dim = state_dim
        self.obs_dim = obs_dim
        self.dt = dt

        # Use constant acceleration model (can degrade to CV when acceleration is zero)
        self.F = self._create_constant_acceleration_matrix()

        # Fixed observation matrix
        self.H = np.zeros((obs_dim, state_dim))
        self.H[0:3, 0:3] = np.eye(3)

        # Initialize covariance matrices based on data generation parameters
        # Process noise: based on process_noise_range (0.01, 0.5), use moderate value
        self.Q = np.eye(state_dim) * 0.1
        # Observation noise: based on observation_noise_range (0.1, 3.0), use moderate value
        self.R = np.eye(obs_dim) * 0.5

    def _create_constant_acceleration_matrix(self):
        """Create state transition matrix for constant acceleration motion"""
        F = np.eye(self.state_dim)
        F[0:3, 3:6] = np.eye(3) * self.dt
        F[0:3, 6:9] = 0.5 * np.eye(3) * self.dt ** 2
        F[3:6, 6:9] = np.eye(3) * self.dt
        return F

    def filter(self, observations):
        """Kalman filtering"""
        T = observations.shape[0]
        states = np.zeros((T, self.state_dim))

        # Initial state
        state = np.zeros(self.state_dim)
        state[0:3] = observations[0]  # Initialize position with first observation
        state[3:6] = (observations[1] - observations[0]) / self.dt if T > 1 else np.zeros(3)  # Initial velocity
        state[6:9] = np.zeros(3)  # Initial acceleration

        P = np.eye(self.state_dim) * 1.0  # Initial covariance

        for t in range(T):
            # Prediction step
            state_pred = self.F @ state
            P_pred = self.F @ P @ self.F.T + self.Q

            # Update step
            obs = observations[t]
            innovation = obs - self.H @ state_pred
            S = self.H @ P_pred @ self.H.T + self.R

            # Kalman gain
            try:
                K = P_pred @ self.H.T @ np.linalg.inv(S)
            except np.linalg.LinAlgError:
                K = P_pred @ self.H.T @ np.linalg.pinv(S)

            # State update
            state = state_pred + K @ innovation
            P = (np.eye(self.state_dim) - K @ self.H) @ P_pred

            states[t] = state

        return states

    def filter_with_mask_single_sensor(self, observations, mask):
        """
        Kalman filtering with multi-sensor mask support (single sensor mode)
        Uses only the first valid sensor at each time step
        
        Args:
            observations: shape (T, num_sensors, 3) multi-sensor observations
            mask: shape (T, num_sensors) sensor validity mask (1=valid, 0=invalid)
        
        Returns:
            states: shape (T, state_dim) filtered states
        """
        T = observations.shape[0]
        num_sensors = observations.shape[1]
        states = np.zeros((T, self.state_dim))

        # Initial state - use first valid observation from first time step
        state = np.zeros(self.state_dim)
        init_obs = None
        for s in range(num_sensors):
            if mask[0, s] == 1:
                init_obs = observations[0, s, :]
                break
        
        if init_obs is None:
            init_obs = observations[0, 0, :]  # Fallback to first sensor
        
        state[0:3] = init_obs
        state[3:6] = np.zeros(3)  # Initial velocity
        state[6:9] = np.zeros(3)  # Initial acceleration

        P = np.eye(self.state_dim) * 1.0  # Initial covariance

        for t in range(T):
            # Prediction step (always execute)
            state_pred = self.F @ state
            P_pred = self.F @ P @ self.F.T + self.Q

            # Select best available sensor
            best_sensor_idx = -1
            for s in range(num_sensors):
                if mask[t, s] == 1:  # Sensor is valid
                    best_sensor_idx = s
                    break  # Use first valid sensor

            # Update step (only if valid sensor available)
            if best_sensor_idx >= 0:
                obs = observations[t, best_sensor_idx, :]
                innovation = obs - self.H @ state_pred
                S = self.H @ P_pred @ self.H.T + self.R

                # Kalman gain
                try:
                    K = P_pred @ self.H.T @ np.linalg.inv(S)
                except np.linalg.LinAlgError:
                    K = P_pred @ self.H.T @ np.linalg.pinv(S)

                # State update
                state = state_pred + K @ innovation
                P = (np.eye(self.state_dim) - K @ self.H) @ P_pred
            else:
                # No valid sensor, use prediction only
                state = state_pred
                P = P_pred

            states[t] = state

        return states

    def filter_with_mask_sequential(self, observations, mask):
        """
        Kalman filtering with multi-sensor mask support (sequential update mode)
        Sequentially updates with all valid sensors at each time step
        
        Args:
            observations: shape (T, num_sensors, 3) multi-sensor observations
            mask: shape (T, num_sensors) sensor validity mask (1=valid, 0=invalid)
        
        Returns:
            states: shape (T, state_dim) filtered states
        """
        T = observations.shape[0]
        num_sensors = observations.shape[1]
        states = np.zeros((T, self.state_dim))

        # Initial state - use first valid observation from first time step
        state = np.zeros(self.state_dim)
        init_obs = None
        for s in range(num_sensors):
            if mask[0, s] == 1:
                init_obs = observations[0, s, :]
                break
        
        if init_obs is None:
            init_obs = observations[0, 0, :]  # Fallback to first sensor
        
        state[0:3] = init_obs
        state[3:6] = np.zeros(3)  # Initial velocity
        state[6:9] = np.zeros(3)  # Initial acceleration

        P = np.eye(self.state_dim) * 1.0  # Initial covariance

        for t in range(T):
            # Prediction step (execute once per time step)
            state_pred = self.F @ state
            P_pred = self.F @ P @ self.F.T + self.Q

            # Sequential update with all valid sensors
            current_state = state_pred
            current_P = P_pred
            
            for s in range(num_sensors):
                if mask[t, s] == 1:  # Sensor is valid
                    obs = observations[t, s, :]
                    innovation = obs - self.H @ current_state
                    S = self.H @ current_P @ self.H.T + self.R

                    # Kalman gain
                    try:
                        K = current_P @ self.H.T @ np.linalg.inv(S)
                    except np.linalg.LinAlgError:
                        K = current_P @ self.H.T @ np.linalg.pinv(S)

                    # Update state and covariance
                    current_state = current_state + K @ innovation
                    current_P = (np.eye(self.state_dim) - K @ self.H) @ current_P

            # Save final state after all updates
            state = current_state
            P = current_P
            states[t] = state

        return states

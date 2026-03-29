import numpy as np

class PID:
    def __init__(self, kp, ki, kd, target):
        """
        [Short Description]: Task-agnostic PID controller for scalar or vector targets.
        Args:
            kp (float | np.ndarray): Proportional gain(s).
            ki (float | np.ndarray): Integral gain(s).
            kd (float | np.ndarray): Derivative gain(s).
            target (float | np.ndarray): Desired setpoint.
        Returns:
            None
        Notes:
            Supports scalar or numpy-vector targets. Includes simple anti-windup by clipping the integral term.
        """
        self.kp = np.array(kp, dtype=np.float64)
        self.ki = np.array(ki, dtype=np.float64)
        self.kd = np.array(kd, dtype=np.float64)
        self.target = np.array(target, dtype=np.float64)

        # Error state
        self._prev_error = None
        self._integral = np.zeros_like(self.target, dtype=np.float64)
        self._last_error = np.zeros_like(self.target, dtype=np.float64)

        # Anti-windup: bound integral contribution to a reasonable range
        self._integral_limit = 1.0

    def reset(self, target=None):
        """
        [Short Description]: Reset controller history (integral + derivative memory).
        Args:
            target (float | np.ndarray | None): If provided, replaces the setpoint.
        Returns:
            None
        Notes:
            Clears integral and derivative memory; optional target update.
        """
        if target is not None:
            self.target = np.array(target, dtype=np.float64)
            # Keep shapes consistent
            self._integral = np.zeros_like(self.target, dtype=np.float64)
            self._last_error = np.zeros_like(self.target, dtype=np.float64)
        self._prev_error = None
        self._integral[...] = 0.0
        self._last_error[...] = 0.0

    def get_error(self):
        """
        [Short Description]: Return the magnitude of the most recent error.
        Args:
            None
        Returns:
            float: norm of last error (or 0 if never updated)
        Notes:
            None
        """
        return float(np.linalg.norm(self._last_error))

    def update(self, current_pos, dt):
        """
        [Short Description]: Compute PID control signal from current state.
        Args:
            current_pos (float | np.ndarray): Current measurement.
            dt (float): Timestep (seconds). Must be > 0.
        Returns:
            np.ndarray: Control output (same shape as target).
        Notes:
            Uses dt=1e-3 if dt is None or <= 0 to avoid NaNs.
        """
        x = np.array(current_pos, dtype=np.float64)

        # Safety: handle dt=0 or negative (shouldn't happen, but prevents NaNs)
        if dt is None or dt <= 1e-8:
            dt = 1e-3

        error = self.target - x
        self._last_error = error

        # Integral term with simple anti-windup
        self._integral = self._integral + error * dt
        self._integral = np.clip(self._integral, -self._integral_limit, self._integral_limit)

        # Derivative term
        if self._prev_error is None:
            d_error = np.zeros_like(error)
        else:
            d_error = (error - self._prev_error) / dt

        self._prev_error = error

        # formula
        u = self.kp * error + self.ki * self._integral + self.kd * d_error
        return u

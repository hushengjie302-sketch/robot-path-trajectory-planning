"""Course environment, with reproducible maps and two views in one figure.

Interface and random draw order follow sli-zju/Intelligent_Mobile_Robotics_Project
(df1f00b). Units: m. Cylinder rows are [cx, cy, height, physical radius].
"""
import numpy as np


class FlightEnvironment:
    def __init__(self, obs_num, seed=None):
        self.env_width, self.env_length, self.env_height = self.space_size = (20., 20., 5.)
        self._obs_num = obs_num
        self.rng = np.random if seed is None else np.random.RandomState(seed)
        self.cylinders = self.generate_random_cylinders(self.space_size, obs_num,
                                                         0.1, 0.3, 5., 5.)

    def generate_random_cylinders(self, space_size, N, min_radius, max_radius,
                                  min_height, max_height, max_tries=100000):
        if N < 0:
            raise ValueError("Cylinder count must be non-negative.")
        X, Y, Z = space_size
        result = np.empty((N, 4))
        n = 0
        for _ in range(max_tries):
            if n == N:
                break
            r = self.rng.uniform(min_radius, max_radius)
            h = self.rng.uniform(min_height, min(max_height, Z))
            x = self.rng.uniform(r, X-r)
            y = self.rng.uniform(r, Y-r)
            prev = result[:n]
            if np.all(np.hypot(prev[:, 0]-x, prev[:, 1]-y) >= prev[:, 3]+r):
                result[n] = (x, y, h, r)
                n += 1
        if n < N:
            raise RuntimeError("Could not place all cylinders without overlap.")
        return result

    def is_outside(self, point):
        p = np.asarray(point)
        return not np.all((0 <= p) & (p <= self.space_size))

    def is_collide(self, point, epsilon=0.2):
        x, y, z = point
        cx, cy, h, r = self.cylinders.T
        return bool(np.any((0 <= z) & (z <= h) & (np.hypot(cx-x, cy-y) <= r+epsilon)))

    def plot_cylinders(self, path=None, trajectory=None, epsilon=0.2, show=True):
        """Draw the 3-D result and the XY safety margins, sharing a single window."""
        from plots import spatial_figure
        import matplotlib.pyplot as plt
        fig = spatial_figure(self, path, trajectory, epsilon)
        if show:
            plt.show()
        return fig

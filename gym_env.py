"""
gym_env.py — one RL decision = one effector choosing one target.

Whenever an effector can fire and has drones in range, the agent picks one
of exactly those drones (invalid drones are masked out). There is no
rule-based fallback: every shot in an episode is the agent's own choice.
"""
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from environment import Environment


def observe(env, effector):
    """
    Simulation state, plus which effector is deciding (one-hot) and which
    drones it can reach (0/1 per drone).
    """
    deciding = np.zeros(len(env.effectors), dtype=np.float32)
    deciding[effector.id] = 1.0
    return np.concatenate(
        [env.get_state(), deciding, action_mask(env, effector).astype(np.float32)])


def action_mask(env, effector):
    """True for every drone this effector may shoot at."""
    return np.array([d.alive and effector.in_range(d) for d in env.drones])


class DroneSwarmEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, num_effectors=3, max_steps=300):
        super().__init__()
        self.num_effectors = num_effectors
        self.max_steps     = max_steps       # limit in simulation time steps

        # Build temp env to get sizes
        _tmp = Environment(num_effectors=num_effectors)
        self._num_drones = _tmp.num_drones
        obs_size         = _tmp.state_size() + num_effectors + self._num_drones

        self.observation_space = spaces.Box(
            low=-200.0, high=200.0,
            shape=(obs_size,), dtype=np.float32,
        )
        self.action_space = spaces.Discrete(self._num_drones)

        self.env      = None
        self._pending = None     # effector waiting for a decision
        self._queue   = []       # effectors still to be asked this time step

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            np.random.seed(seed)             # the simulation uses NumPy's RNG
        self.env      = Environment(num_effectors=self.num_effectors)
        self._pending = None
        self._queue   = []
        self._next_decision()
        return self._observation(), {}

    def step(self, action):
        if self._pending is None:
            raise RuntimeError("Episode is over; call reset().")
        mask = action_mask(self.env, self._pending)
        if not mask[int(action)]:
            raise ValueError(f"Drone {int(action)} is not a valid target.")

        prev_damage = self.env.damage
        prev_hits   = self.env.hits

        self.env.fire(self._pending, self.env.drones[int(action)])
        self._next_decision()

        # Reward:
        #   -10 each drone that reaches target
        #   +5  each successful interception
        reward  = -10.0 * (self.env.damage - prev_damage)
        reward +=   5.0 * (self.env.hits - prev_hits)

        terminated = self.env.is_done()
        truncated  = not terminated and self._pending is None

        return (self._observation(), reward, terminated, truncated,
                self.env.get_info())

    def action_masks(self):
        """Read by MaskablePPO before every decision."""
        if self._pending is None:            # episode over: nothing to mask
            return np.ones(self._num_drones, dtype=bool)
        return action_mask(self.env, self._pending)

    def _next_decision(self):
        """Run the simulation until an effector has something to shoot at."""
        while True:
            while self._queue:
                eff = self._queue.pop(0)
                if eff.can_fire() and self.env.targets_in_range(eff):
                    self._pending = eff
                    return
            if self.env.is_done() or self.env.time_step >= self.max_steps:
                self._pending = None
                return
            self.env.advance()
            self._queue = list(self.env.effectors)

    def _observation(self):
        eff = self._pending or self.env.effectors[0]
        return observe(self.env, eff)

    def render(self):
        info = self.env.get_info()
        print(f"Step {info['time_step']:4d} | Alive: {info['alive_drones']:3d} | "
              f"Damage: {info['damage']} | Accuracy: {info['accuracy_pct']}%")

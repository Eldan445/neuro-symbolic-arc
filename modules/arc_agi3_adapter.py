# modules/arc_agi3_adapter.py

import numpy as np

try:
    import arc_agi
    from arcengine import GameAction, GameState
    ARC_AVAILABLE = True
except ImportError:
    ARC_AVAILABLE = False
    GameAction = None
    GameState = None


class ARCAGI3Adapter:
    """
    Environment-agnostic adapter bridging the Neuro-Symbolic Agent
    with the official ARC-AGI-3 EnvironmentWrapper.
    Supports both standalone runs and multi-game evaluation on a shared Arcade scorecard.
    """

    def __init__(self, game_id="ls20", render_mode=None, scorecard_id=None, arcade=None):
        if not ARC_AVAILABLE:
            raise ImportError(
                "The 'arc-agi' toolkit is not installed. Run: python -m pip install arc-agi"
            )
        self.arcade = arcade if arcade is not None else arc_agi.Arcade()
        self.env = self.arcade.make(
            game_id,
            scorecard_id=scorecard_id,
            render_mode=render_mode,
        )
        if self.env is None:
            raise RuntimeError(f"Failed to initialize ARC-AGI-3 game: {game_id}")

        self.current_task = game_id
        self.grid = None
        self.width = 64
        self.height = 64
        self.last_obs = None
        self._sync_observation(self.env.observation_space)

    def _sync_observation(self, obs):
        """Extracts the settled 2D grid frame from FrameDataRaw."""
        self.last_obs = obs
        if obs is not None and getattr(obs, "frame", None):
            settled = np.array(obs.frame[-1], dtype=int)
            self.grid = settled
            self.height, self.width = settled.shape

    def reset(self, task_key=None):
        """Resets the active environment via EnvironmentWrapper.reset()."""
        obs = self.env.reset()
        self._sync_observation(obs)
        return self.grid

    def get_available_actions(self):
        """Returns dynamic legal actions from env.action_space."""
        return [
            {
                "name": action.name,
                "action_obj": action,
                "is_complex": action.is_complex(),
            }
            for action in self.env.action_space
        ]

    def step(self, action_name, x=None, y=None, reasoning_text=""):
        """
        Executes a validated GameAction in ARC-AGI-3 and returns:
        (done: bool, status_message: str, frame_delta_count: int)
        """
        action_map = {a.name: a for a in self.env.action_space}
        if action_name not in action_map:
            return False, f"Blocked invalid action '{action_name}' (not in action_space).", 0

        action_obj = action_map[action_name]
        action_data = None
        if action_obj.is_complex():
            cx = int(np.clip(x if x is not None else self.width // 2, 0, self.width - 1))
            cy = int(np.clip(y if y is not None else self.height // 2, 0, self.height - 1))
            action_data = {"x": cx, "y": cy}

        prev_grid = self.grid.copy() if self.grid is not None else None
        obs = self.env.step(
            action_obj,
            data=action_data,
            reasoning={"thought": reasoning_text[:300]},
        )
        self._sync_observation(obs)

        changed_cells = 0
        if prev_grid is not None and self.grid is not None and prev_grid.shape == self.grid.shape:
            changed_cells = int(np.sum(prev_grid != self.grid))

        state = getattr(obs, "state", None) if obs else None
        done = bool(state == GameState.WIN)
        state_name = state.name if state else "RUNNING"
        levels = getattr(obs, "levels_completed", 0)

        if state == GameState.GAME_OVER:
            self.reset()
            state_name = "GAME_OVER (Auto-Reset)"

        action_label = (
            f"{action_name}@({action_data['x']},{action_data['y']})"
            if action_data
            else action_name
        )
        msg = (
            f"ARC-AGI-3 [{state_name}] | Levels: {levels} | "
            f"Action: {action_label} | Changed cells: {changed_cells}"
        )
        return done, msg, changed_cells
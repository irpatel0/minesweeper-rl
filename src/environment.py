import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .game import Minesweeper


class MinesweeperEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(self, rows=9, cols=9, num_mines=10, render_mode=None):
        super().__init__()
        if render_mode not in (None, "human"):
            raise ValueError(f"Unsupported render mode: {render_mode}")
        self.game = Minesweeper(rows, cols, num_mines)
        self.action_space = spaces.Discrete(rows * cols)
        self.observation_space = spaces.Box(-1, 8, shape=(rows, cols), dtype=np.int8)
        self.render_mode = render_mode
        self.renderer = None
        self.reason = None
        self.num_invalids = 0

    def info(self):
        return {
            "is_success": self.game.won,
            "tiles_remaining": self.game.num_tiles_left,
            "invalid_moves": self.num_invalids,
            "termination_reason": self.reason,
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.game.reset(self.np_random)
        self.num_invalids = 0
        self.reason = None
        self.render()
        return self.game.player_board.copy(), self.info()

    def action_masks(self):
        return self.game.player_board.ravel() == -1

    def step(self, action):
        if self.reason is not None:
            raise RuntimeError("Reset the environment after termination")
        game = self.game
        if not self.action_space.contains(action):
            raise ValueError("Action outside the board")
        row, col = divmod(int(action), game.cols)

        reward = 0.0

        if not game.make_move(row, col):
            self.num_invalids += 1
            reward = -3.0
            if self.num_invalids >= 6:
                reward, self.reason = -10.0, "invalid_limit"
        elif game.lost:
            reward, self.reason = -20.0, "mine"
        elif game.won:
            reward, self.reason = 20.0, "win"

        self.render()
        return game.player_board.copy(), reward, self.reason is not None, False, self.info()

    def render(self):
        if self.render_mode is None:
            return
        if self.renderer is None:
            from .renderer import Renderer

            self.renderer = Renderer(self.game)
        self.renderer.draw(self.reason)

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

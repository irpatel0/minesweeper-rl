import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .game import Minesweeper


class MinesweeperEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(self, rows=9, cols=9, num_mines=10, render_mode=None, *, two_channel=True):
        super().__init__()
        if render_mode not in (None, "human"):
            raise ValueError(f"Unsupported render mode: {render_mode}")
        self.game = Minesweeper(rows, cols, num_mines)
        self.total_safe_tiles = rows * cols - num_mines
        self.action_space = spaces.Discrete(rows * cols)
        self.two_channel = two_channel
        if two_channel:
            self.observation_space = spaces.Box(0, 1, shape=(2, rows, cols), dtype=np.float32)
        else:
            self.observation_space = spaces.Box(-1, 8, shape=(rows, cols), dtype=np.int8)
        self.render_mode = render_mode
        self.renderer = None
        self.reason = None
        self.num_invalids = 0

    def observation(self):
        board = self.game.player_board
        if not self.two_channel:
            return board.copy()
        # Hidden tiles and revealed zeros have the same clue but different visibility.
        obs = np.empty(self.observation_space.shape, dtype=np.float32)
        obs[0] = board == -1
        np.maximum(board, 0, out=obs[1])
        obs[1] /= 8
        return obs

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
        return self.observation(), self.info()

    def action_masks(self):
        return self.game.player_board.ravel() == -1

    def step(self, action):
        if self.reason is not None:
            raise RuntimeError("Reset the environment after termination")
        game = self.game
        if not self.action_space.contains(action):
            raise ValueError("Action outside the board")
        row, col = divmod(int(action), game.cols)

        first_move = game.first_move
        tiles_before = game.num_tiles_left

        if not game.make_move(row, col):
            self.num_invalids += 1
            reward = -3.0
            if self.num_invalids >= 6:
                reward, self.reason = -10.0, "invalid_limit"
        elif game.lost:
            reward, self.reason = -20.0, "mine"
        elif game.won:
            reward, self.reason = 20.0, "win"
        elif first_move:
            reward = 0.0
        else:
            tiles_revealed = tiles_before - game.num_tiles_left
            survival_reward = 10.0 / self.total_safe_tiles
            progress_reward = 10.0 * tiles_revealed / self.total_safe_tiles
            reward = survival_reward + progress_reward

        self.render()
        return self.observation(), reward, self.reason is not None, False, self.info()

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

"""PPO training statistics and deterministic checkpoint selection."""

from collections import deque

from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import TensorBoardOutputFormat

from scripts.evaluate import evaluate


class GameMetrics:
    """Track terminal results across all parallel environments."""

    def __init__(self, safe_tiles):
        self.safe_tiles = safe_tiles
        self.games = deque(maxlen=100)
        self.pending = 0

    def update(self, dones, infos):
        for done, info in zip(dones, infos):
            if done:
                self.games.append((info["tiles_remaining"], info["termination_reason"]))
                self.pending += 1

    def write(self, writer, step):
        if not self.pending:
            return
        tiles, reasons = zip(*self.games)
        remaining = sum(tiles) / len(tiles)
        writer.add_scalar("game/mean_tiles_remaining_100", remaining, step)
        writer.add_scalar("game/mean_completion_100", 1 - remaining / self.safe_tiles, step)
        for reason in ("win", "mine", "invalid_limit"):
            writer.add_scalar(f"game/{reason}_rate_100", reasons.count(reason) / len(reasons), step)
        self.pending = 0


class GameCallback(BaseCallback):
    def __init__(self, safe_tiles):
        super().__init__()
        self.metrics = GameMetrics(safe_tiles)

    def _on_training_start(self):
        self.writer = next(output.writer for output in self.logger.output_formats
                           if isinstance(output, TensorBoardOutputFormat))

    def _on_step(self):
        self.metrics.update(self.locals["dones"], self.locals["infos"])
        if self.metrics.pending >= 10:
            self.metrics.write(self.writer, self.num_timesteps)
        return True

    def _on_training_end(self):
        self.metrics.write(self.writer, self.num_timesteps)
        self.writer.flush()


class ValidationCallback(BaseCallback):
    def __init__(self, env, output, frequency, episodes, seed):
        super().__init__()
        self.env = env
        self.output = output
        self.frequency = frequency
        self.episodes = episodes
        self.seed = seed
        self.best_score = None

    def _on_training_start(self):
        self.next_validation = self.model.num_timesteps + self.frequency
        self.writer = next(output.writer for output in self.logger.output_formats
                           if isinstance(output, TensorBoardOutputFormat))

    def _on_step(self):
        # Count transitions across all environments, including when resuming.
        if self.num_timesteps >= self.next_validation:
            if self.num_timesteps < self.model._total_timesteps:
                self._validate()
            self.next_validation += self.frequency
        return True

    def _on_training_end(self):
        # PPO updates the policy after collecting the last rollout.
        self._validate()

    def _validate(self):
        result = evaluate(self.env, lambda obs: self.model.predict(obs, deterministic=True)[0],
                          self.episodes, self.seed)
        metrics = {
            "win_rate": result["win_pct"] / 100,
            "mine_rate": result["mine_loss_pct"] / 100,
            "invalid_limit_rate": result["invalid_limit_pct"] / 100,
            "mean_completion": result["mean_completion_pct"] / 100,
            "mean_tiles_remaining": result["mean_tiles_remaining"],
            "mean_reward": result["mean_reward"],
            "mean_episode_length": result["mean_steps"],
        }
        for name, value in metrics.items():
            self.writer.add_scalar(f"validation/{name}", value, self.num_timesteps)
        self.writer.flush()

        score = (metrics["win_rate"], metrics["mean_completion"])
        improved = self.best_score is None or score > self.best_score
        if improved:
            self.model.save(self.output / "best.zip")
            self.best_score = score
        print(f"Validation at {self.num_timesteps:,} steps | wins {score[0]:.2%} | "
              f"completion {score[1]:.2%}" + (" | saved best.zip" if improved else ""))

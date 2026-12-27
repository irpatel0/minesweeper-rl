"""Train PPO or continue a trusted checkpoint. Run from the repository root."""

import argparse
import sys
from collections import deque
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from src.environment import MinesweeperEnv
from src.game import DIFFICULTIES


class GameMetrics:
    """Track terminal results across all parallel environments."""

    def __init__(self):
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
        writer.add_scalar("game/mean_tiles_remaining_100", sum(tiles) / len(tiles), step)
        for reason in ("win", "mine", "invalid_limit"):
            writer.add_scalar(f"game/{reason}_rate_100", reasons.count(reason) / len(reasons), step)
        self.pending = 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--difficulty", choices=DIFFICULTIES, default="testing")
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--n-envs", type=int, default=16)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=55)
    parser.add_argument("--resume", type=Path, help="Trusted PPO checkpoint (.zip)")
    parser.add_argument("--save-freq", type=int, default=100_000,
                        help="Steps between checkpoints, rounded up to a vector step")
    args = parser.parse_args()
    if min(args.n_envs, args.timesteps, args.save_freq) < 1:
        parser.error("n-envs, timesteps and save-freq must be positive")
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    if args.resume and not args.resume.is_file():
        parser.error(f"Checkpoint does not exist: {args.resume}")

    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.logger import TensorBoardOutputFormat

    class GameCallback(BaseCallback):
        def _on_training_start(self):
            self.metrics = GameMetrics()
            self.writer = next(output.writer for output in self.logger.output_formats
                               if isinstance(output, TensorBoardOutputFormat))

        def _on_step(self):
            self.metrics.update(self.locals["dones"], self.locals["infos"])
            # Write directly so PPO's rollout logging doesn't discard intermediate points.
            if self.metrics.pending >= 10:
                self.metrics.write(self.writer, self.num_timesteps)
            return True

        def _on_training_end(self):
            self.metrics.write(self.writer, self.num_timesteps)
            self.writer.flush()

    run = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = ROOT / "models" / "runs" / args.difficulty / run
    logs = ROOT / "logs" / args.difficulty / run
    dimensions = DIFFICULTIES[args.difficulty]
    env = make_vec_env(lambda: MinesweeperEnv(*dimensions), n_envs=args.n_envs, seed=args.seed)
    try:
        options = dict(env=env, device=args.device, seed=args.seed,
                       tensorboard_log=str(logs), verbose=1)
        if args.resume:
            model = PPO.load(args.resume, **options)
        else:
            model = PPO("MlpPolicy", **options)
        output.mkdir(parents=True, exist_ok=False)
        checkpoint = CheckpointCallback(
            save_freq=(args.save_freq + args.n_envs - 1) // args.n_envs,
            save_path=str(output),
            name_prefix="ppo",
        )
        model.learn(total_timesteps=args.timesteps, callback=[checkpoint, GameCallback()],
                    reset_num_timesteps=args.resume is None, tb_log_name="PPO")
        model.save(output / "final.zip")
        print(f"Saved {output / 'final.zip'}")
    finally:
        env.close()


if __name__ == "__main__":
    main()

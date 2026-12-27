"""Train MaskablePPO or continue a trusted discrete MaskablePPO checkpoint."""

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate import FINAL_EPISODES, FINAL_SEED, evaluate, masked_policy, print_results
from src.environment import MinesweeperEnv
from src.game import DIFFICULTIES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--difficulty", choices=DIFFICULTIES, default="very_easy")
    parser.add_argument("--architecture", choices=["cnn", "mlp"], default="cnn",
                        help="Spatial CNN (default) or original integer-board MLP")
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--n-envs", type=int, default=16)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=55)
    parser.add_argument("--validation-freq", type=int, default=50_000, help="Training transitions between validations")
    parser.add_argument("--validation-episodes", type=int, default=500)
    parser.add_argument("--validation-seed", type=int, default=100_000)
    parser.add_argument("--final-episodes", type=int, default=FINAL_EPISODES)
    parser.add_argument("--final-seed", type=int, default=FINAL_SEED)
    parser.add_argument("--resume", type=Path, help="Trusted MaskablePPO checkpoint (.zip)")
    parser.add_argument("--save-freq", type=int, default=100_000,
                        help="Steps between checkpoints, rounded up to a vector step")
    args = parser.parse_args()
    if min(args.n_envs, args.timesteps, args.save_freq) < 1:
        parser.error("n-envs, timesteps and save-freq must be positive")
    if min(args.validation_freq, args.validation_episodes, args.final_episodes) < 1:
        parser.error("Validation frequency and episode counts must be positive")
    if min(args.seed, args.validation_seed, args.final_seed) < 0:
        parser.error("Seeds must be nonnegative")
    if (args.validation_seed < args.final_seed + args.final_episodes and
            args.final_seed < args.validation_seed + args.validation_episodes):
        parser.error("Validation and final evaluation seed ranges must be disjoint")
    if args.resume and not args.resume.is_file():
        parser.error(f"Checkpoint does not exist: {args.resume}")

    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.env_util import make_vec_env
    from src.callbacks import GameCallback, ValidationCallback
    from src.policy import MinesweeperCNN

    cnn = args.architecture == "cnn"
    prefix = "maskable_ppo_cnn" if cnn else "maskable_ppo"
    run = datetime.now().strftime(f"{prefix}-%Y%m%d-%H%M%S-%f")
    output = ROOT / "models" / "runs" / args.difficulty / run
    logs = ROOT / "logs" / args.difficulty / run
    dimensions = DIFFICULTIES[args.difficulty]
    def make_env():
        return MinesweeperEnv(*dimensions, two_channel=cnn)

    validation_env = make_env()
    env = make_vec_env(make_env, n_envs=args.n_envs, seed=args.seed)
    try:
        options = dict(env=env, device=args.device, seed=args.seed,
                       tensorboard_log=str(logs), verbose=1)
        if args.resume:
            model = MaskablePPO.load(args.resume, **options)
        else:
            model = MaskablePPO(MinesweeperCNN if cnn else "MlpPolicy", **options)
        output.mkdir(parents=True, exist_ok=False)
        checkpoint = CheckpointCallback(
            save_freq=(args.save_freq + args.n_envs - 1) // args.n_envs,
            save_path=str(output),
            name_prefix=prefix,
        )
        validation = ValidationCallback(validation_env, output, args.validation_freq,
                                        args.validation_episodes, args.validation_seed)
        rows, cols, mines = dimensions
        callbacks = [checkpoint, GameCallback(rows * cols - mines), validation]
        model.learn(total_timesteps=args.timesteps, callback=callbacks,
                    reset_num_timesteps=args.resume is None,
                    tb_log_name="MaskablePPO_CNN" if cnn else "MaskablePPO")
        model.save(output / "final.zip")
        print(f"Saved {output / 'final.zip'}")
        best = MaskablePPO.load(output / "best.zip", device=args.device)
        print(f"Held-out evaluation of {output / 'best.zip'}")
        print_results(evaluate(validation_env, masked_policy(best, validation_env),
                               args.final_episodes, args.final_seed))
    finally:
        validation_env.close()
        env.close()


if __name__ == "__main__":
    main()

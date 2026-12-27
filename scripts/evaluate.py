"""Evaluate MaskablePPO, legacy coordinate PPO, or random baselines."""

import argparse
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from src import WindowClosed
from src.environment import MinesweeperEnv
from src.game import DIFFICULTIES


MODELS = ROOT / "models"
FINAL_EPISODES = 10_000
FINAL_SEED = 200_000
CHECKPOINTS = {
    "very_easy": MODELS / "Very_Easy" / "VeryEasy-BestModel.zip",
    "easy": MODELS / "Easy" / "Easy-BestModel.zip",
    "intermediate": MODELS / "Intermediate" / "Intermediate-BestModel.zip",
}


def masked_policy(model, env):
    def predict(obs):
        action, _ = model.predict(obs, deterministic=True, action_masks=env.action_masks())
        return int(action)

    return predict


def make_policy(args, env):
    if args.policy == "maskable-ppo":
        from sb3_contrib import MaskablePPO

        model = MaskablePPO.load(args.model, device=args.device)
        if model.action_space != env.action_space:
            raise ValueError("Checkpoint action space does not match this board")
        if model.observation_space.shape == env.game.player_board.shape and env.two_channel:
            # An explicit pre-CNN checkpoint can still be evaluated without extra flags.
            predict = masked_policy(model, env)
            return lambda obs: predict(env.game.player_board)
        if model.observation_space != env.observation_space:
            raise ValueError("Checkpoint observation space does not match this board or architecture")
        return masked_policy(model, env)
    if args.policy == "ppo":
        from stable_baselines3 import PPO

        # Preserve the original unmasked baseline for comparisons.
        model = PPO.load(args.model, device=args.device)
        if model.observation_space != env.observation_space or not np.array_equal(
            getattr(model.action_space, "nvec", None), env.observation_space.shape
        ):
            raise ValueError("Expected a coordinate PPO checkpoint for this board size")

        def legacy_policy(obs):
            row, col = model.predict(obs, deterministic=True)[0]
            return int(row * env.game.cols + col)

        return legacy_policy
    if args.policy == "random":
        env.action_space.seed(args.seed)
        return lambda obs: env.action_space.sample()

    rng = np.random.default_rng(args.seed)

    def random_valid(obs):
        return int(rng.choice(np.flatnonzero(env.action_masks())))

    return random_valid


def evaluate(env, policy, episodes, seed, fps=3):
    clock = None
    if env.render_mode == "human":
        import pygame

        clock = pygame.time.Clock()
    safe_tiles = env.game.rows * env.game.cols - env.game.num_mines
    outcomes = {"win": 0, "mine": 0, "invalid_limit": 0}
    steps = invalids = remaining = 0
    total_reward = 0.0
    start = perf_counter()
    for episode in range(episodes):
        obs, _ = env.reset(seed=seed + episode)
        if clock is not None:
            clock.tick(fps)
        while True:
            obs, reward, terminated, truncated, info = env.step(policy(obs))
            if clock is not None:
                clock.tick(fps)
            steps += 1
            total_reward += reward
            if terminated or truncated:
                break
        outcomes[info["termination_reason"]] += 1
        remaining += info["tiles_remaining"]
        invalids += info["invalid_moves"]
    elapsed = perf_counter() - start
    return {
        "episodes": episodes,
        "seed": seed,
        "win_pct": 100 * outcomes["win"] / episodes,
        "mine_loss_pct": 100 * outcomes["mine"] / episodes,
        "invalid_limit_pct": 100 * outcomes["invalid_limit"] / episodes,
        "mean_reward": total_reward / episodes,
        "mean_tiles_remaining": remaining / episodes,
        "mean_completion_pct": 100 * (1 - remaining / (episodes * safe_tiles)),
        "mean_steps": steps / episodes,
        "mean_invalid_moves": invalids / episodes,
        "episodes_per_second": episodes / elapsed,
    }


def print_results(result):
    for name, value in result.items():
        print(f"{name}: {value:.4f}" if isinstance(value, float) else f"{name}: {value}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--difficulty", choices=DIFFICULTIES, default="easy")
    parser.add_argument("--architecture", choices=["cnn", "mlp"], default="cnn",
                        help="Select the latest masked CNN or MLP run")
    parser.add_argument("--policy", choices=["maskable-ppo", "ppo", "random", "random-valid"],
                        default="maskable-ppo", help="Use ppo for legacy coordinate checkpoints")
    parser.add_argument("--model", type=Path, help="Override the default trusted checkpoint")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=FINAL_SEED, help="First episode seed")
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--fps", type=int, default=3, help="Playback speed")
    parser.add_argument("--render", action="store_true", help="Watch the agent play")
    args = parser.parse_args()
    if args.episodes is None:
        args.episodes = 1 if args.render else FINAL_EPISODES
    if args.episodes < 1 or args.fps < 1 or args.seed < 0:
        parser.error("Use positive episodes and fps, and a nonnegative seed")
    if args.policy in ("maskable-ppo", "ppo"):
        if args.model is None:
            if args.policy == "ppo":
                args.model = CHECKPOINTS.get(args.difficulty)
            else:
                runs = MODELS / "runs" / args.difficulty
                prefix = "maskable_ppo_cnn" if args.architecture == "cnn" else "maskable_ppo"
                args.model = max(runs.glob(f"{prefix}-*/best.zip"), default=None)
        if not args.model or not args.model.is_file():
            parser.error("No matching checkpoint. Supply --model PATH or use --policy ppo for legacy models")
        print(f"Loading {args.model}")
    elif args.model:
        parser.error("--model cannot be used with a random policy")

    mode = "human" if args.render else None
    env = MinesweeperEnv(*DIFFICULTIES[args.difficulty], render_mode=mode,
                         two_channel=args.policy != "ppo" and args.architecture == "cnn")
    try:
        policy = make_policy(args, env)
        result = {"difficulty": args.difficulty, "policy": args.policy,
                  "model": args.model.name if args.model else ""}
        result.update(evaluate(env, policy, args.episodes, args.seed, fps=args.fps))
    except WindowClosed:
        return
    finally:
        env.close()
    print_results(result)


if __name__ == "__main__":
    main()

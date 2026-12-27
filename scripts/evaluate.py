"""Evaluate PPO or random baselines on seeded games."""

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


def make_policy(args, env):
    if args.policy == "ppo":
        from stable_baselines3 import PPO

        model = PPO.load(args.model, env=env, device=args.device)
        return lambda obs: model.predict(obs, deterministic=True)[0]
    if args.policy == "random":
        env.action_space.seed(args.seed)
        return lambda obs: env.action_space.sample()

    rng = np.random.default_rng(args.seed)

    def random_valid(obs):
        return divmod(int(rng.choice(np.flatnonzero(obs == -1))), obs.shape[1])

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
    parser.add_argument("--policy", choices=["ppo", "random", "random-valid"], default="ppo")
    parser.add_argument("--model", type=Path, help="Override the default trusted PPO checkpoint")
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
    if args.model and args.policy != "ppo":
        parser.error("--model requires --policy ppo")
    if args.policy == "ppo":
        args.model = args.model or CHECKPOINTS.get(args.difficulty)
        if not args.model or not args.model.is_file():
            parser.error("No checkpoint found for this difficulty. Supply --model PATH")

    mode = "human" if args.render else None
    env = MinesweeperEnv(*DIFFICULTIES[args.difficulty], render_mode=mode)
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

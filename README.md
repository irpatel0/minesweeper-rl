# Reinforcement Learning for Minesweeper

This project implements a Proximal Policy Optimization (PPO) agents to play Minesweeper. I implemented a custom Gymnasium environment and trained three agents on each of five difficulties using Stable-Baselines3 and SB3-Contrib.

On Very Easy difficulty, the baseline PPO agent won 1.77% of games. After changing the action space and masking revealed tiles, the agent won **42.50% of games** over 10,000 evaluation episodes.

## Agent Demo

![MaskablePPO agent clearing a 9x9 Minesweeper board in 20 moves](assets/easy-win.gif)

The MaskablePPO agent trained with the hybrid reward function reveals all 71 safe tiles in 20 moves on Easy difficulty. The green outline shows the tile selected by the agent. This game was selected from the validation set (seed 100346).

## Method

The observation space consists of a two-dimensional array representing the visible board. Unrevealed tiles are assigned a value of -1, while revealed tiles contain the number of adjacent mines, ranging from 0 to 8. Mines are placed after the first move so that the selected tile and its neighbors are guaranteed to be safe. Selecting a tile with no adjacent mines automatically reveals the surrounding tiles.

The baseline PPO agent selects a row and column independently. Selecting an already revealed tile results in a reward of -3. The sixth invalid move ends the game with a reward of -10. To prevent the agent from selecting revealed tiles, I changed the action space to a single discrete action for each tile and trained a second agent using MaskablePPO. The action mask is determined entirely by the visible board, so unrevealed mines remain valid actions.

Both agents receive a reward of +20 for revealing all safe tiles and -20 for selecting a mine. All other valid moves receive a reward of 0. Since the agents rarely won on the larger boards, I trained a third agent using MaskablePPO with a hybrid reward function. For a board with $N$ safe tiles, the agent receives $10/N$ for making a safe move and an additional $10/N$ for each tile revealed by that move. The opening move receives no intermediate reward. Winning and losing still result in rewards of +20 and -20, respectively.

Each agent was trained for approximately 1 million timesteps using 16 parallel environments and a multilayer perceptron with two hidden layers of 64 units each. Every 50,000 timesteps and at the end of training, the agent was evaluated over 500 validation episodes. The model with the highest win rate was selected, using mean board completion to break ties.

## Results

Each selected model was evaluated on 10,000 episodes using deterministic action selection and seeds 200000 through 209999. The random agent selects uniformly from the remaining unrevealed tiles. The same seeds were used across all four policies, although different opening moves can result in different mine placements.

### Win Rate

| Difficulty | Board | Mines | Random | PPO | MaskablePPO | MaskablePPO (Hybrid) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Testing | 5x5 | 2 | 28.74% | 97.00% | 96.85% | **97.12%** |
| Very Easy | 7x7 | 5 | 1.92% | 1.77% | **42.50%** | 36.21% |
| Easy | 9x9 | 10 | 0.01% | 0.00% | **0.28%** | 0.22% |
| Intermediate | 16x16 | 40 | 0.00% | 0.00% | 0.00% | 0.00% |
| Hard | 22x22 | 100 | 0.00% | 0.00% | 0.00% | 0.00% |

On Very Easy difficulty, 53% of the baseline PPO agent's games ended after selecting previously revealed tiles six times. Action masking eliminated these losses. On Easy difficulty, the MaskablePPO agent won 28 games and the agent trained with the hybrid reward function won 22. None of the agents won a game on Intermediate or Hard difficulty.

### Mean Board Completion

Since the agents rarely won on the larger boards, I also measured the percentage of safe tiles revealed by the end of each game. This includes tiles automatically revealed on the first move.

| Difficulty | Random | PPO | MaskablePPO | MaskablePPO (Hybrid) |
| --- | ---: | ---: | ---: | ---: |
| Testing | 91.53% | 99.71% | 99.73% | 99.73% |
| Very Easy | 81.25% | 79.17% | **94.09%** | 90.65% |
| Easy | 67.34% | 64.30% | 70.12% | **74.30%** |
| Intermediate | 35.54% | 26.22% | 36.37% | **39.98%** |
| Hard | 13.20% | 10.80% | **15.13%** | 14.22% |

The hybrid reward function increased mean board completion on Easy and Intermediate by 4.18 and 3.61 percentage points, respectively. This did not translate to a higher win rate on either difficulty. Each configuration was trained using a single training seed, so the results do not account for variation between training runs.

### Pretrained Models

The three PPO models included in [models](models/) were trained prior to these experiments using different training budgets. I evaluated each model over the same 10,000 seeds.

| Difficulty | Training timesteps | Win rate | Mean board completion |
| --- | ---: | ---: | ---: |
| [Very Easy](models/Very_Easy/VeryEasy-BestModel.zip) | 52,885,504 | 47.43% | 87.25% |
| [Easy](models/Easy/Easy-BestModel.zip) | 174,456,832 | 0.01% | 66.86% |
| [Intermediate](models/Intermediate/Intermediate-BestModel.zip) | 55,869,440 | 0.00% | 30.14% |

## Setup

From the root directory, install the requirements in a virtual environment using Python 3.12.

```bash
python -m pip install -r requirements.txt
```

## Training

To train a MaskablePPO agent on Easy difficulty for 1 million timesteps, run the following command.

```bash
python scripts/train.py --difficulty easy --timesteps 1000000 --n-envs 16
```

The available difficulties are `testing`, `very_easy`, `easy`, `intermediate`, and `hard`. The current training script uses the terminal reward function. The coordinate PPO and hybrid reward experiments were run using earlier versions of the environment.

The experiment checkpoints are stored locally and are excluded from Git. Models are saved in `models/runs/<difficulty>/<run>/`. The script saves the best validation model as `best.zip` and the model at the end of training as `final.zip`. After training, the best model is evaluated over 10,000 episodes. To continue training, pass the path to a MaskablePPO checkpoint using `--resume`.

Performance can be monitored in TensorBoard.

```bash
tensorboard --logdir logs/
```

## Evaluation

To watch the original PPO agent included in this repository play a game on Very Easy difficulty, run the following command.

```bash
python scripts/evaluate.py --policy ppo --difficulty very_easy --render
```

To evaluate the best checkpoint from the most recent MaskablePPO run on Easy difficulty and compare it to an agent selecting random unrevealed tiles, run the following commands after training.

```bash
python scripts/evaluate.py --difficulty easy
python scripts/evaluate.py --difficulty easy --policy random-valid
```

Evaluation defaults to 10,000 episodes starting at seed 200000. Use `--model` to select a specific checkpoint or `--render` to watch a single episode. The script prints the win rate, board completion, termination rates, and average episode length to the terminal.

## Playing Minesweeper

To play on a 9x9 board with 10 mines, run the following command.

```bash
python scripts/play.py --size 9 --mines 10
```

Left click to reveal a tile, press R to restart, and press Escape to quit.

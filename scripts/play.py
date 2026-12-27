import argparse
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import WindowClosed
from src.game import Minesweeper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=9)
    parser.add_argument("--mines", type=int, default=10)
    args = parser.parse_args()

    import pygame
    from src.renderer import Renderer

    game = Minesweeper(rows=args.size, cols=args.size, num_mines=args.mines)
    renderer = Renderer(game)
    clock = pygame.time.Clock()
    try:
        while True:
            for event in renderer.events():
                if event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                    game.reset()
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    tile = renderer.clicked_tile(event.pos)
                    if tile is not None and not (game.won or game.lost):
                        game.make_move(*tile)
            reason = "win" if game.won else "mine" if game.lost else None
            renderer.draw(reason, interactive=True)
            clock.tick(30)
    except WindowClosed:
        pass
    finally:
        renderer.close()


if __name__ == "__main__":
    main()

"""Pygame display for human play and agent playback."""

import pygame

from . import WindowClosed


class Renderer:
    MARGIN = 14
    HEADER = 66
    COLORS = [None, "#2457cb", "#147442", "#cc3434", "#38328a",
              "#862222", "#007879", "#202431", "#626971"]

    def __init__(self, game):
        self.game = game
        self.tile = max(1, min(60, 720 // max(game.rows, game.cols)))
        width = max(330, game.cols * self.tile + 2 * self.MARGIN)
        height = self.HEADER + game.rows * self.tile + self.MARGIN
        self.left = (width - game.cols * self.tile) // 2
        pygame.font.init()
        self.title = pygame.font.Font(None, 29)
        self.label = pygame.font.Font(None, 21)
        self.number = pygame.font.Font(None, max(12, int(self.tile * 0.85)))
        pygame.display.init()
        pygame.display.set_caption("Minesweeper")
        self.surface = pygame.display.set_mode((width, height))

    def events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            ):
                raise WindowClosed
            yield event

    def clicked_tile(self, pos):
        x, y = pos
        row, col = (y - self.HEADER) // self.tile, (x - self.left) // self.tile
        if 0 <= row < self.game.rows and 0 <= col < self.game.cols:
            return row, col
        return None

    def _draw_tile(self, row, col, value):
        rect = pygame.Rect(self.left + col * self.tile, self.HEADER + row * self.tile,
                           self.tile, self.tile)
        draw = pygame.draw
        surface = self.surface
        if self.game.exploded == (row, col):
            draw.rect(surface, "#ff7866", rect)
            radius = self.tile // 4
            for dx, dy in [(1, 0), (0, 1), (0.75, 0.75), (0.75, -0.75)]:
                delta = pygame.Vector2(dx, dy) * radius * 1.45
                draw.line(surface, "#152034", rect.center - delta, rect.center + delta, 3)
            draw.circle(surface, "#152034", rect.center, radius)
            draw.circle(surface, "white", (rect.centerx - radius // 3, rect.centery - radius // 3),
                        radius // 4)
        elif value == -1:
            draw.rect(surface, "#53677f", rect)
            draw.polygon(surface, "#f7fbff", [rect.bottomleft, rect.topleft, rect.topright])
            bevel = max(2, self.tile // 6)
            draw.rect(surface, "#b3c4d6", rect.inflate(-bevel, -bevel))
        else:
            draw.rect(surface, "#e6edf4", rect)
            if value:
                glyph = self.number.render(str(value), True, self.COLORS[value])
                surface.blit(glyph, glyph.get_rect(center=rect.center))
        draw.rect(surface, "#7b90a6", rect, 1)

    def draw(self, reason=None, interactive=False):
        if not interactive:
            for _ in self.events():
                pass
        game = self.game
        surface = self.surface
        surface.fill("#162336")
        status = {"win": "You win!", "mine": "Mine hit", "invalid_limit": "Invalid move limit"}
        title = status.get(reason, "Minesweeper")
        color = "#73efbb" if game.won else "#ff9385" if reason else "white"
        surface.blit(self.title.render(title, True, color), (self.MARGIN, 12))
        detail = f"{game.num_mines} mines   /   {game.num_tiles_left} safe tiles left"
        surface.blit(self.label.render(detail, True, "#c6d6ec"), (self.MARGIN, 39))
        if interactive:
            hint = self.label.render("R to restart", True, "#c6d6ec")
            surface.blit(hint, (surface.get_width() - hint.get_width() - self.MARGIN, 39))
        for row, tiles in enumerate(game.player_board):
            for col, value in enumerate(tiles):
                self._draw_tile(row, col, value)
        pygame.display.flip()

    def close(self):
        pygame.display.quit()

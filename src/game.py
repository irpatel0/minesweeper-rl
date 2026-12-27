import numpy as np

# rows, columns, mines
DIFFICULTIES = {
    "testing": (5, 5, 3),
    "very_easy": (7, 7, 5),
    "easy": (9, 9, 10),
    "intermediate": (16, 16, 40),
    "hard": (22, 22, 100),
}


class Minesweeper:
    def __init__(self, rows=9, cols=9, num_mines=10):
        self.rows = rows
        self.cols = cols
        self.num_mines = num_mines
        if rows < 1 or cols < 1:
            raise ValueError("Board dimensions must be positive")
        max_mines = rows * cols - min(rows, 3) * min(cols, 3)
        if not 0 <= num_mines <= max_mines:
            raise ValueError(f"An empty opening requires 0 to {max_mines} mines")
        self.master_board = np.empty((rows, cols), dtype=np.int8)
        self.player_board = np.empty_like(self.master_board)
        self._neighbors = [
            tuple(i * cols + j
                  for i in range(max(0, r - 1), min(rows, r + 2))
                  for j in range(max(0, c - 1), min(cols, c + 2))
                  if (i, j) != (r, c))
            for r in range(rows) for c in range(cols)
        ]
        self.reset()

    def reset(self, rng=None):
        self.rng = rng if rng is not None else np.random.default_rng()
        self.master_board.fill(0)
        self.player_board.fill(-1)
        self.num_tiles_left = self.rows * self.cols - self.num_mines
        self.first_move = True
        self.exploded = None

    @property
    def won(self):
        return self.num_tiles_left == 0

    @property
    def lost(self):
        return self.exploded is not None

    def place_mines(self, row, col):
        eligible = np.ones(self.master_board.shape, dtype=bool)
        eligible[max(0, row - 1):row + 2, max(0, col - 1):col + 2] = False
        mines = self.rng.choice(np.flatnonzero(eligible), self.num_mines, replace=False)

        # Sum the eight shifted mine masks, with zero padding at the edges.
        mask = np.zeros_like(self.master_board)
        mask.flat[mines] = 1
        padded = np.zeros((self.rows + 2, self.cols + 2), dtype=np.int8)
        padded[1:-1, 1:-1] = mask
        for i in range(3):
            for j in range(3):
                if (i, j) != (1, 1):
                    self.master_board += padded[i:i + self.rows, j:j + self.cols]
        self.master_board.flat[mines] = -1

    def reveal_tiles(self, row, col):
        # A zero has no neighboring mines. Expand only from zeros.
        # Flat views let us mark tiles immediately so no tile is queued twice.
        visible = memoryview(self.player_board.ravel())
        board = memoryview(self.master_board.ravel())
        start = row * self.cols + col
        visible[start] = board[start]
        self.num_tiles_left -= 1
        pending = [start] if board[start] == 0 else []
        while pending:
            for tile in self._neighbors[pending.pop()]:
                if visible[tile] == -1:
                    visible[tile] = board[tile]
                    self.num_tiles_left -= 1
                    if board[tile] == 0:
                        pending.append(tile)

    def make_move(self, row, col):
        #return false if the player presses a revealed tile
        if self.player_board[row, col] != -1:
            return False
        #place mines after the first click
        if self.first_move:
            self.place_mines(row, col)
            self.first_move = False
        #mark as exploded if player hits a mine
        if self.master_board[row, col] == -1:
            self.exploded = (row, col)
        #if we hit a safe tile, expand all safe tiles
        else:
            self.reveal_tiles(row, col)
        return True

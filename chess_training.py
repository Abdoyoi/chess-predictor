import io
import random

import chess
import chess.pgn
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import zstandard as zstd

from torch.utils.data import IterableDataset, DataLoader
from tqdm import tqdm


def open_pgn(filename):
    """Open a .pgn or .pgn.zst file as a TEXT stream (python-chess needs text)."""
    if filename.endswith(".zst"):
        raw = open(filename, "rb")
        reader = zstd.ZstdDecompressor().stream_reader(raw)
        return io.TextIOWrapper(reader, encoding="utf-8")
    return open(filename, "r", encoding="utf-8")


# ==========================================
# CONFIGURATION
# ==========================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 128
LEARNING_RATE = 0.001
EPOCHS = 2
MODEL_FILE = "chess_model.pth"

TRAIN_GAMES = 10000   # games scanned per epoch (the full month is ~17M, too big)
VAL_POSITIONS = 20_000      # held-out positions used for evaluation
SHUFFLE_BUFFER = 50_000   # shuffle buffer for training positions
HOLDOUT_EVERY = 20        # every 20th game is held out (5%)

NUM_MOVES = 64 * 64 * 5
PAD = NUM_MOVES           # padding index for legal-move lists


# ==========================================
# BOARD ENCODING
# ==========================================

def encode_board(board):

    # Always represent the player to move as White.
    flip = board.turn == chess.BLACK

    planes = np.zeros((18, 8, 8), dtype=np.float32)

    for square, piece in board.piece_map().items():

        mapped = square ^ 56 if flip else square

        row = 7 - chess.square_rank(mapped)
        col = chess.square_file(mapped)

        # Channels 0-5: current player's pieces
        # Channels 6-11: opponent's pieces

        channel = piece.piece_type - 1

        if piece.color != board.turn:
            channel += 6

        planes[channel, row, col] = 1.0

    # Castling rights
    rights = [
        board.has_kingside_castling_rights(board.turn),
        board.has_queenside_castling_rights(board.turn),
        board.has_kingside_castling_rights(not board.turn),
        board.has_queenside_castling_rights(not board.turn)
    ]

    for i, value in enumerate(rights):
        if value:
            planes[12 + i, :, :] = 1.0

    # En passant square
    if board.ep_square is not None:

        ep = board.ep_square ^ 56 if flip else board.ep_square

        row = 7 - chess.square_rank(ep)
        col = chess.square_file(ep)

        planes[16, row, col] = 1.0

    # Repetition/halfmove information is not included in
    # this basic version.

    return planes


# ==========================================
# MOVE ENCODING
# ==========================================

PROMOTIONS = {
    None: 0,
    chess.QUEEN: 1,
    chess.ROOK: 2,
    chess.BISHOP: 3,
    chess.KNIGHT: 4
}


def encode_move(move, board):

    flip = board.turn == chess.BLACK

    from_sq = move.from_square
    to_sq = move.to_square

    if flip:
        from_sq ^= 56
        to_sq ^= 56

    promotion = PROMOTIONS[move.promotion]

    # 64 x 64 x 5 possible move outputs
    return (from_sq * 64 + to_sq) * 5 + promotion


def decode_move(index, board):

    promotion_index = index % 5
    index //= 5

    to_sq = index % 64
    from_sq = index // 64

    if board.turn == chess.BLACK:
        from_sq ^= 56
        to_sq ^= 56

    promotion = {
        0: None,
        1: chess.QUEEN,
        2: chess.ROOK,
        3: chess.BISHOP,
        4: chess.KNIGHT
    }[promotion_index]

    return chess.Move(
        from_sq,
        to_sq,
        promotion=promotion
    )


# ==========================================
# LICHESS TRAINING DATASET
# ==========================================

class ChessDataset(IterableDataset):

    def __init__(self, pgn_file, split="train", max_games=TRAIN_GAMES,
                 max_positions=None, shuffle_buffer=0):
        self.pgn_file = pgn_file
        self.split = split
        self.max_games = max_games
        self.max_positions = max_positions
        self.shuffle_buffer = shuffle_buffer

    def _positions(self):
        count = 0
        with open_pgn(self.pgn_file) as f:
            for game_idx in range(self.max_games):

                # Split by GAME, so no game is in both train and val
                is_holdout = game_idx % HOLDOUT_EVERY == 0
                if (self.split == "val") != is_holdout:
                    chess.pgn.skip_game(f)
                    continue

                game = chess.pgn.read_game(f)
                if game is None:
                    break

                try:
                    white = int(game.headers["WhiteElo"])
                    black = int(game.headers["BlackElo"])
                except (KeyError, ValueError):
                    continue

                # Ignore games with missing or implausible ratings
                if not (400 <= white <= 3000 and 400 <= black <= 3000):
                    continue

                board = game.board()
                for move in game.mainline_moves():
                    rating = white if board.turn == chess.WHITE else black

                    # Padded list of legal move indices (max 218 legal moves)
                    legal = np.full(256, PAD, dtype=np.int16)
                    idxs = [encode_move(m, board) for m in board.legal_moves]
                    legal[:len(idxs)] = idxs

                    yield (
                        encode_board(board),
                        np.array([(rating - 1500) / 1000.0], dtype=np.float32),
                        np.array(encode_move(move, board), dtype=np.int64),
                        legal,
                    )

                    board.push(move)
                    count += 1
                    if self.max_positions and count >= self.max_positions:
                        return

    def __iter__(self):
        stream = self._positions()
        if self.shuffle_buffer <= 0:
            yield from stream
            return

        # Shuffle buffer: breaks up correlated consecutive positions
        buf = []
        for item in stream:
            if len(buf) < self.shuffle_buffer:
                buf.append(item)
                continue
            i = random.randrange(len(buf))
            yield buf[i]
            buf[i] = item
        random.shuffle(buf)
        yield from buf


# ==========================================
# ILLEGAL MOVE MASKING
# ==========================================

def legal_mask(legal, device):
    """Turn padded legal-move index lists into a [batch, 20480] bool mask."""
    legal = legal.to(device).long()
    mask = torch.zeros(legal.shape[0], NUM_MOVES + 1, dtype=torch.bool, device=device)
    mask.scatter_(1, legal, torch.ones_like(legal, dtype=torch.bool))
    return mask[:, :NUM_MOVES]


def masked_logits(model, boards, ratings, legal):
    logits = model(boards, ratings)
    return logits.masked_fill(~legal_mask(legal, logits.device), -1e9)


# ==========================================
# RESIDUAL BLOCK
# ==========================================

class ResidualBlock(nn.Module):

    def __init__(self, channels):

        super().__init__()

        self.conv1 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1
        )

        self.bn1 = nn.BatchNorm2d(channels)

        self.conv2 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1
        )

        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):

        residual = x

        x = F.relu(self.bn1(self.conv1(x)))

        x = self.bn2(self.conv2(x))

        return F.relu(x + residual)


# ==========================================
# CHESS NEURAL NETWORK
# ==========================================

class ChessModel(nn.Module):

    def __init__(self):

        super().__init__()

        # Extract board features
        self.input_conv = nn.Conv2d(
            18,
            64,
            kernel_size=3,
            padding=1
        )

        self.input_bn = nn.BatchNorm2d(64)

        # Residual layers
        self.residual_blocks = nn.Sequential(
            *[ResidualBlock(64) for _ in range(6)]
        )

        # Each square becomes a 64-dimensional feature
        # vector, then source and destination features
        # are combined to predict the move.

        self.move_head = nn.Sequential(
            nn.Linear(64 * 2 + 1, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 5)
        )

    def forward(self, board, rating):

        x = F.relu(
            self.input_bn(self.input_conv(board))
        )

        x = self.residual_blocks(x)

        batch = x.shape[0]

        # FIX: board planes are stored top-down (row = 7 - rank), but move
        # indices use square = rank * 8 + file. Flip the row axis so the
        # feature index matches the square index used in encode_move.
        x = x.flip(2)

        # [batch, 64 squares, 64 features]
        features = x.permute(
            0, 2, 3, 1
        ).reshape(batch, 64, 64)

        # Create every possible source/destination pair
        source = features.unsqueeze(2).expand(
            -1, -1, 64, -1
        )

        destination = features.unsqueeze(1).expand(
            -1, 64, -1, -1
        )

        rating_features = rating.view(
            batch, 1, 1, 1
        ).expand(-1, 64, 64, 1)

        combined = torch.cat(
            [source, destination, rating_features],
            dim=-1
        )

        logits = self.move_head(combined)

        # [batch, 20480]
        return logits.reshape(batch, -1)


# ==========================================
# EVALUATION
# ==========================================

@torch.no_grad()
def evaluate(model, pgn_file):
    loader = DataLoader(
        ChessDataset(pgn_file, split="val", max_positions=VAL_POSITIONS),
        batch_size=BATCH_SIZE, num_workers=0)

    model.eval()
    n = top1 = top3 = 0

    for boards, ratings, targets, legal in tqdm(loader, desc="Validating"):
        boards = boards.to(DEVICE)
        ratings = ratings.to(DEVICE)
        targets = targets.to(DEVICE)

        logits = masked_logits(model, boards, ratings, legal)
        top = logits.topk(3, dim=1).indices

        top1 += (top[:, 0] == targets).sum().item()
        top3 += (top == targets[:, None]).any(dim=1).sum().item()
        n += targets.numel()

    return top1 / max(n, 1), top3 / max(n, 1), n


# ==========================================
# TRAINING
# ==========================================

def train_model(pgn_file):

    loader = DataLoader(
        ChessDataset(pgn_file, split="train", shuffle_buffer=SHUFFLE_BUFFER),
        batch_size=BATCH_SIZE,
        num_workers=0
    )

    model = ChessModel().to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.0001
    )

    best_top1 = 0.0

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0.0
        batches = 0

        progress = tqdm(loader, desc=f"Epoch {epoch + 1}/{EPOCHS}")

        for boards, ratings, targets, legal in progress:

            boards = boards.to(DEVICE)
            ratings = ratings.to(DEVICE)
            targets = targets.to(DEVICE)

            optimizer.zero_grad()

            # Illegal moves are masked out in training too
            logits = masked_logits(model, boards, ratings, legal)

            loss = F.cross_entropy(logits, targets)

            loss.backward()

            optimizer.step()

            total_loss += loss.item()
            batches += 1

            progress.set_postfix(loss=f"{loss.item():.4f}")

        t1, t3, n = evaluate(model, pgn_file)

        print(
            f"Epoch {epoch + 1}: "
            f"train loss {total_loss / max(batches, 1):.4f} | "
            f"held-out top-1 {t1:.3%} | top-3 {t3:.3%} ({n} positions)"
        )

        # Keep the best model by held-out accuracy
        if t1 > best_top1:
            best_top1 = t1
            torch.save(model.state_dict(), MODEL_FILE)

    print("Training complete!")
    print(f"Best held-out top-1: {best_top1:.3%}. Saved to {MODEL_FILE}")


# ==========================================
# START TRAINING
# ==========================================

if __name__ == "__main__":

    # Smoke test first: set TRAIN_GAMES = 2000 and VAL_POSITIONS = 5000 above.
    train_model("lichess_db_standard_rated_2015-12.pgn.zst")

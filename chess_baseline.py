"""
Frequency-count baseline vs the CNN, scored on the same held-out games.

Usage:
    python chess_baseline.py build     # count moves in the training games -> baseline.db
    python chess_baseline.py eval      # score baseline AND CNN on held-out positions
    python chess_baseline.py           # does both
"""
import os
import sqlite3
import sys
from collections import Counter

import chess
import chess.pgn
import numpy as np
import torch
from tqdm import tqdm

# Reuse the exact same settings, split rule and encoders as training
from chess_training import (
    open_pgn, encode_board, encode_move, ChessModel,
    TRAIN_GAMES, VAL_POSITIONS, HOLDOUT_EVERY, BATCH_SIZE, DEVICE,
)

PGN_FILE = "lichess_db_standard_rated_2015-12.pgn.zst"
DB_FILE = "baseline.db"
MODEL_FILE = "chess_model.pth"
BUCKET_SIZE = 200          # rating buckets: 1400-1599 -> 1400, etc.


def bucket(rating):
    return rating // BUCKET_SIZE * BUCKET_SIZE


def iter_positions(split, max_positions=None):
    """
    Yields (board, move, rating) for every position, using the SAME rules as
    ChessDataset: split by game index (every 20th game is held out), same
    rating filter, same position cap.

    NOTE: `board` is reused and pushed forward after each yield, so use it
    immediately and don't keep a reference.
    """
    count = 0
    with open_pgn(PGN_FILE) as f:
        for game_idx in range(TRAIN_GAMES):
            is_holdout = game_idx % HOLDOUT_EVERY == 0
            if (split == "val") != is_holdout:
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
            if not (400 <= white <= 3000 and 400 <= black <= 3000):
                continue

            board = game.board()
            for move in game.mainline_moves():
                rating = white if board.turn == chess.WHITE else black
                yield board, move, rating

                board.push(move)
                count += 1
                if max_positions and count >= max_positions:
                    return


# ==========================================
# BUILD THE FREQUENCY TABLE
# ==========================================

def build_db():
    if os.path.exists(DB_FILE):
        os.remove(DB_FILE)

    con = sqlite3.connect(DB_FILE)
    con.execute("""
        CREATE TABLE moves (
            position TEXT,      -- EPD: pieces, side to move, castling, en passant
            bucket   INTEGER,   -- mover's rating bucket
            move     TEXT,      -- UCI move, e.g. e2e4
            count    INTEGER,
            PRIMARY KEY (position, bucket, move)
        )
    """)

    pending = Counter()

    def flush():
        con.executemany(
            "INSERT INTO moves VALUES (?, ?, ?, ?) "
            "ON CONFLICT(position, bucket, move) "
            "DO UPDATE SET count = count + excluded.count",
            [(p, b, m, c) for (p, b, m), c in pending.items()],
        )
        con.commit()
        pending.clear()

    for board, move, rating in tqdm(iter_positions("train"), desc="Counting moves"):
        pending[(board.epd(), bucket(rating), move.uci())] += 1
        if len(pending) >= 500_000:
            flush()
    flush()

    rows = con.execute("SELECT COUNT(*) FROM moves").fetchone()[0]
    print(f"Built {DB_FILE}: {rows:,} (position, bucket, move) rows")
    con.close()


# ==========================================
# EVALUATE BASELINE AND CNN TOGETHER
# ==========================================

def evaluate():
    con = sqlite3.connect(DB_FILE)
    cur = con.cursor()

    model = ChessModel().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_FILE, map_location=DEVICE))
    model.eval()

    seen, base1, base3 = [], [], []
    cnn1, cnn3 = [], []

    buf_x, buf_r, buf_t, buf_l = [], [], [], []

    def run_cnn_batch():
        if not buf_x:
            return
        x = torch.from_numpy(np.stack(buf_x)).to(DEVICE)
        r = torch.tensor(buf_r, dtype=torch.float32, device=DEVICE).unsqueeze(1)
        with torch.no_grad():
            logits = model(x, r)
        mask = torch.zeros_like(logits, dtype=torch.bool)
        for i, legal in enumerate(buf_l):
            mask[i, legal] = True                      # only legal moves allowed
        logits = logits.masked_fill(~mask, -1e9)
        top = logits.topk(3, dim=1).indices.cpu().numpy()
        t = np.array(buf_t)
        cnn1.extend((top[:, 0] == t).tolist())
        cnn3.extend((top == t[:, None]).any(axis=1).tolist())
        buf_x.clear(); buf_r.clear(); buf_t.clear(); buf_l.clear()

    for board, move, rating in tqdm(
        iter_positions("val", max_positions=VAL_POSITIONS), desc="Evaluating",
        total=VAL_POSITIONS,
    ):
        # --- baseline: look up exact position + rating bucket ---
        preds = [m for (m,) in cur.execute(
            "SELECT move FROM moves WHERE position=? AND bucket=? "
            "ORDER BY count DESC LIMIT 3",
            (board.epd(), bucket(rating)),
        )]
        actual = move.uci()
        seen.append(len(preds) > 0)
        base1.append(len(preds) > 0 and preds[0] == actual)
        base3.append(actual in preds)

        # --- CNN: queue this position for batched inference ---
        buf_x.append(encode_board(board))
        buf_r.append((rating - 1500) / 1000.0)
        buf_t.append(encode_move(move, board))
        buf_l.append([encode_move(m, board) for m in board.legal_moves])
        if len(buf_x) >= BATCH_SIZE:
            run_cnn_batch()

    run_cnn_batch()

    seen = np.array(seen)
    base1, base3 = np.array(base1), np.array(base3)
    cnn1, cnn3 = np.array(cnn1), np.array(cnn3)
    n = len(seen)

    def line(name, mask):
        k = int(mask.sum())
        if k == 0:
            print(f"  {name:<22} (no positions)")
            return
        print(f"  {name:<22} n={k:>6} | "
              f"baseline top-1 {base1[mask].mean():6.2%} top-3 {base3[mask].mean():6.2%} | "
              f"CNN top-1 {cnn1[mask].mean():6.2%} top-3 {cnn3[mask].mean():6.2%}")

    print(f"\nHeld-out positions: {n:,}")
    print(f"Baseline had seen the position (same rating bucket): {seen.mean():.2%}")
    print(f"Baseline had NOT seen it:                            {(~seen).mean():.2%}\n")

    line("All positions", np.ones(n, dtype=bool))
    line("Seen by baseline", seen)
    line("Unseen by baseline", ~seen)

    con.close()


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    if step in ("build", "all"):
        build_db()
    if step in ("eval", "all"):
        evaluate()
# Chess Predictor

A neural network that predicts **which move a human player is likely to play** in a given chess position, taking the player's rating into account. It is trained on real games from the [Lichess open database](https://database.lichess.org/) and compared against a simple frequency-count baseline.

Given a position (FEN) and the two players' ratings, `chess_predict.py` prints the top 3 most likely moves for the side to move and for the opponent, alongside Stockfish's best move for comparison.

## How it works

- **Input:** the board as 18 planes (own pieces, opponent pieces, castling rights, en passant), always oriented from the side to move's point of view, plus the mover's rating.
- **Model:** a CNN with 6 residual blocks (64 channels). A small head scores every source/destination square pair (64 × 64 × 5 promotion options), so the output is a score for each possible move.
- **Legal moves only:** illegal moves are masked out during both training and prediction.
- **Baseline:** for each exact position and rating bucket (200 Elo wide), predict the most commonly played moves from the training games. It can only answer for positions it has already seen.
- **Evaluation:** both methods are scored on the same held-out games (every 20th game is held out, so no game appears in both training and testing). Metrics are top-1 and top-3 accuracy: how often the move actually played is the model's first choice, or among its top three.

## Files

| File | Purpose |
|------|---------|
| `chess_training.py` | Model, board/move encoding and training loop. Saves the best model to `chess_model.pth` |
| `chess_baseline.py` | Builds the frequency-count baseline (`baseline.db`) and scores it against the CNN |
| `chess_predict.py` | Predicts likely moves for a position and compares with Stockfish |
| `chess_model.pth` | Pre-trained weights, so you can run `chess_predict.py` without training |

## Requirements

- Python 3.9+
- [Stockfish](https://stockfishchess.org/download/) (only needed for `chess_predict.py`)
- A Lichess database file, e.g. `lichess_db_standard_rated_2015-12.pgn.zst` from <https://database.lichess.org/>. Download it and place it in the project folder (don't unzip it).

```bash
pip install torch python-chess zstandard numpy tqdm
```

## Important: set your Stockfish path

`chess_predict.py` contains the path to the author's own Stockfish install. **Before running it, change `STOCKFISH_PATH` near the top of `chess_predict.py` to the location of Stockfish on your machine**, for example:

```python
STOCKFISH_PATH = r"C:\stockfish\stockfish.exe"   # Windows
STOCKFISH_PATH = "/usr/games/stockfish"          # Linux
```

## Usage

```bash
# 1. Train the model (saves chess_model.pth)
python chess_training.py

# 2. Build the baseline and compare it with the model on held-out positions
python chess_baseline.py

# 3. Predict moves for a position
python chess_predict.py
```

- Training settings (number of games, epochs, batch size, etc.) are at the top of `chess_training.py`. By default it uses the first 10,000 games for 2 epochs. Raise `TRAIN_GAMES` for better accuracy; this also makes it slower.
- `chess_baseline.py` also accepts `build` or `eval` to run just one step.
- To try your own position, edit the FEN and the two ratings in the last line of `chess_predict.py`.

## Results

Evaluated on 20,000 held-out positions from games the model never saw during training. The baseline was built from about 636,000 training positions (588,864 unique position / rating-bucket / move rows).

| Positions | Count | Baseline top-1 | Baseline top-3 | CNN top-1 | CNN top-3 |
|-----------|------:|---------------:|---------------:|----------:|----------:|
| All | 20,000 | 5.12% | 7.55% | **41.31%** | **68.51%** |
| Seen by baseline | 2,161 | **47.39%** | 69.88% | 44.15% | **72.79%** |
| Not seen by baseline | 17,839 | 0.00% | 0.00% | **40.97%** | **67.99%** |

**Takeaways**

- Overall, the CNN is far more accurate than the baseline: 41.3% vs 5.1% top-1, and 68.5% vs 7.6% top-3.
- The baseline had only seen 10.8% of the held-out positions (in the same rating bucket). On the other 89.2% it has no answer at all, so it scores 0%.
- On the positions the baseline *has* seen, it is slightly better at top-1 (47.4% vs 44.2%), because it memorises exactly what players did there, but the CNN is still better at top-3 (72.8% vs 69.9%).
- The CNN scores about the same on unseen positions (41.0% top-1) as on seen ones, which shows it generalises to new positions rather than memorising.

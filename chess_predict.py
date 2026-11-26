import chess
import chess.engine
import torch
from chess_training import ChessModel, encode_board, encode_move, DEVICE

STOCKFISH_PATH = r"C:\Users\2642148\OneDrive - University of Dundee\ChessPredictor\stockfish-windows-x86-64-universal\stockfish\stockfish-windows-x86-64-universal.exe" 

def load_model(path="chess_model.pth"):
    model = ChessModel().to(DEVICE)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.eval()
    return model


@torch.no_grad()
def predict(model, board, rating, k=3):
    x = torch.from_numpy(encode_board(board)).unsqueeze(0).to(DEVICE)
    r = torch.tensor([[(rating - 1500) / 1000.0]], dtype=torch.float32, device=DEVICE)
    logits = model(x, r)[0]

    moves = list(board.legal_moves)          # only legal moves can be chosen
    if not moves:
        return []
    idx = torch.tensor([encode_move(m, board) for m in moves], device=DEVICE)
    probs = torch.softmax(logits[idx], dim=0)
    top = probs.topk(min(k, len(moves)))
    return [(board.san(moves[i]), p.item()) for p, i in zip(top.values, top.indices.tolist())]


def opponent_view(board):
    b = board.copy()
    b.push(chess.Move.null())                # "what if the opponent were to move?"
    return b


def analyse(fen, white_rating, black_rating):
    model = load_model()
    board = chess.Board(fen)
    mover_rating = white_rating if board.turn == chess.WHITE else black_rating
    opp_rating = black_rating if board.turn == chess.WHITE else white_rating

    print("Most likely for side to move:", predict(model, board, mover_rating))
    print("Most likely for opponent:   ", predict(model, opponent_view(board), opp_rating))

    with chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH) as engine:
        best = engine.play(board, chess.engine.Limit(time=0.2)).move
        print("Stockfish best:", board.san(best))


if __name__ == "__main__":
    analyse("2r2rk1/ppR2pp1/1q2pn1p/3b4/3P4/1P1B1N2/P1Q2PPP/2R3K1 b - - 2 18", 1549, 1512)
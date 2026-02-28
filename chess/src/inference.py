import chess
import numpy as np
import joblib
import os

# Import the board_to_matrix function from preprocess
# For simplicity, I'll redefine it here or import it.
def board_to_matrix(board):
    matrix = np.zeros(64)
    piece_map = {
        'P': 1, 'N': 2, 'B': 3, 'R': 4, 'Q': 5, 'K': 6,
        'p': -1, 'n': -2, 'b': -3, 'r': -4, 'q': -5, 'k': -6
    }
    for square, piece in board.piece_map().items():
        matrix[square] = piece_map[piece.symbol()]
    return matrix

def evaluate_position(fen, model_path):
    if not os.path.exists(model_path):
        print("Model file not found.")
        return None
    
    model = joblib.load(model_path)
    board = chess.Board(fen)
    features = board_to_matrix(board).reshape(1, -1)
    
    prediction = model.predict(features)[0]
    return prediction

if __name__ == "__main__":
    model_path = os.path.join("src", "chess_model.pkl")
    
    # Test FENs
    test_fens = [
        chess.STARTING_FEN,
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1", # 1. e4
        "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3" # Ruy Lopez
    ]
    
    for fen in test_fens:
        eval_score = evaluate_position(fen, model_path)
        if eval_score is not None:
            print(f"FEN: {fen}")
            print(f"Predicted Outcome: {eval_score:.4f} (1.0 = Win for White, 0.0 = Win for Black, 0.5 = Draw)")
            print("-" * 20)

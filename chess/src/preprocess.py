import chess
import chess.pgn
import numpy as np
import pandas as pd
import os

def board_to_matrix(board):
    # Represent board as an 8x8x12 matrix (piece types for each side)
    # or a simpler 64-element array for scikit-learn
    matrix = np.zeros(64)
    piece_map = {
        'P': 1, 'N': 2, 'B': 3, 'R': 4, 'Q': 5, 'K': 6,
        'p': -1, 'n': -2, 'b': -3, 'r': -4, 'q': -5, 'k': -6
    }
    for square, piece in board.piece_map().items():
        matrix[square] = piece_map[piece.symbol()]
    return matrix

def preprocess_pgn(pgn_file):
    data = []
    with open(pgn_file) as f:
        while True:
            game = chess.pgn.read_game(f)
            if game is None:
                break
            
            board = game.board()
            for move in game.mainline_moves():
                # Store the board state and the move (or evaluation if available)
                # For now, let's just store board state and who won in the end?
                # Actually, let's try to predict the move or use game result.
                # A common approach for evaluation is to use game result: 1 for win, 0 for loss, 0.5 for draw.
                result = game.headers["Result"]
                reward = 0.5
                if result == "1-0":
                    reward = 1.0
                elif result == "0-1":
                    reward = 0.0
                
                features = board_to_matrix(board)
                data.append((features, reward))
                board.push(move)
                
    return data

if __name__ == "__main__":
    pgn_path = os.path.join("data", "sample.pgn")
    if os.path.exists(pgn_path):
        print(f"Processing {pgn_path}...")
        dataset = preprocess_pgn(pgn_path)
        print(f"Extracted {len(dataset)} positions.")
        
        # Save as CSV for training
        df = pd.DataFrame([np.append(f, r) for f, r in dataset])
        df.columns = [f"sq_{i}" for i in range(64)] + ["target"]
        df.to_csv(os.path.join("data", "processed_data.csv"), index=False)
        print("Dataset saved to data/processed_data.csv")
    else:
        print("Sample PGN not found.")

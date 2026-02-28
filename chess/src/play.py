import chess
import joblib
import numpy as np
import os

def board_to_matrix(board):
    matrix = np.zeros(64)
    piece_map = {
        'P': 1, 'N': 2, 'B': 3, 'R': 4, 'Q': 5, 'K': 6,
        'p': -1, 'n': -2, 'b': -3, 'r': -4, 'q': -5, 'k': -6
    }
    for square, piece in board.piece_map().items():
        matrix[square] = piece_map[piece.symbol()]
    return matrix

def get_best_move(board, model):
    best_move = None
    best_eval = -float('inf') if board.turn == chess.WHITE else float('inf')
    
    for move in board.legal_moves:
        board.push(move)
        features = board_to_matrix(board).reshape(1, -1)
        evaluation = model.predict(features)[0]
        board.pop()
        
        if board.turn == chess.WHITE:
            if evaluation > best_eval:
                best_eval = evaluation
                best_move = move
        else:
            if evaluation < best_eval:
                best_eval = evaluation
                best_move = move
                
    return best_move, best_eval

def play():
    model_path = os.path.join("src", "chess_model.pkl")
    if not os.path.exists(model_path):
        print("Model not found. Please train the model first.")
        return

    model = joblib.load(model_path)
    board = chess.Board()

    print("Welcome to Chess ML! You are playing as White.")
    print("Enter moves in SAN format (e.g., e4, Nf3, Bb5).")
    
    while not board.is_game_over():
        print("\n", board)
        
        # User move
        try:
            move_str = input("\nYour move: ")
            move = board.parse_san(move_str)
            if move in board.legal_moves:
                board.push(move)
            else:
                print("Invalid move. Try again.")
                continue
        except ValueError:
            print("Invalid SAN format. Try again.")
            continue
            
        if board.is_game_over():
            break
            
        # Model move
        print("Model is thinking...")
        model_move, evaluation = get_best_move(board, model)
        print(f"Model move: {board.san(model_move)} (Eval: {evaluation:.4f})")
        board.push(model_move)

    print("\nGame Over!")
    print("Result:", board.result())

if __name__ == "__main__":
    play()

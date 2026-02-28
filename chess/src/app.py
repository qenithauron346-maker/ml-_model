from flask import Flask, render_template, request, jsonify
import chess
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load the model
MODEL_PATH = os.path.join("src", "chess_model.pkl")
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
    print("Model loaded successfully.")
else:
    model = None
    print("Model not found. Please train the model first.")

def board_to_matrix(board):
    matrix = np.zeros(64)
    piece_map = {
        'P': 1, 'N': 2, 'B': 3, 'R': 4, 'Q': 5, 'K': 6,
        'p': -1, 'n': -2, 'b': -3, 'r': -4, 'q': -5, 'k': -6
    }
    for square, piece in board.piece_map().items():
        matrix[square] = piece_map[piece.symbol()]
    return matrix

def order_moves(board):
    # Heuristic: Checks > Captures > Rest
    def move_score(move):
        score = 0
        if board.is_capture(move):
            score += 10
        if board.gives_check(move):
            score += 5
        return score
    
    return sorted(board.legal_moves, key=move_score, reverse=True)

def minimax(board, depth, alpha, beta, is_maximizing, model):
    if depth == 0 or board.is_game_over():
        features = board_to_matrix(board).reshape(1, -1)
        return model.predict(features)[0]

    moves = order_moves(board)

    if is_maximizing:
        max_eval = -float('inf')
        for move in moves:
            board.push(move)
            eval = minimax(board, depth - 1, alpha, beta, False, model)
            board.pop()
            max_eval = max(max_eval, eval)
            alpha = max(alpha, eval)
            if beta <= alpha:
                break
        return max_eval
    else:
        min_eval = float('inf')
        for move in moves:
            board.push(move)
            eval = minimax(board, depth - 1, alpha, beta, True, model)
            board.pop()
            min_eval = min(min_eval, eval)
            beta = min(beta, eval)
            if beta <= alpha:
                break
        return min_eval

def get_best_move(board, model, depth=2):
    best_move = None
    is_maximizing = board.turn == chess.WHITE
    best_eval = -float('inf') if is_maximizing else float('inf')
    alpha = -float('inf')
    beta = float('inf')
    
    legal_moves = order_moves(board)
    if not legal_moves:
        return None, 0

    for move in legal_moves:
        board.push(move)
        # Pass opposing side as maximizing for next level
        evaluation = minimax(board, depth - 1, alpha, beta, not is_maximizing, model)
        board.pop()
        
        if is_maximizing:
            if evaluation > best_eval:
                best_eval = evaluation
                best_move = move
            alpha = max(alpha, evaluation)
        else:
            if evaluation < best_eval:
                best_eval = evaluation
                best_move = move
            beta = min(beta, evaluation)
                
    return best_move, best_eval

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/move', methods=['POST'])
def move():
    if not model:
        return jsonify({'error': 'Model not loaded'}), 500
        
    data = request.json
    fen = data.get('fen')
    
    if not fen:
        return jsonify({'error': 'No FEN provided'}), 400
        
    board = chess.Board(fen)
    
    if board.is_game_over():
        return jsonify({'game_over': True, 'result': board.result()})
        
    best_move, evaluation = get_best_move(board, model)
    
    if best_move:
        return jsonify({
            'move': best_move.uci(),
            'eval': float(evaluation),
            'fen': board.fen() # This might not be needed if we return the move
        })
    else:
        return jsonify({'error': 'No legal moves found'}), 400

if __name__ == '__main__':
    app.run(debug=True)

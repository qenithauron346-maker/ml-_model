# Grandmaster Chess ML Engine

A machine learning-based chess engine trained on the games of **Garry Kasparov**, **Magnus Carlsen**, **Mikhail Tal**, and **Jose Raul Capablanca**. It combines their distinct styles (Aggression, Universal, Tactics, Positional) with a Minimax search algorithm for a challenging 1v1 experience.

## Features
-   **Machine Learning Model**: `RandomForestRegressor` trained on historical PGN data from legendary Grandmasters.
-   **Minimax Algorithm**: Uses Alpha-Beta pruning with a search depth of 3 to calculate the best moves.
-   **Web Interface**: Dark-themed, responsive UI built with Flask and Chessboard.js.
-   **Real-time Evaluation**: Displays the model's evaluation of the current board position.

## Installation

1.  **Clone/Open the Repository**
2.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

### 1. Play via Web Interface (Recommended)
Run the Flask application:
```bash
python src/app.py
```
Then open your browser to [http://127.0.0.1:5000](http://127.0.0.1:5000).

### 2. Play via Terminal
Run the interactive script:
```bash
python src/play.py
```

### 3. Retrain the Model
If you add more PGN files to the `data/` directory, you can retrain the model:
```bash
python src/preprocess.py  # Converts PGNs to dataset
python src/train.py       # Trains the model
```

## Project Structure
-   `src/app.py`: Flask backend for the web interface.
-   `src/templates/index.html`: Web interface frontend.
-   `src/play.py`: Terminal-based gameplay script.
-   `src/inference.py`: Script for single-position evaluation.
-   `src/train.py`: Model training script.
-   `src/preprocess.py`: Data preprocessing script.
-   `data/`: Contains PGN files and processed CSVs.

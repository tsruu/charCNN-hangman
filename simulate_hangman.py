"""
Simulate full Hangman games with a trained CharCNN and report win rate.

The model guesses one letter at a time (greedy: the highest-scoring letter it
hasn't already tried). A game is won when every letter is revealed and lost
after MAX_FAILS wrong guesses.
"""

import argparse
from collections import defaultdict

import numpy as np
import torch
from tqdm import tqdm

from CharCNN_final import CharCNN

# ---- Constants ----
ALPHA = "abcdefghijklmnopqrstuvwxyz"
LETTER_TO_IDX = {c: i + 1 for i, c in enumerate(ALPHA)}  # a->1 ... z->26; 0 = masked
PAD_IDX = 263
MAX_WORD_LEN = 40
MAX_FAILS = 6
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def encode_input(masked_word, wrong_guesses):
    """Encode the board state into the 66-dim vector the model expects.

    [0:40]  -> letter indices (0 = masked/hidden, PAD_IDX = padding)
    [40:66] -> 26-dim binary mask of letters already guessed wrong
    """
    arr = np.full(MAX_WORD_LEN, PAD_IDX, dtype=np.int64)
    for i, c in enumerate(masked_word[:MAX_WORD_LEN]):
        arr[i] = 0 if c == "_" else LETTER_TO_IDX[c]

    wrong_mask = np.zeros(26, dtype=np.float32)
    for i, c in enumerate(ALPHA):
        if c in wrong_guesses:
            wrong_mask[i] = 1.0

    x = np.concatenate([arr, wrong_mask]).reshape(1, MAX_WORD_LEN + 26)
    return torch.tensor(x, dtype=torch.long, device=DEVICE)


def simulate_game(model, word, verbose=False):
    """Play one game of Hangman. Returns True on a win, False on a loss."""
    word = word.strip()
    masked = ["_" for _ in word]
    guessed, wrong_guesses = set(), set()
    fails = 0

    if verbose:
        print(f"\n[GAME START] Target word: {word}")

    while True:
        x = encode_input(masked, wrong_guesses)
        with torch.no_grad():
            logits = model(x).cpu().numpy().flatten()

        # Never re-guess a letter.
        for i, c in enumerate(ALPHA):
            if c in guessed:
                logits[i] = -np.inf
        if not np.isfinite(logits).any():
            return False

        guess = ALPHA[int(np.argmax(logits))]
        guessed.add(guess)

        if guess in word:
            for i, c in enumerate(word):
                if c == guess:
                    masked[i] = guess
        else:
            wrong_guesses.add(guess)
            fails += 1

        if verbose:
            print(f"Guess '{guess}' -> {'hit' if guess in word else 'miss'} | "
                  f"{''.join(masked)} | fails {fails}/{MAX_FAILS}")

        if "_" not in masked:
            return True
        if fails >= MAX_FAILS:
            return False


def main():
    parser = argparse.ArgumentParser(description="Simulate Hangman games with a trained CharCNN.")
    parser.add_argument("--model-path", default="charcnnfin.pt", help="Path to the model checkpoint (.pt).")
    parser.add_argument("--words-path", default="test_words.txt", help="Newline-separated word list to test on.")
    parser.add_argument("--n-games", type=int, default=10000, help="Number of games to simulate.")
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed for reproducibility.")
    args = parser.parse_args()

    model = CharCNN().to(DEVICE)
    model.load_state_dict(torch.load(args.model_path, map_location=DEVICE))
    model.eval()

    with open(args.words_path) as f:
        words = [w.strip().lower() for w in f if w.strip()]
    words = [w for w in words if 0 < len(w) <= MAX_WORD_LEN]

    if args.seed is not None:
        np.random.seed(args.seed)
    n_games = min(args.n_games, len(words))
    sample = np.random.choice(words, size=n_games, replace=False)

    wins = 0
    by_len_win = defaultdict(int)
    by_len_total = defaultdict(int)

    for i, word in enumerate(tqdm(sample, desc="Simulating games")):
        result = simulate_game(model, word)
        wins += int(result)
        by_len_total[len(word)] += 1
        by_len_win[len(word)] += int(result)
        if (i + 1) % 500 == 0:
            tqdm.write(f"{i + 1} games — win rate {wins / (i + 1):.3f}")

    print(f"\nFinal win rate over {n_games} games: {wins / n_games:.3f}\n")
    print("Win rate by word length:")
    for length in sorted(by_len_total):
        total = by_len_total[length]
        print(f"  len {length:2d}: {by_len_win[length]:5d}/{total:<5d} "
              f"({100.0 * by_len_win[length] / total:.1f}%)")


if __name__ == "__main__":
    main()

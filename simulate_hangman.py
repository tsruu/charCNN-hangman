import torch
import numpy as np
from charCNN import CharCNNv2, CharCNNHangman, CharCNNv2Transformer, CharCNNv2_Attn, CharCNNv4, CharCNNv5, CharCNNv6, CharCNNv7, CharCNNv10, CharCNNv11, CharCNNv13, CharCNNv14, CharCNNv15, CharCNNv16, CharCNNv17, CharCNNv18, CharCNNv19, CharCNNv20, CharCNNv21, CharCNNv24
from tqdm import tqdm  # Make sure tqdm is installed: pip install tqdm


# Parameters
MODEL_PATH = 'charcnnv6.pt'
WORDS_PATH = 'test_words.txt'
N_GAMES = 10000  # Number of games to simulate
MAX_FAILS = 6
MAX_WORD_LEN = 40  # <--- Add this parameter for max word length
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Letter to index mapping (1-26), 0 for mask, 263 for pad
alpha = 'abcdefghijklmnopqrstuvwxyz'
letter_to_idx = {c: i+1 for i, c in enumerate(alpha)}
idx_to_letter = {i+1: c for i, c in enumerate(alpha)}

# Helper to encode masked word and wrong guesses
# def encode_input(masked_word, wrong_guesses):
#     # masked_word: list of chars or '_' (length <= 40)
#     arr = np.zeros(40, dtype=np.int64)
#     for i, c in enumerate(masked_word):
#         if c == '_':
#             arr[i] = 0
#         else:
#             arr[i] = letter_to_idx[c]
#     # Pad with 263 if shorter than 40
#     if len(masked_word) < 40:
#         arr[len(masked_word):] = 263
#     # wrong_guesses: set of chars
#     wrong_mask = np.zeros(26, dtype=np.float32)
#     for i, c in enumerate(alpha):
#         if c in wrong_guesses:
#             wrong_mask[i] = 1.0
#     # Concatenate
#     x = np.concatenate([arr, wrong_mask]).reshape(1, 66)
#     return torch.tensor(x, dtype=torch.long, device=DEVICE)
def encode_input(masked_word, wrong_guesses):
    # masked_word: list of chars or '_' (length <= MAX_WORD_LEN)
    arr = np.zeros(MAX_WORD_LEN, dtype=np.int64)
    for i, c in enumerate(masked_word):
        if i >= MAX_WORD_LEN:
            break
        if c == '_':
            arr[i] = 0
        else:
            arr[i] = letter_to_idx[c]
    # Pad with 263 if shorter than MAX_WORD_LEN
    if len(masked_word) < MAX_WORD_LEN:
        arr[len(masked_word):] = 263
    # wrong_guesses: set of chars
    wrong_mask = np.zeros(26, dtype=np.float32)
    for i, c in enumerate(alpha):
        if c in wrong_guesses:
            wrong_mask[i] = 1.0
    # Concatenate
    x = np.concatenate([arr, wrong_mask]).reshape(1, MAX_WORD_LEN + 26)
    return torch.tensor(x, dtype=torch.long, device=DEVICE)


# def simulate_game(model, word):
#     word = word.strip()
#     masked = ['_' for _ in word]
#     guessed = set()
#     wrong_guesses = set()
#     fails = 0
#     while True:
#         # Prepare input
#         x = encode_input(masked, wrong_guesses)
#         with torch.no_grad():
#             probs = model(x).cpu().numpy().flatten()
#         # Mask out already guessed letters
#         for i, c in enumerate(alpha):
#             if c in guessed:
#                 probs[i] = -1
#         guess_idx = np.argmax(probs)
#         guess = alpha[guess_idx]
#         guessed.add(guess)
#         if guess in word:
#             for i, c in enumerate(word):
#                 if c == guess:
#                     masked[i] = guess
#             if '_' not in masked:
#                 return True  # Win
#         else:
#             wrong_guesses.add(guess)
#             fails += 1
#             if fails >= MAX_FAILS:
#                 return False  # Lose

# def simulate_game(model, word):
#     word = word.strip()
#     masked = ['_' for _ in word]
#     guessed = set()
#     wrong_guesses = set()
#     fails = 0

#     while True:
#         x = encode_input(masked, wrong_guesses)

#         with torch.no_grad():
#             logits = model(x)
#             if torch.isnan(logits).any() or torch.isinf(logits).any():
#                 print(f"[WARN] Invalid model output (NaN or Inf) for word: {word}")
#                 return False  # Treat as failed game

#             logits = logits.cpu().numpy().flatten()

#         # Mask out already guessed letters by setting them to -inf
#         for i, c in enumerate(alpha):
#             if c in guessed:
#                 logits[i] = -np.inf

#         if not np.isfinite(logits).any():
#             print(f"[WARN] All logits invalid for word: {word}")
#             return False  # Treat as failed game

#         guess_idx = np.argmax(logits)
#         guess = alpha[guess_idx]
#         guessed.add(guess)

#         if guess in word:
#             for i, c in enumerate(word):
#                 if c == guess:
#                     masked[i] = guess
#             if '_' not in masked:
#                 return True  # Win
#         else:
#             wrong_guesses.add(guess)
#             fails += 1
#             if fails >= MAX_FAILS:
#                 return False  # Lose

# def main():
#     # Load model
#     model = CharCNNv14().to(DEVICE)
#     model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
#     model.eval()

#     # Load words
#     with open(WORDS_PATH, 'r') as f:
#         words = [line.strip().lower() for line in f if line.strip()]

#     # np.random.seed(42)
#     sample_words = np.random.choice(words, size=N_GAMES, replace=False)

#     # Simulate with tqdm
#     wins = 0
#     for i, word in enumerate(tqdm(sample_words, desc="Simulating Games")):
#         try:
#             result = simulate_game(model, word)
#         except Exception as e:
#             print(f"Error simulating game for word: {word}, error: {e}")
#             continue
#         wins += int(result)
#         if (i+1) % 100 == 0:
#             tqdm.write(f"Simulated {i+1} games, current win rate: {wins/(i+1):.3f}")

#     print(f"Final accuracy over {N_GAMES} games: {wins/N_GAMES:.3f}")

# if __name__ == "__main__":
#     main() 
def simulate_game(model, word, verbose=False):
    word = word.strip()
    masked = ['_' for _ in word]
    guessed = set()
    wrong_guesses = set()
    fails = 0

    if verbose:
        print(f"\n[GAME START] Target word: {word}")

    while True:
        x = encode_input(masked, wrong_guesses)

        with torch.no_grad():
            logits = model(x)
            if torch.isnan(logits).any() or torch.isinf(logits).any():
                print(f"[WARN] Invalid model output (NaN or Inf) for word: {word}")
                return False  # Treat as failed game

            logits = logits.cpu().numpy().flatten()

        # Mask out already guessed letters by setting them to -inf
        for i, c in enumerate(alpha):
            if c in guessed:
                logits[i] = -np.inf

        if not np.isfinite(logits).any():
            print(f"[WARN] All logits invalid for word: {word}")
            return False  # Treat as failed game

        guess_idx = np.argmax(logits)
        guess = alpha[guess_idx]
        guessed.add(guess)

        if guess in word:
            for i, c in enumerate(word):
                if c == guess:
                    masked[i] = guess
            if verbose:
                print(f"[INFO] Guess '{guess}' was correct!")
        else:
            wrong_guesses.add(guess)
            fails += 1
            if verbose:
                print(f"[INFO] Guess '{guess}' was incorrect.")

        if verbose:
            print(f"Masked: {''.join(masked)} | Guessed: {sorted(guessed)} | Wrong: {sorted(wrong_guesses)} | Fails: {fails}/{MAX_FAILS}\n")

        if '_' not in masked:
            if verbose:
                print(f"[RESULT] Word guessed correctly: {word}")
            return True  # Win
        elif fails >= MAX_FAILS:
            if verbose:
                print(f"[RESULT] Failed to guess the word: {word}")
            return False  # Lose

# def main():
#     # Load model
#     model = CharCNNv14().to(DEVICE)
#     model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
#     model.eval()

#     # Load words
#     with open(WORDS_PATH, 'r') as f:
#         words = [line.strip().lower() for line in f if line.strip()]

#     sample_words = np.random.choice(words, size=N_GAMES, replace=False)

#     # Simulate with tqdm
#     wins = 0
#     for i, word in enumerate(tqdm(sample_words, desc="Simulating Games")):
#         try:
#             result = simulate_game(model, word, verbose=True)  # Change to True if you want to debug a specific game
#         except Exception as e:
#             print(f"Error simulating game for word: {word}, error: {e}")
#             continue
#         wins += int(result)
#         if (i+1) % 100 == 0:
#             tqdm.write(f"Simulated {i+1} games, current win rate: {wins/(i+1):.3f}")

#     print(f"Final accuracy over {N_GAMES} games: {wins/N_GAMES:.3f}")

from collections import defaultdict

# def main():
#     # Load model
#     model = CharCNNv15().to(DEVICE)
#     model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
#     model.eval()

#     # Load words
#     with open(WORDS_PATH, 'r') as f:
#         words = [line.strip().lower() for line in f if line.strip()]
#     np.random.seed(42)
#     sample_words = np.random.choice(words, size=N_GAMES, replace=False)

#     # Tracking
#     wins = 0
#     length_win_counter = defaultdict(int)
#     length_total_counter = defaultdict(int)

#     for i, word in enumerate(tqdm(sample_words, desc="Simulating Games")):
#         try:
#             result = simulate_game(model, word, verbose=False)
#         except Exception as e:
#             print(f"Error simulating game for word: {word}, error: {e}")
#             continue

#         word_len = len(word)
#         length_total_counter[word_len] += 1
#         length_win_counter[word_len] += int(result)
#         wins += int(result)

#         if (i + 1) % 100 == 0:
#             tqdm.write(f"Simulated {i+1} games, current win rate: {wins/(i+1):.3f}")

#     # Final summary
#     print(f"\nFinal accuracy over {N_GAMES} games: {wins/N_GAMES:.3f}\n")

#     print("Win Rate Breakdown by Word Length:")
#     for length in sorted(length_total_counter.keys()):
#         total = length_total_counter[length]
#         win = length_win_counter[length]
#         pct = 100.0 * win / total if total > 0 else 0.0
#         print(f"  Length {length}: {win}/{total} wins ({pct:.2f}%)")

def main():
    # Load model
    model = CharCNNv6().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    # Load words
    with open(WORDS_PATH, 'r') as f:
        words = [line.strip().lower() for line in f if line.strip()]
    # Filter words by MAX_WORD_LEN
    words = [w for w in words if len(w) <= MAX_WORD_LEN]
    if len(words) < N_GAMES:
        print(f"[WARN] Only {len(words)} words available after filtering by MAX_WORD_LEN={MAX_WORD_LEN}. Reducing N_GAMES to {len(words)}.")
        n_games = len(words)
    else:
        n_games = N_GAMES
    # np.random.seed(42)
    sample_words = np.random.choice(words, size=n_games, replace=False)

    # Tracking
    wins = 0
    length_win_counter = defaultdict(int)
    length_total_counter = defaultdict(int)

    for i, word in enumerate(tqdm(sample_words, desc="Simulating Games")):
        try:
            result = simulate_game(model, word, verbose=False)
        except Exception as e:
            print(f"Error simulating game for word: {word}, error: {e}")
            continue

        word_len = len(word)
        length_total_counter[word_len] += 1
        length_win_counter[word_len] += int(result)
        wins += int(result)

        if (i + 1) % 100 == 0:
            tqdm.write(f"Simulated {i+1} games, current win rate: {wins/(i+1):.3f}")

    # Final summary
    print(f"\nFinal accuracy over {n_games} games: {wins/n_games:.3f}\n")

    print("Win Rate Breakdown by Word Length:")
    for length in sorted(length_total_counter.keys()):
        total = length_total_counter[length]
        win = length_win_counter[length]
        pct = 100.0 * win / total if total > 0 else 0.0
        print(f"  Length {length}: {win}/{total} wins ({pct:.2f}%)")

if __name__ == "__main__":
    main()
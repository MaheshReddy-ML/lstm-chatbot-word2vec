import pandas as pd
import ast
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle


def load_data(path):
    df = pd.read_csv(path)

    dialogs = df["dialog"].apply(ast.literal_eval)

    sentences = []
    for conv in dialogs:
        for sentence in conv:
            sentences.append(sentence.lower())

    return sentences


def build_tokenizer(texts, vocab_size=10000):
    tokenizer = Tokenizer(num_words=vocab_size, oov_token="<OOV>")
    tokenizer.fit_on_texts(texts)

    with open("tokenizer.pkl", "wb") as f:
        pickle.dump(tokenizer, f)

    return tokenizer


def create_sequences(tokenizer, texts, max_len=30):

    sequences = []

    for line in texts:
        tokens = tokenizer.texts_to_sequences([line])[0]

        for i in range(1, len(tokens)):
            seq = tokens[:i+1]
            sequences.append(seq)

    sequences = pad_sequences(sequences, maxlen=max_len, padding="pre")

    X = sequences[:, :-1]
    y = sequences[:, -1]

    return X, y
from preprocess import load_data, build_tokenizer, create_sequences
from model import build_model

texts = load_data("data/train.csv")

tokenizer = build_tokenizer(texts)

X_train, y_train = create_sequences(tokenizer, texts)

vocab_size = min(10000, len(tokenizer.word_index) + 1)
seq_len = X_train.shape[1]

model = build_model(vocab_size, tokenizer, seq_len)

model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=64
)

model.save("chat_model.h5")

print("Model training finished")
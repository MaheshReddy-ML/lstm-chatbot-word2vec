import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

model = load_model("chat_model.h5")

with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

def generate(seed_text, next_words=20):

    for _ in range(next_words):

        token_list = tokenizer.texts_to_sequences([seed_text])[0]
        token_list = pad_sequences([token_list], maxlen=20, padding="pre")

        predicted = model.predict(token_list)
        word_id = predicted.argmax()

        word = tokenizer.index_word.get(word_id, "")

        seed_text += " " + word

    return seed_text


print(generate("hello"), end="\n\n")
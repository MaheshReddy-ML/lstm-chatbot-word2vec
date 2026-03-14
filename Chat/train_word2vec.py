from gensim.models import Word2Vec
from preprocess import load_data

texts = load_data("data/train.csv")

sentences = [s.split() for s in texts]

model = Word2Vec(
    sentences=sentences,
    vector_size=100,
    window=5,
    min_count=1,
    workers= 4
)

model.save("word2vec.model")
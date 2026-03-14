# LSTM Chatbot with Word2Vec

A conversational language model built using **classical NLP techniques**.
This project explores how dialogue models were implemented **before the transformer era**, combining **Word2Vec semantic embeddings** with an **LSTM sequence model** to generate chat-like responses.

The system learns conversational patterns from dialogue data and predicts the **next word in a sequence**, allowing it to generate responses based on user prompts.

---

# Project Overview

Natural language conversations require understanding both:

* **Semantic meaning of words**
* **Sequential context of dialogue**

This project solves these using a two-stage pipeline:

1. **Word2Vec** learns semantic relationships between words.
2. **LSTM sequence model** learns conversational patterns and sentence structure.

The result is a chatbot-style generator capable of producing coherent text based on input prompts.

---

# Architecture

↓ Tokenizer

↓ Word2Vec Embeddings

↓ Embedding Layer (Pretrained)

↓ LSTM Layer (128 units)

↓ Dropout (0.2)

↓ LSTM Layer (128 units)

↓ Dense Softmax Layer (Vocabulary Prediction)

---

# Key Features

* Pretrained **Word2Vec embeddings** for semantic word representation
* **Two-layer LSTM architecture** for sequence modeling
* **Temperature sampling** for more natural text generation
* Conversational dataset training pipeline
* Modular code structure (preprocessing, training, generation separated)

---

# Dataset

The model is trained on a **daily dialogue dataset** containing conversational exchanges.

Dataset characteristics:

* Dialogue-based conversations
* Multiple sentences per conversation
* Used to generate training sequences for next-word prediction

Training samples are created by progressively building sequences such as:

Example:

Input sequence:

```
how are
```

Target word:

```
you
```

This allows the model to learn conversational flow and sentence continuation.

---

# Training Configuration

| Parameter       | Value    |
| --------------- | -------- |
| Embedding Model | Word2Vec |
| Embedding Size  | 100      |
| LSTM Layers     | 2        |
| LSTM Units      | 128      |
| Batch Size      | 64       |
| Epochs          | 10       |
| Vocabulary Size | 10,000   |
| Sequence Length | 30       |

---

# Training Results

After training for **10 epochs**, the model achieved:

Accuracy: ~20%
Loss: ~4.5

For next-word prediction with a vocabulary of ~10k words, this is a reasonable performance for a classical LSTM language model trained on a relatively small dataset.

---

# Project Structure

```
Chat/
│
├── data/
│   └── train.csv
│
├── preprocess.py
├── train_word2vec.py
├── model.py
├── train.py
├── generate.py
│
├── tokenizer.pkl
├── word2vec.model
└── chat_model.h5
```

---

# Installation

Clone the repository:

```
git clone https://github.com/Maheshreddy-ML/lstm-chatbot-word2vec.git
cd lstm-chatbot-word2vec
```

Install dependencies:

```
pip install -r requirements.txt
```

---

# Usage

### Train Word2Vec embeddings

```
python train_word2vec.py
```

### Train the chatbot model

```
python train.py
```

### Generate chatbot responses

```
python generate.py
```

Example prompt:

```
how are you
```

Example output (varies due to temperature sampling):

```
how are you doing today i am glad to hear that
```

---

# Limitations

* Dataset size is relatively small (~11k dialogues)
* Model uses classical LSTM architecture
* Responses may occasionally repeat or drift off-topic

Modern transformer-based architectures typically achieve stronger performance.

---

# Future Improvements

Possible extensions for this project:

* Transformer-based chatbot model
* Attention mechanisms for sequence modeling
* Larger conversational datasets
* Web-based chatbot interface
* Fine-tuning embeddings during training

---

# Learning Goals

This project was built to explore the **core foundations of NLP sequence models**, including:

* Tokenization and text preprocessing
* Word embedding generation (Word2Vec)
* Sequence modeling with LSTM
* Probabilistic text generation

Understanding these classical techniques provides a strong foundation before moving into **transformer-based language models**.

---
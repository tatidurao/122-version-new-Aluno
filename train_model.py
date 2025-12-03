import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dropout, Dense
from tensorflow.keras.callbacks import EarlyStopping

# ----------------------------
# 1 - CARREGAR DATASET
# ----------------------------
df = pd.read_csv("./static/assets/data_files/tweet_emotions.csv")

sentences = df["content"].astype(str).tolist()
labels = df["sentiment"].tolist()

# Converter labels para valores numéricos
label_map = {label: idx for idx, label in enumerate(sorted(set(labels)))}
y = np.array([label_map[l] for l in labels])

num_classes = len(label_map)

# ----------------------------
# 2 - TOKENIZAÇÃO
# ----------------------------
vocab_size = 40000
max_length = 100

tokenizer = Tokenizer(num_words=vocab_size, oov_token="<OOV>")
tokenizer.fit_on_texts(sentences)

sequences = tokenizer.texts_to_sequences(sentences)
padded = pad_sequences(sequences, maxlen=max_length, padding="post", truncating="post")

X = np.array(padded)

# ----------------------------
# 3 - MODELO ATUALIZADO (TF 2.15+)
# ----------------------------
model = Sequential([
    Embedding(input_dim=vocab_size, output_dim=128),
    LSTM(128, return_sequences=False),
    Dropout(0.3),
    Dense(64, activation="relu"),
    Dropout(0.3),
    Dense(num_classes, activation="softmax")
])

model.compile(
    loss="sparse_categorical_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

model.summary()

# ----------------------------
# 4 - TREINAMENTO
# ----------------------------
es = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)

history = model.fit(
    X,
    y,
    epochs=10,
    batch_size=64,
    validation_split=0.2,
    callbacks=[es],
    verbose=1
)

# ----------------------------
# 5 - SALVAR MODELO E TOKENIZER
# ----------------------------
model.save("./static/assets/model_files/Tweet_Emotion.h5")

import pickle
with open("./static/assets/model_files/tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

# Salvar também o mapa de labels
with open("./static/assets/model_files/label_map.pkl", "wb") as f:
    pickle.dump(label_map, f)

print("Modelo treinado e salvo com sucesso!")

import pandas as pd
import numpy as np
import pickle

from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model

# ----------------------------
# 1. CARREGAR MODELO E OBJETOS TREINADOS
# ----------------------------

# Modelo treinado pelo train_model.py
model = load_model("./static/assets/model_files/Tweet_Emotion.h5")

# Tokenizer salvo no treinamento
with open("./static/assets/model_files/tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

# Mapa de labels salvo no treinamento
with open("./static/assets/model_files/label_map.pkl", "rb") as f:
    label_map = pickle.load(f)

# Inverter o mapa: índice -> label
inv_label_map = {v: k for k, v in label_map.items()}

max_length = 100

# ----------------------------
# 2. DICIONÁRIO DE EMOÇÕES E IMAGENS
# ----------------------------

emo_code_url = {
    "vazio": [0, "./static/assets/emoticons/Empty.png"],
    "tristeza": [1, "./static/assets/emoticons/Sadness.png"],
    "entusiasmo": [2, "./static/assets/emoticons/Enthusiasm.png"],
    "neutro": [3, "./static/assets/emoticons/Neutral.png"],
    "preocupacao": [4, "./static/assets/emoticons/Worry.png"],
    "surpresa": [5, "./static/assets/emoticons/Surprise.png"],
    "amor": [6, "./static/assets/emoticons/Love.png"],
    "diversao": [7, "./static/assets/emoticons/fun.png"],
    "odio": [8, "./static/assets/emoticons/hate.png"],
    "felicidade": [9, "./static/assets/emoticons/happiness.png"],
    "tedio": [10, "./static/assets/emoticons/boredom.png"],
    "alivio": [11, "./static/assets/emoticons/relief.png"],
    "raiva": [12, "./static/assets/emoticons/anger.png"],
}

# ----------------------------
# 3. FUNÇÃO DE PREDIÇÃO
# ----------------------------

def predict(text):
    """
    Recebe um texto e devolve:
    - nome da emoção (string)
    - caminho da imagem correspondente
    """

    if not text or text.strip() == "":
        return "", ""

    # Transformar texto em sequência numérica
    sequences = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(
        sequences,
        maxlen=max_length,
        padding="post",
        truncating="post"
    )

    # Previsão do modelo
    prediction = model.predict(padded)
    predicted_class_idx = int(np.argmax(prediction[0]))

    # Recuperar o rótulo de emoção pelo índice
    emotion_label = inv_label_map.get(predicted_class_idx, "neutro")

    # Tentar pegar a imagem diretamente pelo nome da emoção
    emotion_img_url = None
    if emotion_label in emo_code_url:
        emotion_img_url = emo_code_url[emotion_label][1]
    else:
        # Fallback: procurar pelo índice numérico
        for key, value in emo_code_url.items():
            if value[0] == predicted_class_idx:
                emotion_label = key
                emotion_img_url = value[1]
                break

    return emotion_label, emotion_img_url


# ----------------------------
# 4. FUNÇÃO PARA MOSTRAR ÚLTIMAS ENTRADAS
# ----------------------------

def show_entry():
    """
    Lê o arquivo data_entry.csv e retorna uma lista
    com as 3 últimas entradas (data, texto, emoção, imagem).
    """

    day_entry_list = pd.read_csv("./static/assets/data_files/data_entry.csv")

    # Inverter a ordem para pegar as últimas entradas
    day_entry_list = day_entry_list.iloc[::-1]

    # Se tiver menos de 3 entradas, ajusta pra não quebrar
    num_entries = min(len(day_entry_list), 3)

    entries = []
    for i in range(num_entries):
        date = day_entry_list['date'].values[i]
        entry_text = day_entry_list['text'].values[i]
        emotion = day_entry_list['emotion'].values[i]

        emotion_url = ""
        for key, value in emo_code_url.items():
            if key == emotion:
                emotion_url = value[1]
                break

        entries.append({
            "date": date,
            "entry": entry_text,
            "emotion": emotion,
            "emotion_url": emotion_url
        })

    return entries

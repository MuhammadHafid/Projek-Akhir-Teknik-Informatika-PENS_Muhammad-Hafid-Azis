from flask import Flask, request, jsonify, render_template
import re
from nltk.tokenize import word_tokenize
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
import os
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from flask_cors import CORS
import nltk

from v_apprepo.new_stopword import custom_stopwords
from synonym import list_synonyms

# Setup NLTK data path
nltk.data.path.append('/Users/muhammadhafidazis/nltk_data')

app = Flask(__name__)
CORS(app)

@app.route("/")
def home():
    return render_template("index.html")

# File paths
dataset_file = 'dataset/test_fix_qna_testcase.csv'
processed_file = 'processed_texts.pkl'
tfidf_file = 'tfidf_matrix_dataset.pkl'
vectorizer_file = 'vectorizer.pkl'

# Load dataset
dataset = pd.read_csv(dataset_file)
texts = dataset['Pertanyaan'].tolist()
synonym_tokens_query = []

# Fungsi untuk mengambil sinonim dari suatu kata (jika ada)
def get_synonyms(word, synonym_data=None):
    synonyms = {word}
    if synonym_data and word in synonym_data:
        synonyms.update(synonym_data[word])
    return list(synonyms)

# Preprocessing awal
def text_preprocessing(text):
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', '', text)
    return text.strip()

# Tokenisasi dan perluasan sinonim
def text_tokenizing(text):
    tokens = word_tokenize(text)
    synonym_tokens_query.clear()
    expanded_tokens = []
    for word in tokens:
        synonyms = get_synonyms(word, synonym_data=list_synonyms)
        expanded_tokens.extend(synonyms)
    synonym_tokens_query.extend(expanded_tokens)
    return expanded_tokens

# Stopword filtering
def text_filtering(tokens):
    return [word for word in tokens if word not in custom_stopwords]

# Stemming
def text_stemming(tokens):
    stemmer = StemmerFactory().create_stemmer()
    return [stemmer.stem(word) for word in tokens]

# Preprocessing dataset
if not os.path.exists(processed_file) or not os.path.exists(tfidf_file) or not os.path.exists(vectorizer_file):
    processed_texts = []
    for text in texts:
        text = text_preprocessing(text)
        tokens = text_tokenizing(text)
        filtered_tokens = text_filtering(tokens)
        stemmed_tokens = text_stemming(filtered_tokens)
        processed_texts.append(' '.join(stemmed_tokens))

# Menyimpan list teks yang sudah diproses ke dalam file .pkl.
    joblib.dump(processed_texts, processed_file)

# Menginisialisasi TfidfVectorizer, kombinasi unigram & big gram, pengurangan dimensi max_df & min_df
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_df=0.95, min_df=2)
    tfidf_matrix_dataset = vectorizer.fit_transform(processed_texts)
# Melatih (fit) vectorizer pada teks yang diproses dan mengubahnya menjadi matriks TF-IDF.
# `fit` mempelajari kosakata dan `transform` membuat matriks.

# Menyimpan matriks TF-IDF & Vectorizer dataset ke dalam file .pkl.
    joblib.dump(tfidf_matrix_dataset, tfidf_file)
    joblib.dump(vectorizer, vectorizer_file)
else:
    processed_texts = joblib.load(processed_file) # Memuat teks yang sudah diproses dari file.
    tfidf_matrix_dataset = joblib.load(tfidf_file)
    vectorizer = joblib.load(vectorizer_file)

@app.route("/chatbot", methods=["GET"])
def chatbot():
    query = request.args.get('msg')
    if not query:
        return jsonify({'message': 'Pertanyaan tidak boleh kosong.'}), 400
    processed_query = text_preprocessing(query)
    tokens_query = text_tokenizing(processed_query)
    filtered_tokens_query = text_filtering(tokens_query)
    stemmed_tokens_query = text_stemming(filtered_tokens_query)
    final_query_text = ' '.join(stemmed_tokens_query)

    # Mengubah query pengguna menjadi representasi TF-IDF menggunakan vectorizer yang sudah dilatih
    tfidf_matrix_query = vectorizer.transform([final_query_text])
    # Menghitung kemiripan kosinus antara query pengguna dan setiap pertanyaan di dataset
    cosine_similarities = cosine_similarity(tfidf_matrix_query, tfidf_matrix_dataset).flatten() # Menghitung kemiripan kosinus antara query dan semua pertanyaan dataset, lalu meratakan hasilnya menjadi array 1D.

    similarity_threshold = 0.6 # Menentukan ambang batas skor kemiripan. Jika skor di bawah ini, chatbot tidak mengerti.
    most_similar_idx = np.argmax(cosine_similarities) # Mendapatkan indeks pertanyaan di dataset dengan skor kemiripan tertinggi.
    highest_score = cosine_similarities[most_similar_idx] # Mendapatkan skor kemiripan tertinggi.

    if highest_score >= similarity_threshold:
        jawaban = dataset['Jawaban'][most_similar_idx]
        top_n = 5
        top_indices = np.argsort(cosine_similarities)[-top_n:][::-1]
        top_pertanyaan_skors = [
            {"pertanyaan": dataset['Pertanyaan'][i], "skor": round(float(cosine_similarities[i]), 4)}
            for i in top_indices
        ]
        return jsonify({'message': jawaban, 'related': top_pertanyaan_skors})
    else:
        return jsonify({'message': 'Maaf, saya tidak mengerti pertanyaan Anda.', 'related': []})

if __name__ == "__main__":
    app.run(debug=True, port=8000)
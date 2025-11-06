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
from scipy.sparse import vstack
from v_apprepo.new_stopword import custom_stopwords
from synonym import list_synonyms
from flask_cors import CORS
import nltk

# Setup NLTK data path
nltk.data.path.append('/Users/muhammadhafidazis/nltk_data')

app = Flask(__name__)
CORS(app)

# File paths
dataset_file = 'dataset/new_qna_testcase.csv'
processed_file = 'processed_texts.pkl'
tfidf_file = 'tfidf_matrix_dataset.pkl'

# Load dataset
dataset = pd.read_csv(dataset_file)
texts = dataset['Pertanyaan'].tolist()
synonym_tokens_query = []

# Synonym function
# def get_synonyms(word, synonym_data=None):
#     synonyms = set()
#     if synonym_data and word in synonym_data:
#         synonyms.update(synonym_data[word])
#     else:
#         return [word]
#     return list(synonyms)

def get_synonyms(word, synonym_data=None):
    synonyms = {word}  # Selalu sertakan kata asli
    if synonym_data and word in synonym_data:
        synonyms.update(synonym_data[word])  # Tambahkan sinonim jika ada
    return list(synonyms)


# Preprocessing functions
def text_preprocessing(text):
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', '', text)
    return text.strip()

# def text_tokenizing(text):
#     tokens = word_tokenize(text)
#     synonym_tokens_query.clear()
#     for word in tokens:
#         synonyms = get_synonyms(word, synonym_data=list_synonyms)
#         synonym_tokens_query.extend(synonyms)
#     return tokens

def text_tokenizing(text):
    tokens = word_tokenize(text)
    synonym_tokens_query.clear()
    expanded_tokens = []
    
    for word in tokens:
        synonyms = get_synonyms(word, synonym_data=list_synonyms)
        expanded_tokens.extend(synonyms)  # Tambahkan sinonim ke dalam daftar token

    synonym_tokens_query.extend(expanded_tokens)  # Simpan hasil sinonim di variabel global
    return expanded_tokens  # Gunakan daftar token yang telah diperluas


def text_filtering(tokens):
    return [word for word in tokens if word not in custom_stopwords]

def text_stemming(tokens):
    stemmer = StemmerFactory().create_stemmer()
    return [stemmer.stem(word) for word in tokens]

# Processing dataset and vectorizing
if not os.path.exists(processed_file) or not os.path.exists(tfidf_file):
    processed_texts = []
    for text in texts:
        text = text_preprocessing(text)
        tokens = text_tokenizing(text)
        filtered_tokens = text_filtering(tokens)
        stemmed_tokens = text_stemming(filtered_tokens)
        processed_texts.append(' '.join(stemmed_tokens))
    joblib.dump(processed_texts, processed_file)

    vectorizer = TfidfVectorizer()
    tfidf_matrix_dataset = vectorizer.fit_transform(processed_texts)
    joblib.dump(tfidf_matrix_dataset, tfidf_file)
else:
    processed_texts = joblib.load(processed_file)
    tfidf_matrix_dataset = joblib.load(tfidf_file)

@app.route("/chatbot", methods=["GET"])
def chatbot():
    query = request.args.get('msg')

    if not query:
        return jsonify({'message': 'Invalid input format. Include "msg" in the request.'}), 400

    processed_query = text_preprocessing(query)
    tokens_query = text_tokenizing(processed_query)
    filtered_tokens_query = text_filtering(tokens_query)
    stemmed_tokens_query = text_stemming(filtered_tokens_query)
    # processed_query = ' '.join(stemmed_tokens_query)
    processed_query = ' '.join(synonym_tokens_query)  # Gunakan sinonim yang sudah diperluas

    vectorizer = TfidfVectorizer()
    vectorizer.fit(processed_texts)
    tfidf_matrix_query = vectorizer.transform([processed_query])

    # Combining query with dataset
    tfidf_matrix = vstack([tfidf_matrix_dataset, tfidf_matrix_query])
    cosine_similarities = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1])

    similarity_threshold = 0.6
    above_threshold_indices = np.where(cosine_similarities > similarity_threshold)[0]

    if len(above_threshold_indices) > 0:
        most_similar_idx = np.argmax(cosine_similarities)
        most_similar_text = texts[most_similar_idx] if most_similar_idx < len(texts) else "Pertanyaan tidak ditemukan."
        jawaban = dataset['Jawaban'][most_similar_idx] if most_similar_idx < len(dataset['Jawaban']) else "Jawaban tidak ditemukan."
        response = {
            'most_similar_question': most_similar_text,
            'message': jawaban
        }
    else:
        response = {'message': 'Maaf, saya tidak mengerti pertanyaan Anda.'}

    return jsonify(response)

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=8000, debug=True)

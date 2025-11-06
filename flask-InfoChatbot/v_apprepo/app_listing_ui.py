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

nltk.data.path.append('/Users/muhammadhafidazis/nltk_data')

app = Flask(__name__)
CORS(app)

@app.route("/")
def home():
    return render_template("index.html")

# File paths
dataset_file = 'dataset/new_qna_testcase.csv'
processed_file = 'processed_texts.pkl'
tfidf_file = 'tfidf_matrix_dataset.pkl'
vectorizer_file = 'vectorizer.pkl'

# Load dataset
dataset = pd.read_csv(dataset_file)
texts = dataset['Pertanyaan'].tolist()
synonym_tokens_query = []

def get_synonyms(word, synonym_data=None):
    synonyms = {word}
    if synonym_data and word in synonym_data:
        synonyms.update(synonym_data[word])
    return list(synonyms)

def text_preprocessing(text):
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', '', text)
    return text.strip()

def text_tokenizing(text):
    tokens = word_tokenize(text)
    synonym_tokens_query.clear()
    expanded_tokens = []
    for word in tokens:
        synonyms = get_synonyms(word, synonym_data=list_synonyms)
        expanded_tokens.extend(synonyms)
    synonym_tokens_query.extend(expanded_tokens)
    return expanded_tokens

def text_filtering(tokens):
    return [word for word in tokens if word not in custom_stopwords]

def text_stemming(tokens):
    stemmer = StemmerFactory().create_stemmer()
    return [stemmer.stem(word) for word in tokens]

def format_answer(text):
    lines = text.strip().split('\n')
    if len(lines) > 1:
        formatted = '<ul>'
        for line in lines:
            clean_line = line.strip()
            if clean_line.startswith(('-', '*', '•', '1.', '2.', '3.')):  # Deteksi bullet
                clean_line = re.sub(r'^[-•*0-9. ]+', '', clean_line)
            formatted += f'<li>{clean_line}</li>'
        formatted += '</ul>'
        return formatted
    return text

# Preprocessing & vectorizing
if not os.path.exists(processed_file) or not os.path.exists(tfidf_file) or not os.path.exists(vectorizer_file):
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
    joblib.dump(vectorizer, vectorizer_file)
else:
    processed_texts = joblib.load(processed_file)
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

    tfidf_matrix_query = vectorizer.transform([final_query_text])
    cosine_similarities = cosine_similarity(tfidf_matrix_query, tfidf_matrix_dataset).flatten()

    similarity_threshold = 0.6
    most_similar_idx = np.argmax(cosine_similarities)
    highest_score = cosine_similarities[most_similar_idx]

    if highest_score >= similarity_threshold:
        jawaban = dataset['Jawaban'][most_similar_idx]
        formatted_jawaban = format_answer(jawaban)
        return jsonify({'message': formatted_jawaban})
    else:
        return jsonify({'message': 'Maaf, saya tidak mengerti pertanyaan Anda.'})

if __name__ == "__main__":
    app.run(debug=True, port=8000)

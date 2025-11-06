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

nltk.data.path.append('/Users/muhammadhafidazis/nltk_data')

app = Flask(__name__)
CORS(app)

@app.route("/")
def home():
    return render_template("index.html")

dataset_file = 'dataset/test_fix_qna_testcase.csv'
processed_file = 'processed_texts.pkl'
tfidf_file = 'tfidf_matrix_dataset.pkl'
vectorizer_file = 'vectorizer.pkl'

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

if not os.path.exists(processed_file) or not os.path.exists(tfidf_file) or not os.path.exists(vectorizer_file):
    processed_texts = []
    for text in texts:
        text = text_preprocessing(text)
        tokens = text_tokenizing(text)
        filtered_tokens = text_filtering(tokens)
        stemmed_tokens = text_stemming(filtered_tokens)
        processed_texts.append(' '.join(stemmed_tokens))

    joblib.dump(processed_texts, processed_file)

    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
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

    top_n = 5
    top_indices = np.argsort(cosine_similarities)[-top_n:][::-1]
    top_pertanyaan_skors = [
        {
            "pertanyaan": dataset['Pertanyaan'][i],
            "skor": round(float(cosine_similarities[i]), 4)
        }
        for i in top_indices
    ]

    if highest_score >= similarity_threshold:
        jawaban = dataset['Jawaban'][most_similar_idx]
        return jsonify({
            'message': jawaban,
            'related': top_pertanyaan_skors
        })
    else:
        # Tetap kirim related dalam key terpisah untuk debugging/logging
        return jsonify({
            'message': 'Maaf, saya tidak mengerti pertanyaan Anda.',
            'related': [],
            'debug_top_match': top_pertanyaan_skors
        })


if __name__ == "__main__":
    app.run(debug=True, port=8000)
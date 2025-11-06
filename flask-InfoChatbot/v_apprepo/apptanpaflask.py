# Import libraries yang dibutuhkan
import re
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
import os
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import vstack
import nltk

# Setup NLTK path jika perlu (optional jika sudah di-download di Google Colab)
nltk.download('punkt')

# Inisialisasi Dataset
dataset = pd.read_csv('/content/qna_komcad.csv')
texts = dataset['Pertanyaan'].tolist()
synonym_tokens_query = []

# Fungsi synonym
def get_synonyms(word, synonym_data=None):
    synonyms = set()
    if synonym_data and word in synonym_data:
        synonyms.update(synonym_data[word])
    else:
        return [word]
    return list(synonyms)

# Fungsi preprocessing teks
def text_preprocessing(text):
    if isinstance(text, float):
        text = str(text)
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = text.strip()
    return text

def text_tokenizing(text):
    tokens = word_tokenize(text)
    synonym_tokens_query.clear()
    for word in tokens:
        synonyms = get_synonyms(word, synonym_data=list_synonyms)
        synonym_tokens_query.extend(synonyms)
    return tokens

def text_filtering(tokens):
    tokens = [word for word in tokens if word not in custom_stopwords]
    return tokens

def text_stemming(tokens):
    stemmer = StemmerFactory().create_stemmer()
    stemmed_tokens = [stemmer.stem(word) for word in tokens]
    return stemmed_tokens

# Text preprocessing dataset
processed_texts = []
for text in texts:
    text = text_preprocessing(text)
    tokens = text_tokenizing(text)
    filtered_tokens = text_filtering(tokens)
    stemmed_tokens = text_stemming(filtered_tokens)
    processed_text = ' '.join(stemmed_tokens)
    processed_texts.append(processed_text)

# Fungsi utama chatbot tanpa Flask
def chatbot_response(query):
    processed_query = text_preprocessing(query)
    tokens_query = text_tokenizing(processed_query)
    filtered_tokens_query = text_filtering(tokens_query)
    stemmed_tokens_query = text_stemming(filtered_tokens_query)
    processed_query = ' '.join(stemmed_tokens_query)

    # tf idf vectorizer
    vectorizer = TfidfVectorizer()
    tfidf_matrix_dataset = vectorizer.fit_transform(processed_texts)
    tfidf_matrix_query = vectorizer.transform([processed_query])
    tfidf_matrix = vstack([tfidf_matrix_dataset, tfidf_matrix_query])

    cosine_similarities = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1])

    similarity_threshold = 0.5
    above_threshold_indices = np.where(cosine_similarities > similarity_threshold)[0]

    if len(above_threshold_indices) > 0:
        most_similar_idx = np.argmax(cosine_similarities)
        jawaban = dataset['Jawaban'][most_similar_idx]
        return jawaban
    else:
        return 'Maaf, saya tidak mengerti pertanyaan Anda.'

# Contoh pengujian di Google Colab
query = input("Masukkan pertanyaan: ")
response = chatbot_response(query)
print("Jawaban:", response)
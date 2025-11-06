import pandas as pd
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import re
from nltk.tokenize import word_tokenize
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
import matplotlib.pyplot as plt
import seaborn as sns

# Import stopwords & synonym list sesuai project kamu
from v_apprepo.new_stopword import custom_stopwords
from synonym import list_synonyms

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
    expanded_tokens = []
    for word in tokens:
        synonyms = get_synonyms(word, synonym_data=list_synonyms)
        expanded_tokens.extend(synonyms)
    return expanded_tokens

def text_filtering(tokens):
    return [word for word in tokens if word not in custom_stopwords]

def text_stemming(tokens):
    stemmer = StemmerFactory().create_stemmer()
    return [stemmer.stem(word) for word in tokens]

# -------------------------
# === Step 1: Load Training Data
# -------------------------
train_df = pd.read_csv('dataset/train_dataset.csv')
train_questions = train_df['Pertanyaan'].tolist()
train_labels = train_df['Kategori'].tolist()

# Preprocessing training data
processed_train = []
for q in train_questions:
    q = text_preprocessing(q)
    q_tokens = text_tokenizing(q)
    q_filtered = text_filtering(q_tokens)
    q_stemmed = text_stemming(q_filtered)
    processed_train.append(' '.join(q_stemmed))

# TF-IDF vectorizer
vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_df=0.95, min_df=2)
tfidf_matrix_dataset = vectorizer.fit_transform(processed_train)

# -------------------------
# === Step 2: Load Test Data & Evaluasi
# -------------------------
test_df = pd.read_csv('dataset/test_dataset.csv')
test_questions = test_df['Pertanyaan'].tolist()
true_labels = test_df['Kategori'].tolist()

predicted_labels = []

for query in test_questions:
    q = text_preprocessing(query)
    q_tokens = text_tokenizing(q)
    q_filtered = text_filtering(q_tokens)
    q_stemmed = text_stemming(q_filtered)
    processed_q = ' '.join(q_stemmed)

    query_vector = vectorizer.transform([processed_q])
    cosine_similarities = cosine_similarity(query_vector, tfidf_matrix_dataset).flatten()
    most_similar_idx = np.argmax(cosine_similarities)
    predicted_label = train_labels[most_similar_idx]
    predicted_labels.append(predicted_label)

# -------------------------
# === Step 3: Evaluasi (Confusion Matrix + Metrics)
# -------------------------
label_encoder = LabelEncoder()
y_true = label_encoder.fit_transform(true_labels)
y_pred = label_encoder.transform(predicted_labels)

# Print hasil evaluasi
print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))

print("\nAccuracy:", accuracy_score(y_true, y_pred))

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=label_encoder.classes_))

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=label_encoder.classes_,
            yticklabels=label_encoder.classes_)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix Chatbot Evaluation')
plt.tight_layout()
plt.savefig('confusion_matrix_chatbot.png')  # untuk dimasukkan ke paper
plt.show()
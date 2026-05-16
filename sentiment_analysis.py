#!/usr/bin/env python3
"""
Sentiment Analysis Tool
A text-based sentiment classifier using NLTK movie_reviews dataset.
"""

import re
import string
import nltk
import joblib
import numpy as np

from nltk.corpus import movie_reviews, stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

# ── 1. IMPORTS & SETUP ───────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("   SENTIMENT ANALYSIS TOOL")
print("=" * 60)

print("\n[1/4] Loading and preprocessing data...")

for pkg in ['movie_reviews', 'stopwords', 'punkt', 'punkt_tab', 'wordnet', 'averaged_perceptron_tagger']:
    nltk.download(pkg, quiet=True)

stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

# ── 2. DATA LOADING & PREPROCESSING ───────────────────────────────────────────
def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\d+', '', text)
    tokens = word_tokenize(text)
    tokens = [stemmer.stem(lemmatizer.lemmatize(word)) for word in tokens if word not in stop_words]
    return ' '.join(tokens)

print("Loading movie_reviews corpus...")
fileids = movie_reviews.fileids()
pos_files = [f for f in fileids if f.startswith('pos')]
neg_files = [f for f in fileids if f.startswith('neg')]

pos_texts = [movie_reviews.raw(f) for f in pos_files]
neg_texts = [movie_reviews.raw(f) for f in neg_files]

X = pos_texts + neg_texts
y = ['positive'] * len(pos_texts) + ['negative'] * len(neg_texts)

print(f"Total samples: {len(X)} (positive: {len(pos_texts)}, negative: {len(neg_texts)})")

print("Cleaning text data (this may take a moment)...")
X_cleaned = [clean_text(text) for text in X]

print("\n--- Sample Raw vs Cleaned Text ---")
for i in range(5):
    print(f"\n[{i+1}] RAW:    {X[i][:100]}...")
    print(f"    CLEANED: {X_cleaned[i][:100]}...")

# ── 3. FEATURE EXTRACTION ─────────────────────────────────────────────────────
print("\n[2/4] Extracting features...")

X_train, X_test, y_train, y_test = train_test_split(
    X_cleaned, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")

print("\nVectorizing with CountVectorizer...")
count_vec = CountVectorizer(max_features=5000)
X_train_count = count_vec.fit_transform(X_train)
X_test_count = count_vec.transform(X_test)

print("Vectorizing with TfidfVectorizer...")
tfidf_vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X_train_tfidf = tfidf_vec.fit_transform(X_train)
X_test_tfidf = tfidf_vec.transform(X_test)

# ── 4. MODEL TRAINING & EVALUATION ────────────────────────────────────────────
print("\n[3/4] Training classifiers...")

results = []

def evaluate_model(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    report = classification_report(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    return acc, f1, report, cm

print("\n--- Training MultinomialNB with CountVectorizer ---")
nb_count = MultinomialNB(alpha=1.0)
nb_count.fit(X_train_count, y_train)
acc, f1, report, cm = evaluate_model("NB + Count", nb_count, X_test_count, y_test)
print(f"Accuracy: {acc:.4f} | F1: {f1:.4f}")
print("\nClassification Report:")
print(report)
print("Confusion Matrix:")
print(f"               Predicted")
print(f"               Neg    Pos")
print(f"Actual Neg    {cm[0][0]:4d}  {cm[0][1]:4d}")
print(f"       Pos    {cm[1][0]:4d}  {cm[1][1]:4d}")
results.append(("MultinomialNB", "CountVectorizer", acc, f1, nb_count, count_vec))

print("\n--- Training MultinomialNB with TfidfVectorizer ---")
nb_tfidf = MultinomialNB(alpha=1.0)
nb_tfidf.fit(X_train_tfidf, y_train)
acc, f1, report, cm = evaluate_model("NB + TFIDF", nb_tfidf, X_test_tfidf, y_test)
print(f"Accuracy: {acc:.4f} | F1: {f1:.4f}")
print("\nClassification Report:")
print(report)
print("Confusion Matrix:")
print(f"               Predicted")
print(f"               Neg    Pos")
print(f"Actual Neg    {cm[0][0]:4d}  {cm[0][1]:4d}")
print(f"       Pos    {cm[1][0]:4d}  {cm[1][1]:4d}")
results.append(("MultinomialNB", "TfidfVectorizer", acc, f1, nb_tfidf, tfidf_vec))

print("\n--- Training LogisticRegression with CountVectorizer ---")
lr_count = LogisticRegression(max_iter=1000, C=1.0, solver='lbfgs')
lr_count.fit(X_train_count, y_train)
acc, f1, report, cm = evaluate_model("LR + Count", lr_count, X_test_count, y_test)
print(f"Accuracy: {acc:.4f} | F1: {f1:.4f}")
print("\nClassification Report:")
print(report)
print("Confusion Matrix:")
print(f"               Predicted")
print(f"               Neg    Pos")
print(f"Actual Neg    {cm[0][0]:4d}  {cm[0][1]:4d}")
print(f"       Pos    {cm[1][0]:4d}  {cm[1][1]:4d}")
results.append(("LogisticRegression", "CountVectorizer", acc, f1, lr_count, count_vec))

print("\n--- Training LogisticRegression with TfidfVectorizer ---")
lr_tfidf = LogisticRegression(max_iter=1000, C=1.0, solver='lbfgs')
lr_tfidf.fit(X_train_tfidf, y_train)
acc, f1, report, cm = evaluate_model("LR + TFIDF", lr_tfidf, X_test_tfidf, y_test)
print(f"Accuracy: {acc:.4f} | F1: {f1:.4f}")
print("\nClassification Report:")
print(report)
print("Confusion Matrix:")
print(f"               Predicted")
print(f"               Neg    Pos")
print(f"Actual Neg    {cm[0][0]:4d}  {cm[0][1]:4d}")
print(f"       Pos    {cm[1][0]:4d}  {cm[1][1]:4d}")
results.append(("LogisticRegression", "TfidfVectorizer", acc, f1, lr_tfidf, tfidf_vec))

best = max(results, key=lambda x: x[3])
best_clf, best_vec_name, best_acc, best_f1, best_model, best_vectorizer = best

print(f"\n>>> Best Model: {best_clf} + {best_vec_name}")
print(f">>> Accuracy: {best_acc:.4f} | F1: {best_f1:.4f}")

model_data = {'model': best_model, 'vectorizer': best_vectorizer, 'clean_func': clean_text}
joblib.dump(model_data, 'best_model.pkl')
print("Saved best model to best_model.pkl")

# ── 5. CLI INTERFACE ──────────────────────────────────────────────────────────
print("\n[4/4] Launching CLI...")

def ascii_bar(prob, max_blocks=12):
    blocks = int(round(prob * max_blocks))
    return '█' * blocks + '░' * (max_blocks - blocks)

model = model_data['model']
vectorizer = model_data['vectorizer']

header = f"""
============================================
   SENTIMENT ANALYSIS TOOL
   Model: {best_clf} + {best_vec_name}
   Accuracy: {best_acc*100:.1f}% | F1: {best_f1:.3f}
============================================
"""

print(header)

while True:
    try:
        user_input = input("\nEnter text to analyze (or 'quit' to exit):\n> ").strip()
    except EOFError:
        break

    if not user_input:
        print("Result:\n  Please enter some text to analyze.")
        continue

    if user_input.lower() in ['quit', 'exit', 'q']:
        print("\nGoodbye!")
        break

    cleaned = clean_text(user_input)
    vec = vectorizer.transform([cleaned])
    pred = model.predict(vec)[0]
    proba = model.predict_proba(vec)[0]
    classes = list(model.classes_)
    pos_idx = classes.index('positive')
    neg_idx = classes.index('negative')
    pos_prob = proba[pos_idx]
    neg_prob = proba[neg_idx]
    confidence = max(pos_prob, neg_prob) * 100

    sentiment = pred.upper()
    symbol = "✓" if pred == 'positive' else "✗"

    print(f"""
Result:
  Text     : "{user_input}"
  Sentiment: {sentiment} {symbol} (confidence: {confidence:.1f}%)

  Probability breakdown:
    Positive : {ascii_bar(pos_prob)} {pos_prob*100:.1f}%
    Negative : {ascii_bar(neg_prob)} {neg_prob*100:.1f}%""")
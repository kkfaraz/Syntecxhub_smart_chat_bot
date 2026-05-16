# 🧠 Syntecxhub — Sentiment Analysis Tool

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4.0-orange?style=for-the-badge&logo=scikit-learn)
![NLTK](https://img.shields.io/badge/NLTK-3.8.1-green?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Active-brightgreen?style=for-the-badge)

**A classical NLP pipeline that classifies text as Positive or Negative**  
**using Naive Bayes and Logistic Regression — no deep learning required.**

[Features](#-features) • [Installation](#-installation) • [Usage](#-usage) • [Results](#-results) • [Structure](#-project-structure)

</div>

---

## 📌 Overview

This tool implements a full end-to-end **Sentiment Analysis** pipeline entirely in pure Python:

1. **Loads** NLTK's `movie_reviews` corpus (2,000 labeled reviews)
2. **Preprocesses** text — cleans, tokenizes, lemmatizes
3. **Vectorizes** with CountVectorizer and TF-IDF
4. **Trains** Naive Bayes & Logistic Regression classifiers
5. **Evaluates** with accuracy, F1, precision, recall, confusion matrix
6. **Launches** an interactive terminal CLI for real-time predictions

No PyTorch. No TensorFlow. No internet needed after first run.

---

## ✨ Features

| Feature | Detail |
|---|---|
| 📥 Auto data download | NLTK corpora downloaded on first run |
| 🧹 Text cleaning | Lowercase, HTML strip, URL remove, lemmatize |
| 📊 Two vectorizers | CountVectorizer & TF-IDF (bigrams) |
| 🤖 Two classifiers | Multinomial Naive Bayes & Logistic Regression |
| 📈 Full evaluation | Accuracy, F1, classification report, confusion matrix |
| 💾 Model persistence | Best model auto-saved as `best_model.pkl` |
| 🖥️ Live CLI | Interactive terminal with confidence % and ASCII bars |

---

## ⚙️ Installation

### Prerequisites
- Python 3.8 or higher
- pip

### Step 1 — Clone the repository
```bash
git clone https://github.com/Syntecxhub/Syntecxhub_Sentiment_Analysis_Tool.git
cd Syntecxhub_Sentiment_Analysis_Tool
```

### Step 2 — Install dependencies
```bash
pip install -r requirements.txt
```

> NLTK corpora are downloaded automatically on first run (requires internet once).

---

## 🚀 Usage

Run the full pipeline with a single command:

```bash
python sentiment_analysis.py
```

The script will:
1. Download and preprocess data
2. Train all model combinations
3. Print evaluation results
4. Launch the interactive CLI

---

## 🖥️ Example Session

```
╔══════════════════════════════════════════════════════════╗
║        Syntecxhub — Sentiment Analysis Tool              ║
║        github.com/Syntecxhub                             ║
╚══════════════════════════════════════════════════════════╝

[1/4] Loading and preprocessing data...
      Loaded 2000 reviews  (pos=1000, neg=1000)

[2/4] Extracting features...
      Vectorizers ready. Train=1600, Test=400

[3/4] Training classifiers...

  ┌─ Naive Bayes  +  CountVectorizer
  │  Accuracy : 82.25%   F1 : 0.8224
  │  ...

  ┌─ Logistic Regression  +  TF-IDF  ★ BEST
  │  Accuracy : 88.00%   F1 : 0.8800
  │  ...

  ✔ Best model saved → best_model.pkl
    (Logistic Regression + TF-IDF, F1=0.8800)

[4/4] Launching CLI...

  Model    : Logistic Regression  +  TF-IDF
  Best F1  : 88.0%
  Type 'quit' / 'exit' / 'q' to stop.

════════════════════════════════════════════════════════════

  Enter text → This movie was absolutely fantastic!

  ┌────────────────────────────────────────────────────────
  │  Input     : "This movie was absolutely fantastic!"
  │  Sentiment : POSITIVE ✅   (confidence: 96.3%)
  │
  │  Positive  ████████████████████  96.3%
  │  Negative  █░░░░░░░░░░░░░░░░░░░   3.7%
  └────────────────────────────────────────────────────────

  Enter text → The plot was dull and the acting was terrible.

  ┌────────────────────────────────────────────────────────
  │  Input     : "The plot was dull and the acting was terrible."
  │  Sentiment : NEGATIVE ❌   (confidence: 91.8%)
  │
  │  Positive  ██░░░░░░░░░░░░░░░░░░   8.2%
  │  Negative  ██████████████████░░  91.8%
  └────────────────────────────────────────────────────────

  Enter text → quit

  Goodbye! 👋
```

---

## 📊 Results

Expected performance on NLTK `movie_reviews` corpus:

| Model | Vectorizer | Accuracy | F1 Score |
|---|---|---|---|
| Naive Bayes | CountVectorizer | ~82% | ~0.82 |
| Naive Bayes | TF-IDF | ~84% | ~0.84 |
| Logistic Regression | CountVectorizer | ~86% | ~0.86 |
| **Logistic Regression** | **TF-IDF** | **~88%** | **~0.88** ⭐ |

> Results may vary slightly due to random_state in train/test split.

---

## 📁 Project Structure

```
Syntecxhub_Sentiment_Analysis_Tool/
│
├── sentiment_analysis.py   # Main script — all pipeline logic
├── requirements.txt        # Python dependencies
├── LICENSE                 # MIT License
├── README.md               # This file
└── best_model.pkl          # Auto-generated after first run
```

### Code Sections in `sentiment_analysis.py`

```python
# ── 1. IMPORTS & SETUP ──────────────────────────────────────
# ── 2. DATA LOADING & PREPROCESSING ─────────────────────────
# ── 3. FEATURE EXTRACTION ────────────────────────────────────
# ── 4. MODEL TRAINING & EVALUATION ───────────────────────────
# ── 5. CLI INTERFACE ─────────────────────────────────────────
```

---

## 🔧 How It Works

### Text Preprocessing Pipeline
```
Raw Text
   │
   ▼
Lowercase  →  Strip HTML/URLs  →  Remove punctuation & digits
   │
   ▼
Tokenize (NLTK word_tokenize)
   │
   ▼
Remove stopwords  →  Lemmatize (WordNetLemmatizer)
   │
   ▼
Cleaned Token String
```

### Model Pipeline
```
Cleaned Text
   │
   ├── CountVectorizer (5000 features)
   │      ├── Naive Bayes
   │      └── Logistic Regression
   │
   └── TF-IDF Vectorizer (5000 features, bigrams)
          ├── Naive Bayes
          └── Logistic Regression ← Best model ⭐
```

---

## 📦 Dependencies

| Package | Version | Purpose |
|---|---|---|
| `nltk` | 3.8.1 | Tokenization, corpora, stopwords, lemmatizer |
| `scikit-learn` | 1.4.0 | Vectorizers, classifiers, metrics |
| `joblib` | 1.3.2 | Model serialization |
| `numpy` | 1.26.0 | Numerical operations |

---

## 🤝 Contributing

Contributions are welcome!

1. Fork the repo
2. Create your feature branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m 'Add your feature'`
4. Push to the branch: `git push origin feature/your-feature`
5. Open a Pull Request

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 👨‍💻 Author

**Syntecxhub**  
GitHub: [@Syntecxhub](https://github.com/Syntecxhub)

---

<div align="center">

⭐ **Star this repo if you found it helpful!** ⭐

</div>

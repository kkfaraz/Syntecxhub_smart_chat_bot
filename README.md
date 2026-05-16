# Sentiment Analysis Tool

A Python-based text classification tool that analyzes the sentiment of user-provided text as positive or negative. Built using NLTK's movie_reviews corpus and scikit-learn classifiers.

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Usage

```bash
python sentiment_analysis.py
```

The tool will:
1. Download required NLTK data
2. Load and preprocess the movie_reviews dataset
3. Train multiple classifier + vectorizer combinations
4. Display evaluation metrics for each
5. Save the best model
6. Launch an interactive CLI for sentiment analysis

---

## Example Session

```
============================================
   SENTIMENT ANALYSIS TOOL
   Model: LogisticRegression + TfidfVectorizer
   Accuracy: 87.4% | F1: 0.874
============================================

Enter text to analyze (or 'quit' to exit):
> This movie was absolutely amazing, I loved every minute of it!

Result:
  Text     : "This movie was absolutely amazing, I loved every minute of it!"
  Sentiment: POSITIVE ✓ (confidence: 92.3%)

  Probability breakdown:
    Positive : ████████████ 92.3%
    Negative : ███          7.7%

Enter text to analyze (or 'quit' to exit):
> quit

Goodbye!
```

---

## Expected Performance

| Classifier           | Expected Accuracy |
|---------------------|-------------------|
| MultinomialNB       | ~82–85%          |
| LogisticRegression  | ~86–89%          |

The best performing model is automatically saved to `best_model.pkl`.
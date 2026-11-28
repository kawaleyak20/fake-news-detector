# Fake News Detection System 🔍

A beginner-friendly machine learning project that classifies news articles as **FAKE** or **TRUE** using Logistic Regression and TF-IDF vectorization. Built with the Kaggle Fake and Real News Dataset (~45,000 articles).

## 📋 Project Overview

This notebook demonstrates a complete ML pipeline in a single Jupyter notebook — perfect for learning and interviews.

**What You'll Learn:**
- Loading and merging multiple CSV files
- Adding labels for supervised learning
- Why shuffling data matters
- Text preprocessing
- TF-IDF feature extraction
- Logistic Regression training
- Model evaluation with confusion matrix

## 📁 Files

```
fake-news-detector/
├── Fake_News_Detection.ipynb   ⭐ Main notebook
├── data/
│   ├── Fake.csv                Fake news articles (label=0)
│   └── True.csv                True news articles (label=1)
├── fake_news_model.pkl         Trained model (created after running)
├── requirements.txt            Dependencies
└── README.md                   This file
```

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the notebook
jupyter notebook Fake_News_Detection.ipynb
```

Then run all cells from top to bottom (Shift+Enter).

## 📊 Dataset

**Source**: [Kaggle Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)

| File | Description | Label |
|------|-------------|-------|
| `data/Fake.csv` | Fake news articles (~23,500) | 0 |
| `data/True.csv` | True/real news articles (~21,400) | 1 |

**Columns**: `title`, `text`, `subject`, `date`

The notebook loads both files separately, adds labels, merges them, and shuffles the data before training.

## 🧠 Technologies

| Technology | Purpose |
|-----------|---------|
| **Python 3** | Programming language |
| **Jupyter** | Interactive notebook |
| **Pandas** | Data loading & merging |
| **NumPy** | Numerical operations |
| **Scikit-learn** | ML algorithms |
| **Matplotlib** | Visualizations |
| **Pickle** | Model serialization |

## 📖 Notebook Sections

| # | Section | Description |
|---|---------|-------------|
| 1 | Project Introduction | Overview & learning goals |
| 2 | Import Libraries | Load all packages |
| 3 | Load & Merge Datasets | Load Fake.csv + True.csv, add labels, merge, shuffle |
| 4 | Data Exploration | Shape, samples, label distribution |
| 5 | Data Cleaning & Preprocessing | Lowercase, remove punctuation |
| 6 | TF-IDF Vectorization | Convert text to numeric features |
| 7 | Train-Test Split | 80% training / 20% testing |
| 8 | Model Training | Logistic Regression |
| 9 | Model Evaluation | Accuracy & classification report |
| 10 | Confusion Matrix | Visualize predictions |
| 11 | Custom Prediction | Test with your own articles |
| 12 | Save Model | Pickle serialization |
| 13 | Conclusion | Summary & interview Q&A |

## 🎯 How It Works

### Data Pipeline
```
Fake.csv ──→ label = 0 ──┐
                          ├──→ pd.concat() → shuffle → preprocess → TF-IDF → train → evaluate
True.csv ──→ label = 1 ──┘
```

### Prediction Pipeline
```
New article → clean text → TF-IDF transform → model.predict() → FAKE or TRUE (+ confidence %)
```

## 📈 Model Performance

- **Testing Accuracy**: Usually 95–99% on the Kaggle dataset
- **Confusion Matrix**: Shows correct predictions and mistakes
- **Classification Report**: Precision, Recall, F1-Score

## 💻 Making Custom Predictions

```python
from predict_news import predict_news  # Defined in notebook

result = predict_news("Your news article text here")
print(f"Prediction: {result['prediction']}")    # FAKE or TRUE
print(f"Confidence: {result['confidence']:.2f}%")
```

## 🎓 Interview Preparation

**Q: Why load two separate CSV files?**  
A: The Kaggle dataset ships fake and real news separately. Loading separately lets us label each correctly (0=fake, 1=true).

**Q: Why shuffle the data?**  
A: After merging, all fake articles come first. If not shuffled, the train-test split could get biased. Shuffling ensures random distribution.

**Q: What is TF-IDF?**  
A: TF-IDF converts text to numbers — common words get low scores, unique words get high scores. The model learns from the most informative words.

**Q: Why Logistic Regression?**  
A: Simple, fast, interpretable, and works great for binary text classification.

## 🔧 Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| File not found | Make sure `Fake.csv` and `True.csv` are in the `data/` folder |
| Low accuracy | Ensure dataset files are complete (not truncated) |
| Memory error | Reduce `max_features` in the TF-IDF vectorizer |

---

**Happy learning! 🚀**

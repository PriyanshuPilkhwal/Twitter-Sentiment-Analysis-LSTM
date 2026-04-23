# Twitter Sentiment Analysis using RNN and LSTM

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?style=for-the-badge&logo=python"/>
  <img src="https://img.shields.io/badge/TensorFlow-2.x-orange?style=for-the-badge&logo=tensorflow"/>
  <img src="https://img.shields.io/badge/Keras-red?style=for-the-badge&logo=keras"/>
  <img src="https://img.shields.io/badge/NLP-LSTM-green?style=for-the-badge"/>
</p>

---

## 👤 Author
**Priyanshu Pilkhwal**
- GitHub: [@PriyanshuPilkhwal](https://github.com/PriyanshuPilkhwal)
- Email: priyanshupilkhwal024email@gmail.com

---

## 📌 Project Overview

This project builds a deep learning model to classify the sentiment of tweets as
**Positive** or **Negative** using Recurrent Neural Networks (RNN) with Long
Short-Term Memory (LSTM) layers.

The model uses **GloVe pre-trained word embeddings** (50-dimensional) to convert
tweets into numerical vectors, which are then fed into a 3-layer LSTM network
for classification.

---

## 🧠 Model Architecture

- **Embedding:** GloVe 6B 50d (pre-trained word vectors)
- **Layer 1:** LSTM (64 units) + Dropout (0.2)
- **Layer 2:** LSTM (64 units) + Dropout (0.2)
- **Layer 3:** LSTM (64 units) + Dropout (0.2)
- **Output:** Dense (1 unit, Sigmoid activation)
- **Loss:** Binary Crossentropy
- **Optimizer:** Adam (lr=0.0001)
- **Metric:** Accuracy + AUC

---

## 📊 Dataset

- **Source:** Kaggle — Sentiment Analysis Dataset
- **Size:** 27,000+ tweets
- **Labels:**
  - `1` → Positive sentiment
  - `0` → Negative / Neutral sentiment
- **Split:** 70% Train | 15% Validation | 15% Test

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.x | Core language |
| TensorFlow / Keras | Model building & training |
| NLTK | Tokenization & Lemmatization |
| GloVe Embeddings | Word vectorization |
| Pandas / NumPy | Data processing |
| Matplotlib | Visualization |
| Scikit-learn | Evaluation metrics |

---

## 🚀 How to Run

**1. Clone the repo**
```bash
git clone https://github.com/PriyanshuPilkhwal/Twitter-Sentiment-Analysis-LSTM.git
cd Twitter-Sentiment-Analysis-LSTM
```

**2. Install dependencies**
```bash
pip install tensorflow keras nltk pandas numpy scikit-learn matplotlib
```

**3. Download GloVe embeddings**

Download from [Stanford NLP](http://downloads.cs.stanford.edu/nlp/data/glove.6B.zip),
extract `glove.6B.50d.txt` and place it in the project root.

**4. Download dataset**

Download from [Kaggle](https://www.kaggle.com/datasets/abhi8923shriv/sentiment-analysis-dataset),
place `train.csv` and `test.csv` inside a `Dataset/` folder.

**5. Run the notebook**
```bash
jupyter notebook Final_Twitter.ipynb
```

---

## 📈 Results

| Metric | Score |
|--------|-------|
| Training Accuracy | ~80%+ |
| Validation Accuracy | ~78%+ |
| AUC Score | ~0.85+ |

---

## 📁 Project Structure

Twitter-Sentiment-Analysis-LSTM/
├── Dataset/               # CSV files (not tracked in git)
│   ├── train.csv
│   └── test.csv
├── models/
│   └── tw.keras           # Saved trained model
├── Final_Twitter.ipynb    # Main notebook
├── README.md
└── .gitignore

---

## 💡 Key Concepts Used

- **GloVe Word Embeddings** — Pre-trained vectors capturing semantic meaning
- **LSTM** — Handles long-term dependencies in sequential text data
- **Dropout Regularization** — Prevents overfitting
- **Class Weight Balancing** — Handles imbalanced sentiment labels
- **Lemmatization** — Reduces words to base form for better generalization
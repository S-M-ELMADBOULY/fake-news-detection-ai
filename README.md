# 📰 Fake News Detection using Machine Learning

This project is a complete **Fake News Detection system** built using **Machine Learning and Natural Language Processing (NLP)**.  
The model classifies news articles as **Real** or **Fake** based on their textual content.

---

## 🚀 Project Overview

Fake news has become a serious problem in the digital world.  
This project demonstrates how **text preprocessing, TF-IDF feature extraction, and machine learning models** can be used to automatically detect fake news articles.

The project includes:
- Data preprocessing and cleaning
- Feature extraction using TF-IDF
- Model training and evaluation
- Saving trained models for reuse

---

## 🧠 Machine Learning Pipeline

1. **Data Loading**
   - Load real and fake news datasets from CSV files

2. **Text Cleaning**
   - Convert text to lowercase
   - Remove punctuation and special characters
   - Remove stopwords

3. **Feature Extraction**
   - TF-IDF Vectorization
   - Unigrams and Bigrams

4. **Model Training**
   - Logistic Regression

5. **Evaluation**
   - Accuracy score
   - Precision, Recall, F1-score
   - Confusion Matrix

---

## 🛠 Technologies Used

- Python 3
- Pandas
- NumPy
- Scikit-learn
- NLTK
- Matplotlib
- Seaborn
- Joblib
- Jupyter Notebook

---

## 📂 Project Structure

Fake-News-Detection-AI/
│
├── data/
│   ├── Fake.csv
│   └── True.csv
│
├── notebooks/
│   └── 01_exploration.ipynb
│
├── src/
│   ├── data/
│   │   └── load_data.py
│   ├── preprocessing/
│   │   └── text_cleaning.py
│   ├── models/
│   │   └── train.py
│   └── main.py
│
├── models_saved/
│   ├── fake_news_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── requirements.txt
├── .gitignore
└── README.md

---

## ▶️ How to Run the Project

1️⃣ Clone the repository
```bash
git clone https://github.com/your-username/fake-news-detection-ai.git
cd fake-news-detection-ai


2️⃣Create and activate a virtual environment

```bash
python -m venv venv
source venv/bin/activate   # macOS / Linux


3️⃣ Install dependencies
```bash
pip install -r requirements.txt


4️⃣ Run the training pipeline
```bash
python -m src.main


📊 Model Performance
	•	High accuracy on the test dataset
	•	Strong precision and recall for both real and fake news
	•	Confusion matrix shows balanced classification performance


    Example Prediction
    predict_news("Breaking: Scientists announce a miracle cure that works instantly!")

    Output
      FAKE ❌





📌 Future Improvements
	•	Try advanced models (SVM, Random Forest)
	•	Apply Deep Learning models (LSTM, BERT)
	•	Build a Web Interface (Flask or Streamlit)
	•	Integrate live news scraping



👤 Author

SOHIB ELMADBOULY
Computer Engineering Student
Interested in Artificial Intelligence and Machine Learning
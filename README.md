Fake News Detection AI

A machine learning project that detects whether a news article is Real or Fake using Natural Language Processing (NLP) techniques and classical ML models.

The project includes:
	-	Data preprocessing and feature extraction (TF-IDF)
	-	Multiple ML models comparison
	-	A clean and interactive Web Interface built with Streamlit (English and Arabic)

⸻

Project Overview

Fake news has become a serious problem in digital media.
This project aims to classify news articles as Real or Fake based on their textual content.

Key features:
	-	Text cleaning and normalization
	-	TF-IDF vectorization (unigrams and bigrams)
	-	Multiple ML models comparison
	-	Interactive web application
	-	Language switch (English / Arabic)

⸻

Machine Learning Pipeline
	1.	Text cleaning (lowercasing, removing symbols and stopwords)
	2.	Feature extraction using TF-IDF
	3.	Train/Test split (80/20)
	4.	Model training
	5.	Model evaluation
	6.	Model persistence for web usage

⸻

Model Comparison (TF-IDF + ML)

We compared several classical machine learning models using the same preprocessing pipeline.

Model: Linear SVM (LinearSVC)
Accuracy: 0.9951
Precision (Real=1): 0.9953
Recall (Real=1): 0.9943
F1 Score: 0.9948

Model: Logistic Regression
Accuracy: 0.9891
Precision (Real=1): 0.9866
Recall (Real=1): 0.9903
F1 Score: 0.9885

Model: Multinomial Naive Bayes
Accuracy: 0.9449
Precision (Real=1): 0.9422
Recall (Real=1): 0.9411
F1 Score: 0.9417

Best performing model: Linear SVM (LinearSVC)

⸻

Web Application (Streamlit)

The project includes an interactive web interface where users can:
	-   Enter Title and Text (or either one)
	-	Switch between English and Arabic
	- 	Load example news articles
	-	Clear inputs instantly
	-	View prediction results as:
	- 	Green circle representing Real probability
	-	Red circle representing Fake probability

To run the web app locally:
streamlit run app.py

⸻

Dataset Setup

Due to GitHub file size limits, the dataset files are not included in this repository.

Please download the dataset manually and place the files as follows:

data/Fake.csv
data/True.csv

Dataset source (Kaggle):
https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset

⸻

▶️ How to Run the Project

	1️⃣	Clone the repository
git clone https://github.com/S-M-ELMADBOULY/fake-news-detection-ai.git
cd fake-news-detection-ai

	2️⃣	Create and activate virtual environment
python -m venv venv
source venv/bin/activate

	3️⃣	Install dependencies
pip install -r requirements.txt

	4️⃣	Train the model
Run the notebook:
01_exploration.ipynb

This will generate:
models_saved/fake_news_model.pkl
models_saved/tfidf_vectorizer.pkl

	5️⃣	Run the web interface
streamlit run app.py

⸻

Project Structure

Fake-News-Detection-AI
app.py
README.md
requirements.txt
.gitignore
data/ (dataset – not tracked)
models_saved/
src/models/compare_models.py
notebooks/01_exploration.ipynb
venv/

⸻

Future Improvements
	-	Deploy the web app publicly
    -	Add deep learning models (LSTM / Transformers)
	-	Support more languages
	-	Add explainability and feature importance
	-	Add REST API support

⸻

Author

SOHIB ELMADBOULY
Computer Engineering Student
Interested in Artificial Intelligence, Machine Learning, and Cybersecurity

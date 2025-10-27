import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
import joblib

# Download stopwords if not already
nltk.download('stopwords')

# Load dataset
df = pd.read_csv("spam.csv", encoding='latin-1')
df = df[['v1', 'v2']]
df.columns = ['label', 'text']

# Encode labels: ham = 0, spam = 1
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# Text Cleaning
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = re.sub(r'[^a-zA-Z]', ' ', text)  # keep only alphabets
    text = text.lower()
    text = text.split()
    text = [stemmer.stem(word) for word in text if word not in stop_words]
    return ' '.join(text)

df['clean_text'] = df['text'].apply(clean_text)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    df['clean_text'], df['label'], test_size=0.2, random_state=42
)

# TF-IDF Vectorizer - upgraded
tfidf = TfidfVectorizer(
    max_features=6000,
    min_df=2,
    ngram_range=(1, 2)  # include bigrams for better spam detection
)
X_train = tfidf.fit_transform(X_train)
X_test = tfidf.transform(X_test)

# Train Model (SVM with class balancing)
model = LinearSVC(class_weight='balanced')
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Results
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred)

print(" Model: Linear SVM")
print(" Accuracy:", round(accuracy * 100, 2), "%")
print("\nConfusion Matrix:\n", cm)
print("\nClassification Report:\n", report)

# Test some messages
test_messages = [
    "Congratulations! You won a free ticket. Claim now!",
    "Hi, are we still meeting at 5 pm?",
    "Free recharge click here",
    "Urgent! You have won a lottery. Call now"
]

print("\n Testing Sample Messages:")
for msg in test_messages:
    clean_msg = clean_text(msg)
    vec = tfidf.transform([clean_msg])
    pred = model.predict(vec)
    print(msg, "=>", "Spam" if pred[0] == 1 else "Ham")

# Save model and vectorizer
joblib.dump(model, "spam_model.pkl")
joblib.dump(tfidf, "vectorizer.pkl")

print("\n Model & Vectorizer saved successfully!")

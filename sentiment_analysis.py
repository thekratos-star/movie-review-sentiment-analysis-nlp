import pandas as pd
import re
import nltk

from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

nltk.download('stopwords')

# Load Dataset
df = pd.read_csv("data/IMDB Dataset.csv")

# Text Cleaning Function
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\\S+', '', text)
    text = re.sub(r'[^a-zA-Z ]', '', text)

    stop_words = set(stopwords.words('english'))
    words = [word for word in text.split() if word not in stop_words]

    return " ".join(words)

print("Cleaning Reviews...")
df["clean_review"] = df["review"].apply(clean_text)

# Features and Labels
X = df["clean_review"]
y = df["sentiment"]

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(max_features=5000)

X = vectorizer.fit_transform(X)

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Model
model = LogisticRegression(max_iter=1000)

print("Training Model...")
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
accuracy = accuracy_score(y_test, y_pred)

print("\\nAccuracy:", round(accuracy * 100, 2), "%")

print("\\nClassification Report:\\n")
print(classification_report(y_test, y_pred))

# User Prediction
while True:
    review = input("\\nEnter Movie Review (type exit to quit): ")

    if review.lower() == "exit":
        break

    cleaned = clean_text(review)

    vector = vectorizer.transform([cleaned])

    prediction = model.predict(vector)

    print("Predicted Sentiment:", prediction[0])

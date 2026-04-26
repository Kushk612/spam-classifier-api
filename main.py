# Project Flow:
# STEP 1: Dataset
#    ↓
# STEP 2: NLP (CountVectorizer)
#    ↓
# STEP 3: ML Model (Naive Bayes)
#    ↓
# STEP 4: Evaluation (accuracy)
#    ↓
# STEP 5: API (FastAPI)
#    ↓
# STEP 6: User interacts
# -----------------------------------------------
# Analogy:
# User → orders food
# API → waiter
# NLP → translates language
# ML → chef prepares food
# Evaluation → feedback rating
# -----------------------------------------------
# Terms:
# ML → decision making
# NLP → text handling
# API → serving
# Evaluation → validation

from fastapi import FastAPI
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

app = FastAPI()

df = pd.read_csv("spam.csv")

x = df["message"]
y  =df["label"]

# split data
x_train, x_test, y_train, y_test = train_test_split(
  x, y, test_size=0.2, random_state=42
)

# vectorization
vectorizer = CountVectorizer()
# x_vectorized = vectorizer.fit_transform(x)
x_train_vectorized = vectorizer.fit_transform(x_train)
x_test_vectorized = vectorizer.transform(x_test)

# train model
model = MultinomialNB()
# model.fit(x_vectorized,y)
model.fit(x_train_vectorized,y_train)

@app.get("/")
def home():
  return {"message": "Spam classifier API running"}

@app .post("/predict")
def predict(message: str):
  input_data = vectorizer.transform([message])
  prediction = model.predict(input_data)
  return {"prediction": prediction[0]}
  
@app.get("/metrics")
def metrics():
    y_pred = model.predict(x_test_vectorized)
    return {
      "Accuracy:", accuracy_score(y_test, y_pred)
    }

# to run "uvicorn main:app"
# Spam Classifier API

## Overview

This project is an NLP-based spam detection system built using Machine Learning and deployed as a REST API.

## Tech Stack

- Python
- FastAPI
- scikit-learn
- Pandas

## Features

- Classifies messages as spam or ham
- Uses CountVectorizer for text processing
- Naive Bayes model for classification
- REST API using FastAPI
- Model evaluation using accuracy score

## API Endpoints

### POST /predict

Input:
{
"message": "Win money now"
}

Output:
{
"prediction": "spam"
}

### GET /metrics

Returns model accuracy

## How to Run

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

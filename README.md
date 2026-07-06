# AI Fake Review Detection Agent

## 1. Team Members and Contributions

- **Anxhela Todaj**: AI model implementation (Logistic Regression & XGBoost), training & evaluation logic.  
- **Ergi Lika**: Data preprocessing, Streamlit interface development, ethical reflection analysis.

## 2. Project Overview

This project implements an intelligent agent for detecting fake product reviews using two different AI techniques: **Logistic Regression** and **XGBoost**.

The system analyzes text reviews and classifies them as either:
- **Genuine (OR – Original)**
- **Fake (CG – Computer Generated)**

The models work in consensus, combining their predictions to provide a confidence score for each classification, increasing the reliability of the detection.

## 3. Installation and Setup

### Dependencies

Install the required libraries:

```bash
python -m pip install pandas scikit-learn xgboost nltk streamlit joblib
```

### Running the Project

#### Data Placement

Download the Fake Reviews Dataset from Kaggle:  
https://www.kaggle.com/datasets/alexanderstephens440/fake-reviews-amazon

Ensure `fake_reviews.csv` is located in the `src` folder.

#### Train & Evaluate

Run this command to load and preprocess the dataset, train both models, evaluate performance on test data (accuracy, F1-scores), and save the trained model files (`.pkl`):

```bash
python main.py
```

### Launch Demo

Run the Streamlit UI to input product reviews and get real-time fake/genuine classification:

```bash
python -m streamlit run src/app.py
```

## 4. AI Approach

### Techniques Used

- **Logistic Regression** – a statistical learning model for binary classification  
- **XGBoost** – a gradient boosting ensemble learning algorithm

### Methodology

#### Preprocessing

Text cleaning (lowercase conversion, punctuation removal), stopword removal using NLTK (Natural Language Toolkit), and TF-IDF vectorization (maximum 5000 features).

#### Classification

Both models are trained independently on the same preprocessed data. Predictions combine probability scores from both models. The final classification uses averaged confidence (consensus approach).

#### Performance Measures

Primary metric: **Accuracy**  
Secondary metrics: **Precision, Recall, F1-score**

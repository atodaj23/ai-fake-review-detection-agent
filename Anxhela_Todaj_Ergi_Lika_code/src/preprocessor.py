import pandas as pd  # used for loading and manipulating the CSV dataset
import re   # used for regular expressions to clean text (remove punctuation)
import os    # used to build file paths and check if the dataset file exists
from sklearn.model_selection import train_test_split # used to split the dataset into training and testing sets
from sklearn.feature_extraction.text import TfidfVectorizer # used to convert text into numerical TF-IDF features
import nltk
from nltk.corpus import stopwords  # NLP library used to remove stopwords (common English words)

# download stopwords
nltk.download('stopwords', quiet=True)

# load and preprocess the fake reviews dataset
def load_and_preprocess(filename="fake_reviews.csv"):
    path = os.path.join(os.path.dirname(__file__), filename)
    if not os.path.exists(path):
        return None, None, None, None, None
    
    df = pd.read_csv(path)
    if 'text_' in df.columns: df.rename(columns={'text_': 'text'}, inplace=True)
    # remove rows with missing text or labels
    df.dropna(subset=['text', 'label'], inplace=True)
    
    # load English stopwords for removal
    stop_words = set(stopwords.words('english'))
    def clean(text):
        text = str(text).lower() # normalize case
        text = re.sub(r'[^\w\s]', '', text) # remove punctuation
        return " ".join([w for w in text.split() if w not in stop_words])

    # apply cleaning to all reviews
    df['clean_text'] = df['text'].apply(clean)
    
    # split into training (80%) and testing (20%) sets
    X_train, X_test, y_train, y_test = train_test_split(
        df['clean_text'], df['label'], test_size=0.2, random_state=42
    )
    
    # convert text to TF-IDF numerical features (max 5000 features)
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    return X_train_vec, X_test_vec, y_train, y_test, vectorizer
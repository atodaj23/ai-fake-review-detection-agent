import streamlit as st # used to build the web user interface for the fake review detector
import joblib
import os
import re
from nltk.corpus import stopwords

st.set_page_config(page_title="Fake Review Detector")
st.title("🔍 Fake Review Detection Agent")
# load saved models
@st.cache_resource
def load_assets():
    curr = os.path.dirname(__file__)
    return (
        joblib.load(os.path.join(curr, 'lr_model.pkl')),
        joblib.load(os.path.join(curr, 'xgb_model.pkl')),
        joblib.load(os.path.join(curr, 'vectorizer.pkl')),
        joblib.load(os.path.join(curr, 'label_encoder.pkl'))
    )

# the same cleaning function from preprocessor.py
def clean_text(text):
    stop_words = set(stopwords.words('english'))
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', '', text)
    return " ".join([w for w in text.split() if w not in stop_words])

try:
    lr, xgb, vec, le = load_assets()
    
    user_input = st.text_area("Enter a review to test:")

    if st.button("Detect"):
        if user_input:
            # clean input first
            cleaned_input = clean_text(user_input)
            transformed = vec.transform([cleaned_input])
            # get predictions from both models
            prob_lr = lr.predict_proba(transformed)[0]
            prob_xgb = xgb.predict_proba(transformed)[0]
            # check which class is which
            class_names = le.classes_  # ['CG', 'OR']
            fake_idx = list(class_names).index('CG')
            real_idx = list(class_names).index('OR')
            
            # average probabilities for each classification
            prob_fake = (prob_lr[fake_idx] + prob_xgb[fake_idx]) / 2
            prob_real = (prob_lr[real_idx] + prob_xgb[real_idx]) / 2
            
            # classify based on higher probability
            if prob_fake > prob_real:
                label = "Fake (CG)"
                confidence = prob_fake
            else:
                label = "Real (OR)"
                confidence = prob_real
            
            # display results
            st.subheader(f"Prediction: {label}")
            st.progress(confidence)
            st.write(f"Consensus Confidence Score: {confidence:.2%}")   
        else:
            st.error("Please enter a review.")
except Exception as e:
    st.info("Please run 'python main.py' first to train the models.")
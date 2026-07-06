from preprocessor import load_and_preprocess
from sklearn.linear_model import LogisticRegression # used to train logistic regression model for text classification
from xgboost import XGBClassifier # used to train XGBoost model
from sklearn.metrics import accuracy_score, classification_report # used to evaluate model performance (accuracy, precision, recall, F1-score)
from sklearn.preprocessing import LabelEncoder # used to convert string labels into numeric form (0, 1)
import joblib # used to save the models for the UI

def train_and_evaluate():
    # load preprocessed data from CSV
    X_train, X_test, y_train, y_test, vectorizer = load_and_preprocess()
    # error handling if dataset not found
    if X_train is None:
        print("Error: Dataset not found in src folder!")
        return

    # convert text labels ('CG', 'OR') to numeric (0, 1) 
    le = LabelEncoder()
    y_train_num = le.fit_transform(y_train)
    y_test_num = le.transform(y_test)

    # technique 1: Logistic Regression
    lr = LogisticRegression(max_iter=1000) 
    lr.fit(X_train, y_train_num)
    
    # technique 2: XGBoost
    xgb = XGBClassifier()
    xgb.fit(X_train, y_train_num)

    # performance comparison
    for name, model in [("Logistic Regression", lr), ("XGBoost", xgb)]:
        preds = model.predict(X_test)
        print(f"\n--- {name} Results ---")
        print(f"Accuracy: {accuracy_score(y_test_num, preds):.4f}")
        # detailed classification report (precision, recall, F1)
        print(classification_report(y_test_num, preds, target_names=le.classes_))

    # save models for the Streamlit UI
    joblib.dump(lr, 'lr_model.pkl')  # logistic regression model
    joblib.dump(xgb, 'xgb_model.pkl') # XGBoost model
    joblib.dump(vectorizer, 'vectorizer.pkl') # TF-IDF vectorizer
    joblib.dump(le, 'label_encoder.pkl') # label encoder
    print("\nModels saved successfully. You can now run the Streamlit app.")

if __name__ == "__main__":
    train_and_evaluate()
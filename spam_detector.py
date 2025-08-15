import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import re
import joblib
# data loading
df = pd.read_csv("spam_ham_dataset.csv", encoding='latin-1')[['Category', 'Message']]
df['label'] = df['Category'].map({'ham': 0, 'spam': 1})
# Cleaning
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " <URL> ", text)
    text = re.sub(r"\S+@\S+", " <EMAIL> ", text)
    text = re.sub(r"\d{10,}", " <PHONE> ", text)
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\d+', '', text)
    return text
df['clean_msg'] = df['Message'].apply(clean_text)
#testt
X_train, X_test, y_train, y_test = train_test_split(
    df['clean_msg'], df['label'], test_size=0.2, random_state=42
)
# using SVM
base_svm = LinearSVC(C=1.5)
svm_model = make_pipeline(
    TfidfVectorizer(max_features=10000, ngram_range=(1,3), analyzer='char_wb'),
    CalibratedClassifierCV(base_svm)
)
# Train
svm_model.fit(X_train, y_train)
y_pred = svm_model.predict(X_test)
print("\n--- SVM Results ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(classification_report(y_test, y_pred))
joblib.dump(svm_model, "spam_svm_model.pkl")
def predict_spam(text):
    cleaned = clean_text(text)
    pred = svm_model.predict([cleaned])[0]
    prob = svm_model.predict_proba([cleaned])[0]
    confidence = max(prob) * 100
    label = "SPAM" if pred == 1 else "HAM"
    return label, confidence
while True:
    choice = input("\nEnter message to check (or 'quit'): ")
    if choice.lower() == 'quit':
        break
    label, conf = predict_spam(choice)
    print(f"Result: {label} (Confidence: {conf:.2f}%)")


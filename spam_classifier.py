# ==========================================
# SPAM EMAIL CLASSIFIER PROJECT
# ==========================================

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# ==========================================
# 1. Load Dataset
# ==========================================
print("Loading dataset...")

data = pd.read_csv("spam.csv", sep='\t', encoding='latin-1')

# Rename columns
data.columns = ["label", "message"]

print("\nDataset Preview:")
print(data.head())


# ==========================================
# 2. Convert Labels to Numeric
# ==========================================
data["label"] = data["label"].map({"ham": 0, "spam": 1})

print("\nSpam/Ham Distribution:")
print(data["label"].value_counts())


# ==========================================
# 3. Split Dataset
# ==========================================
X = data["message"]
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y   # Important for imbalanced dataset
)

print("\nData Split Completed!")


# ==========================================
# 4. Text Vectorization
# ==========================================
vectorizer = CountVectorizer(
    stop_words="english",   # Remove common words
    lowercase=True
)

X_train_counts = vectorizer.fit_transform(X_train)
X_test_counts = vectorizer.transform(X_test)


# ==========================================
# 5. Train Model
# ==========================================
model = MultinomialNB()
model.fit(X_train_counts, y_train)

print("\nModel Training Completed!")


# ==========================================
# 6. Predictions
# ==========================================
y_pred = model.predict(X_test_counts)


# ==========================================
# 7. Evaluation
# ==========================================
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))


# ==========================================
# 8. Confusion Matrix
# ==========================================
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Ham", "Spam"],
            yticklabels=["Ham", "Spam"])

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()


# ==========================================
# 9. Custom Message Prediction Function
# ==========================================
def predict_spam(message):
    message_vector = vectorizer.transform([message])
    prediction = model.predict(message_vector)
    return "Spam" if prediction[0] == 1 else "Not Spam"


# ==========================================
# 10. Interactive User Input
# ==========================================

print("\n======= Spam Email Classifier =======")

while True:
    user_input = input("\nEnter a message (or type 'exit' to quit): ")

    if user_input.lower() == "exit":
        print("Exiting program...")
        break

    result = predict_spam(user_input)
    print("Prediction:", result)


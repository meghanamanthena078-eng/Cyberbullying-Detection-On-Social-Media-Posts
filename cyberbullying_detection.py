import pandas as pd
import nltk
import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# ==============================
# Cyberbullying Detection Project
# ==============================

# Step 1: Import required libraries


# Download stopwords (first time only)
nltk.download('stopwords')

# Step 2: Load dataset
data = pd.read_csv("dataset.csv")

# Step 3: Text preprocessing
ps = PorterStemmer()
corpus = []

for text in data['Text']:
    text = text.lower()                      # lowercase
    text = re.sub('[^a-z]', ' ', text)       # remove symbols & numbers
    words = text.split()
    words = [ps.stem(word) for word in words
             if word not in stopwords.words('english')]
    corpus.append(" ".join(words))

# Step 4: Convert text to numerical form using TF-IDF
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(corpus)
y = data['Label']

# Step 5: Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 6: Train Naive Bayes model
model = MultinomialNB()
model.fit(X_train, y_train)

# Step 7: Test model accuracy
y_pred = model.predict(X_test)
print("Model Accuracy:", accuracy_score(y_test, y_pred))

# Step 8: Take user input and predict
while True:
    user_input = input("\nEnter a social media post (type 'exit' to stop): ")

    if user_input.lower() == "exit":
        print("Program stopped.")
        break

    user_input = user_input.lower()
    user_input = re.sub('[^a-z]', ' ', user_input)
    user_input = user_input.split()
    user_input = [ps.stem(word) for word in user_input
                  if word not in stopwords.words('english')]
    user_input = " ".join(user_input)

    vector = vectorizer.transform([user_input])
    prediction = model.predict(vector)

    if prediction[0] == 1:
        print("⚠️ Cyberbullying Detected")
    else:
        print("✅ Safe Post")

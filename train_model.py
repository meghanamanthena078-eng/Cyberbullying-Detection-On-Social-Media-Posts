import pandas as pd
import random
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import pickle

# 🔥 Cyberbullying words
bully_words = [
    "stupid", "idiot", "loser", "ugly", "dumb", "useless",
    "pathetic", "trash", "garbage", "nonsense", "fool",
    "brainless", "worthless", "crazy", "mental", "disgusting",
    "hate you", "go to hell", "shut up", "bloody fool"
]

# 🌸 Safe words
safe_words = [
    "good job", "well done", "proud of you", "keep going",
    "happy birthday", "congratulations", "great work",
    "awesome", "fantastic", "beautiful", "nice effort",
    "respect", "thank you", "amazing", "best wishes",
    "keep smiling", "stay positive", "you inspire me",
    "wonderful", "brilliant"
]

data = []

# Generate 250 bullying sentences
for _ in range(250):
    sentence = "you are " + random.choice(bully_words)
    data.append([sentence, 1])

# Generate 250 safe sentences
for _ in range(250):
    sentence = random.choice(safe_words)
    data.append([sentence, 0])

# Create DataFrame
df = pd.DataFrame(data, columns=["Text", "Label"])

# Save dataset (optional)
df.to_csv("dataset.csv", index=False)

# Split data
X = df["Text"]
y = df["Label"]

# Convert text to numbers
vectorizer = CountVectorizer()
X_vec = vectorizer.fit_transform(X)

# Train model
model = MultinomialNB()
model.fit(X_vec, y)

# Save model
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("✅ 500-row dataset generated and model trained successfully")

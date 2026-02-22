import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Sample Dataset (Small Demo)
data = {
    'label': ['spam', 'ham', 'spam', 'ham', 'spam', 'ham'],
    'message': [
        'Win money now!!!',
        'Hey, how are you?',
        'Claim your free prize',
        'Let us meet tomorrow',
        'Congratulations you won lottery',
        'Are you coming to class?'
    ]
}

df = pd.DataFrame(data)

# Convert labels into numbers
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

X_train, X_test, y_train, y_test = train_test_split(
    df['message'], df['label'], test_size=0.2, random_state=42
)

vectorizer = TfidfVectorizer()
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

y_pred = model.predict(X_test_tfidf)

print("Accuracy:", accuracy_score(y_test, y_pred))

# Test custom message
msg = ["Congratulations! You won a free ticket"]
msg_tfidf = vectorizer.transform(msg)
prediction = model.predict(msg_tfidf)

if prediction[0] == 1:
    print("Spam Message")
else:
    print("Ham Message")
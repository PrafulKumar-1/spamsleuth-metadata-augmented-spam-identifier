import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import re

# Download required NLTK data (only needs to be done once)
try:
    stopwords.words('english')
except LookupError:
    nltk.download('stopwords')
try:
    PorterStemmer().stem('example')
except LookupError:
    nltk.download('punkt')

# Synthetic Email Data (Content and Metadata)
data = {
    'subject': [
        'Special Offer!',
        'Meeting Reminder',
        'Urgent: Account Alert',
        'Project Update',
        'Free Gift Inside',
        'Team Lunch',
        'Limited Time Deal',
        'Status Report',
        'Congratulations!',
        'New Task Assigned'
    ],
    'sender': [
        'offers@example.com',
        'john.doe@company.com',
        'security@bank.com',
        'jane.smith@company.com',
        'gifts@amazing.com',
        'sarah.jones@company.com',
        'deals@best.com',
        'mike.brown@company.com',
        'rewards@winner.com',
        'david.lee@company.com'
    ],
    'content': [
        'Claim your exclusive discount now!',
        'Reminder about our meeting tomorrow.',
        'Suspicious activity detected on your account.',
        'Please review the latest project updates.',
        'You have won a free gift!',
        'Let\'s have lunch together this week.',
        'Don\'t miss out on this limited-time offer.',
        'Here is the status report for the week.',
        'Congratulations on your achievement!',
        'A new task has been assigned to you.'
    ],
    'timestamp': [
        '2023-11-01 10:00:00',
        '2023-11-01 11:00:00',
        '2023-11-01 12:00:00',
        '2023-11-01 13:00:00',
        '2023-11-01 14:00:00',
        '2023-11-01 15:00:00',
        '2023-11-01 16:00:00',
        '2023-11-01 17:00:00',
        '2023-11-01 18:00:00',
        '2023-11-01 19:00:00'
    ],
    'is_spam': [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]  # 1 = Spam, 0 = Not Spam
}

df = pd.DataFrame(data)

# Feature Engineering
def extract_domain(email):
    try:
        return email.split('@')[1]
    except IndexError:
        return ''

df['sender_domain'] = df['sender'].apply(extract_domain)
df['subject_length'] = df['subject'].apply(len)

# Text Preprocessing
stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

def preprocess_text(text):
    text = re.sub(r'[^\w\s]', '', text, re.UNICODE)
    text = text.lower()
    text = [stemmer.stem(token) for token in text.split(" ")]
    text = [stemmer.stem(token) for token in text if token not in stop_words]
    text = " ".join(text)
    return text

df['content_processed'] = df['content'].apply(preprocess_text)

# Feature Extraction (TF-IDF)
vectorizer = TfidfVectorizer(max_features=5000)  # Limit features for simplicity
X_content = vectorizer.fit_transform(df['content_processed']).toarray()

# Combine Features (TF-IDF + Metadata)
X_metadata = df[['subject_length']].values
X = pd.DataFrame(X_content).join(pd.DataFrame(X_metadata))

y = df['is_spam']

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model Training (Multinomial Naive Bayes)
model = MultinomialNB()
model.fit(X_train, y_train)

# Model Evaluation
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

print(f"Accuracy: {accuracy}")
print(f"Classification Report:\n{report}")
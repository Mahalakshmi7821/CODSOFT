import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.pipeline import Pipeline
import pickle
import re
import string
import nltk
from nltk.corpus import stopwords
import warnings

warnings.filterwarnings('ignore')

# Download stopwords
nltk.download('stopwords', quiet=True)

print("Movie Genre Classification Started")

# LOAD TRAINING DATA
df = pd.read_excel(r'C:\Users\mahal\OneDrive\Desktop\Movie Genre\train_data.xlsx')

print("Dataset Shape:", df.shape)
print("Columns:", df.columns.tolist())

# Remove missing
df = df.dropna(subset=['plot', 'genres'])

#TEXT CLEANING

def clean_text(text):
    text = str(text).lower()
    text = re.sub(f'[{string.punctuation}]', ' ', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    
    tokens = text.split() 
    stop_words = set(stopwords.words('english'))
    
    tokens = [w for w in tokens if w not in stop_words and len(w) > 2]
    return " ".join(tokens)

print("Cleaning text...")
df['clean_plot'] = df['plot'].apply(clean_text)

#EDA

print("Generating EDA...")

genre_counts = df['genres'].value_counts().head(15)

plt.figure(figsize=(10,6))
sns.barplot(x=genre_counts.values, y=genre_counts.index)
plt.title("Top Genres")
plt.savefig("genre_distribution.png")
plt.close()


#TRAIN TEST SPLIT

X = df['clean_plot']
y = df['genres']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

#MODEL TRAINING

models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Linear SVM": LinearSVC()
}

tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1,2))

results = {}
pipelines = {}

for name, model in models.items():
    print(f"\nTraining {name}...")
    
    pipeline = Pipeline([
        ('tfidf', tfidf),
        ('model', model)
    ])
    
    pipeline.fit(X_train, y_train)
    pipelines[name] = pipeline
    
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    
    print(f"{name} Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred))

# BEST MODEL

best_model_name = max(results, key=results.get)
best_model = pipelines[best_model_name]

print("\nBest Model:", best_model_name)

# Confusion Matrix
cm = confusion_matrix(y_test, best_model.predict(X_test))

plt.figure(figsize=(8,6))
sns.heatmap(cm, cmap='Blues')
plt.title("Confusion Matrix")
plt.savefig("confusion_matrix.png")
plt.close()

#SAVE MODEL

with open("movie_genre_model.pkl", "wb") as f:
    pickle.dump(best_model, f)

print("💾 Model saved!")
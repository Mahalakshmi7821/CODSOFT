import streamlit as st
import pickle
import pandas as pd
import re
import string
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords', quiet=True)

# Load model
model = pickle.load(open("movie_genre_model.pkl", "rb"))


# CLEAN FUNCTION

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    
    tokens = text.split()
    stop_words = set(stopwords.words('english'))
    tokens = [w for w in tokens if w not in stop_words and len(w) > 2]
    
    return " ".join(tokens)

# PREDICT FUNCTION
def predict(text):
    text = clean_text(text)
    return model.predict([text])[0]
# UI
st.title("🎬 Movie Genre Predictor")

#USER INPUT
st.subheader("Predict Single Movie")

user_input = st.text_area("Enter Movie Plot:")

if st.button("Predict"):
    if user_input.strip():
        result = predict(user_input)
        st.success(f"Genre: {result}")
    else:
        st.warning("Enter a plot!")

#CSV UPLOAD
st.subheader("Upload CSV for Bulk Prediction")

file = st.file_uploader("Upload test_data.csv", type=["csv"])

if file is not None:
    df = pd.read_csv(file)

    if 'plot' not in df.columns:
        st.error("CSV must contain 'plot' column")
    else:
        st.write("Preview:", df.head())

        df['clean_plot'] = df['plot'].apply(clean_text)
        df['predicted_genre'] = model.predict(df['clean_plot'])

        st.success("Prediction Done!")
        st.write(df[['id', 'title', 'predicted_genre']])

        # Download button
        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button(
            "⬇ Download Predictions",
            csv,
            "predictions.csv",
            "text/csv"
        )
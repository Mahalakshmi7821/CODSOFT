# 🎬 Movie Genre Classification

## 📌 Project Overview
This project predicts the genre of a movie based on its plot description using Machine Learning and Natural Language Processing (NLP).

The model analyzes movie plots and classifies them into genres such as Drama, Thriller, Comedy, Horror, etc.

---

## 🎯 Objectives
- Build a text classification model using ML
- Perform data preprocessing and cleaning
- Train and evaluate multiple models
- Deploy a web app using Streamlit

---

## 🚀 Features
- Predict genre from movie plot (manual input)
- Upload CSV file for bulk predictions
- Model comparison (Naive Bayes, Logistic Regression, SVM)
- Save trained model using Pickle
- Interactive web app using Streamlit

---

## 🛠️ Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- NLTK
- Matplotlib & Seaborn
- Streamlit

---

## 📁 Project Structure
Task1_Movie_Genre/
│
├── movie_genre_classifier.py
├── appmg.py
├── test_data.csv
├── movie_genre_model.pkl
└── README.md

---

## ⚙️ Installation & Setup

1. Install libraries:
pip install pandas numpy scikit-learn nltk matplotlib seaborn streamlit

2. Download NLTK data (run once in Python):
import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

3. Train the model:
python movie_genre_classifier.py

4. Run the app:
streamlit run appmg.py

---

## 📊 Dataset
- IMDB Movie Dataset (Kaggle)
- Columns: id, title, plot, genres

---

## 🧠 Models Used
- Naive Bayes
- Logistic Regression
- Linear SVM

---

## 🔄 Workflow
1. Load dataset  
2. Clean text  
3. Convert to TF-IDF  
4. Train models  
5. Evaluate  
6. Save best model  
7. Predict  

---

## 📂 Sample CSV Format
id,title,plot  
1,Magic School,A boy learns magic in a wizard school  
2,Crime Case,A detective solves a murder mystery  

---

## 🧪 Sample Prediction
Input:  
A group of friends enter a haunted house  

Output:  
Predicted Genre: Horror  

---

## 📈 Output
- Single prediction  
- Bulk CSV prediction  
- Download results  

---

## 📌 Future Improvements
- Deep learning models (LSTM/BERT)
- Better UI design
- Cloud deployment

---

## 🙌 Author
Mahalakshmi Velmurugan

---

## 📎 Internship
CODSOFT Machine Learning Internship

---

## 🔗 Tags
#machinelearning #nlp #python #streamlit #codsoft #internship


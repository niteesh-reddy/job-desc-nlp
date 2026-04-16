import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import nltk


lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    tokens = word_tokenize(text.lower())
    lemmatized_tokens = [lemmatizer.lemmatize(token) for token in tokens]
    return ' '.join(lemmatized_tokens)

def load_and_preprocess_data(file_path):
    df = pd.read_csv('job_description.csv')


    df['combined'] = df['Job Description'] + ' ' + df['Qualifications'] + ' ' + df['skills']

    df['combined'] = df['combined'].apply(preprocess_text)

    return df

def create_vectorizer_model(df):
    vectorizer = HashingVectorizer(n_features=2**20)
    tfidf_matrix = vectorizer.fit_transform(df['combined'])
    return vectorizer, tfidf_matrix

def get_recommendations(user_input, vectorizer, tfidf_matrix, df, top_n=5):
    user_input_processed = preprocess_text(user_input)

    user_vec = vectorizer.transform([user_input_processed])

    from sklearn.metrics.pairwise import cosine_similarity
    cosine_similarities = cosine_similarity(user_vec, tfidf_matrix).flatten()

    indices = cosine_similarities.argsort()[-top_n:][::-1]
    
    return df.iloc[indices]

import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.metrics.pairwise import cosine_similarity

@st.cache_data(ttl=600, persist=True)
def load_preprocessed_data():
    df = pd.read_csv('preprocessed_job_descriptions.csv')
    
    vectorizer = HashingVectorizer(n_features=2**20)
    tfidf_matrix = vectorizer.fit_transform(df['combined'])
    
    return df, vectorizer, tfidf_matrix

def get_recommendations(user_input, vectorizer, tfidf_matrix, df, top_n=5):
    user_input_processed = user_input.lower()  
    user_vec = vectorizer.transform([user_input_processed])
    cosine_similarities = cosine_similarity(user_vec, tfidf_matrix).flatten()
    indices = cosine_similarities.argsort()[-top_n:][::-1]
    return df.iloc[indices]

def main():
    st.title("Job Recommendation System")

    df, vectorizer, tfidf_matrix = load_preprocessed_data()

    user_input = st.text_input("Enter your skills, experience, or job title:")

    if st.button('Recommend'):
        if user_input:
            recommendations = get_recommendations(user_input, vectorizer, tfidf_matrix, df)
            st.write("### Recommended Jobs:")

            for i, row in recommendations.iterrows():
                st.write(f"**Job Title:** {row['Job Title']}")
                st.write(f"**Company:** {row['Company']}")
                st.write(f"**Location:** {row['location']}")
                st.write(f"**Salary Range:** {row['Salary Range']}")
                st.write(f"**Job Description:** {row['Job Description'][:200]}...")  # Show first 200 chars
                st.write("---")
        else:
            st.write("Please enter some input to get recommendations.")

if __name__ == "__main__":
    main()

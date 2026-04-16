# job-desc-nlp

NLP-powered job recommendation app built with Streamlit and scikit-learn — matches your skills to relevant job listings using cosine similarity.

## Features
- Enter your skills, experience, or job title to get personalized job recommendations
- Uses HashingVectorizer + cosine similarity for fast, scalable matching
- Preprocessed job description dataset included
- Simple, interactive Streamlit UI

## Tech Stack
- Python
- Streamlit
- scikit-learn
- Pandas

## Setup

```bash
pip install streamlit pandas scikit-learn
streamlit run app.py
```

## Project Structure
```
job-desc-nlp/
├── app.py                          # Streamlit app
├── preprocess.py                   # Preprocessing script
├── preprocess.ipynb                # Preprocessing notebook
├── job_description.csv             # Raw job data
└── preprocessed_job_descriptions.csv  # Preprocessed data
```

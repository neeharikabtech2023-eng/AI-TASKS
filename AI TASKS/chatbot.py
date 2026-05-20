import streamlit as st
import nltk
import string

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download NLTK data
nltk.download('punkt')
nltk.download('stopwords')

# FAQs
faq_questions = [
    "What is Python",
    "What is AI",
    "What is Machine Learning",
    "What is NLP",
    "What is Streamlit",
    "Who is Elon Musk"
]

faq_answers = [
    "Python is a programming language.",
    "AI means Artificial Intelligence.",
    "Machine Learning is a subset of AI.",
    "NLP means Natural Language Processing.",
    "Streamlit is used to build web applications.",
    "Elon Musk is CEO of Tesla and SpaceX."
]

# Text preprocessing function
def preprocess(text):

    # Lowercase
    text = text.lower()

    # Tokenize
    tokens = word_tokenize(text)

    # Remove punctuation
    tokens = [
        word for word in tokens
        if word not in string.punctuation
    ]

    # Remove stopwords
    stop_words = stopwords.words('english')

    tokens = [
        word for word in tokens
        if word not in stop_words
    ]

    # Join text
    return " ".join(tokens)

# Preprocess FAQ questions
processed_questions = [
    preprocess(question)
    for question in faq_questions
]

# Streamlit UI
st.title("FAQ Chatbot")

user_input = st.text_input("Ask Your Question")

if st.button("Get Answer"):

    # Preprocess user input
    processed_input = preprocess(user_input)

    # TF-IDF Vectorization
    vectorizer = TfidfVectorizer()

    vectors = vectorizer.fit_transform(
        processed_questions + [processed_input]
    )

    # Cosine Similarity
    similarity = cosine_similarity(
        vectors[-1],
        vectors[:-1]
    )

    # Best Match
    best_match = similarity.argmax()

    # Similarity Score
    score = similarity[0][best_match]

    # Threshold
    if score > 0.2:
        st.success(faq_answers[best_match])
    else:
        st.warning("Sorry, I don't understand the question.")
import streamlit as st
import re
import whisper
import pytesseract
import tempfile
import spacy
import os
import nltk
import numpy as np
from collections import Counter

from nltk.tokenize import sent_tokenize, word_tokenize
from nltk import pos_tag
from nltk.corpus import stopwords
from PIL import Image
from pdf2image import convert_from_path
from PyPDF2 import PdfReader
from moviepy.editor import VideoFileClip

# -----------------------------
# Check and install NLTK data
# -----------------------------
@st.cache_resource
def download_nltk_data():
    required_packages = ['punkt_tab', 'punkt', 'stopwords', 'averaged_perceptron_tagger']
    for package in required_packages:
        try:
            nltk.data.find(f'tokenizers/{package}' if 'punkt' in package else f'taggers/{package}' if 'perceptron' in package else f'corpora/{package}')
        except LookupError:
            nltk.download(package)

download_nltk_data()

# Initialize global variables
extracted_text = ""
cleaned_text = ""

# -----------------------------
# Load Models (Cached)
# -----------------------------
@st.cache_resource
def load_whisper_model():
    return whisper.load_model("base")

@st.cache_resource  
def load_spacy_model():
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        st.warning("spaCy model 'en_core_web_sm' not found. Named entity extraction will be limited.")
        st.info("Install with: `python -m spacy download en_core_web_sm`")
        return None

@st.cache_resource
def load_keybert_model():
    try:
        from keybert import KeyBERT
        from sentence_transformers import SentenceTransformer
        sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
        return KeyBERT(model=sentence_model)
    except ImportError:
        st.warning("KeyBERT not installed. Using TF-IDF fallback.")
        st.info("Install with: `pip install keybert sentence-transformers`")
        return None

# Load models
model = load_whisper_model()
nlp = load_spacy_model()
kw_model = load_keybert_model()

# -----------------------------
# Text Cleaning Functions (Your existing code)
# -----------------------------
def basic_normalize(text):
    text = text.lower()
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

FILLERS = ["um", "uh", "you know", "like", "basically", "actually", "okay", "right"]

def remove_fillers(text):
    for filler in FILLERS:
        text = re.sub(rf'\b{filler}\b', '', text, flags=re.IGNORECASE)
    return text

def remove_noise(text):
    text = re.sub(r'[^a-zA-Z0-9.,!?()\s]', '', text)
    text = re.sub(r'[.,!?]{2,}', '.', text)
    return text

def sentence_split(text):
    return sent_tokenize(text)

def filter_sentences(sentences, min_words=5):
    return [s for s in sentences if len(s.split()) >= min_words]

def lemmatize_sentences(sentences):
    if nlp is None:
        return sentences
    cleaned = []
    for sent in sentences:
        doc = nlp(sent)
        cleaned.append(" ".join([token.lemma_ for token in doc]))
    return cleaned

def reconstruct_text(sentences):
    return " ".join(sentences)

def clean_lecture_text(extracted_text):
    if not extracted_text or extracted_text.strip() == "":
        return ""
    text = basic_normalize(extracted_text)
    text = remove_fillers(text)
    text = remove_noise(text)
    sentences = sentence_split(text)
    sentences = filter_sentences(sentences)
    if sentences:
        sentences = lemmatize_sentences(sentences)
    return reconstruct_text(sentences)

# -----------------------------
# Keyword Extraction Functions
# -----------------------------
def extract_tfidf_keywords(text, top_n=20):
    """Fallback method if KeyBERT is not installed"""
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        vectorizer = TfidfVectorizer(stop_words='english', max_features=1000)
        tfidf_matrix = vectorizer.fit_transform([text])
        feature_names = vectorizer.get_feature_names_out()
        scores = tfidf_matrix.toarray().flatten()
        top_indices = scores.argsort()[-top_n:][::-1]
        return {feature_names[i]: float(scores[i]) for i in top_indices}
    except ImportError:
        st.error("scikit-learn not installed. Install with: `pip install scikit-learn`")
        return {}

def extract_keybert_keywords(text, top_n=20):
    """Primary method using KeyBERT"""
    if kw_model is None:
        return extract_tfidf_keywords(text, top_n)
    
    try:
        keywords = kw_model.extract_keywords(
            text,
            keyphrase_ngram_range=(1, 3),
            stop_words='english',
            top_n=top_n,
            diversity=0.5
        )
        return {keyword: float(score) for keyword, score in keywords}
    except Exception as e:
        st.warning(f"KeyBERT failed: {e}. Using TF-IDF fallback.")
        return extract_tfidf_keywords(text, top_n)

def extract_named_entities(text):
    """Extract named entities using spaCy"""
    if nlp is None:
        return []
    
    doc = nlp(text)
    entities = []
    for ent in doc.ents:
        entities.append({
            'Entity': ent.text,
            'Type': ent.label_,
            'Start': ent.start_char,
            'End': ent.end_char
        })
    return entities

def extract_noun_phrases(text):
    """Extract noun phrases"""
    if nlp is None:
        return []
    
    doc = nlp(text)
    phrases = []
    for chunk in doc.noun_chunks:
        phrases.append(chunk.text.lower())
    
    phrase_counts = Counter(phrases)
    return [phrase for phrase, count in phrase_counts.items() 
            if count >= 2 and len(phrase.split()) <= 4]

def categorize_entities(entities):
    """Categorize entities by type"""
    categories = {
        'People': [],
        'Organizations': [],
        'Locations': [],
        'Dates/Times': [],
        'Other': []
    }
    
    type_mapping = {
        'PERSON': 'People',
        'ORG': 'Organizations',
        'GPE': 'Locations',
        'LOC': 'Locations',
        'DATE': 'Dates/Times',
        'TIME': 'Dates/Times'
    }
    
    seen = set()
    for entity in entities:
        text = entity['Entity']
        if text in seen:
            continue
        seen.add(text)
        
        label = entity['Type']
        category = type_mapping.get(label, 'Other')
        categories[category].append(text)
    
    # Remove empty categories
    return {k: v for k, v in categories.items() if v}

# -----------------------------
# Visualization Functions
# -----------------------------
def create_word_cloud(text):
    """Create a word cloud visualization"""
    try:
        from wordcloud import WordCloud
        import matplotlib.pyplot as plt
        
        # Check if wordcloud is installed
        import importlib
        importlib.import_module('wordcloud')
        
        wordcloud = WordCloud(
            width=800, 
            height=400, 
            background_color='white',
            max_words=100,
            contour_width=1,
            contour_color='steelblue'
        ).generate(text)
        
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(wordcloud, interpolation='bilinear')
        ax.axis('off')
        return fig
    except ImportError:
        st.info("Install wordcloud for visualization: `pip install wordcloud matplotlib`")
        return None

# -----------------------------
# File Processing Functions (Your existing code)
# -----------------------------
def speech_to_text(audio_path):
    result = model.transcribe(audio_path)
    return result["text"]

def extract_audio_from_video(video_path):
    clip = VideoFileClip(video_path)
    audio_path = video_path.replace(".mp4", ".wav")
    clip.audio.write_audiofile(audio_path, logger=None)
    return audio_path

def extract_text_from_image(image):
    return pytesseract.image_to_string(image)

def extract_text_from_pdf(pdf_path):
    text = ""
    reader = PdfReader(pdf_path)
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text()

    if text.strip() == "":
        images = convert_from_path(pdf_path)
        for img in images:
            text += pytesseract.image_to_string(img)

    return text

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("📘 Lecturify AI – Text Extraction & Concept Analysis")

uploaded_file = st.file_uploader(
    "Upload Audio / Video / PDF / Image",
    type=["mp3", "wav", "mp4", "pdf", "png", "jpg", "jpeg"]
)

if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp:
        tmp.write(uploaded_file.read())
        file_path = tmp.name

    file_type = uploaded_file.name.split(".")[-1].lower()

    st.info("Processing file...")

    try:
        # AUDIO
        if file_type in ["mp3", "wav"]:
            extracted_text = speech_to_text(file_path)

        # VIDEO
        elif file_type == "mp4":
            audio_path = extract_audio_from_video(file_path)
            extracted_text = speech_to_text(audio_path)
            if os.path.exists(audio_path):
                os.remove(audio_path)

        # PDF
        elif file_type == "pdf":
            extracted_text = extract_text_from_pdf(file_path)

        # IMAGE
        elif file_type in ["png", "jpg", "jpeg"]:
            image = Image.open(file_path)
            extracted_text = extract_text_from_image(image)

        st.success("✅ Text extraction completed!")

        # Display extracted text
        with st.expander("📄 View Raw Extracted Text"):
            st.text_area("", extracted_text, height=200, key="raw_text")

        # Clean text
        if extracted_text and extracted_text.strip():
            cleaned_text = clean_lecture_text(extracted_text)
            
            with st.expander("🧹 View Cleaned Text"):
                st.text_area("", cleaned_text, height=200, key="cleaned_text")

            # CONCEPT EXTRACTION SECTION
            st.header("🔍 Concept & Keyword Extraction")
            
            # Create tabs for different extraction methods
            tab1, tab2, tab3 = st.tabs(["📊 KeyBERT Keywords", "🔤 Named Entities", "📈 Visualizations"])
            
            with tab1:
                st.subheader("Top Keywords (KeyBERT)")
                keywords = extract_keybert_keywords(cleaned_text, top_n=15)
                
                if keywords:
                    # Display as a nice table
                    col1, col2 = st.columns([2, 1])
                    with col1:
                        st.write("**Keyword/Phrase**")
                        for keyword in keywords.keys():
                            st.write(f"• {keyword}")
                    with col2:
                        st.write("**Confidence**")
                        for score in keywords.values():
                            st.write(f"{score:.3f}")
                    
                    # Download button for keywords
                    keywords_text = "\n".join([f"{k}: {v:.3f}" for k, v in keywords.items()])
                    st.download_button(
                        label="📥 Download Keywords",
                        data=keywords_text,
                        file_name="extracted_keywords.txt",
                        mime="text/plain"
                    )
                else:
                    st.info("No keywords extracted. Try with longer text.")
            
            with tab2:
                st.subheader("Named Entities")
                entities = extract_named_entities(cleaned_text)
                
                if entities:
                    # Display categorized entities
                    categories = categorize_entities(entities)
                    
                    for category, items in categories.items():
                        if items:
                            st.write(f"**{category}**")
                            cols = st.columns(3)
                            for idx, item in enumerate(items[:9]):  # Show max 9 items per category
                                with cols[idx % 3]:
                                    st.write(f"• {item}")
                    
                    # Show all entities in a table
                    with st.expander("View All Entities"):
                        import pandas as pd
                        df = pd.DataFrame(entities)
                        st.dataframe(df)
                else:
                    st.info("No named entities found. spaCy model might not be installed.")
                    st.code("pip install spacy && python -m spacy download en_core_web_sm")
            
            with tab3:
                st.subheader("Visualizations")
                
                # Word Cloud
                st.write("**Word Cloud**")
                fig = create_word_cloud(cleaned_text)
                if fig:
                    st.pyplot(fig)
                
                # Noun Phrases
                st.write("**Top Noun Phrases**")
                noun_phrases = extract_noun_phrases(cleaned_text)[:15]
                if noun_phrases:
                    for phrase in noun_phrases:
                        st.write(f"• {phrase}")
                
                # Stats
                st.write("**Text Statistics**")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Words", len(cleaned_text.split()))
                with col2:
                    st.metric("Sentences", len(sent_tokenize(cleaned_text)))
                with col3:
                    st.metric("Characters", len(cleaned_text))

    except Exception as e:
        st.error(f"❌ Error: {str(e)}")
        st.info("Make sure all dependencies are installed. Check the terminal for installation commands.")

    finally:
        if os.path.exists(file_path):
            os.remove(file_path)

else:
    # Show installation instructions if no file uploaded
    with st.expander("📦 Installation Requirements"):
        st.code("""
# Install all required packages:
pip install streamlit whisper pytesseract spacy nltk PyPDF2 pdf2image pillow moviepy
pip install keybert sentence-transformers transformers torch
pip install wordcloud matplotlib scikit-learn pandas

# Download spaCy model:
python -m spacy download en_core_web_sm

# Run the app:
streamlit run app.py
        """)
    
    st.info("👆 Upload a file to begin analysis")
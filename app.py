import streamlit as st
import re
import whisper  # from openai-whisper package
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
import pandas as pd
import google.generativeai as genai
import json
# Configure Streamlit page with light theme
st.set_page_config(
    page_title="Lecturify AI",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items=None
)

# Apply light mode theme styling
st.markdown("""
    <style>
    /* Modern Color Palette & Variables */
    :root {
        --primary-color: #4F46E5; /* Indigo 600 */
        --primary-hover: #4338ca; /* Indigo 700 */
        --secondary-color: #10B981; /* Emerald 500 */
        --background-color: #F9FAFB; /* Gray 50 */
        --card-bg: #FFFFFF;
        --text-primary: #111827; /* Gray 900 */
        --text-secondary: #4B5563; /* Gray 600 */
        --border-color: #E5E7EB; /* Gray 200 */
        --shadow-sm: 0 1px 2px 0 rgba(0, 0, 0, 0.05);
        --shadow-md: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        --shadow-lg: 0 10px 15px -3px rgba(0, 0, 0, 0.1), 0 4px 6px -2px rgba(0, 0, 0, 0.05);
    }

    /* Global Animations */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    @keyframes pulse {
        0% { transform: scale(1); }
        50% { transform: scale(1.02); }
        100% { transform: scale(1); }
    }

    /* Base Styling */
    .stApp {
        background-color: var(--background-color);
        color: var(--text-primary);
        font-family: 'Inter', sans-serif;
    }
    
    h1, h2, h3 {
        color: var(--text-primary) !important;
        font-weight: 700 !important;
    }
    
    /* Header Container */
    .header-container {
        background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 100%);
        padding: 3rem 2rem;
        border-radius: 16px;
        margin-bottom: 2.5rem;
        color: white;
        text-align: center;
        box-shadow: var(--shadow-lg);
        animation: fadeIn 0.8s ease-out;
    }
    
    .header-container h1 {
        color: white !important;
        margin-bottom: 0.5rem;
    }
    
    .header-container p {
        color: #E0E7FF;
        font-size: 1.1rem;
    }

    /* Cards & Containers */
    .info-card, .success-card, .stat-card {
        background-color: var(--card-bg);
        border: 1px solid var(--border-color);
        padding: 1.5rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        box-shadow: var(--shadow-md);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
        animation: fadeIn 0.5s ease-out;
    }
    
    .info-card:hover, .stat-card:hover {
        transform: translateY(-2px);
        box-shadow: var(--shadow-lg);
    }
    
    .success-card {
        border-left: 5px solid var(--secondary-color);
        background-color: #ECFDF5;
    }

    /* Stat Cards */
    .stat-card {
        text-align: center;
        background: linear-gradient(135deg, #ffffff 0%, #f3f4f6 100%);
    }
    
    .stat-card h3 {
        color: var(--primary-color) !important;
        font-size: 2.2rem;
        font-weight: 800;
    }

    /* Chips & Tags */
    .keyword-chip {
        display: inline-flex;
        align-items: center;
        background-color: #EEF2FF;
        color: var(--primary-color);
        padding: 0.5rem 1rem;
        border-radius: 9999px;
        margin: 0.25rem;
        font-size: 0.875rem;
        font-weight: 600;
        border: 1px solid #C7D2FE;
        transition: all 0.2s;
    }
    
    .keyword-chip:hover {
        background-color: var(--primary-color);
        color: white;
        transform: scale(1.05);
    }
    
    .entity-tag {
        display: inline-block;
        background-color: #FEF3C7;
        color: #D97706;
        padding: 0.25rem 0.75rem;
        border-radius: 6px;
        margin: 0.2rem;
        font-size: 0.85rem;
        font-weight: 500;
        border: 1px solid #FDE68A;
    }

    /* Streamlit Components Customization */
    .stButton>button {
        background-color: var(--primary-color);
        color: white;
        border-radius: 8px;
        border: none;
        padding: 0.6rem 1.2rem;
        font-weight: 600;
        box-shadow: var(--shadow-sm);
        transition: all 0.3s ease;
        width: 100%;
    }
    
    .stButton>button:hover {
        background-color: var(--primary-hover);
        box-shadow: 0 4px 12px rgba(79, 70, 229, 0.3);
        transform: translateY(-1px);
    }
    
    .download-btn {
        background-color: var(--secondary-color) !important;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 1rem;
        background-color: transparent;
        border-bottom: 2px solid var(--border-color);
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 60px;
        border-radius: 8px 8px 0 0;
        color: var(--text-secondary);
        font-weight: 600;
        padding: 0 24px;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: transparent;
        color: var(--primary-color);
        border-bottom: 3px solid var(--primary-color);
    }
    
    /* File Uploader */
    [data-testid="stFileUploader"] {
        padding: 2rem;
        border: 2px dashed var(--primary-color);
        border-radius: 12px;
        background-color: #F5F7FF;
        text-align: center;
    }

    /* Expander */
    .stExpander {
        border: 1px solid var(--border-color);
        border-radius: 8px;
        box-shadow: var(--shadow-sm);
        background-color: white;
    }
    </style>
""", unsafe_allow_html=True)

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
        return None

@st.cache_resource
def load_keybert_model():
    try:
        from keybert import KeyBERT
        from sentence_transformers import SentenceTransformer
        sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
        return KeyBERT(model=sentence_model)
    except ImportError:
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

    except ImportError:
        st.info("Install wordcloud for visualization: `pip install wordcloud matplotlib`")
        return None

# -----------------------------
# AI Generation Functions (Gemini)
# -----------------------------
def generate_summary(text, api_key):
    """Generate summary using Gemini"""
    if not api_key:
        return None
    
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-pro')
        
        prompt = f"""
        Summarize the following text into key concepts and a concise summary.
        Format the output as Markdown.
        
        Text:
        {text[:10000]}
        """
        
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        st.error(f"Gemini API Error: {str(e)}")
        return None

def generate_quiz(text, api_key, num_questions=5):
    """Generate quiz using Gemini"""
    if not api_key:
        return None
        
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-pro')
        
        prompt = f"""
        Generate {num_questions} multiple-choice questions based on the text below.
        Return the result correctly formatted as a JSON array of objects.
        Each object should have:
        - "question": The question text
        - "options": A list of 4 options
        - "answer": The correct option string (exact match)
        - "explanation": A brief explanation
        
        Do not include any markdown formatting (like ```json), just the raw JSON string.

        Text:
        {text[:10000]}
        """
        
        response = model.generate_content(prompt)
        # Clean response text just in case
        clean_text = response.text.strip()
        if clean_text.startswith("```json"):
            clean_text = clean_text[7:]
        if clean_text.endswith("```"):
            clean_text = clean_text[:-3]
            
        return json.loads(clean_text)
    except Exception as e:
        st.error(f"Quiz Generation Error: {str(e)}")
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
# Header Section
st.markdown("""
    <div class="header-container">
        <h1 style="margin: 0; text-align: center; font-size: 2.5rem;">📘 Lecturify AI</h1>
        <p style="text-align: center; font-size: 1.1rem; margin-top: 0.5rem;">Intelligent Text Extraction & Concept Analysis Platform</p>
    </div>
""", unsafe_allow_html=True)

# Sidebar for API Key
with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input("🔑 Gemini API Key", type="password", help="Enter your Google Gemini API Key here")
    if not api_key:
        st.warning("⚠️ Access to Summary & Quiz features requires an API Key.")
        st.markdown("[Get API Key](https://aistudio.google.com/app/apikey)")
    st.markdown("---")


# File Upload Section
st.markdown("### 📤 Upload Your Content")

uploaded_file = st.file_uploader(
    "Choose a file to analyze",
    type=["mp3", "wav", "mp4", "pdf", "png", "jpg", "jpeg"],
    help="Supported formats: Audio (MP3, WAV), Video (MP4), PDF, Images (PNG, JPG, JPEG)"
)

if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp:
        tmp.write(uploaded_file.read())
        file_path = tmp.name

    file_type = uploaded_file.name.split(".")[-1].lower()

    try:
        # Progress indicator
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # AUDIO
        if file_type in ["mp3", "wav"]:
            status_text.text("🎵 Processing audio file...")
            extracted_text = speech_to_text(file_path)
            progress_bar.progress(100)

        # VIDEO
        elif file_type == "mp4":
            status_text.text("🎬 Extracting audio from video...")
            progress_bar.progress(25)
            audio_path = extract_audio_from_video(file_path)
            
            status_text.text("🔊 Converting audio to text...")
            progress_bar.progress(75)
            extracted_text = speech_to_text(audio_path)
            if os.path.exists(audio_path):
                os.remove(audio_path)
            progress_bar.progress(100)

        # PDF
        elif file_type == "pdf":
            status_text.text("📄 Extracting text from PDF...")
            extracted_text = extract_text_from_pdf(file_path)
            progress_bar.progress(100)

        # IMAGE
        elif file_type in ["png", "jpg", "jpeg"]:
            status_text.text("🖼️ Recognizing text from image...")
            image = Image.open(file_path)
            extracted_text = extract_text_from_image(image)
            progress_bar.progress(100)

        status_text.empty()
        progress_bar.empty()
        
        # Success message
        st.markdown("""
            <div class="success-card">
                <h4 style="margin: 0; color: #2ca02c;">✅ Text Extraction Complete!</h4>
                <p style="margin: 0.5rem 0 0 0; color: #1b5e20;">Your content has been successfully processed and is ready for analysis.</p>
            </div>
        """, unsafe_allow_html=True)

        # Display extracted text
        with st.expander("📄 View Raw Extracted Text", expanded=False):
            st.text_area("Raw Extracted Text", extracted_text, height=200, key="raw_text", disabled=True)
            
            # Download raw text button
            st.download_button(
                label="📥 Download Raw Text",
                data=extracted_text,
                file_name="raw_extracted_text.txt",
                mime="text/plain",
                key="download_raw"
            )

        # Clean text
        if extracted_text and extracted_text.strip():
            cleaned_text = clean_lecture_text(extracted_text)
            
            with st.expander("🧹 View Cleaned Text", expanded=False):
                st.text_area("Cleaned Text", cleaned_text, height=200, key="cleaned_text", disabled=True)
                
                # Download cleaned text button
                st.download_button(
                    label="📥 Download Cleaned Text",
                    data=cleaned_text,
                    file_name="cleaned_text.txt",
                    mime="text/plain",
                    key="download_cleaned"
                )

            # CONCEPT EXTRACTION SECTION
            st.markdown("---")
            st.markdown("### 🔍 Concept & Keyword Extraction")
            
            # Create tabs for different extraction methods
            tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Keywords", "🏷️ Named Entities", "📈 Analytics", "📝 Summary", "❓ Quiz"])
            
            with tab1:
                st.subheader("Top Keywords (KeyBERT Analysis)")
                keywords = extract_keybert_keywords(cleaned_text, top_n=15)
                
                if keywords:
                    # Create two columns for better layout
                    col1, col2 = st.columns([2, 1])
                    
                    with col1:
                        st.write("**Extracted Keywords/Phrases:**")
                        for keyword in keywords.keys():
                            st.write(f"• {keyword}")
                    
                    with col2:
                        st.write("**Confidence Score:**")
                        for score in keywords.values():
                            st.write(f"{score:.3f}")
                    
                    # Keyword chips display
                    st.write("**Visual Keywords:**")
                    keywords_html = ""
                    for keyword, score in keywords.items():
                        keywords_html += f'<span class="keyword-chip">{keyword}</span>'
                    st.markdown(keywords_html, unsafe_allow_html=True)
                    
                    # Download button for keywords
                    keywords_text = "\n".join([f"{k}: {v:.3f}" for k, v in keywords.items()])
                    st.download_button(
                        label="📥 Download Keywords",
                        data=keywords_text,
                        file_name="extracted_keywords.txt",
                        mime="text/plain",
                        key="download_keywords"
                    )
                else:
                    st.info("ℹ️ No keywords extracted. Try with longer text for better results.")
            
            with tab2:
                st.subheader("Named Entities Recognition")
                entities = extract_named_entities(cleaned_text)
                
                if entities:
                    # Display categorized entities
                    categories = categorize_entities(entities)
                    
                    for category, items in categories.items():
                        if items:
                            st.markdown(f"**{category}**")
                            cols = st.columns(3)
                            for idx, item in enumerate(items[:9]):  # Show max 9 items per category
                                with cols[idx % 3]:
                                    st.markdown(f'<span class="entity-tag">{item}</span>', unsafe_allow_html=True)
                    
                    # Show all entities in a table
                    with st.expander("📋 View All Entities Details"):
                        df = pd.DataFrame(entities)
                        st.dataframe(df, use_container_width=True, hide_index=True)
                else:
                    st.info("ℹ️ No named entities found. Make sure the spaCy model is installed.")
                    st.code("pip install spacy && python -m spacy download en_core_web_sm")
            
            with tab3:
                st.subheader("Content Analytics")
                
                col1, col2, col3 = st.columns(3)
                
                word_count = len(cleaned_text.split())
                sentence_count = len(sent_tokenize(cleaned_text))
                char_count = len(cleaned_text)
                
                with col1:
                    st.markdown(f"""
                        <div class="stat-card">
                            <h3 style="margin: 0; font-size: 2rem;">{word_count}</h3>
                            <p style="margin: 0.5rem 0 0 0;">Total Words</p>
                        </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    st.markdown(f"""
                        <div class="stat-card">
                            <h3 style="margin: 0; font-size: 2rem;">{sentence_count}</h3>
                            <p style="margin: 0.5rem 0 0 0;">Sentences</p>
                        </div>
                    """, unsafe_allow_html=True)
                
                with col3:
                    st.markdown(f"""
                        <div class="stat-card">
                            <h3 style="margin: 0; font-size: 2rem;">{char_count}</h3>
                            <p style="margin: 0.5rem 0 0 0;">Characters</p>
                        </div>
                    """, unsafe_allow_html=True)
                
                # Word Cloud
                st.write("**Word Cloud Visualization:**")
                fig = create_word_cloud(cleaned_text)
                if fig:
                    st.pyplot(fig, use_container_width=True)
                
                # Noun Phrases
                st.write("**Top Noun Phrases:**")
                noun_phrases = extract_noun_phrases(cleaned_text)[:15]
                if noun_phrases:
                    phrase_html = ""
                    for phrase in noun_phrases:
                        phrase_html += f'<span class="keyword-chip">{phrase}</span>'
                    st.markdown(phrase_html, unsafe_allow_html=True)
                else:
                    st.info("No noun phrases detected in the content.")
            
            with tab4:
                st.subheader("📝 AI Summary")
                if api_key:
                    if st.button("Generate Summary"):
                        with st.spinner("Generative Summary..."):
                            summary = generate_summary(cleaned_text, api_key)
                            if summary:
                                st.markdown(summary)
                                st.download_button("📥 Download Summary", summary, "summary.md")
                else:
                    st.warning("Please enter your Gemini API Key in the sidebar to use this feature.")
            
            with tab5:
                st.subheader("❓ AI Quiz Generation")
                if api_key:
                    if st.button("Generate Quiz"):
                        with st.spinner("Generating Questions..."):
                            st.session_state.quiz_data = generate_quiz(cleaned_text, api_key)
                    
                    if 'quiz_data' in st.session_state and st.session_state.quiz_data:
                        quiz_data = st.session_state.quiz_data
                        for i, q in enumerate(quiz_data):
                            st.markdown(f"**Q{i+1}: {q['question']}**")
                            
                            # Uses a unique key for each radio button to avoid state conflicts
                            user_answer = st.radio(f"Select an option for Q{i+1}:", q['options'], key=f"q_{i}")
                            
                            with st.expander(f"Show Answer for Q{i+1}"):
                                if user_answer == q['answer']:
                                    st.success(f"✅ Correct! {q['explanation']}")
                                else:
                                    st.error(f"❌ Incorrect. The correct answer is: {q['answer']}")
                                    st.info(f"Explanation: {q['explanation']}")
                            st.divider()
                else:
                    st.warning("Please enter your Gemini API Key in the sidebar to use this feature.")

    except Exception as e:
        st.error(f"❌ Error Processing File: {str(e)}")
        st.info("💡 Troubleshooting Tips:")
        st.write("- Ensure all dependencies are properly installed")
        st.write("- Check that the file format is correct")
        st.write("- Try with a different file if the error persists")
        st.code("# Install missing dependencies:\npip install -r requirements.txt")

    finally:
        if os.path.exists(file_path):
            os.remove(file_path)

else:   
    # Welcome section when no file is uploaded
    st.markdown("""
        <div class="info-card">
            <h3 style="margin: 0; color: #1f77b4;">👆 Get Started</h3>
            <p style="margin: 0.5rem 0 0 0;">Upload a file to begin intelligent content analysis. Supported formats include:</p>
            <ul style="margin: 0.5rem 0 0 1.5rem;">
                <li><strong>Audio:</strong> MP3, WAV</li>
                <li><strong>Video:</strong> MP4</li>
                <li><strong>Documents:</strong> PDF</li>
                <li><strong>Images:</strong> PNG, JPG, JPEG</li>
            </ul>
        </div>
    """, unsafe_allow_html=True)
    
    # Features overview
    st.markdown("### ✨ Key Features")
    
    feat_col1, feat_col2, feat_col3 = st.columns(3)
    
    with feat_col1:
        st.markdown("""
            **🎙️ Audio & Video**
            
            Extract text from audio and video files with high accuracy using AI-powered transcription.
        """)
    
    with feat_col2:
        st.markdown("""
            **📄 Document & Image**
            
            Process PDFs and images with OCR technology to extract and analyze text content.
        """)
    
    with feat_col3:
        st.markdown("""
            **🔑 Smart Analysis**
            
            Extract keywords, identify entities, and gain insights with advanced NLP models.
        """)
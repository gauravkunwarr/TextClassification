import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from transformers import AutoTokenizer, AutoModel
from datasets import load_dataset
import textstat
import nltk
import re
import warnings
warnings.filterwarnings('ignore')

# Download NLTK data if missing
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

# Page configuration
st.set_page_config(
    page_title="🧠 Interpretable Text Classifier",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for black metric cards and styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem !important; 
        font-weight: bold; 
        color: #1f77b4; 
        text-align: center; 
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #000000 !important;  /* Black background */
        color: #ffffff !important;             /* White text */
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin: 0.5rem 0;
        box-shadow: 0 2px 5px rgba(31, 119, 180, 0.5);
    }
    .metric-card h4, .metric-card h2 {
        color: #ffffff !important;
        margin: 0;
    }
    .stButton > button {
        width: 100%; 
        height: 2.5em;
    }
</style>
""", unsafe_allow_html=True)

class ReadabilityFeatures:
    FEATURE_NAMES = [
        'flesch_reading_ease', 'flesch_kincaid_grade', 'gunning_fog', 
        'smog_index', 'avg_sentence_length', 'avg_word_length', 
        'lexical_diversity', 'syllable_count', 'complex_words_ratio', 'sentence_count'
    ]
    
    def extract_features(self, text):
        if not isinstance(text, str) or len(text.strip()) == 0:
            return [0] * 10
        
        try:
            flesch_reading_ease = textstat.flesch_reading_ease(text)
            flesch_kincaid_grade = textstat.flesch_kincaid_grade(text)
            gunning_fog = textstat.gunning_fog(text)
            smog_index = textstat.smog_index(text)
            
            sentences = re.split(r'[.!?]+', text)
            sentence_count = len([s for s in sentences if s.strip()])
            
            words = re.findall(r'\b\w+\b', text.lower())
            word_count = len(words)
            avg_sentence_length = word_count / max(sentence_count, 1)
            avg_word_length = np.mean([len(w) for w in words]) if words else 0
            
            unique_words = len(set(words))
            lexical_diversity = unique_words / max(word_count, 1)
            
            syllable_count = textstat.syllable_count(text)
            complex_words_ratio = textstat.difficult_words(text) / max(word_count, 1)
            
            return [
                flesch_reading_ease, flesch_kincaid_grade, gunning_fog, smog_index,
                avg_sentence_length, avg_word_length, lexical_diversity,
                syllable_count, complex_words_ratio, sentence_count
            ]
        except:
            return [0] * 10

class InterpretableTextClassifier(nn.Module):
    def __init__(self, num_classes=5, hidden_dim=256):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased')
        self.bert = AutoModel.from_pretrained('distilbert-base-uncased')
        self.readability_dim = 10
        self.attention = nn.MultiheadAttention(768, 8, batch_first=True)
        self.readability_fc = nn.Sequential(
            nn.Linear(10, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, hidden_dim), nn.ReLU()
        )
        self.classifier = nn.Sequential(
            nn.Linear(768 + hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(hidden_dim, num_classes)
        )
    
    def forward(self, input_ids, attention_mask, readability_features):
        bert_output = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        embeddings = bert_output.last_hidden_state
        attn_output, attention_weights = self.attention(embeddings, embeddings, embeddings)
        cls_embedding = attn_output[:, 0, :]
        readability_emb = self.readability_fc(readability_features)
        combined = torch.cat([cls_embedding, readability_emb], dim=-1)
        logits = self.classifier(combined)
        return logits, attention_weights

@st.cache_data
def load_sample_datasets():
    try:
        bbc_dataset = load_dataset("SetFit/bbc-news", split="train[:300]")
        bbc_df = pd.DataFrame(bbc_dataset)
        bbc_df.columns = ['text', 'label']
        bbc_df['source'] = 'BBC News'
        
        ag_dataset = load_dataset("ag_news", split='train[:700]')
        ag_df = pd.DataFrame(ag_dataset)
        ag_df.columns = ['label', 'text', 'title']
        ag_df = ag_df[['text', 'label']].copy()
        ag_df['source'] = 'AG News'
        
        combined_df = pd.concat([bbc_df, ag_df], ignore_index=True)
    except Exception:
        categories = ['Business', 'Technology', 'Politics', 'Sports', 'Entertainment']
        synthetic_texts = []
        labels = []
        for i, category in enumerate(categories):
            for _ in range(200):
                texts = [
                    f"Latest {category.lower()} news: major developments reported today.",
                    f"{category} industry experiences significant growth this quarter.",
                    f"Breaking {category.lower()}: new policy announced.",
                    f"{category} sector faces challenges amid economic uncertainty.",
                    f"Experts predict {category.lower()} boom next year."
                ]
                synthetic_texts.extend(texts)
                labels.extend([i] * len(texts))
        combined_df = pd.DataFrame({
            'text': synthetic_texts[:1000],
            'label': labels[:1000],
            'source': 'Demo Data'
        })
    
    readability_extractor = ReadabilityFeatures()
    feature_list = [readability_extractor.extract_features(text) for text in combined_df['text']]
    feature_df = pd.DataFrame(feature_list, columns=ReadabilityFeatures.FEATURE_NAMES)
    final_df = pd.concat([combined_df.reset_index(drop=True), feature_df.reset_index(drop=True)], axis=1)
    
    return final_df

@st.cache_resource
def load_model(num_classes=5):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = InterpretableTextClassifier(num_classes=num_classes).to(device)
    model.eval()
    return model, device

def predict_text(text, model, device):
    readability_extractor = ReadabilityFeatures()
    features = readability_extractor.extract_features(text)
    feature_tensor = torch.FloatTensor([features]).to(device)
    
    tokenizer = model.tokenizer
    encoding = tokenizer(text, truncation=True, padding='max_length', max_length=256, return_tensors='pt')
    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)
    
    with torch.no_grad():
        logits, attention_weights = model(input_ids, attention_mask, feature_tensor)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
        pred = torch.argmax(logits, dim=-1).cpu().numpy()[0]
    
    tokens = tokenizer.convert_ids_to_tokens(input_ids[0])
    valid_tokens = [t for t in tokens if t not in ['[PAD]', '[CLS]', '[SEP]']][:50]
    
    return {
        'prediction': f"Class {pred}",
        'confidence': float(probs[pred]),
        'probabilities': probs,
        'attention_weights': attention_weights[0, 0].cpu().numpy(),
        'tokens': valid_tokens,
        'features': dict(zip(ReadabilityFeatures.FEATURE_NAMES, features))
    }

def main():
    st.markdown('<h1 class="main-header">🧠 Interpretable Text Classifier</h1>', unsafe_allow_html=True)
    st.markdown("### Attention Heatmaps + Readability Features | BBC News & AG News")
    
    with st.spinner("Loading datasets and model..."):
        df = load_sample_datasets()
        model, device = load_model(num_classes=df['label'].nunique())
    
    st.success(f"✅ Loaded {len(df)} samples from {df['source'].value_counts().to_dict()}")
    
    st.sidebar.header("📊 Controls")
    dataset_view = st.sidebar.selectbox("View Dataset", ["All"] + sorted(df['source'].unique().tolist()))
    view_df = df[df['source'] == dataset_view] if dataset_view != "All" else df
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("🔍 Text Prediction & Analysis")
        
        sample_idx = st.selectbox("Pick sample:", range(min(10, len(view_df))), 
                                  format_func=lambda i: f"Sample {i+1} ({view_df.iloc[i]['source']})")
        user_text = st.text_area(
            "Enter/paste text:",
            value=view_df.iloc[sample_idx]['text'] if len(view_df) > sample_idx else "",
            height=200
        )
        
        if st.button("🚀 ANALYZE TEXT", type="primary", use_container_width=True):
            if user_text.strip():
                with st.spinner("🔬 Computing attention & features..."):
                    result = predict_text(user_text, model, device)
                    
                    c1, c2, c3 = st.columns(3)
                    with c1:
                        st.markdown(f"""
                        <div class="metric-card">
                            <h4>🎯 Prediction</h4>
                            <h2>{result['prediction']}</h2>
                        </div>
                        """, unsafe_allow_html=True)
                    with c2:
                        st.markdown(f"""
                        <div class="metric-card">
                            <h4>📊 Confidence</h4>
                            <h2>{result['confidence']:.1%}</h2>
                        </div>
                        """, unsafe_allow_html=True)
                    with c3:
                        st.markdown(f"""
                        <div class="metric-card">
                            <h4>📝 Tokens</h4>
                            <h2>{len(result['tokens'])}</h2>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    prob_df = pd.DataFrame({
                        'Class': [f'Class {i}' for i in range(len(result['probabilities']))],
                        'Probability': result['probabilities']
                    }).sort_values('Probability', ascending=True)
                    
                    fig_prob = px.bar(prob_df, x='Probability', y='Class', 
                                      orientation='h', title="🔥 Prediction Confidence")
                    st.plotly_chart(fig_prob, use_container_width=True)
                    
                    st.subheader("👁️ Attention Heatmap")
                    fig_attn = go.Figure(data=go.Heatmap(
                        z=[result['attention_weights']],
                        x=result['tokens'],
                        y=['Attention'],
                        colorscale='Viridis',
                        zmid=np.mean(result['attention_weights']),
                        hovertemplate='<b>Token:</b> %{x}<br><b>Attention:</b> %{z:.3f}<extra></extra>'
                    ))
                    fig_attn.update_layout(height=350, xaxis_tickangle=-45, showlegend=False)
                    st.plotly_chart(fig_attn, use_container_width=True)
                    
                    top_idx = np.argsort(result['attention_weights'])[-10:]
                    top_tokens = []
                    for i in top_idx:
                        if i < len(result['tokens']) and result['tokens'][i] not in ['[PAD]', '[CLS]', '[SEP]']:
                            top_tokens.append((result['tokens'][i], result['attention_weights'][i]))
                    
                    st.info("**🔥 Top 10 Most Important Tokens:**")
                    top_df = pd.DataFrame(top_tokens[:10], columns=['Token', 'Attention'])
                    st.dataframe(top_df.style.format({'Attention': '{:.3f}'}), use_container_width=True)
    
    with col2:
        st.header("📈 Dataset Overview")
        
        st.metric("Total Samples", len(view_df))
        st.metric("Classes", view_df['label'].nunique())
        st.metric("Avg Length", f"{view_df['text'].str.len().mean():.0f} chars")
        
        class_counts = view_df['label'].value_counts().sort_index()
        fig_pie = px.pie(
            values=class_counts.values, 
            names=[f"Class {int(i)}" for i in class_counts.index],
            title="Class Distribution"
        )
        st.plotly_chart(fig_pie, use_container_width=True)
        
        st.subheader("📖 Readability Scores")
        col_r1, col_r2 = st.columns(2)
        with col_r1:
            st.metric("Flesch Ease", f"{view_df['flesch_reading_ease'].mean():.1f}")
        with col_r2:
            st.metric("Grade Level", f"{view_df['flesch_kincaid_grade'].mean():.1f}")
    
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 1rem;'>
        ✅ <b>Interpretable Text Classification</b> | 
        DistilBERT + Attention + Readability Features<br>
        BBC News & AG News Datasets | Streamlit + PyTorch
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
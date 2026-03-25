import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.preprocessing import LabelEncoder
import textstat
import nltk
import re
from collections import Counter

nltk.download('stopwords', quiet=True)

class ReadabilityFeatures:
    """Extract readability and cognitive load features"""
    
    FEATURE_NAMES = [
        'flesch_reading_ease', 'flesch_kincaid_grade', 'gunning_fog', 
        'smog_index', 'avg_sentence_length', 'avg_word_length', 
        'lexical_diversity', 'syllable_count', 'complex_words_ratio', 'sentence_count'
    ]
    
    def extract_features(self, text):
        """Extract 10 readability features"""
        if not isinstance(text, str) or len(text.strip()) == 0:
            return [0.0] * 10
        
        try:
            # Textstat features
            flesch_reading_ease = textstat.flesch_reading_ease(text)
            flesch_kincaid_grade = textstat.flesch_kincaid_grade(text)
            gunning_fog = textstat.gunning_fog(text)
            smog_index = textstat.smog_index(text)
            
            # Custom features
            sentences = re.split(r'[.!?]+', text)
            sentence_count = len([s for s in sentences if s.strip()])
            
            words = re.findall(r'\b\w+\b', text.lower())
            word_count = len(words)
            avg_sentence_length = word_count / max(sentence_count, 1)
            avg_word_length = np.mean([len(w) for w in words]) if words else 0.0
            
            unique_words = len(set(words))
            lexical_diversity = unique_words / max(word_count, 1)
            
            syllable_count = textstat.syllable_count(text)
            complex_words_ratio = textstat.difficult_words(text) / max(word_count, 1)
            
            return [
                float(flesch_reading_ease), float(flesch_kincaid_grade), 
                float(gunning_fog), float(smog_index),
                float(avg_sentence_length), float(avg_word_length), 
                float(lexical_diversity), float(syllable_count),
                float(complex_words_ratio), float(sentence_count)
            ]
        except Exception as e:
            print(f"Feature extraction warning: {e}")
            return [0.0] * 10

def load_datasets(max_bbc=500, max_ag=1500):
    """Load BBC News and AG News datasets with proper error handling"""
    try:
        # BBC News Dataset
        print("Loading BBC News dataset...")
        bbc_dataset = load_dataset("SetFit/bbc-news", split=f"train[:{max_bbc}]")
        bbc_df = pd.DataFrame(bbc_dataset)
        if len(bbc_df.columns) >= 2:
            bbc_df.columns = ['text', 'label'] + [f'col_{i}' for i in range(len(bbc_df.columns)-2)]
            bbc_df = bbc_df[['text', 'label']]
        else:
            raise ValueError("BBC dataset columns mismatch")
        print(f"✅ BBC: {len(bbc_df)} samples")
        
        # AG News Dataset
        print("Loading AG News dataset...")
        ag_dataset = load_dataset("ag_news", split=f"train[:{max_ag}]")
        ag_df = pd.DataFrame(ag_dataset)
        # AG News has columns: ['label', 'title', 'text']
        if len(ag_df.columns) >= 3:
            ag_df.columns = ['label', 'title', 'text'] + [f'col_{i}' for i in range(len(ag_df.columns)-3)]
            ag_df = ag_df[['text', 'label']]
        else:
            raise ValueError("AG dataset columns mismatch")
        print(f"✅ AG News: {len(ag_df)} samples")
        
        return bbc_df, ag_df
        
    except Exception as e:
        print(f"❌ Dataset loading failed: {e}")
        print("🔄 Using synthetic fallback data...")
        
        # FIXED: Proper synthetic data with matching lengths
        categories = ['business', 'tech', 'politics', 'sports', 'entertainment']
        bbc_texts = []
        bbc_labels = []
        
        for i, cat in enumerate(categories):
            base_texts = [
                f"The latest economic report shows growth in {cat} sector.",
                f"Scientists discover new {cat} breakthrough.",
                f"Government announces new {cat} policies."
            ]
            bbc_texts.extend(base_texts * 100)  # 300 texts
            bbc_labels.extend([i] * len(base_texts * 100))
        
        bbc_df = pd.DataFrame({
            'text': bbc_texts[:500],
            'label': bbc_labels[:500]
        })
        
        # AG News synthetic
        ag_categories = ['World', 'Sports', 'Business', 'Sci/Tech']
        ag_texts = []
        ag_labels = []
        
        for i, cat in enumerate(ag_categories):
            base_texts = [
                f"{cat}: Team wins championship after dramatic final.",
                f"{cat}: Weather forecast predicts heavy rain.",
                f"{cat}: New smartphone with AI features released."
            ]
            ag_texts.extend(base_texts * 375)  # 1500 texts
            ag_labels.extend([i] * len(base_texts * 375))
        
        ag_df = pd.DataFrame({
            'text': ag_texts[:1500],
            'label': ag_labels[:1500]
        })
        
        print(f"✅ Synthetic data - BBC: {len(bbc_df)}, AG: {len(ag_df)}")
        return bbc_df, ag_df

def prepare_features(df, readability_features):
    """Add readability features to dataframe"""  
    feature_list = []
    for _, row in df.iterrows():
        features = readability_features.extract_features(row['text'])
        feature_list.append(features)
    
    feature_df = pd.DataFrame(feature_list, columns=ReadabilityFeatures.FEATURE_NAMES)
    return pd.concat([df.reset_index(drop=True), feature_df.reset_index(drop=True)], axis=1)
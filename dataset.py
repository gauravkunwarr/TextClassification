import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder  # ✅ FIXED: Added import
from sklearn.model_selection import train_test_split

class TextClassificationDataset(Dataset):
    """Text dataset with readability features"""
    
    def __init__(self, texts, labels, readability_features, tokenizer_name='distilbert-base-uncased', max_length=256):
        self.texts = texts
        self.labels = labels
        self.readability_features = np.array(readability_features, dtype=np.float32)
        self.max_length = max_length
        
        # Safe tokenizer loading
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        except Exception as e:
            print(f"Tokenizer warning: {e}. Using basic tokenizer.")
            self.tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased', trust_remote_code=True)
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text, truncation=True, padding='max_length',
            max_length=self.max_length, return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'readability_features': torch.FloatTensor(self.readability_features[idx]),
            'labels': torch.LongTensor([label])
        }

def prepare_datasets(df, readability_features, test_size=0.15, val_size=0.15, random_state=42):
    """Prepare train/val/test datasets"""
    
    # Encode labels ✅ FIXED
    le = LabelEncoder()
    labels = le.fit_transform(df['label'].astype(str).values)  # Convert to str first
    
    # Features (columns after text, label, source)
    feature_start = 3 if 'source' in df.columns else 2
    feature_cols = df.columns[feature_start:]
    features = df[feature_cols].values.astype(np.float32)
    
    print(f"Features shape: {features.shape}, Labels shape: {labels.shape}")
    
    # Split data
    train_texts, temp_texts, train_labels, temp_labels, train_features, temp_features = train_test_split(
        df['text'], labels, features,
        test_size=test_size + val_size, random_state=random_state, stratify=labels
    )
    
    val_texts, test_texts, val_labels, test_labels, val_features, test_features = train_test_split(
        temp_texts, temp_labels, temp_features,
        test_size=test_size/(test_size + val_size),
        random_state=random_state, stratify=temp_labels
    )
    
    # Create datasets
    train_dataset = TextClassificationDataset(train_texts.values, train_labels, train_features)
    val_dataset = TextClassificationDataset(val_texts.values, val_labels, val_features)
    test_dataset = TextClassificationDataset(test_texts.values, test_labels, test_features)
    
    print(f"✅ Datasets ready - Train:{len(train_dataset)}, Val:{len(val_dataset)}, Test:{len(test_dataset)}")
    return train_dataset, val_dataset, test_dataset, le
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel

class InterpretableTextClassifier(nn.Module):
    """
    Interpretable Text Classifier with Attention and Readability Features
    """
    def __init__(self, num_classes=5, hidden_dim=256, num_attention_heads=8):
        super(InterpretableTextClassifier, self).__init__()
        
        # BERT Model and Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased')
        self.bert = AutoModel.from_pretrained('distilbert-base-uncased')
        
        # Readability feature dimensions (10 features)
        self.readability_dim = 10
        
        # Multi-head attention for interpretability
        self.attention = nn.MultiheadAttention(
            embed_dim=768, 
            num_heads=num_attention_heads, 
            batch_first=True,
            dropout=0.1
        )
        
        # Readability feature processing network
        self.readability_fc = nn.Sequential(
            nn.Linear(self.readability_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, hidden_dim),
            nn.ReLU()
        )
        
        # Combined classification head
        self.classifier = nn.Sequential(
            nn.Linear(768 + hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, num_classes)
        )
        
        self.dropout = nn.Dropout(0.3)
        
    def forward(self, input_ids, attention_mask, readability_features):
        """
        Forward pass with attention weights for interpretability
        """
        # Get BERT embeddings
        bert_output = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        embeddings = bert_output.last_hidden_state  # [batch, seq_len, 768]
        
        # Apply self-attention
        attn_output, attention_weights = self.attention(embeddings, embeddings, embeddings)
        
        # Use [CLS] token representation
        cls_embedding = attn_output[:, 0, :]  # [batch, 768]
        
        # Process readability features
        readability_emb = self.readability_fc(readability_features)  # [batch, hidden_dim]
        
        # Combine BERT + Readability features
        combined = torch.cat([cls_embedding, readability_emb], dim=-1)
        combined = self.dropout(combined)
        
        # Classification
        logits = self.classifier(combined)
        
        return logits, attention_weights
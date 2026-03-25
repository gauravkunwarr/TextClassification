#!/usr/bin/env python3
"""
✅ COMPLETE WORKING Training Script (FIXED)
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
import joblib
from tqdm import tqdm
import argparse

# Safe imports
try:
    from model import InterpretableTextClassifier
    from dataset import prepare_datasets
    from utils import load_datasets, ReadabilityFeatures, prepare_features
    print("✅ All modules imported successfully")
except ImportError as e:
    print(f"❌ Import error: {e}")
    exit(1)


# ✅ FIX FUNCTION (centralized label handling)
def process_labels(labels):
    if labels.dim() > 1:
        labels = labels.squeeze()      # (B,1) → (B,)
    return labels.long()              # required by CrossEntropyLoss


def train_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0, 0, 0
    
    progress = tqdm(dataloader, desc="Training")
    for batch in progress:
        optimizer.zero_grad()
        
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        readability_features = batch['readability_features'].to(device)
        
        # ✅ FIX APPLIED
        labels = process_labels(batch['labels'].to(device))
        
        logits, _ = model(input_ids, attention_mask, readability_features)
        loss = criterion(logits, labels)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = logits.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        progress.set_postfix(loss=loss.item(), acc=f"{100.*correct/total:.1f}%")
    
    return total_loss/len(dataloader), 100.*correct/total


def validate(model, dataloader, criterion, device):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    all_preds, all_labels = [], []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validation"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            readability_features = batch['readability_features'].to(device)
            
            # ✅ FIX APPLIED
            labels = process_labels(batch['labels'].to(device))
            
            logits, _ = model(input_ids, attention_mask, readability_features)
            loss = criterion(logits, labels)
            
            total_loss += loss.item()
            _, predicted = logits.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    acc = 100.*correct/total
    return total_loss/len(dataloader), acc, all_preds, all_labels


def main(args):
    os.makedirs('models', exist_ok=True)
    
    print("📥 Loading datasets...")
    bbc_df, ag_df = load_datasets()
    
    bbc_df['source'] = 'BBC'
    ag_df['source'] = 'AG'
    df = pd.concat([bbc_df, ag_df], ignore_index=True)
    
    print(f"✅ Dataset: {len(df)} samples, {df['label'].nunique()} classes")
    
    # Feature engineering
    rf = ReadabilityFeatures()
    df = prepare_features(df, rf)
    
    # Dataset split
    train_ds, val_ds, test_ds, le = prepare_datasets(df, rf)
    
    # Loaders
    train_loader = DataLoader(train_ds, args.batch_size, True)
    val_loader = DataLoader(val_ds, args.batch_size, False)
    test_loader = DataLoader(test_ds, args.batch_size, False)
    
    # Model setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = InterpretableTextClassifier(num_classes=len(le.classes_)).to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    
    # Training loop
    best_acc = 0
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc, _, _ = validate(model, val_loader, criterion, device)
        
        print(f"Train: {train_loss:.4f} ({train_acc:.1f}%) | Val: {val_loss:.4f} ({val_acc:.1f}%)")
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                'model': model.state_dict(),
                'le': le,
                'epoch': epoch,
                'acc': val_acc
            }, 'models/best_model.pth')
    
    # Final test
    test_loss, test_acc, _, _ = validate(model, test_loader, criterion, device)
    print(f"\n🏆 FINAL TEST: {test_acc:.1f}%")
    
    joblib.dump(le, 'models/label_encoder.pkl')
    print("✅ Saved models/best_model.pth")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--lr', type=float, default=2e-5)
    args = parser.parse_args()
    
    main(args)
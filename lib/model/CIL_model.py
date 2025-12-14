import torch
import torch.nn as nn
from torch.utils.data import random_split
import torch.optim as optim
import os
from torch.utils.data import DataLoader
import numpy as np


class DynamicEmbedding(nn.Module):
    def __init__(self, vocab, embed_dim, padding_idx=0):
        """
        Initialize the DynamicEmbedding module.

        Args:
            vocab: Vocabulary dictionary mapping tokens to their indices.
            embed_dim: Dimension of the embedding vectors.
            padding_idx: Index of the padding token.
        """
        super().__init__()
        self.vocab = vocab.copy()
        self.embed_dim = embed_dim
        self.padding_idx = padding_idx
        self.embedding = nn.Embedding(len(self.vocab), embed_dim, padding_idx=padding_idx)
    
    def expand_vocab(self, new_tokens):
        """
        Expands the embedding matrix to accommodate new tokens.

        Args:
            new_tokens (list): List of new tokens to add to the vocabulary
        """
        old_vocab_size = len(self.vocab)
        tokens_to_add = [t for t in new_tokens if t not in self.vocab]
        
        if not tokens_to_add:
            return  # No new tokens to add
        
        # Get device from existing embedding to preserve it
        device = next(self.embedding.parameters()).device
        
        # Create a new embedding matrix and copy the old weights
        new_vocab_size = old_vocab_size + len(tokens_to_add)
        new_embedding = nn.Embedding(new_vocab_size, self.embed_dim, padding_idx=self.padding_idx)
        new_embedding = new_embedding.to(device)  # Move to same device
        with torch.no_grad():
            new_embedding.weight[:old_vocab_size] = self.embedding.weight
            # Initialize new embeddings with small random values
            new_embedding.weight[old_vocab_size:] = torch.randn(
                len(tokens_to_add), self.embed_dim, device=device) * 0.02
        self.embedding = new_embedding

        # Update vocabulary
        for token in tokens_to_add:
            self.vocab[token] = len(self.vocab)
    
    def forward(self, token_idxs):
        return self.embedding(token_idxs)

class FeatureExtractor(nn.Module):
    def __init__(self, vocab, embed_dim=64, hidden_dim=128, padding_idx=0):
        super().__init__()
        self.embed = DynamicEmbedding(vocab, embed_dim, padding_idx)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
    
    def forward(self, input_tensor):
        embeds = self.embed(input_tensor)
        lstm_out, _ = self.lstm(embeds)
        features = lstm_out[:, -1, :]
        return features

class IncrementalLSTMClassifier(nn.Module):
    def __init__(self, vocab, embed_dim=64, hidden_dim=128, num_classes=10, padding_idx=0):
        super().__init__()
        self.feature_extractor = FeatureExtractor(vocab, embed_dim, hidden_dim, padding_idx)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, input_tensor):
        """
        Forward pass using pre-encoded inputs
        Args:
            input_tensor: Tensor of token indices, shape (B, T)
        Returns:
            logits: Tensor of logits, shape (B, num_classes)
        """
        features = self.feature_extractor(input_tensor)
        logits = self.classifier(features)
        return logits

    def extract_features(self, input_tensor):
        return self.feature_extractor(input_tensor)

    def incremental_learning(self, new_tokens, new_classes):
        """
        Incremental learning to add new tokens and classes.
        """
        # Update embeddings to accommodate new tokens
        if new_tokens:
            self.feature_extractor.embed.expand_vocab(new_tokens)
        
        # Update the classification head to accommodate new classes
        if new_classes > self.classifier.out_features:
            device = next(self.classifier.parameters()).device
            
            old_weight = self.classifier.weight.data
            old_bias = self.classifier.bias.data
            
            new_classifier = nn.Linear(self.classifier.in_features, new_classes)
            new_classifier = new_classifier.to(device)  # Move to same device
            with torch.no_grad():
                new_classifier.weight[:self.classifier.out_features] = old_weight
                new_classifier.bias[:self.classifier.out_features] = old_bias
                
                # Initialize new weights with small random values
                new_classifier.weight[self.classifier.out_features:] = torch.randn(
                    new_classes - self.classifier.out_features, 
                    self.classifier.in_features, device=device) * 0.02
                new_classifier.bias[self.classifier.out_features:] = 0
                
            self.classifier = new_classifier

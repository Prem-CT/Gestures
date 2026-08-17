import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    """
    Standard sinusoidal positional encoding to inject sequential order into the transformer input.
    """
    def __init__(self, d_model, max_len=1000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: [batch_size, seq_len, d_model]
        # Adds the positional encoding to the input representation
        x = x + self.pe[:, :x.size(1)]
        return x

class TemporalTransformerClassifier(nn.Module):
    """
    Temporal Transformer Encoder with multi-task prediction heads for
    classifying both the gloss (gesture class) and intent (question/command/statement).
    """
    def __init__(self, input_dim=1629, num_classes=6, num_intents=3, d_model=256, nhead=4, num_layers=2, dim_feedforward=512, dropout=0.1):
        super().__init__()
        # Project 1629-dimensional landmarks vector into a d_model space
        self.input_projection = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        
        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=dim_feedforward, 
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Task 1 Head: Gesture/Gloss Classifier
        self.fc_gloss = nn.Linear(d_model, num_classes)
        
        # Task 2 Head: Intent Classifier (question, command, statement/emotion)
        self.fc_intent = nn.Linear(d_model, num_intents)
        
    def forward(self, x):
        # Input shape: [batch_size, seq_len, input_dim]
        
        # 1. Project to d_model space
        x = self.input_projection(x) # [batch_size, seq_len, d_model]
        
        # 2. Apply positional encoding
        x = self.pos_encoder(x)
        
        # 3. Pass through Transformer Encoder
        x = self.transformer_encoder(x) # [batch_size, seq_len, d_model]
        
        # 4. Global Average Pooling (temporal average)
        # Squeeze the sequence length dimension
        x = x.mean(dim=1) # [batch_size, d_model]
        
        # 5. Classify
        gloss_logits = self.fc_gloss(x)
        intent_logits = self.fc_intent(x)
        
        return gloss_logits, intent_logits

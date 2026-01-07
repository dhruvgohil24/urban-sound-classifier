"""
Hybrid CNN-LSTM-Attention Model for Urban Sound Classification

This model combines:
- Convolutional layers for spatial feature extraction from spectrograms
- LSTM layers for temporal sequence modeling
- Multi-head attention for focusing on important time steps
- Squeeze-and-Excitation blocks for channel-wise attention
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional


class SqueezeExcitation(nn.Module):
    """
    Squeeze-and-Excitation block for channel attention.
    
    Reference: "Squeeze-and-Excitation Networks" (Hu et al., 2018)
    """
    
    def __init__(self, channels: int, reduction: int = 16):
        """
        Initialize SE block.
        
        Args:
            channels: Number of input channels
            reduction: Reduction ratio for bottleneck
        """
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor (batch, channels, height, width)
            
        Returns:
            Attention-weighted tensor
        """
        b, c, _, _ = x.size()
        # Squeeze: global average pooling
        y = self.avg_pool(x).view(b, c)
        # Excitation: FC layers
        y = self.fc(y).view(b, c, 1, 1)
        # Scale
        return x * y.expand_as(x)


class ConvBlock(nn.Module):
    """
    Convolutional block with BatchNorm, ReLU, and optional SE.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Tuple[int, int] = (3, 3),
        stride: Tuple[int, int] = (1, 1),
        padding: Tuple[int, int] = (1, 1),
        use_se: bool = True,
        se_reduction: int = 16
    ):
        """
        Initialize convolutional block.
        
        Args:
            in_channels: Input channels
            out_channels: Output channels
            kernel_size: Convolution kernel size
            stride: Stride
            padding: Padding
            use_se: Whether to use SE block
            se_reduction: SE reduction ratio
        """
        super().__init__()
        
        self.conv = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.use_se = use_se
        if use_se:
            self.se = SqueezeExcitation(out_channels, se_reduction)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        
        if self.use_se:
            x = self.se(x)
        
        return x


class MultiHeadAttention(nn.Module):
    """
    Multi-head self-attention mechanism.
    """
    
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.1
    ):
        """
        Initialize multi-head attention.
        
        Args:
            embed_dim: Embedding dimension
            num_heads: Number of attention heads
            dropout: Dropout probability
        """
        super().__init__()
        
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input tensor (batch, seq_len, embed_dim)
            mask: Attention mask
            
        Returns:
            Output tensor and attention weights
        """
        batch_size, seq_len, embed_dim = x.shape
        
        # Compute Q, K, V
        qkv = self.qkv(x).reshape(
            batch_size, seq_len, 3, self.num_heads, self.head_dim
        )
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Scaled dot-product attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        attn_output = torch.matmul(attn_weights, v)
        
        # Reshape and project
        attn_output = attn_output.transpose(1, 2).reshape(
            batch_size, seq_len, embed_dim
        )
        output = self.out_proj(attn_output)
        
        return output, attn_weights.mean(dim=1)  # Average over heads


class HybridCNNLSTMAttention(nn.Module):
    """
    Hybrid model combining CNN, LSTM, and Attention mechanisms.
    
    Architecture:
    1. CNN backbone for spatial feature extraction
    2. Bidirectional LSTM for temporal modeling
    3. Multi-head attention for temporal aggregation
    4. Classification head
    """
    
    def __init__(
        self,
        num_classes: int = 8,
        input_channels: int = 1,
        cnn_channels: List[int] = [64, 128, 256, 512],
        cnn_kernels: Optional[List[Tuple[int, int]]] = None,
        lstm_hidden: int = 256,
        lstm_layers: int = 2,
        lstm_bidirectional: bool = True,
        attention_heads: int = 8,
        attention_dim: int = 512,
        dropout: float = 0.3,
        use_se: bool = True,
        se_reduction: int = 16
    ):
        """
        Initialize hybrid model.
        
        Args:
            num_classes: Number of output classes
            input_channels: Number of input channels (1 for mono)
            cnn_channels: List of CNN channel dimensions
            cnn_kernels: List of CNN kernel sizes
            lstm_hidden: LSTM hidden dimension
            lstm_layers: Number of LSTM layers
            lstm_bidirectional: Whether LSTM is bidirectional
            attention_heads: Number of attention heads
            attention_dim: Attention dimension
            dropout: Dropout probability
            use_se: Whether to use SE blocks
            se_reduction: SE reduction ratio
        """
        super().__init__()
        
        self.num_classes = num_classes
        
        # Default kernels if not provided
        if cnn_kernels is None:
            cnn_kernels = [(3, 3)] * len(cnn_channels)
        
        # CNN backbone
        self.cnn_blocks = nn.ModuleList()
        in_ch = input_channels
        
        for out_ch, kernel in zip(cnn_channels, cnn_kernels):
            self.cnn_blocks.append(
                ConvBlock(
                    in_ch, out_ch,
                    kernel_size=kernel,
                    padding=(kernel[0]//2, kernel[1]//2),
                    use_se=use_se,
                    se_reduction=se_reduction
                )
            )
            in_ch = out_ch
        
        # Max pooling after each CNN block
        self.pool = nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2))
        
        # Adaptive pooling to fixed size
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, None))
        
        # LSTM for temporal modeling
        lstm_input_size = cnn_channels[-1]
        self.lstm = nn.LSTM(
            input_size=lstm_input_size,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0,
            bidirectional=lstm_bidirectional
        )
        
        # Attention mechanism
        lstm_output_size = lstm_hidden * 2 if lstm_bidirectional else lstm_hidden
        self.attention = MultiHeadAttention(
            embed_dim=attention_dim,
            num_heads=attention_heads,
            dropout=dropout
        )
        
        # Projection to attention dimension
        self.proj = nn.Linear(lstm_output_size, attention_dim)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(attention_dim, attention_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(attention_dim // 2, num_classes)
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize model weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input tensor (batch, channels, height, width)
            return_attention: Whether to return attention weights
            
        Returns:
            Class logits (and optionally attention weights)
        """
        # CNN feature extraction
        for cnn_block in self.cnn_blocks:
            x = cnn_block(x)
            x = self.pool(x)
        
        # x shape: (batch, channels, height, width)
        
        # Adaptive pooling over frequency dimension
        x = self.adaptive_pool(x)  # (batch, channels, 1, time)
        x = x.squeeze(2)  # (batch, channels, time)
        
        # Transpose for LSTM: (batch, time, channels)
        x = x.transpose(1, 2)
        
        # LSTM
        lstm_out, _ = self.lstm(x)  # (batch, time, lstm_hidden*2)
        
        # Project to attention dimension
        x = self.proj(lstm_out)  # (batch, time, attention_dim)
        
        # Multi-head attention
        attn_out, attn_weights = self.attention(x)  # (batch, time, attention_dim)
        
        # Global average pooling over time
        x = attn_out.mean(dim=1)  # (batch, attention_dim)
        
        # Classification
        logits = self.classifier(x)  # (batch, num_classes)
        
        if return_attention:
            return logits, attn_weights
        return logits
    
    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract embeddings before classification layer.
        
        Args:
            x: Input tensor
            
        Returns:
            Feature embeddings
        """
        # Forward pass without classification
        for cnn_block in self.cnn_blocks:
            x = cnn_block(x)
            x = self.pool(x)
        
        x = self.adaptive_pool(x).squeeze(2).transpose(1, 2)
        lstm_out, _ = self.lstm(x)
        x = self.proj(lstm_out)
        attn_out, _ = self.attention(x)
        embeddings = attn_out.mean(dim=1)
        
        return embeddings


if __name__ == "__main__":
    # Test model
    model = HybridCNNLSTMAttention(
        num_classes=8,
        input_channels=1,
        cnn_channels=[64, 128, 256, 512],
        lstm_hidden=256,
        attention_heads=8
    )
    
    # Dummy input: (batch=4, channels=1, freq=128, time=173)
    x = torch.randn(4, 1, 128, 173)
    
    # Forward pass
    logits, attention = model(x, return_attention=True)
    
    print(f"Model: HybridCNNLSTMAttention")
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {logits.shape}")
    print(f"Attention shape: {attention.shape}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

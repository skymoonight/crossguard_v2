"""Model configuration for CrossGuard V2."""

from dataclasses import dataclass
from typing import Dict, Any, Optional


@dataclass
class ModelConfig:
    """Configuration for CrossGuard V2 dual-branch model."""
    
    # TGN Branch (Graph) Settings
    tgn_node_dim: int = 16  # Kairos와 동일한 노드 임베딩 차원
    tgn_edge_dim: int = 100  # 엣지 임베딩 차원
    tgn_time_dim: int = 100  # 시간 인코딩 차원
    tgn_memory_dim: int = 100  # 메모리 상태 차원
    tgn_neighbor_size: int = 20  # 이웃 샘플링 크기
    tgn_num_layers: int = 2  # TGN 레이어 수
    
    # Transformer Branch (Sequence) Settings
    transformer_vocab_size: int = 195  # 실제 어휘 크기 (CADETS E3 + 38 missing tokens)
    transformer_hidden_dim: int = 768  # 은닉 차원
    transformer_num_heads: int = 12  # 어텐션 헤드 수
    transformer_num_layers: int = 6  # 트랜스포머 레이어 수
    transformer_max_seq_length: int = 512  # 최대 시퀀스 길이
    transformer_dropout: float = 0.1  # 드롭아웃 비율
    
    # Cross-Modal Fusion Settings
    fusion_hidden_dim: int = 256  # 융합 레이어 은닉 차원
    fusion_num_layers: int = 3  # 융합 레이어 수
    fusion_dropout: float = 0.2  # 융합 드롭아웃
    fusion_method: str = "attention"  # "attention", "concat", "gated"
    
    # Output Settings
    output_dim: int = 256  # 최종 출력 차원
    num_anomaly_types: int = 15  # 이상 탐지 타입 수 (보안 특징 수와 동일)
    
    # Training Settings
    learning_rate: float = 0.0001
    weight_decay: float = 0.01
    batch_size: int = 32
    max_epochs: int = 100
    patience: int = 10  # Early stopping
    
    # Loss Function Settings
    reconstruction_weight: float = 1.0  # 재구성 손실 가중치 (주요 학습 신호)
    contrastive_weight: float = 0.0  # 대조 학습 손실 가중치 (비활성화)
    consistency_weight: float = 0.5  # 브랜치 간 일관성 손실 가중치
    anomaly_weight: float = 0.0  # 이상 탐지 손실 가중치 (초기 학습에서는 비활성화)
    
    # Unsupervised Learning Settings
    temperature: float = 0.07  # 대조 학습 온도
    negative_samples: int = 16  # 음성 샘플 수
    reconstruction_threshold: float = 0.5  # 재구성 오류 임계값
    
    # Model Architecture Options
    use_memory_module: bool = True  # TGN 메모리 모듈 사용
    use_cross_attention: bool = True  # 브랜치 간 크로스 어텐션 사용
    use_residual_connections: bool = True  # 잔차 연결 사용
    use_layer_norm: bool = True  # 레이어 정규화 사용
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {
            'tgn': {
                'node_dim': self.tgn_node_dim,
                'edge_dim': self.tgn_edge_dim,
                'time_dim': self.tgn_time_dim,
                'memory_dim': self.tgn_memory_dim,
                'neighbor_size': self.tgn_neighbor_size,
                'num_layers': self.tgn_num_layers
            },
            'transformer': {
                'vocab_size': self.transformer_vocab_size,
                'hidden_dim': self.transformer_hidden_dim,
                'num_heads': self.transformer_num_heads,
                'num_layers': self.transformer_num_layers,
                'max_seq_length': self.transformer_max_seq_length,
                'dropout': self.transformer_dropout
            },
            'fusion': {
                'hidden_dim': self.fusion_hidden_dim,
                'num_layers': self.fusion_num_layers,
                'dropout': self.fusion_dropout,
                'method': self.fusion_method
            },
            'training': {
                'learning_rate': self.learning_rate,
                'weight_decay': self.weight_decay,
                'batch_size': self.batch_size,
                'max_epochs': self.max_epochs,
                'patience': self.patience
            },
            'loss_weights': {
                'reconstruction': self.reconstruction_weight,
                'contrastive': self.contrastive_weight,
                'consistency': self.consistency_weight,
                'anomaly': self.anomaly_weight
            }
        }
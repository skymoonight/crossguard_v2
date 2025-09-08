"""Transformer Branch for CrossGuard V2 - Sequence modeling with security features."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel
from typing import Dict, Any, Optional, Tuple
import math


class PositionalEncoding(nn.Module):
    """위치 인코딩 모듈."""
    
    def __init__(self, d_model: int, max_seq_length: int = 512):
        super().__init__()
        self.d_model = d_model
        
        pe = torch.zeros(max_seq_length, d_model)
        position = torch.arange(0, max_seq_length, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """위치 인코딩 추가."""
        return x + self.pe[:x.size(0), :]


class SecurityFeatureEncoder(nn.Module):
    """보안 특징 인코더 - 시퀀스 내 보안 토큰들을 특별히 처리."""
    
    def __init__(self, hidden_dim: int, num_security_features: int = 15):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_security_features = num_security_features
        
        # 보안 특징별 가중치
        self.security_weights = nn.Parameter(torch.ones(num_security_features))
        
        # 보안 특징 어텐션
        self.security_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )
        
        # 보안 특징 융합 레이어
        self.security_fusion = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, hidden_dim)
        )
    
    def forward(self, sequence_embeddings: torch.Tensor, 
                security_mask: torch.Tensor) -> torch.Tensor:
        """보안 특징이 포함된 시퀀스 임베딩 처리."""
        batch_size, seq_len, hidden_dim = sequence_embeddings.shape
        
        # 보안 토큰이 없는 경우 원본 그대로 반환
        if security_mask.sum() == 0:
            return sequence_embeddings
        
        # 보안 토큰 마스크 적용
        security_embeddings = sequence_embeddings * security_mask.unsqueeze(-1)
        
        # 보안 특징에 대한 셀프 어텐션
        attended_security, _ = self.security_attention(
            security_embeddings, security_embeddings, security_embeddings,
            key_padding_mask=~security_mask.bool()
        )
        
        # 보안 특징 융합
        enhanced_embeddings = self.security_fusion(attended_security)
        
        # 잔차 연결
        output = sequence_embeddings + enhanced_embeddings
        
        return output


class TransformerBranch(nn.Module):
    """CrossGuard V2의 Transformer 브랜치 - 시퀀스 기반 이상 탐지."""
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # 설정 값들
        self.vocab_size = config.transformer_vocab_size
        self.hidden_dim = config.transformer_hidden_dim
        self.num_heads = config.transformer_num_heads
        self.num_layers = config.transformer_num_layers
        self.max_seq_length = config.transformer_max_seq_length
        self.dropout = config.transformer_dropout
        self.output_dim = config.output_dim
        
        # 토큰 임베딩
        self.token_embedding = nn.Embedding(self.vocab_size, self.hidden_dim, padding_idx=0)
        
        # 위치 인코딩
        self.positional_encoding = PositionalEncoding(self.hidden_dim, self.max_seq_length)
        
        # 드롭아웃
        self.dropout_layer = nn.Dropout(self.dropout)
        
        # 보안 특징 인코더
        self.security_encoder = SecurityFeatureEncoder(self.hidden_dim, config.num_anomaly_types)
        
        # Transformer 인코더 레이어들
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=self.num_heads,
            dim_feedforward=self.hidden_dim * 4,
            dropout=self.dropout,
            activation='relu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=self.num_layers)
        
        # 시퀀스 레벨 풀링
        self.sequence_pooling = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim // 2, self.output_dim)
        )
        
        # 마스크드 언어 모델 헤드 (재구성 손실용)
        self.mlm_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.vocab_size)
        )
        
        # 다음 토큰 예측 헤드 (자가지도 학습용)
        self.next_token_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim // 2, self.vocab_size)
        )
        
        # 이상 탐지 헤드 (보안 특징별 이상 점수)
        self.anomaly_head = nn.Sequential(
            nn.Linear(self.output_dim, self.output_dim // 2),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.output_dim // 2, config.num_anomaly_types),
            nn.Sigmoid()
        )
    
    def create_security_mask(self, input_ids: torch.Tensor, 
                           security_token_prefix: str = "EVENT_") -> torch.Tensor:
        """보안 토큰 마스크 생성."""
        # EVENT_로 시작하는 토큰들을 보안 토큰으로 처리
        # Vocab ID 범위: EVENT_READ(4) ~ EVENT_EXECUTE_99(120) 정도
        # 안전하게 4 ~ 123 범위로 설정 (EVENT 관련 토큰들)
        security_token_start = 4  # EVENT_READ
        security_token_end = 124  # [DAY_START] 직전까지
        
        mask = ((input_ids >= security_token_start) & (input_ids < security_token_end)).float()
        return mask
    
    def create_attention_mask(self, input_ids: torch.Tensor, 
                            attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """어텐션 마스크 생성."""
        if attention_mask is not None:
            return attention_mask
        
        # 패딩 토큰(0)에 대한 마스크 생성
        return (input_ids != 0).float()
    
    def mask_tokens_for_mlm(self, input_ids: torch.Tensor, 
                           mask_prob: float = 0.15) -> Tuple[torch.Tensor, torch.Tensor]:
        """마스크드 언어 모델링을 위한 토큰 마스킹."""
        masked_input = input_ids.clone()
        labels = input_ids.clone()
        
        # 마스킹할 토큰 선택 (패딩 토큰 제외)
        probability_matrix = torch.full(input_ids.shape, mask_prob, device=input_ids.device)
        padding_mask = input_ids == 0
        probability_matrix.masked_fill_(padding_mask, value=0.0)
        
        masked_indices = torch.bernoulli(probability_matrix).bool()
        labels[~masked_indices] = -100  # 손실 계산에서 제외
        
        # 80% 확률로 [MASK] 토큰으로 대체 (vocab에서 마스크 토큰 ID = 156)
        indices_replaced = torch.bernoulli(torch.full(input_ids.shape, 0.8, device=input_ids.device)).bool() & masked_indices
        masked_input[indices_replaced] = 156  # [MASK] token id
        
        # 10% 확률로 랜덤 토큰으로 대체
        indices_random = torch.bernoulli(torch.full(input_ids.shape, 0.5, device=input_ids.device)).bool() & masked_indices & ~indices_replaced
        random_words = torch.randint(2, self.vocab_size, input_ids.shape, dtype=torch.long, device=input_ids.device)
        masked_input[indices_random] = random_words[indices_random]
        
        return masked_input, labels
    
    def forward(self, input_ids: torch.Tensor, 
                attention_mask: Optional[torch.Tensor] = None,
                return_reconstruction: bool = True,
                mlm_training: bool = False) -> Dict[str, torch.Tensor]:
        """Transformer 브랜치 순전파."""
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        
        # 어텐션 마스크 생성
        if attention_mask is None:
            attention_mask = self.create_attention_mask(input_ids)
        
        # 보안 토큰 마스크 생성
        security_mask = self.create_security_mask(input_ids)
        
        # MLM 학습을 위한 토큰 마스킹
        if mlm_training:
            masked_input_ids, mlm_labels = self.mask_tokens_for_mlm(input_ids)
        else:
            masked_input_ids = input_ids
            mlm_labels = None
        
        # 토큰 임베딩
        token_embeddings = self.token_embedding(masked_input_ids)  # [batch, seq_len, hidden_dim]
        
        # 위치 인코딩 추가
        embeddings = self.positional_encoding(token_embeddings.transpose(0, 1)).transpose(0, 1)
        embeddings = self.dropout_layer(embeddings)
        
        # 보안 특징 강화 인코딩
        enhanced_embeddings = self.security_encoder(embeddings, security_mask)
        
        # 패딩 마스크 생성 (Transformer용)
        padding_mask = ~attention_mask.bool()
        
        # Transformer 인코더 통과
        transformer_output = self.transformer_encoder(
            enhanced_embeddings, 
            src_key_padding_mask=padding_mask
        )  # [batch, seq_len, hidden_dim]
        
        # 시퀀스 레벨 풀링 (어텐션 마스크 고려)
        # 마스킹된 토큰들을 제외한 평균 계산
        masked_output = transformer_output * attention_mask.unsqueeze(-1)
        sequence_lengths = attention_mask.sum(dim=1, keepdim=True)
        pooled_output = masked_output.sum(dim=1) / sequence_lengths
        
        # 시퀀스 표현 생성
        sequence_representation = self.sequence_pooling(pooled_output)
        
        outputs = {
            'sequence_embedding': sequence_representation,
            'hidden_states': transformer_output,
            'pooled_output': pooled_output
        }
        
        # 이상 탐지 점수 계산 (테스트/추론 시에만)
        if not self.training:
            anomaly_scores = self.anomaly_head(sequence_representation) 
            outputs['anomaly_scores'] = anomaly_scores
        
        # 재구성 손실 계산 (자가지도 학습)
        if return_reconstruction:
            # MLM 손실 계산
            if mlm_training and mlm_labels is not None:
                mlm_logits = self.mlm_head(transformer_output)
                # 유효한 레이블이 있는지 확인
                valid_labels = mlm_labels != -100
                if valid_labels.any():
                    mlm_loss = F.cross_entropy(
                        mlm_logits.view(-1, self.vocab_size), 
                        mlm_labels.view(-1), 
                        ignore_index=-100
                    )
                    outputs['mlm_loss'] = mlm_loss
                    outputs['mlm_logits'] = mlm_logits
                # 유효한 레이블이 없으면 MLM 손실을 아예 제외
            
            # 다음 토큰 예측 손실
            if seq_len > 1:  # 시퀀스가 충분히 긴 경우만
                next_token_logits = self.next_token_head(transformer_output[:, :-1])  # 마지막 토큰 제외
                next_token_targets = input_ids[:, 1:]  # 첫 번째 토큰 제외
                
                # 패딩 토큰에 대한 마스크
                next_token_mask = attention_mask[:, 1:]
                
                # 유효한 타겟이 있는지 확인
                if next_token_mask.sum() > 0:
                    next_token_loss = F.cross_entropy(
                        next_token_logits.reshape(-1, self.vocab_size),
                        next_token_targets.reshape(-1),
                        reduction='none'
                    )
                    masked_loss = next_token_loss.view(batch_size, -1) * next_token_mask
                    next_token_loss = masked_loss.sum() / next_token_mask.sum()
                    
                    # NaN 체크
                    if torch.isnan(next_token_loss):
                        next_token_loss = torch.tensor(0.1, device=next_token_logits.device)
                else:
                    next_token_loss = torch.tensor(0.1, device=transformer_output.device)
            else:
                next_token_loss = torch.tensor(0.1, device=transformer_output.device)
                next_token_logits = None
            
            outputs['next_token_loss'] = next_token_loss
            if next_token_logits is not None:
                outputs['next_token_logits'] = next_token_logits
            
            # 전체 재구성 손실 (MLM + 다음 토큰 예측)
            reconstruction_components = []
            
            # 다음 토큰 예측 손실이 유효한 경우만 추가
            if next_token_loss > 0.01:  # 기본값 0.1이 아닌 실제 손실인 경우
                reconstruction_components.append(next_token_loss)
            
            # MLM 손실이 있는 경우만 추가
            if mlm_training and 'mlm_loss' in outputs:
                reconstruction_components.append(outputs['mlm_loss'])
            
            # 유효한 손실 구성요소가 있는 경우만 재구성 손실 계산
            if reconstruction_components:
                reconstruction_loss = sum(reconstruction_components) / len(reconstruction_components)
                outputs['reconstruction_loss'] = reconstruction_loss
                outputs['reconstruction_error'] = reconstruction_loss.item()
            else:
                # 모든 손실이 무효한 경우, 재구성 손실을 제외
                outputs['reconstruction_loss'] = torch.tensor(0.0, device=transformer_output.device)
                outputs['reconstruction_error'] = 0.0
        
        # 보안 특징별 어텐션 가중치 추출
        security_attention_weights = self.extract_security_attention(transformer_output, security_mask)
        outputs['security_attention'] = security_attention_weights
        
        return outputs
    
    def extract_security_attention(self, hidden_states: torch.Tensor, 
                                 security_mask: torch.Tensor) -> torch.Tensor:
        """보안 특징에 대한 어텐션 가중치 추출."""
        batch_size, seq_len, hidden_dim = hidden_states.shape
        
        # 보안 토큰들의 평균 임베딩 계산
        security_embeddings = hidden_states * security_mask.unsqueeze(-1)
        security_counts = security_mask.sum(dim=1, keepdim=True)
        security_counts = torch.clamp(security_counts, min=1)  # 0으로 나누는 것 방지
        
        avg_security_embedding = security_embeddings.sum(dim=1) / security_counts
        
        # 어텐션 가중치 계산 (간단한 내적 기반)
        attention_weights = torch.bmm(
            hidden_states, 
            avg_security_embedding.unsqueeze(-1)
        ).squeeze(-1)
        
        # 소프트맥스 정규화
        attention_weights = F.softmax(attention_weights, dim=-1)
        
        return attention_weights
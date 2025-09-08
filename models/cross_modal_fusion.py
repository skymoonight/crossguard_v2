"""Cross-Modal Fusion module for CrossGuard V2 - Combines TGN and Transformer branches."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional, Tuple
import math


class CrossAttentionModule(nn.Module):
    """그래프와 시퀀스 표현 간의 크로스 어텐션."""
    
    def __init__(self, hidden_dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        
        assert self.head_dim * num_heads == hidden_dim, "hidden_dim must be divisible by num_heads"
        
        # 그래프 -> 시퀀스 크로스 어텐션
        self.graph_to_seq_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # 시퀀스 -> 그래프 크로스 어텐션
        self.seq_to_graph_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # 피드포워드 네트워크
        self.feed_forward = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim)
        )
        
        # 레이어 정규화
        self.layer_norm1 = nn.LayerNorm(hidden_dim)
        self.layer_norm2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, graph_embedding: torch.Tensor, 
                sequence_embedding: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """크로스 어텐션 순전파."""
        # 입력 차원 맞추기 (필요한 경우)
        if graph_embedding.dim() == 1:
            graph_embedding = graph_embedding.unsqueeze(0).unsqueeze(1)  # [1, 1, hidden]
        elif graph_embedding.dim() == 2:
            graph_embedding = graph_embedding.unsqueeze(1)  # [batch, 1, hidden]
        
        if sequence_embedding.dim() == 1:
            sequence_embedding = sequence_embedding.unsqueeze(0).unsqueeze(1)  # [1, 1, hidden]
        elif sequence_embedding.dim() == 2:
            sequence_embedding = sequence_embedding.unsqueeze(1)  # [batch, 1, hidden]
        
        # 그래프 -> 시퀀스 크로스 어텐션
        graph_attended, _ = self.graph_to_seq_attention(
            query=sequence_embedding,
            key=graph_embedding,
            value=graph_embedding
        )
        
        # 시퀀스 -> 그래프 크로스 어텐션
        seq_attended, _ = self.seq_to_graph_attention(
            query=graph_embedding,
            key=sequence_embedding,
            value=sequence_embedding
        )
        
        # 잔차 연결과 레이어 정규화
        enhanced_graph = self.layer_norm1(graph_embedding + self.dropout(seq_attended))
        enhanced_sequence = self.layer_norm1(sequence_embedding + self.dropout(graph_attended))
        
        # 피드포워드 네트워크
        enhanced_graph = self.layer_norm2(enhanced_graph + self.dropout(self.feed_forward(enhanced_graph)))
        enhanced_sequence = self.layer_norm2(enhanced_sequence + self.dropout(self.feed_forward(enhanced_sequence)))
        
        return enhanced_graph.squeeze(1), enhanced_sequence.squeeze(1)


class GatedFusionModule(nn.Module):
    """게이트 메커니즘을 사용한 융합."""
    
    def __init__(self, input_dim: int, output_dim: int, dropout: float = 0.2):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        # 게이트 네트워크
        self.graph_gate = nn.Sequential(
            nn.Linear(input_dim * 2, input_dim),
            nn.Sigmoid()
        )
        
        self.sequence_gate = nn.Sequential(
            nn.Linear(input_dim * 2, input_dim),
            nn.Sigmoid()
        )
        
        # 융합 네트워크
        self.fusion_network = nn.Sequential(
            nn.Linear(input_dim * 2, input_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(input_dim, output_dim)
        )
        
    def forward(self, graph_embedding: torch.Tensor, 
                sequence_embedding: torch.Tensor) -> torch.Tensor:
        """게이트 융합 순전파."""
        # 입력 결합
        combined = torch.cat([graph_embedding, sequence_embedding], dim=-1)
        
        # 게이트 계산
        graph_gate = self.graph_gate(combined)
        sequence_gate = self.sequence_gate(combined)
        
        # 게이트 적용
        gated_graph = graph_embedding * graph_gate
        gated_sequence = sequence_embedding * sequence_gate
        
        # 융합
        fused_embedding = torch.cat([gated_graph, gated_sequence], dim=-1)
        output = self.fusion_network(fused_embedding)
        
        return output


class AdaptiveFusionModule(nn.Module):
    """적응적 가중치를 사용한 융합."""
    
    def __init__(self, input_dim: int, output_dim: int, num_heads: int = 4):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_heads = num_heads
        
        # 어텐션 기반 가중치 계산
        self.attention_weights = nn.MultiheadAttention(
            embed_dim=input_dim,
            num_heads=num_heads,
            dropout=0.1,
            batch_first=True
        )
        
        # 모달리티별 가중치 학습
        self.modality_weights = nn.Parameter(torch.tensor([0.5, 0.5]))
        
        # 출력 프로젝션
        self.output_projection = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.LayerNorm(output_dim)
        )
        
    def forward(self, graph_embedding: torch.Tensor, 
                sequence_embedding: torch.Tensor) -> torch.Tensor:
        """적응적 융합 순전파."""
        batch_size = graph_embedding.shape[0]
        
        # 모달리티 스택 생성
        modalities = torch.stack([graph_embedding, sequence_embedding], dim=1)  # [batch, 2, dim]
        
        # 셀프 어텐션을 통한 모달리티 간 상호작용
        attended_modalities, attention_weights = self.attention_weights(
            modalities, modalities, modalities
        )
        
        # 학습된 가중치 적용
        weighted_modalities = attended_modalities * F.softmax(self.modality_weights, dim=0).view(1, 2, 1)
        
        # 가중 평균
        fused_embedding = weighted_modalities.sum(dim=1)
        
        # 출력 프로젝션
        output = self.output_projection(fused_embedding)
        
        return output


class ConsistencyLoss(nn.Module):
    """브랜치 간 일관성 손실 - 중간 복잡도의 안정적 버전."""
    
    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature
        
    def forward(self, graph_embedding: torch.Tensor, 
                sequence_embedding: torch.Tensor) -> torch.Tensor:
        """안정적이면서도 효과적인 일관성 손실 계산."""
        # 입력 검증
        if torch.isnan(graph_embedding).any() or torch.isnan(sequence_embedding).any():
            return torch.tensor(0.5, device=graph_embedding.device, requires_grad=True)
        
        # 배치 크기 매칭
        if graph_embedding.shape[0] != sequence_embedding.shape[0]:
            min_batch = min(graph_embedding.shape[0], sequence_embedding.shape[0])
            graph_embedding = graph_embedding[:min_batch]
            sequence_embedding = sequence_embedding[:min_batch]
        
        # 차원 매칭
        if graph_embedding.shape[-1] != sequence_embedding.shape[-1]:
            min_dim = min(graph_embedding.shape[-1], sequence_embedding.shape[-1])
            graph_embedding = graph_embedding[..., :min_dim]
            sequence_embedding = sequence_embedding[..., :min_dim]
        
        # 1. 기본 정규화 (안정성)
        graph_norm = F.normalize(graph_embedding, p=2, dim=-1)
        seq_norm = F.normalize(sequence_embedding, p=2, dim=-1)
        
        # 2. 두 가지 손실 조합
        # (a) 직접 유사도 - 같은 시간창은 비슷해야 함
        direct_sim = torch.sum(graph_norm * seq_norm, dim=-1)
        direct_loss = 1.0 - direct_sim.mean()
        
        # (b) 특징 분포 일치 - 두 브랜치가 비슷한 특징 분포를 가져야 함
        # 배치가 여러 개일 때만 분포 손실 계산
        if graph_embedding.shape[0] > 1:
            graph_mean = graph_embedding.mean(dim=0)
            seq_mean = sequence_embedding.mean(dim=0)
            distribution_loss = F.mse_loss(graph_mean, seq_mean)
            
            # 분포 손실 스케일 조정 (너무 크지 않도록)
            distribution_loss = torch.clamp(distribution_loss, 0.0, 1.0)
        else:
            # 단일 샘플일 경우 분포 손실 없음
            distribution_loss = torch.tensor(0.0, device=graph_embedding.device)
        
        # 안정적인 조합
        total_loss = 0.7 * direct_loss + 0.3 * distribution_loss
        
        # 최종 안전 검증
        if torch.isnan(total_loss) or torch.isinf(total_loss):
            total_loss = torch.tensor(0.5, device=graph_embedding.device, requires_grad=True)
        
        return torch.clamp(total_loss, 0.0, 2.0)


class CrossModalFusion(nn.Module):
    """CrossGuard V2의 크로스 모달 융합 모듈."""
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # 설정값들
        self.hidden_dim = config.fusion_hidden_dim
        self.num_layers = config.fusion_num_layers
        self.dropout = config.fusion_dropout
        self.fusion_method = config.fusion_method
        self.output_dim = config.output_dim
        
        # 입력 차원 매칭
        self.graph_projection = nn.Linear(config.output_dim, self.hidden_dim)
        self.sequence_projection = nn.Linear(config.output_dim, self.hidden_dim)
        
        # 융합 방법에 따른 모듈 선택
        if self.fusion_method == "attention":
            self.fusion_modules = nn.ModuleList([
                CrossAttentionModule(self.hidden_dim, num_heads=8, dropout=self.dropout)
                for _ in range(self.num_layers)
            ])
            self.final_fusion = AdaptiveFusionModule(self.hidden_dim, self.output_dim)
            
        elif self.fusion_method == "gated":
            self.fusion_modules = nn.ModuleList([
                GatedFusionModule(self.hidden_dim, self.hidden_dim, dropout=self.dropout)
                for _ in range(self.num_layers - 1)
            ])
            self.final_fusion = GatedFusionModule(self.hidden_dim, self.output_dim, dropout=self.dropout)
            
        elif self.fusion_method == "concat":
            self.fusion_network = nn.Sequential(
                nn.Linear(self.hidden_dim * 2, self.hidden_dim),
                nn.ReLU(),
                nn.Dropout(self.dropout),
                nn.Linear(self.hidden_dim, self.hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(self.dropout),
                nn.Linear(self.hidden_dim // 2, self.output_dim)
            )
        
        # 일관성 손실 (중간 복잡도)
        self.consistency_loss = ConsistencyLoss(temperature=0.1)
        
        # 최종 이상 탐지 헤드
        self.anomaly_classifier = nn.Sequential(
            nn.Linear(self.output_dim, self.output_dim // 2),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.output_dim // 2, config.num_anomaly_types),
            nn.Sigmoid()
        )
        
        # 전역 이상 점수 (전체적인 이상 정도)
        self.global_anomaly_head = nn.Sequential(
            nn.Linear(self.output_dim, self.output_dim // 4),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.output_dim // 4, 1),
            nn.Sigmoid()
        )
        
    def forward(self, graph_outputs: Dict[str, torch.Tensor],
                sequence_outputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """크로스 모달 융합 순전파."""
        
        # 입력 임베딩 추출
        graph_embedding = graph_outputs['graph_embedding']
        sequence_embedding = sequence_outputs['sequence_embedding']
        
        # 안전한 배치 크기 매칭
        seq_batch_size = sequence_embedding.shape[0]
        graph_batch_size = graph_embedding.shape[0] if graph_embedding.dim() > 1 else 1
        
        # 그래프 임베딩 배치 크기 조정
        if graph_embedding.dim() == 1:
            # 1D 임베딩을 배치 크기에 맞게 확장
            graph_embedding = graph_embedding.unsqueeze(0).expand(seq_batch_size, -1)
        elif graph_batch_size == 1 and seq_batch_size > 1:
            # 배치 크기 1을 시퀀스 배치에 맞게 확장
            graph_embedding = graph_embedding.expand(seq_batch_size, -1)
        elif graph_batch_size != seq_batch_size:
            # 배치 크기가 다른 경우 작은 쪽에 맞춤
            min_batch = min(graph_batch_size, seq_batch_size)
            graph_embedding = graph_embedding[:min_batch]
            sequence_embedding = sequence_embedding[:min_batch]
        
        # 차원 매칭
        graph_proj = self.graph_projection(graph_embedding)
        sequence_proj = self.sequence_projection(sequence_embedding)
        
        # 융합 방법에 따른 처리
        if self.fusion_method == "attention":
            # 다층 크로스 어텐션
            for fusion_module in self.fusion_modules:
                graph_proj, sequence_proj = fusion_module(graph_proj, sequence_proj)
            
            # 최종 융합
            fused_embedding = self.final_fusion(graph_proj, sequence_proj)
            
        elif self.fusion_method == "gated":
            # 다층 게이트 융합
            current_graph = graph_proj
            current_sequence = sequence_proj
            
            for fusion_module in self.fusion_modules[:-1]:
                fused = fusion_module(current_graph, current_sequence)
                current_graph = fused
                current_sequence = fused
            
            # 최종 융합
            fused_embedding = self.final_fusion(current_graph, current_sequence)
            
        elif self.fusion_method == "concat":
            # 단순 연결 후 MLP
            concatenated = torch.cat([graph_proj, sequence_proj], dim=-1)
            fused_embedding = self.fusion_network(concatenated)
        
        # 이상 탐지 점수 계산
        anomaly_scores = self.anomaly_classifier(fused_embedding)
        global_anomaly_score = self.global_anomaly_head(fused_embedding)
        
        # 일관성 손실 계산
        consistency_loss = self.consistency_loss(graph_embedding, sequence_embedding)
        
        # 브랜치별 재구성 손실 결합
        total_reconstruction_loss = 0.0
        if 'reconstruction_loss' in graph_outputs:
            total_reconstruction_loss += graph_outputs['reconstruction_loss']
        if 'reconstruction_loss' in sequence_outputs:
            total_reconstruction_loss += sequence_outputs['reconstruction_loss']
        
        outputs = {
            'fused_embedding': fused_embedding,
            'anomaly_scores': anomaly_scores,  # [batch, num_anomaly_types]
            'global_anomaly_score': global_anomaly_score.squeeze(-1),  # [batch]
            'consistency_loss': consistency_loss,
            'total_reconstruction_loss': total_reconstruction_loss,
            
            # 개별 브랜치 출력도 포함
            'graph_embedding': graph_embedding,
            'sequence_embedding': sequence_embedding,
            'enhanced_graph_embedding': graph_proj,
            'enhanced_sequence_embedding': sequence_proj,
        }
        
        # 브랜치별 상세 정보 추가
        if 'anomaly_scores' in graph_outputs:
            outputs['graph_anomaly_scores'] = graph_outputs['anomaly_scores']
        if 'anomaly_scores' in sequence_outputs:
            outputs['sequence_anomaly_scores'] = sequence_outputs['anomaly_scores']
            
        return outputs
    
    def compute_branch_agreement(self, graph_outputs: Dict[str, torch.Tensor],
                               sequence_outputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        """브랜치 간 합의 정도 계산."""
        if 'anomaly_scores' in graph_outputs and 'anomaly_scores' in sequence_outputs:
            graph_scores = graph_outputs['anomaly_scores']
            sequence_scores = sequence_outputs['anomaly_scores']
            
            # 코사인 유사도로 합의 정도 측정
            graph_norm = F.normalize(graph_scores, p=2, dim=-1)
            sequence_norm = F.normalize(sequence_scores, p=2, dim=-1)
            agreement = torch.sum(graph_norm * sequence_norm, dim=-1)
            
            return agreement
        else:
            return torch.ones(graph_outputs['graph_embedding'].shape[0], 
                            device=graph_outputs['graph_embedding'].device)
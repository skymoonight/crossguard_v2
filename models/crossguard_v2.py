"""CrossGuard V2 Main Model - Dual-branch architecture with TGN and Transformer."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import TemporalData
from typing import Dict, Any, Optional, List, Tuple

from .tgn_branch import TGNBranch
from .transformer_branch import TransformerBranch
from .cross_modal_fusion import CrossModalFusion


class CrossGuardV2(nn.Module):
    """CrossGuard V2 메인 모델 - TGN과 Transformer의 듀얼 브랜치 아키텍처."""
    
    def __init__(self, model_config, data_config):
        super().__init__()
        self.model_config = model_config
        self.data_config = data_config
        
        # 브랜치별 모델 초기화
        self.tgn_branch = TGNBranch(model_config)
        self.transformer_branch = TransformerBranch(model_config)
        
        # 크로스 모달 융합 모듈
        self.cross_modal_fusion = CrossModalFusion(model_config)
        
        # 학습 모드 설정
        self.unsupervised_mode = True  # Kairos와 같은 자가지도 학습
        
        # 손실 가중치
        self.loss_weights = {
            'reconstruction': model_config.reconstruction_weight,
            'contrastive': model_config.contrastive_weight,
            'consistency': model_config.consistency_weight,
            'anomaly': model_config.anomaly_weight
        }
        
        # 이상 탐지 임계값 (학습 중 동적으로 업데이트)
        self.register_buffer('anomaly_threshold', torch.tensor(model_config.reconstruction_threshold))
        self.register_buffer('running_mean_score', torch.tensor(0.0))
        self.register_buffer('running_std_score', torch.tensor(1.0))
        
    def forward(self, graph_data: TemporalData, 
                sequence_data: Dict[str, torch.Tensor],
                return_detailed: bool = False) -> Dict[str, torch.Tensor]:
        """CrossGuard V2 순전파."""
        
        # TGN 브랜치 (그래프 기반)
        graph_outputs = self.tgn_branch(
            graph_data, 
            return_reconstruction=True
        )
        
        # Transformer 브랜치 (시퀀스 기반)
        sequence_outputs = self.transformer_branch(
            input_ids=sequence_data['input_ids'],
            attention_mask=sequence_data.get('attention_mask'),
            return_reconstruction=True,
            mlm_training=self.training  # 학습 시에만 MLM 적용
        )
        
        # 크로스 모달 융합
        fusion_outputs = self.cross_modal_fusion(graph_outputs, sequence_outputs)
        
        # 최종 출력 구성
        outputs = {
            'fused_embedding': fusion_outputs['fused_embedding']
        }
        
        # 이상 탐지 점수는 테스트/추론 시에만 포함
        if not self.training:
            outputs['anomaly_scores'] = fusion_outputs.get('anomaly_scores', torch.zeros(1))
            outputs['global_anomaly_score'] = fusion_outputs.get('global_anomaly_score', torch.zeros(1))
        
        # 손실 계산 (학습 모드일 때)
        if self.training:
            total_loss = self.compute_total_loss(fusion_outputs, graph_outputs, sequence_outputs)
            outputs.update(total_loss)
        
        # 상세 정보 반환 (디버깅/분석용)
        if return_detailed:
            outputs.update({
                'graph_outputs': graph_outputs,
                'sequence_outputs': sequence_outputs,
                'fusion_outputs': fusion_outputs,
                'branch_agreement': self.cross_modal_fusion.compute_branch_agreement(
                    graph_outputs, sequence_outputs
                )
            })
        
        return outputs
    
    def forward_batch(self, graph_data: TemporalData, 
                     sequences_data: List[List[str]],
                     return_detailed: bool = False) -> Dict[str, torch.Tensor]:
        """새로운 배치 구조: 그래프 1개 + 여러 시퀀스 처리."""
        
        # TGN 브랜치 (그래프 기반) - 1개 그래프 처리
        graph_outputs = self.tgn_branch(
            graph_data, 
            return_reconstruction=True
        )
        
        # Transformer 브랜치 (시퀀스 기반) - 배치 동적 패딩 사용
        batch_sequence_data = self._prepare_batch_sequence_data(sequences_data)
        batch_input_ids = batch_sequence_data['input_ids']
        batch_attention_masks = batch_sequence_data['attention_mask']
        
        # 한번에 배치 처리
        combined_sequence_outputs = self.transformer_branch(
            input_ids=batch_input_ids,
            attention_mask=batch_attention_masks,
            return_reconstruction=True,
            mlm_training=self.training
        )
        
        # 크로스 모달 융합 (1개 그래프 + 여러 시퀀스)
        fusion_outputs = self.cross_modal_fusion(graph_outputs, combined_sequence_outputs)
        
        # 최종 출력 구성
        outputs = {
            'fused_embedding': fusion_outputs['fused_embedding']
        }
        
        # 이상 탐지 점수는 테스트/추론 시에만 포함
        if not self.training:
            outputs['anomaly_scores'] = fusion_outputs.get('anomaly_scores', torch.zeros(1))
            outputs['global_anomaly_score'] = fusion_outputs.get('global_anomaly_score', torch.zeros(1))
        
        # 손실 계산 (학습 모드일 때)
        if self.training:
            total_loss = self.compute_total_loss(fusion_outputs, graph_outputs, combined_sequence_outputs)
            outputs.update(total_loss)
        
        # 상세 정보 반환 (디버깅/분석용)
        if return_detailed:
            outputs.update({
                'graph_outputs': graph_outputs,
                'sequence_outputs': combined_sequence_outputs,
                'fusion_outputs': fusion_outputs
            })
        
        return outputs
    
    def forward_sequential_time_windows(self, time_window_data: List[Dict], 
                                      reset_memory: bool = True) -> List[Dict[str, torch.Tensor]]:
        """시간창별 데이터를 순차적으로 처리하여 시간적 연속성 유지.
        
        Args:
            time_window_data: List of {'graph': TemporalData, 'sequence': tokens, 'metadata': dict}
            reset_memory: Whether to reset TGN memory at the start
            
        Returns:
            List of outputs for each time window
        """
        if reset_memory:
            self.tgn_branch.reset_memory()
        
        # 시간 순서로 정렬 (graph_id 기준)
        sorted_data = sorted(time_window_data, key=lambda x: x['metadata']['graph_id'])
        
        # 그래프들만 추출하여 TGN에서 순차 처리
        graphs = [item['graph'] for item in sorted_data]
        graph_results = self.tgn_branch.forward_sequential(graphs, return_reconstructions=True)
        
        # 각 시간창별로 전체 모델 처리
        results = []
        for i, (data_item, graph_result) in enumerate(zip(sorted_data, graph_results)):
            # 시퀀스 데이터 준비
            sequence_tokens = data_item['sequence']
            sequence_data = self._prepare_sequence_data(sequence_tokens)
            
            # Transformer 브랜치 처리
            sequence_outputs = self.transformer_branch(
                input_ids=sequence_data['input_ids'],
                attention_mask=sequence_data.get('attention_mask'),
                return_reconstruction=True,
                mlm_training=self.training
            )
            
            # 크로스 모달 융합 (이미 계산된 graph_result 사용)
            fusion_outputs = self.cross_modal_fusion(graph_result, sequence_outputs)
            
            # 최종 출력 구성
            output = {
                'fused_embedding': fusion_outputs['fused_embedding'],
                'time_window_id': i,
                'metadata': data_item['metadata']
            }
            
            # 이상 탐지 점수는 테스트/추론 시에만 포함
            if not self.training:
                output['anomaly_scores'] = fusion_outputs.get('anomaly_scores', torch.zeros(1))
                output['global_anomaly_score'] = fusion_outputs.get('global_anomaly_score', torch.zeros(1))
            
            # 손실 계산 (학습 모드일 때)
            if self.training:
                total_loss = self.compute_total_loss(fusion_outputs, graph_result, sequence_outputs)
                output.update(total_loss)
            
            results.append(output)
        
        return results
    
    def set_vocab_info(self, vocab_info: Dict[str, Any]):
        """전처리에서 생성된 vocab 정보 설정."""
        self.vocab_info = vocab_info
        
        # vocab_size 불일치 확인
        if hasattr(self, 'transformer_branch') and self.transformer_branch.vocab_size != vocab_info['vocab_size']:
            raise ValueError(
                f"Vocab size mismatch! Model initialized with {self.transformer_branch.vocab_size} "
                f"but data has {vocab_info['vocab_size']}. "
                f"Please set model_config.transformer_vocab_size correctly before model initialization."
            )
    
    def _prepare_sequence_data(self, tokens: List[str], max_length: Optional[int] = None) -> Dict[str, torch.Tensor]:
        """토큰 리스트를 모델 입력 형태로 변환 (적응적 길이 지원)."""
        # 전처리에서 생성된 vocab 사용
        if not hasattr(self, 'vocab_info'):
            raise ValueError("vocab_info not set. Call set_vocab_info() first.")
        
        token_to_id = self.vocab_info['token_to_id']
        token_ids = [token_to_id.get(token, token_to_id.get('[UNK]', 0)) for token in tokens]
        
        # 적응적 길이 계산
        if max_length is None:
            # 실제 토큰 길이 + 여유분 (최소 32, 최대 512)
            actual_length = len(token_ids)
            max_length = min(max(actual_length + 16, 32), 512)
        
        # 패딩/트런케이션
        if len(token_ids) > max_length:
            token_ids = token_ids[:max_length]
        else:
            token_ids.extend([0] * (max_length - len(token_ids)))
        
        # attention mask 생성
        attention_mask = [1 if token_id != 0 else 0 for token_id in token_ids]
        
        device = next(self.parameters()).device
        return {
            'input_ids': torch.tensor([token_ids], dtype=torch.long, device=device),
            'attention_mask': torch.tensor([attention_mask], dtype=torch.long, device=device)
        }
    
    def _prepare_batch_sequence_data(self, token_sequences: List[List[str]]) -> Dict[str, torch.Tensor]:
        """배치 시퀀스를 동적 패딩으로 처리."""
        if not hasattr(self, 'vocab_info'):
            raise ValueError("vocab_info not set. Call set_vocab_info() first.")
        
        token_to_id = self.vocab_info['token_to_id']
        batch_token_ids = []
        
        # 모든 시퀀스를 토큰 ID로 변환
        for tokens in token_sequences:
            token_ids = [token_to_id.get(token, token_to_id.get('[UNK]', 0)) for token in tokens]
            batch_token_ids.append(token_ids)
        
        # 배치 내 최대 길이 계산 (적응적)
        actual_lengths = [len(token_ids) for token_ids in batch_token_ids]
        max_length = max(actual_lengths)
        
        # 최소/최대 제한 적용
        max_length = min(max(max_length + 8, 32), 512)
        
        # 패딩 적용
        padded_ids = []
        attention_masks = []
        
        for token_ids in batch_token_ids:
            # 트런케이션
            if len(token_ids) > max_length:
                token_ids = token_ids[:max_length]
            
            # 패딩
            padded_token_ids = token_ids + [0] * (max_length - len(token_ids))
            attention_mask = [1] * len(token_ids) + [0] * (max_length - len(token_ids))
            
            padded_ids.append(padded_token_ids)
            attention_masks.append(attention_mask)
        
        device = next(self.parameters()).device
        return {
            'input_ids': torch.tensor(padded_ids, dtype=torch.long, device=device),
            'attention_mask': torch.tensor(attention_masks, dtype=torch.long, device=device),
            'actual_lengths': actual_lengths,
            'dynamic_max_length': max_length
        }
    
    def compute_total_loss(self, fusion_outputs: Dict[str, torch.Tensor],
                          graph_outputs: Dict[str, torch.Tensor],
                          sequence_outputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """전체 손실 계산."""
        
        total_loss = 0.0
        loss_components = {}
        
        # 1. 재구성 손실 (Kairos의 핵심 아이디어)
        reconstruction_loss = 0.0
        if 'reconstruction_loss' in graph_outputs:
            reconstruction_loss += graph_outputs['reconstruction_loss']
            loss_components['graph_reconstruction_loss'] = graph_outputs['reconstruction_loss']
        
        if 'reconstruction_loss' in sequence_outputs:
            reconstruction_loss += sequence_outputs['reconstruction_loss']
            loss_components['sequence_reconstruction_loss'] = sequence_outputs['reconstruction_loss']
        
        loss_components['total_reconstruction_loss'] = reconstruction_loss
        total_loss += self.loss_weights['reconstruction'] * reconstruction_loss
        
        # 2. 일관성 손실 (브랜치 간 일관성)
        if 'consistency_loss' in fusion_outputs:
            consistency_loss = fusion_outputs['consistency_loss']
            loss_components['consistency_loss'] = consistency_loss
            total_loss += self.loss_weights['consistency'] * consistency_loss
        
        # 3. 대조 학습 손실 제거 (batch_size=1에서 의미 없음)
        # KAIROS 스타일: 재구성 기반 학습에 집중
        
        # 4. 자가지도 학습 단계에서는 이상 탐지 손실 제거
        # 정상 데이터만으로 재구성 학습에 집중
        loss_components['anomaly_consistency_loss'] = 0.0
        
        loss_components['total_loss'] = total_loss
        
        return loss_components
    
    # compute_contrastive_loss 제거됨 - batch_size=1에서 불필요
    
    def compute_anomaly_consistency_loss(self, graph_outputs: Dict[str, torch.Tensor],
                                       sequence_outputs: Dict[str, torch.Tensor],
                                       fusion_outputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        """이상 탐지 일관성 손실 계산."""
        
        loss = 0.0
        count = 0
        
        # 브랜치별 이상 점수와 융합된 점수 간의 일관성
        if 'anomaly_scores' in graph_outputs and 'anomaly_scores' in fusion_outputs:
            graph_scores = graph_outputs['anomaly_scores']
            fused_scores = fusion_outputs['anomaly_scores']
            loss += F.mse_loss(graph_scores, fused_scores.detach())
            count += 1
        
        if 'anomaly_scores' in sequence_outputs and 'anomaly_scores' in fusion_outputs:
            seq_scores = sequence_outputs['anomaly_scores']
            fused_scores = fusion_outputs['anomaly_scores']
            loss += F.mse_loss(seq_scores, fused_scores.detach())
            count += 1
        
        # 브랜치 간 이상 점수 일관성
        if 'anomaly_scores' in graph_outputs and 'anomaly_scores' in sequence_outputs:
            graph_scores = graph_outputs['anomaly_scores']
            seq_scores = sequence_outputs['anomaly_scores']
            loss += F.mse_loss(graph_scores, seq_scores)
            count += 1
        
        return loss / max(count, 1)
    
    def detect_anomalies(self, graph_data: TemporalData,
                        sequence_data: Dict[str, torch.Tensor],
                        threshold: Optional[float] = None) -> Dict[str, Any]:
        """이상 탐지 수행."""
        self.eval()
        
        with torch.no_grad():
            outputs = self.forward(graph_data, sequence_data, return_detailed=True)
            
            # 임계값 설정
            if threshold is None:
                threshold = self.anomaly_threshold.item()
            
            # 전역 이상 점수
            global_score = outputs['global_anomaly_score']
            global_anomaly = global_score > threshold
            
            # 브랜치별 이상 점수
            anomaly_scores = outputs['anomaly_scores']
            feature_anomalies = anomaly_scores > threshold
            
            # 브랜치 간 합의
            branch_agreement = outputs.get('branch_agreement', torch.ones_like(global_score))
            
            # 신뢰도 점수 (합의 정도와 점수 확신도)
            confidence = branch_agreement * torch.max(global_score, 1 - global_score)
            
            # 결과 구성
            results = {
                'is_anomaly': global_anomaly.cpu().numpy(),
                'anomaly_score': global_score.cpu().numpy(),
                'feature_anomalies': feature_anomalies.cpu().numpy(),
                'feature_scores': anomaly_scores.cpu().numpy(),
                'confidence': confidence.cpu().numpy(),
                'branch_agreement': branch_agreement.cpu().numpy(),
                
                # 상세 분석
                'graph_reconstruction_error': outputs['graph_outputs'].get('reconstruction_error', 0),
                'sequence_reconstruction_error': outputs['sequence_outputs'].get('reconstruction_error', 0),
            }
            
            return results
    
    def update_threshold(self, validation_scores: torch.Tensor, percentile: float = 95.0):
        """검증 데이터를 기반으로 이상 탐지 임계값 업데이트."""
        threshold = torch.quantile(validation_scores, percentile / 100.0)
        self.anomaly_threshold.data = threshold
        
        # 실행 통계 업데이트
        self.running_mean_score.data = validation_scores.mean()
        self.running_std_score.data = validation_scores.std()
    
    def get_model_summary(self) -> Dict[str, Any]:
        """모델 요약 정보 반환."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        tgn_params = sum(p.numel() for p in self.tgn_branch.parameters())
        transformer_params = sum(p.numel() for p in self.transformer_branch.parameters())
        fusion_params = sum(p.numel() for p in self.cross_modal_fusion.parameters())
        
        return {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'tgn_branch_parameters': tgn_params,
            'transformer_branch_parameters': transformer_params,
            'fusion_parameters': fusion_params,
            'model_config': self.model_config.to_dict(),
            'anomaly_threshold': self.anomaly_threshold.item(),
            'fusion_method': self.model_config.fusion_method
        }
    
    def save_model(self, path: str, include_config: bool = True):
        """모델 저장."""
        save_dict = {
            'model_state_dict': self.state_dict(),
            'anomaly_threshold': self.anomaly_threshold.item(),
            'running_mean_score': self.running_mean_score.item(),
            'running_std_score': self.running_std_score.item()
        }
        
        if include_config:
            save_dict['model_config'] = self.model_config.to_dict()
            save_dict['data_config'] = {
                'essential_security_features': self.data_config.essential_security_features,
                'seq_max_length': self.data_config.seq_max_length,
                'time_window_ns': self.data_config.time_window_ns
            }
        
        torch.save(save_dict, path)
    
    def load_model(self, path: str, strict: bool = True):
        """모델 로드."""
        checkpoint = torch.load(path, map_location='cpu')
        
        self.load_state_dict(checkpoint['model_state_dict'], strict=strict)
        
        if 'anomaly_threshold' in checkpoint:
            self.anomaly_threshold.data = torch.tensor(checkpoint['anomaly_threshold'])
        if 'running_mean_score' in checkpoint:
            self.running_mean_score.data = torch.tensor(checkpoint['running_mean_score'])
        if 'running_std_score' in checkpoint:
            self.running_std_score.data = torch.tensor(checkpoint['running_std_score'])
        
        return checkpoint.get('model_config'), checkpoint.get('data_config')
"""Data loader for CrossGuard V2 training."""

import torch
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import TemporalData
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import random


class CrossGuardDataset(Dataset):
    """CrossGuard V2를 위한 데이터셋."""
    
    def __init__(self, unified_data: Dict[str, Any], split: str = 'train', 
                 augment: bool = False):
        """
        Args:
            unified_data: UnifiedPreprocessor의 출력
            split: 'train' 또는 'test'
            augment: 데이터 증강 사용 여부
        """
        self.split = split
        self.augment = augment
        
        # 새로운 데이터 구조에 맞게 데이터 추출
        if split == 'train':
            # Train data를 (그래프, 시퀀스) 개별 쌍으로 평면화
            self.individual_pairs = []
            for pair in unified_data[split]:
                # 이미 individual pairs 형태라면 그대로 사용
                self.individual_pairs.append({
                    'graph': pair['graph'],
                    'sequence': pair['sequence'],
                    'metadata': pair['metadata']
                })
            
        else:
            # Test data는 기존 구조 유지
            self.graphs = unified_data[split]['graphs']
            self.sequences = unified_data[split]['sequences']
            self.labels = unified_data[split]['labels']
            assert len(self.graphs) == len(self.sequences) == len(self.labels), "그래프, 시퀀스, 레이블 데이터 수가 맞지 않습니다"
        
        self.vocab_info = unified_data['vocab_info']
        
        # 데이터 증강을 위한 설정
        self.noise_std = 0.1
        self.mask_prob = 0.15
        
    def __len__(self):
        if self.split == 'train':
            return len(self.individual_pairs)
        else:
            return len(self.graphs)
    
    def __getitem__(self, idx):
        """(그래프, 시퀀스) 개별 쌍을 반환."""
        if self.split == 'train':
            # 개별 (그래프, 시퀀스) 쌍 반환
            pair = self.individual_pairs[idx]
            graph = pair['graph']
            sequence = pair['sequence']
            metadata = pair['metadata']
            
            # 데이터 증강 적용 (학습 시에만)
            if self.augment:
                graph = self._augment_graph(graph)
                sequence = self._augment_sequence(sequence)
            
            return {
                'graph': graph,
                'sequence': sequence,  # 단일 시퀀스
                'label': 0,  # 모두 정상 패턴
                'graph_id': metadata['graph_id'],
                'metadata': metadata
            }
        else:
            # Test data는 기존 방식 유지
            graph = self.graphs[idx]
            sequence_data = self.sequences[idx]
            label = self.labels[idx]
            
            return {
                'graph': graph,
                'sequence': sequence_data,
                'label': label,
                'graph_id': f"{self.split}_{idx}"
            }
    
    def _augment_graph(self, graph: TemporalData) -> TemporalData:
        """그래프 데이터 증강."""
        augmented_graph = graph.clone()
        
        # 메시지 벡터에 노이즈 추가
        if hasattr(augmented_graph, 'msg') and augmented_graph.msg is not None:
            noise = torch.randn_like(augmented_graph.msg) * self.noise_std
            augmented_graph.msg = augmented_graph.msg + noise
        
        # 랜덤하게 일부 엣지 제거 (5% 확률)
        if random.random() < 0.05 and len(augmented_graph.src) > 10:
            num_edges = len(augmented_graph.src)
            keep_mask = torch.rand(num_edges) > 0.1  # 10% 엣지 제거
            
            augmented_graph.src = augmented_graph.src[keep_mask]
            augmented_graph.dst = augmented_graph.dst[keep_mask]
            augmented_graph.t = augmented_graph.t[keep_mask]
            if hasattr(augmented_graph, 'msg'):
                augmented_graph.msg = augmented_graph.msg[keep_mask]
        
        return augmented_graph
    
    def _augment_sequence(self, sequence_data: Dict[str, Any]) -> Dict[str, Any]:
        """시퀀스 데이터 증강."""
        augmented_data = sequence_data.copy()
        
        # 랜덤 마스킹 (원래 마스킹과 다른 패턴)
        if random.random() < 0.3:
            input_ids = augmented_data['input_ids'].clone()
            attention_mask = augmented_data['attention_mask'].clone()
            
            # 패딩이 아닌 토큰들 중에서 랜덤 마스킹
            valid_positions = (input_ids != 0) & (input_ids != 1)  # PAD, MASK 토큰 제외
            valid_indices = torch.where(valid_positions)[0]
            
            if len(valid_indices) > 0:
                num_mask = max(1, int(len(valid_indices) * 0.1))  # 10% 마스킹
                mask_indices = torch.randperm(len(valid_indices))[:num_mask]
                mask_positions = valid_indices[mask_indices]
                input_ids[mask_positions] = 1  # MASK 토큰
            
            augmented_data['input_ids'] = input_ids
        
        return augmented_data


class CrossGuardDataLoader:
    """CrossGuard V2를 위한 데이터 로더 관리자."""
    
    def __init__(self, unified_data: Dict[str, Any], batch_size: int = 32,
                 num_workers: int = 4, pin_memory: bool = True):
        """
        Args:
            unified_data: UnifiedPreprocessor의 출력
            batch_size: 배치 크기
            num_workers: 데이터 로더 워커 수
            pin_memory: GPU 메모리 고정 사용 여부
        """
        self.unified_data = unified_data
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        
        # 데이터셋 생성 (KAIROS 스타일에서는 증강 비활성화)
        self.train_dataset = CrossGuardDataset(
            unified_data, split='train', augment=False
        )
        # KAIROS 스타일에서는 validation split이 없으므로 None으로 설정
        self.val_dataset = None
        self.test_dataset = CrossGuardDataset(
            unified_data, split='test', augment=False
        )
        
        # 새로운 시간창 기반 데이터 구조 저장
        self.train_data_pairs = unified_data.get('train', [])  # List of {'graph': graph, 'sequence': tokens, 'metadata': dict}
    
    def get_train_data_pairs(self) -> List[Dict[str, Any]]:
        """시간창 기반 학습 데이터 페어 반환."""
        return self.train_data_pairs
        
    def get_train_loader(self, shuffle: bool = True) -> DataLoader:
        """학습용 데이터 로더 반환."""
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=self._collate_fn,
            drop_last=True  # 배치 크기 일관성을 위해
        )
    
    def get_val_loader(self, shuffle: bool = False) -> Optional[DataLoader]:
        """검증용 데이터 로더 반환."""
        if self.val_dataset is None:
            return None
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=self._collate_fn,
            drop_last=False
        )
    
    def get_test_loader(self, shuffle: bool = False) -> DataLoader:
        """테스트용 데이터 로더 반환."""
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=self._collate_fn,
            drop_last=False
        )
    
    def _collate_fn(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        """배치 데이터 집계 함수 - 그래프별 그룹 구조 유지."""
        token_to_id = self.unified_data['vocab_info']['token_to_id']
        pad_token_id = self.unified_data['vocab_info']['pad_token_id']
        max_seq_length = self.unified_data['vocab_info']['max_seq_length']
        
        # Train 데이터의 경우 그래프별 그룹 처리 - raw tokens 전달
        if 'sequences' in batch[0]:  # Train data
            # 각 배치 아이템은 이미 그래프별로 그룹화된 데이터
            batch_groups = []
            
            for item in batch:
                graph = item['graph']
                sequences = item['sequences']  # List of token sequences (raw strings)
                graph_id = item['graph_id']
                
                # Raw token sequences 그대로 전달 (모델에서 동적 패딩 처리)
                group_data = {
                    'graph': graph,
                    'sequences': sequences,  # Raw token sequences - 모델이 처리
                    'graph_id': graph_id,
                    'num_sequences': len(sequences)
                }
                batch_groups.append(group_data)
            
            return {
                'groups': batch_groups,
                'batch_size': len(batch_groups),
                'is_grouped': True
            }
        
        else:  # Test data - 기존 방식 유지
            graphs = [item['graph'] for item in batch]
            
            input_ids_list = []
            attention_mask_list = []
            sequence_lengths = []
            
            for item in batch:
                token_sequence = item['sequence']
                token_ids = [token_to_id.get(token, token_to_id['[UNK]']) for token in token_sequence]
                
                # 패딩 적용
                seq_len = len(token_ids)
                if seq_len > max_seq_length:
                    token_ids = token_ids[:max_seq_length]
                    attention_mask = [1] * max_seq_length
                    seq_len = max_seq_length
                else:
                    attention_mask = [1] * seq_len + [0] * (max_seq_length - seq_len)
                    token_ids.extend([pad_token_id] * (max_seq_length - seq_len))
                
                input_ids_list.append(torch.tensor(token_ids, dtype=torch.long))
                attention_mask_list.append(torch.tensor(attention_mask, dtype=torch.long))
                sequence_lengths.append(seq_len)
            
            # 텐서로 스택
            input_ids = torch.stack(input_ids_list)
            attention_mask = torch.stack(attention_mask_list)
            
            batch_dict = {
                'graphs': graphs,
                'sequences': {
                    'input_ids': input_ids,
                    'attention_mask': attention_mask,
                    'sequence_lengths': sequence_lengths
                },
                'graph_ids': [item['graph_id'] for item in batch],
                'batch_size': len(batch),
                'is_grouped': False
            }
            
            # 레이블 추가
            if 'label' in batch[0]:
                labels = torch.tensor([item['label'] for item in batch], dtype=torch.float32)
                batch_dict['labels'] = labels
                
            return batch_dict
    
    def get_data_info(self) -> Dict[str, Any]:
        """데이터 정보 반환."""
        return {
            'train_size': len(self.train_dataset),
            'val_size': len(self.val_dataset) if self.val_dataset is not None else 0,
            'test_size': len(self.test_dataset),
            'vocab_size': self.unified_data['vocab_info']['vocab_size'],
            'max_seq_length': self.unified_data['vocab_info']['max_seq_length'],
            'security_features': len(self.unified_data['config']['security_features']) if 'config' in self.unified_data else 0
        }


class ContrastiveSampler:
    """대조 학습을 위한 샘플러."""
    
    def __init__(self, dataset: CrossGuardDataset, num_negatives: int = 16):
        """
        Args:
            dataset: CrossGuard 데이터셋
            num_negatives: 음성 샘플 수
        """
        self.dataset = dataset
        self.num_negatives = num_negatives
    
    def sample_negatives(self, anchor_idx: int) -> List[int]:
        """앵커 샘플에 대한 음성 샘플들 선택."""
        dataset_size = len(self.dataset)
        
        # 앵커를 제외한 랜덤 샘플들 선택
        negative_indices = []
        while len(negative_indices) < self.num_negatives:
            neg_idx = random.randint(0, dataset_size - 1)
            if neg_idx != anchor_idx and neg_idx not in negative_indices:
                negative_indices.append(neg_idx)
        
        return negative_indices
    
    def create_contrastive_batch(self, batch_indices: List[int]) -> Dict[str, Any]:
        """대조 학습용 배치 생성."""
        anchors = []
        positives = []  # 같은 샘플의 증강된 버전
        negatives = []
        
        for anchor_idx in batch_indices:
            # 앵커 샘플
            anchor = self.dataset[anchor_idx]
            anchors.append(anchor)
            
            # 포지티브 샘플 (같은 데이터의 다른 증강)
            positive = self.dataset[anchor_idx]  # 데이터 증강이 적용됨
            positives.append(positive)
            
            # 네거티브 샘플들
            negative_indices = self.sample_negatives(anchor_idx)
            batch_negatives = [self.dataset[neg_idx] for neg_idx in negative_indices]
            negatives.append(batch_negatives)
        
        return {
            'anchors': anchors,
            'positives': positives,
            'negatives': negatives
        }


class TemporalSampler:
    """시간적 순서를 고려한 샘플러."""
    
    def __init__(self, dataset: CrossGuardDataset, window_size: int = 5):
        """
        Args:
            dataset: CrossGuard 데이터셋
            window_size: 시간 윈도우 크기
        """
        self.dataset = dataset
        self.window_size = window_size
        
        # 그래프들을 시간순으로 정렬
        self._sort_by_time()
    
    def _sort_by_time(self):
        """데이터를 시간순으로 정렬."""
        time_indices = []
        for i, graph in enumerate(self.dataset.graphs):
            if hasattr(graph, 't') and len(graph.t) > 0:
                avg_time = graph.t.float().mean().item()
                time_indices.append((avg_time, i))
            else:
                time_indices.append((float('inf'), i))
        
        # 시간순 정렬
        time_indices.sort(key=lambda x: x[0])
        self.temporal_order = [idx for _, idx in time_indices]
    
    def get_temporal_batches(self, batch_size: int) -> List[List[int]]:
        """시간적 순서를 고려한 배치들 생성."""
        batches = []
        
        for i in range(0, len(self.temporal_order), batch_size):
            batch_indices = self.temporal_order[i:i + batch_size]
            if len(batch_indices) == batch_size:  # 완전한 배치만 사용
                batches.append(batch_indices)
        
        return batches
    
    def get_sequential_context(self, index: int) -> List[int]:
        """특정 인덱스 주변의 시간적 컨텍스트 반환."""
        pos_in_order = self.temporal_order.index(index)
        
        start = max(0, pos_in_order - self.window_size // 2)
        end = min(len(self.temporal_order), pos_in_order + self.window_size // 2 + 1)
        
        context_indices = self.temporal_order[start:end]
        context_indices.remove(index)  # 자기 자신 제외
        
        return context_indices
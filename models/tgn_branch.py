"""TGN (Temporal Graph Network) Branch for CrossGuard V2."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import TemporalData
from torch_geometric.nn import Linear
from typing import Dict, Any, Optional, Tuple, List
import numpy as np
import math


class TimeEncoder(nn.Module):
    """시간 인코딩 모듈 (Kairos 스타일)."""
    
    def __init__(self, time_dim: int = 100):
        super().__init__()
        self.time_dim = time_dim
        self.w = nn.Linear(1, time_dim)
        self.reset_parameters()
    
    def reset_parameters(self):
        """파라미터 초기화."""
        self.w.weight = nn.Parameter((torch.from_numpy(1 / 10 ** np.linspace(0, 9, self.time_dim)))
                                   .float().reshape(self.time_dim, -1))
        self.w.bias = nn.Parameter(torch.zeros(self.time_dim).float())
    
    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """시간 임베딩 생성."""
        t = t.view(-1, 1).float()
        output = torch.cos(self.w(t))
        return output


class MemoryModule(nn.Module):
    """메모리 모듈 (Kairos의 TGN 메모리 시스템)."""
    
    def __init__(self, num_nodes: int, memory_dim: int = 100, time_dim: int = 100):
        super().__init__()
        self.num_nodes = num_nodes
        self.memory_dim = memory_dim
        self.time_dim = time_dim
        
        # 노드 메모리와 최근 업데이트 시간 (buffer로 등록하여 gradient 추적 방지)
        self.register_buffer('memory', torch.empty(num_nodes, memory_dim))
        self.register_buffer('last_update', torch.zeros(num_nodes))
        
        # 메모리 업데이트 함수
        self.memory_updater = nn.GRUCell(time_dim + memory_dim, memory_dim)
        
        # 시간 인코더
        self.time_encoder = TimeEncoder(time_dim)
        
        self.reset_parameters()
    
    def reset_parameters(self):
        """파라미터 초기화."""
        nn.init.xavier_uniform_(self.memory)
        self.last_update.fill_(0)
    
    def reset_memory(self):
        """메모리 상태 초기화."""
        self.memory.fill_(0.0)
        self.last_update.fill_(0.0)
    
    def get_memory(self, node_ids: torch.Tensor, timestamps: torch.Tensor) -> torch.Tensor:
        """노드 메모리 조회."""
        return self.memory[node_ids]
    
    def update_memory(self, node_ids: torch.Tensor, timestamps: torch.Tensor, 
                     messages: torch.Tensor):
        """메모리 업데이트."""
        unique_nodes = torch.unique(node_ids)
        
        for node_id in unique_nodes:
            # 해당 노드의 모든 메시지와 타임스탬프 수집
            mask = node_ids == node_id
            node_timestamps = timestamps[mask]
            node_messages = messages[mask]
            
            # 시간순 정렬
            sorted_indices = torch.argsort(node_timestamps)
            node_timestamps = node_timestamps[sorted_indices]
            node_messages = node_messages[sorted_indices]
            
            # 순차적으로 메모리 업데이트
            current_memory = self.memory[node_id]
            
            for timestamp, message in zip(node_timestamps, node_messages):
                # 시간 임베딩 생성
                time_diff = timestamp - self.last_update[node_id]
                time_emb = self.time_encoder(time_diff.unsqueeze(0))
                
                # 메시지와 시간 임베딩 결합
                input_tensor = torch.cat([message, time_emb.squeeze(0)])
                
                # GRU를 통한 메모리 업데이트
                current_memory = self.memory_updater(input_tensor.unsqueeze(0), 
                                                   current_memory.unsqueeze(0)).squeeze(0)
                
                # 업데이트 시간 기록
                self.last_update[node_id] = timestamp
            
            # 메모리 저장 (buffer이므로 직접 할당 가능)
            self.memory[node_id] = current_memory.detach()


class NeighborSampler(nn.Module):
    """이웃 샘플링 모듈 (Kairos 스타일)."""
    
    def __init__(self, neighbor_size: int = 20):
        super().__init__()
        self.neighbor_size = neighbor_size
    
    def sample_neighbors(self, graph: TemporalData, node_ids: torch.Tensor, 
                        timestamps: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """시간 기반 이웃 샘플링."""
        all_neighbors = []
        all_edge_times = []
        all_edge_features = []
        
        for node_id, timestamp in zip(node_ids, timestamps):
            # 해당 노드와 연결된 엣지 찾기 (시간 제약)
            src_mask = (graph.src == node_id) & (graph.t <= timestamp)
            dst_mask = (graph.dst == node_id) & (graph.t <= timestamp)
            
            # 소스와 대상 엣지 모두 고려
            src_neighbors = graph.dst[src_mask]
            dst_neighbors = graph.src[dst_mask]
            src_times = graph.t[src_mask]
            dst_times = graph.t[dst_mask]
            
            # 이웃 노드들 결합
            neighbors = torch.cat([src_neighbors, dst_neighbors])
            edge_times = torch.cat([src_times, dst_times])
            
            # 시간순 정렬 후 최근 이웃들 선택
            if len(neighbors) > 0:
                sorted_indices = torch.argsort(edge_times, descending=True)
                neighbors = neighbors[sorted_indices][:self.neighbor_size]
                edge_times = edge_times[sorted_indices][:self.neighbor_size]
                
                # 패딩 (필요한 경우)
                if len(neighbors) < self.neighbor_size:
                    padding_size = self.neighbor_size - len(neighbors)
                    neighbors = torch.cat([neighbors, torch.zeros(padding_size, dtype=torch.long, device=neighbors.device)])
                    edge_times = torch.cat([edge_times, torch.zeros(padding_size, dtype=torch.long, device=edge_times.device)])
            else:
                neighbors = torch.zeros(self.neighbor_size, dtype=torch.long, device=node_idxs.device)
                edge_times = torch.zeros(self.neighbor_size, dtype=torch.long, device=node_idxs.device)
            
            all_neighbors.append(neighbors)
            all_edge_times.append(edge_times)
        
        return torch.stack(all_neighbors), torch.stack(all_edge_times), None


class TGNLayer(nn.Module):
    """TGN 레이어 (Graph Attention with Memory)."""
    
    def __init__(self, node_dim: int, edge_dim: int, time_dim: int, output_dim: int):
        super().__init__()
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.time_dim = time_dim
        self.output_dim = output_dim
        
        # 어텐션 메커니즘
        self.query_proj = Linear(node_dim, output_dim)
        self.key_proj = Linear(node_dim + time_dim, output_dim)
        self.value_proj = Linear(node_dim + edge_dim + time_dim, output_dim)
        
        # 시간 인코더
        self.time_encoder = TimeEncoder(time_dim)
        
        # 출력 프로젝션
        self.output_proj = Linear(output_dim, output_dim)
        
    def forward(self, node_embeddings: torch.Tensor, neighbor_embeddings: torch.Tensor,
                edge_features: torch.Tensor, timestamps: torch.Tensor) -> torch.Tensor:
        """TGN 레이어 순전파."""
        batch_size, num_neighbors, _ = neighbor_embeddings.shape
        
        # 시간 임베딩
        time_emb = self.time_encoder(timestamps.view(-1)).view(batch_size, num_neighbors, -1)
        
        # Query, Key, Value 계산
        queries = self.query_proj(node_embeddings.unsqueeze(1))  # [batch, 1, output_dim]
        keys = self.key_proj(torch.cat([neighbor_embeddings, time_emb], dim=-1))  # [batch, neighbors, output_dim]
        
        # Edge features가 없는 경우 0으로 패딩
        if edge_features is None:
            edge_features = torch.zeros(batch_size, num_neighbors, self.edge_dim, 
                                      device=neighbor_embeddings.device)
        
        values = self.value_proj(torch.cat([neighbor_embeddings, edge_features, time_emb], dim=-1))
        
        # 어텐션 스코어 계산
        attention_scores = torch.bmm(queries, keys.transpose(-2, -1)) / math.sqrt(self.output_dim)
        attention_weights = F.softmax(attention_scores, dim=-1)
        
        # 어텐션 적용
        attended_values = torch.bmm(attention_weights, values)
        
        # 출력 프로젝션
        output = self.output_proj(attended_values.squeeze(1))
        
        return output


class TGNBranch(nn.Module):
    """CrossGuard V2의 TGN 브랜치."""
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # 설정 값들
        self.node_dim = config.tgn_node_dim
        self.edge_dim = config.tgn_edge_dim
        self.time_dim = config.tgn_time_dim
        self.memory_dim = config.tgn_memory_dim
        self.neighbor_size = config.tgn_neighbor_size
        self.num_layers = config.tgn_num_layers
        self.output_dim = config.output_dim
        
        # 노드 임베딩 (입력 특징을 임베딩으로 변환)
        self.node_embedding = Linear(self.node_dim, self.memory_dim)
        
        # 메모리 모듈 (노드 수는 동적으로 설정)
        self.memory_module = None
        
        # 이웃 샘플러
        self.neighbor_sampler = NeighborSampler(self.neighbor_size)
        
        # TGN 레이어들
        self.tgn_layers = nn.ModuleList([
            TGNLayer(self.memory_dim, self.edge_dim, self.time_dim, self.memory_dim)
            for _ in range(self.num_layers)
        ])
        
        # 그래프 레벨 풀링 (memory_dim * 2 차원을 처리)
        self.graph_pooling = nn.Sequential(
            Linear(self.memory_dim * 2, self.memory_dim),
            nn.ReLU(),
            Linear(self.memory_dim, self.output_dim)
        )
        
        # 재구성을 위한 디코더 (shortcut 학습 방지를 위한 더 복잡한 구조)
        self.reconstruction_decoder = nn.Sequential(
            Linear(self.output_dim, self.memory_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.1),  # 정규화 추가
            Linear(self.memory_dim * 2, self.memory_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            Linear(self.memory_dim, self.edge_dim + self.node_dim),  # 차원 축소로 복잡한 매핑 강제
            nn.Tanh()  # Sigmoid 대신 Tanh로 더 넓은 출력 범위
        )
    
    def init_memory(self, num_nodes: int):
        """메모리 모듈 초기화."""
        if self.memory_module is None:
            self.memory_module = MemoryModule(num_nodes, self.memory_dim, self.time_dim)
            if self.training:
                self.memory_module = self.memory_module.to(next(self.parameters()).device)
    
    def reset_memory(self):
        """메모리 상태 초기화 (새로운 에폭 시작 시)."""
        if self.memory_module is not None:
            self.memory_module.reset_memory()
    
    def forward_sequential(self, graphs: List[TemporalData], return_reconstructions: bool = True) -> List[Dict[str, torch.Tensor]]:
        """시간 순서대로 그래프들을 순차적으로 처리하여 시간적 연속성 유지."""
        device = next(self.parameters()).device
        results = []
        
        # 전체 노드 집합 계산 (메모리 크기 결정용)
        all_nodes = set()
        for graph in graphs:
            graph_nodes = torch.unique(torch.cat([graph.src, graph.dst]))
            all_nodes.update(graph_nodes.cpu().numpy())
        
        max_node_id = max(all_nodes) if all_nodes else 0
        
        # 메모리 초기화 (한 번만)
        if self.memory_module is None:
            self.init_memory(max_node_id + 1)
        
        # 시간 순서대로 각 그래프 처리
        for i, graph in enumerate(graphs):
            # 개별 그래프 처리 (메모리 상태는 자동으로 업데이트됨)
            result = self.forward(graph, return_reconstruction=return_reconstructions)
            
            # 시간창 정보 추가
            result['time_window_id'] = i
            if hasattr(graph, 'window_id'):
                result['window_id'] = graph.window_id
            
            results.append(result)
        
        return results
    
    def forward(self, graph: TemporalData, return_reconstruction: bool = True) -> Dict[str, torch.Tensor]:
        """TGN 브랜치 순전파."""
        device = next(self.parameters()).device
        graph = graph.to(device)
        
        # 고유 노드 수 계산
        unique_nodes = torch.unique(torch.cat([graph.src, graph.dst]))
        num_nodes = len(unique_nodes)
        
        # 메모리 초기화 (전체 데이터셋을 고려한 충분한 크기로)
        if self.memory_module is None:
            # 안전한 크기로 설정 (실제 최대 노드 ID: 20033 이상)
            self.init_memory(25000)
        
        # 초기 노드 임베딩 (Kairos의 16차원 특징 해싱 결과 사용)
        if hasattr(graph, 'x') and graph.x is not None:
            initial_embeddings = self.node_embedding(graph.x)
        else:
            # 기본 임베딩 사용
            initial_embeddings = self.node_embedding(torch.randn(num_nodes, self.node_dim, device=device))
        
        # 엣지별로 노드 임베딩 업데이트
        edge_embeddings = []
        
        for i in range(len(graph.src)):
            src_id = graph.src[i]
            dst_id = graph.dst[i]
            timestamp = graph.t[i]
            edge_msg = graph.msg[i] if hasattr(graph, 'msg') else torch.zeros(self.edge_dim, device=device)
            
            # 메모리에서 현재 노드 상태 가져오기
            src_memory = self.memory_module.get_memory(src_id.unsqueeze(0), timestamp.unsqueeze(0))
            dst_memory = self.memory_module.get_memory(dst_id.unsqueeze(0), timestamp.unsqueeze(0))
            
            # 이웃 샘플링
            neighbors, neighbor_times, edge_features = self.neighbor_sampler.sample_neighbors(
                graph, torch.tensor([src_id, dst_id]), torch.tensor([timestamp, timestamp])
            )
            
            # 이웃 임베딩 가져오기
            neighbor_embeddings = []
            for j in range(2):  # src, dst
                node_neighbors = neighbors[j]
                neighbor_embs = self.memory_module.get_memory(node_neighbors, 
                                                            neighbor_times[j].repeat(len(node_neighbors)))
                neighbor_embeddings.append(neighbor_embs)
            
            neighbor_embeddings = torch.stack(neighbor_embeddings)
            
            # TGN 레이어들 통과
            current_embs = torch.stack([src_memory.squeeze(0), dst_memory.squeeze(0)])
            
            for layer in self.tgn_layers:
                current_embs = layer(current_embs, neighbor_embeddings, None, 
                                   neighbor_times.float())
            
            # 메모리 업데이트
            self.memory_module.update_memory(
                torch.tensor([src_id, dst_id], device=device),
                torch.tensor([timestamp, timestamp], device=device),
                current_embs
            )
            
            # 엣지 임베딩 저장 (소스와 대상 노드 임베딩 결합)
            edge_embedding = torch.cat([current_embs[0], current_embs[1]])
            edge_embeddings.append(edge_embedding)
        
        # 그래프 레벨 표현 생성 (모든 엣지 임베딩의 평균)
        if edge_embeddings:
            graph_embedding = torch.stack(edge_embeddings).mean(dim=0)
        else:
            graph_embedding = torch.zeros(self.memory_dim * 2, device=device)
        
        # 그래프 풀링을 통한 최종 표현
        graph_representation = self.graph_pooling(graph_embedding)
        
        outputs = {
            'graph_embedding': graph_representation,
            'node_embeddings': torch.stack(edge_embeddings) if edge_embeddings else torch.zeros(0, self.memory_dim * 2, device=device)
        }
        
        # 재구성 손실 계산 (자가지도 학습)
        if return_reconstruction:
            reconstruction = self.reconstruction_decoder(graph_representation)
            reconstruction_dim = reconstruction.shape[-1]
            
            # 원본 그래프와 재구성 비교를 위한 타겟 생성
            if hasattr(graph, 'msg') and len(graph.msg) > 0:
                # Shortcut 방지를 위한 변환된 타겟 생성
                # 1. 엣지 메시지의 변환: 평균이 아닌 표준편차와 최대/최소값 조합
                edge_std = graph.msg.std(dim=0) if graph.msg.shape[0] > 1 else torch.zeros_like(graph.msg[0])
                edge_max = graph.msg.max(dim=0)[0]
                edge_min = graph.msg.min(dim=0)[0]
                target_edges = edge_std * 0.5 + (edge_max - edge_min) * 0.25 + graph.msg.mean(dim=0) * 0.25
                
                # 2. 노드 특징의 변환: 시간적 패턴 반영
                # 최근 노드와 초기 노드의 차이를 포함
                node_temporal_diff = initial_embeddings[-1] - initial_embeddings[0] if len(initial_embeddings) > 1 else torch.zeros_like(initial_embeddings[0])
                target_nodes = initial_embeddings.mean(dim=0) * 0.7 + node_temporal_diff * 0.3
                
                # 3. 비선형 변환 추가 (tanh로 정규화)
                target = torch.cat([torch.tanh(target_edges), torch.tanh(target_nodes)])
            else:
                # graph.msg가 없는 경우: 그래프 구조 정보를 기반으로 타겟 생성
                # 엣지 연결 정보와 노드 임베딩을 결합
                edge_count = len(graph.src)
                
                # 가상 엣지 특징 생성 (엣지 수 기반)
                if edge_count > 0:
                    # 소스-대상 노드 쌍들의 평균 임베딩
                    src_embeddings = initial_embeddings[graph.src] if hasattr(graph, 'x') and graph.x is not None else torch.randn(edge_count, self.node_dim, device=device)
                    dst_embeddings = initial_embeddings[graph.dst] if hasattr(graph, 'x') and graph.x is not None else torch.randn(edge_count, self.node_dim, device=device)
                    
                    # Shortcut 방지를 위한 복잡한 타겟 생성
                    # 1. 엣지 특징: 소스-대상 관계의 비대칭성 반영
                    edge_asymmetry = torch.norm(src_embeddings - dst_embeddings, dim=1).mean()
                    pseudo_edge_features = (src_embeddings - dst_embeddings).std(dim=0) * 0.3 + \
                                         (src_embeddings + dst_embeddings).mean(dim=0) * 0.4 + \
                                         torch.ones_like(src_embeddings[0]) * edge_asymmetry * 0.3
                    
                    # 2. 노드 특징: 그래프 구조 특성 반영  
                    node_degrees = torch.bincount(graph.src, minlength=len(initial_embeddings)).float()
                    weighted_node_embedding = (initial_embeddings.T * node_degrees).T.sum(dim=0) / (node_degrees.sum() + 1e-6)
                    
                    # 3. 비선형 변환
                    target = torch.cat([torch.tanh(pseudo_edge_features), torch.sigmoid(weighted_node_embedding)])
                else:
                    # 엣지가 없는 경우: 기본 타겟 생성 (edge_dim + node_dim 크기)
                    target = torch.zeros(self.edge_dim + self.node_dim, device=device)
            
            # 재구성 오류 계산
            reconstruction = reconstruction.view(-1)  # flatten to 1D
            target = target.view(-1)  # flatten to 1D
            
            # 크기가 다른 경우 처리
            if reconstruction.shape[0] != target.shape[0]:
                min_dim = min(reconstruction.shape[0], target.shape[0])
                reconstruction = reconstruction[:min_dim]
                target = target[:min_dim]
            
            # target.detach() 제거 - 양방향 그래디언트 허용으로 더 안정적인 학습
            reconstruction_error = F.mse_loss(reconstruction, target)
            outputs['reconstruction_loss'] = reconstruction_error
            outputs['reconstruction_error'] = reconstruction_error.item()
        
        return outputs
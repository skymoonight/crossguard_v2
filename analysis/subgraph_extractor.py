"""Subgraph extraction for suspicious time windows - Kairos style."""

import torch
import networkx as nx
import numpy as np
from torch_geometric.data import TemporalData
from typing import Dict, List, Any, Tuple, Optional, Set
import logging
from datetime import datetime, timedelta
import pickle
import os
import json


class SubgraphExtractor:
    """의심스러운 시간 윈도우의 subgraph 추출 - Kairos 스타일."""
    
    def __init__(self, node_metadata: Dict[int, Dict], vocab_info: Dict[str, Any]):
        """
        Args:
            node_metadata: 노드 메타데이터 (from preprocessing)
            vocab_info: 어휘 정보 (from preprocessing)
        """
        self.node_metadata = node_metadata
        self.vocab_info = vocab_info
        self.logger = logging.getLogger(__name__)
        
        # Kairos와 동일한 경로 추상화
        self.path_replacements = {
            '/run/shm/': '/run/shm/*',
            '/home/admin/.cache/mozilla/firefox/': '/home/admin/.cache/mozilla/firefox/*',
            '/home/admin/.mozilla/firefox': '/home/admin/.mozilla/firefox*',
            '/data/replay_logdb/': '/data/replay_logdb/*',
            '/home/admin/.local/share/applications/': '/home/admin/.local/share/applications/*',
            '/usr/share/applications/': '/usr/share/applications/*',
            '/lib/x86_64-linux-gnu/': '/lib/x86_64-linux-gnu/*',
            '/proc/': '/proc/*',
            '/stat': '*/stat',
            '/etc/bash_completion.d/': '/etc/bash_completion.d/*',
            '/usr/bin/python2.7': '/usr/bin/python2.7/*',
            '/usr/lib/python2.7': '/usr/lib/python2.7/*',
        }
    
    def extract_suspicious_subgraph(self, temporal_graph: TemporalData, 
                                   anomaly_scores: torch.Tensor,
                                   threshold: float = 0.7,
                                   time_window_minutes: int = 15) -> Dict[str, Any]:
        """의심스러운 subgraph 추출."""
        
        # 이상 점수가 높은 시간 구간 식별
        suspicious_windows = self._identify_suspicious_windows(
            temporal_graph, anomaly_scores, threshold, time_window_minutes
        )
        
        if not suspicious_windows:
            self.logger.info("No suspicious windows found")
            return {'suspicious_windows': [], 'subgraphs': []}
        
        # 각 의심스러운 윈도우에 대해 subgraph 추출
        extracted_subgraphs = []
        
        for window_info in suspicious_windows:
            subgraph_data = self._extract_window_subgraph(
                temporal_graph, window_info
            )
            extracted_subgraphs.append(subgraph_data)
        
        self.logger.info(f"Extracted {len(extracted_subgraphs)} suspicious subgraphs")
        
        return {
            'suspicious_windows': suspicious_windows,
            'subgraphs': extracted_subgraphs,
            'extraction_metadata': {
                'threshold': threshold,
                'time_window_minutes': time_window_minutes,
                'total_edges': len(temporal_graph.src),
                'extraction_time': datetime.now().isoformat()
            }
        }
    
    def _identify_suspicious_windows(self, temporal_graph: TemporalData,
                                   anomaly_scores: torch.Tensor,
                                   threshold: float,
                                   window_minutes: int) -> List[Dict[str, Any]]:
        """의심스러운 시간 윈도우 식별."""
        
        # 시간 윈도우 크기 (나노초)
        window_size_ns = window_minutes * 60 * 1000000000
        
        # 전체 시간 범위
        if len(temporal_graph.t) == 0:
            return []
        
        min_time = temporal_graph.t.min().item()
        max_time = temporal_graph.t.max().item()
        
        suspicious_windows = []
        
        # 슬라이딩 윈도우로 검사
        current_time = min_time
        while current_time < max_time:
            window_end = current_time + window_size_ns
            
            # 현재 윈도우의 엣지들 찾기
            window_mask = ((temporal_graph.t >= current_time) & 
                          (temporal_graph.t < window_end))
            
            if window_mask.sum() > 0:
                # 윈도우 내 이상 점수 평균
                if len(anomaly_scores) == len(temporal_graph.src):
                    window_scores = anomaly_scores[window_mask]
                    avg_score = window_scores.mean().item()
                    max_score = window_scores.max().item()
                else:
                    # 전체 그래프에 대한 단일 점수인 경우
                    avg_score = anomaly_scores.mean().item() if anomaly_scores.numel() > 1 else anomaly_scores.item()
                    max_score = avg_score
                
                # 임계값 초과 시 의심스러운 윈도우로 판단
                if avg_score > threshold or max_score > threshold:
                    window_info = {
                        'start_time': current_time,
                        'end_time': window_end,
                        'start_time_str': self._timestamp_to_string(current_time),
                        'end_time_str': self._timestamp_to_string(window_end),
                        'avg_anomaly_score': avg_score,
                        'max_anomaly_score': max_score,
                        'num_edges': window_mask.sum().item(),
                        'edge_indices': torch.where(window_mask)[0].tolist()
                    }
                    suspicious_windows.append(window_info)
            
            # 다음 윈도우로 이동 (50% 오버랩)
            current_time += window_size_ns // 2
        
        return suspicious_windows
    
    def _extract_window_subgraph(self, temporal_graph: TemporalData,
                                window_info: Dict[str, Any]) -> Dict[str, Any]:
        """특정 시간 윈도우의 subgraph 추출."""
        
        edge_indices = window_info['edge_indices']
        
        # 윈도우 내 엣지들 추출
        window_src = temporal_graph.src[edge_indices]
        window_dst = temporal_graph.dst[edge_indices] 
        window_t = temporal_graph.t[edge_indices]
        
        if hasattr(temporal_graph, 'msg'):
            window_msg = temporal_graph.msg[edge_indices]
        else:
            window_msg = None
        
        # 관련된 노드들 찾기
        involved_nodes = torch.unique(torch.cat([window_src, window_dst]))
        
        # NetworkX 그래프로 변환
        nx_graph = self._convert_to_networkx(
            window_src, window_dst, window_t, window_msg, involved_nodes
        )
        
        # 공격 경로 분석
        attack_paths = self._analyze_attack_paths(nx_graph, involved_nodes)
        
        # Subgraph 메타데이터
        subgraph_metadata = {
            'window_info': window_info,
            'num_nodes': len(involved_nodes),
            'num_edges': len(edge_indices),
            'node_types': self._analyze_node_types(involved_nodes),
            'temporal_span': (window_t.min().item(), window_t.max().item()),
            'attack_paths': attack_paths
        }
        
        return {
            'networkx_graph': nx_graph,
            'pytorch_data': {
                'src': window_src,
                'dst': window_dst,
                't': window_t,
                'msg': window_msg,
                'involved_nodes': involved_nodes
            },
            'metadata': subgraph_metadata
        }
    
    def _convert_to_networkx(self, src: torch.Tensor, dst: torch.Tensor,
                            t: torch.Tensor, msg: Optional[torch.Tensor],
                            involved_nodes: torch.Tensor) -> nx.DiGraph:
        """PyTorch 데이터를 NetworkX 그래프로 변환."""
        
        G = nx.DiGraph()
        
        # 노드 추가 (메타데이터 포함)
        for node_id in involved_nodes:
            node_id_int = node_id.item()
            node_info = self.node_metadata.get(node_id_int, {})
            
            # 노드 속성 설정
            node_attrs = {
                'node_id': node_id_int,
                'node_info': node_info,
                'node_type': list(node_info.keys())[0] if node_info else 'unknown',
                'properties': list(node_info.values())[0] if node_info else 'unknown'
            }
            
            # 경로 추상화 적용
            if 'properties' in node_attrs and isinstance(node_attrs['properties'], str):
                node_attrs['properties'] = self._replace_path_name(node_attrs['properties'])
            
            G.add_node(node_id_int, **node_attrs)
        
        # 엣지 추가 (시간 정보 포함)
        for i, (s, d, time) in enumerate(zip(src, dst, t)):
            edge_attrs = {
                'timestamp': time.item(),
                'timestamp_str': self._timestamp_to_string(time.item()),
                'edge_index': i
            }
            
            if msg is not None:
                edge_attrs['message'] = msg[i].tolist()
            
            G.add_edge(s.item(), d.item(), **edge_attrs)
        
        return G
    
    def _analyze_attack_paths(self, graph: nx.DiGraph, 
                             involved_nodes: torch.Tensor) -> List[Dict[str, Any]]:
        """공격 경로 분석."""
        
        attack_paths = []
        
        # 잠재적 공격 시작점 찾기 (높은 out-degree)
        out_degrees = dict(graph.out_degree())
        potential_sources = sorted(out_degrees.items(), key=lambda x: x[1], reverse=True)[:5]
        
        # 잠재적 공격 대상 찾기 (높은 in-degree)
        in_degrees = dict(graph.in_degree())
        potential_targets = sorted(in_degrees.items(), key=lambda x: x[1], reverse=True)[:5]
        
        # 소스에서 타겟까지의 경로 찾기
        for source_node, _ in potential_sources:
            for target_node, _ in potential_targets:
                if source_node != target_node:
                    try:
                        # 최단 경로 찾기
                        if nx.has_path(graph, source_node, target_node):
                            shortest_path = nx.shortest_path(graph, source_node, target_node)
                            
                            # 경로 메타데이터 수집
                            path_info = self._analyze_path(graph, shortest_path)
                            
                            attack_paths.append({
                                'source': source_node,
                                'target': target_node,
                                'path': shortest_path,
                                'path_length': len(shortest_path),
                                'path_info': path_info
                            })
                    except nx.NetworkXNoPath:
                        continue
        
        return attack_paths
    
    def _analyze_path(self, graph: nx.DiGraph, path: List[int]) -> Dict[str, Any]:
        """특정 경로 분석."""
        
        path_info = {
            'nodes': [],
            'edges': [],
            'node_types': [],
            'timeline': []
        }
        
        # 노드 정보 수집
        for node in path:
            node_data = graph.nodes[node]
            path_info['nodes'].append({
                'node_id': node,
                'type': node_data.get('node_type', 'unknown'),
                'properties': node_data.get('properties', 'unknown')
            })
            path_info['node_types'].append(node_data.get('node_type', 'unknown'))
        
        # 엣지 정보 수집
        for i in range(len(path) - 1):
            source, target = path[i], path[i + 1]
            if graph.has_edge(source, target):
                edge_data = graph.edges[source, target]
                path_info['edges'].append({
                    'source': source,
                    'target': target,
                    'timestamp': edge_data.get('timestamp', 0),
                    'timestamp_str': edge_data.get('timestamp_str', 'unknown')
                })
                path_info['timeline'].append(edge_data.get('timestamp', 0))
        
        # 시간순 정렬
        path_info['timeline'].sort()
        
        return path_info
    
    def _analyze_node_types(self, involved_nodes: torch.Tensor) -> Dict[str, int]:
        """관련 노드들의 타입 분석."""
        
        node_type_counts = {}
        
        for node_id in involved_nodes:
            node_id_int = node_id.item()
            node_info = self.node_metadata.get(node_id_int, {})
            
            if node_info:
                node_type = list(node_info.keys())[0]
            else:
                node_type = 'unknown'
            
            node_type_counts[node_type] = node_type_counts.get(node_type, 0) + 1
        
        return node_type_counts
    
    def _replace_path_name(self, path_name: str) -> str:
        """경로 이름 추상화 (Kairos 스타일)."""
        for pattern, replacement in self.path_replacements.items():
            if pattern in path_name:
                return replacement
        return path_name
    
    def _timestamp_to_string(self, timestamp_ns: int) -> str:
        """나노초 타임스탬프를 문자열로 변환."""
        try:
            timestamp_s = timestamp_ns / 1000000000
            dt = datetime.fromtimestamp(timestamp_s)
            return dt.strftime('%Y-%m-%d %H:%M:%S.%f')
        except (ValueError, OSError):
            return f"timestamp_{timestamp_ns}"
    
    def save_subgraph(self, subgraph_data: Dict[str, Any], save_path: str):
        """Subgraph 데이터 저장."""
        
        # NetworkX 그래프 제외하고 저장 (직렬화 문제 때문)
        saveable_data = {
            'pytorch_data': {
                'src': subgraph_data['pytorch_data']['src'].tolist(),
                'dst': subgraph_data['pytorch_data']['dst'].tolist(),
                't': subgraph_data['pytorch_data']['t'].tolist(),
                'involved_nodes': subgraph_data['pytorch_data']['involved_nodes'].tolist()
            },
            'metadata': subgraph_data['metadata']
        }
        
        if subgraph_data['pytorch_data']['msg'] is not None:
            saveable_data['pytorch_data']['msg'] = subgraph_data['pytorch_data']['msg'].tolist()
        
        # JSON으로 저장
        with open(save_path, 'w') as f:
            json.dump(saveable_data, f, indent=2)
        
        # NetworkX 그래프는 별도로 pickle로 저장
        nx_path = save_path.replace('.json', '_networkx.pkl')
        with open(nx_path, 'wb') as f:
            pickle.dump(subgraph_data['networkx_graph'], f)
        
        self.logger.info(f"Subgraph saved: {save_path}, NetworkX: {nx_path}")
    
    def load_subgraph(self, save_path: str) -> Dict[str, Any]:
        """저장된 subgraph 로드."""
        
        # JSON 데이터 로드
        with open(save_path, 'r') as f:
            data = json.load(f)
        
        # PyTorch 텐서로 복원
        pytorch_data = {
            'src': torch.tensor(data['pytorch_data']['src'], dtype=torch.long),
            'dst': torch.tensor(data['pytorch_data']['dst'], dtype=torch.long),
            't': torch.tensor(data['pytorch_data']['t'], dtype=torch.long),
            'involved_nodes': torch.tensor(data['pytorch_data']['involved_nodes'], dtype=torch.long)
        }
        
        if 'msg' in data['pytorch_data'] and data['pytorch_data']['msg'] is not None:
            pytorch_data['msg'] = torch.tensor(data['pytorch_data']['msg'], dtype=torch.float)
        else:
            pytorch_data['msg'] = None
        
        # NetworkX 그래프 로드
        nx_path = save_path.replace('.json', '_networkx.pkl')
        try:
            with open(nx_path, 'rb') as f:
                networkx_graph = pickle.load(f)
        except FileNotFoundError:
            self.logger.warning(f"NetworkX graph not found: {nx_path}")
            networkx_graph = None
        
        return {
            'pytorch_data': pytorch_data,
            'metadata': data['metadata'],
            'networkx_graph': networkx_graph
        }
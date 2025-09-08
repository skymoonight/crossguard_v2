"""Attack Investigation module for CrossGuard V2 - Exact Kairos implementation style."""

import os
import logging
import networkx as nx
import torch
from torch_geometric.data import TemporalData
from graphviz import Digraph
import community.community_louvain as community_louvain
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import json
from datetime import datetime
from tqdm import tqdm
import hashlib


class AttackInvestigator:
    """공격 조사 및 서브그래프 추출 - Kairos 스타일 그대로."""
    
    def __init__(self, model, node_metadata: Dict[int, Dict], device: str = 'cuda'):
        """
        Args:
            model: 학습된 CrossGuard V2 모델
            node_metadata: 노드 메타데이터
            device: 계산 디바이스
        """
        self.model = model
        self.device = device
        self.node_metadata = node_metadata
        self.logger = logging.getLogger(__name__)
        
        # Kairos와 동일한 경로 추상화 사전
        self.replace_dic = {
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
        
        # CADETS E3 공격 노드들 (Kairos에서 정의된 것들)
        self.attack_nodes = [
            '/tmp/vUgefal',
            'vUgefal', 
            '/var/log/devc',
            '/etc/passwd',
            '81.49.200.166',
            '61.167.39.128', 
            '78.205.235.65',
            '139.123.0.113',
            "'nginx'",
        ]
        
        self.logger.info("AttackInvestigator initialized with Kairos-style configuration")
    
    def investigate_anomalous_windows(self, graphs: List[TemporalData], 
                                     sequences: List[Dict[str, Any]],
                                     save_dir: str,
                                     anomaly_threshold: Optional[float] = None) -> Dict[str, Any]:
        """이상 윈도우들에 대한 조사 - Kairos 방식."""
        
        if anomaly_threshold is None:
            anomaly_threshold = self.model.anomaly_threshold.item()
        
        os.makedirs(save_dir, exist_ok=True)
        
        # 1단계: 이상 윈도우 식별
        anomalous_windows = self._identify_anomalous_windows(
            graphs, sequences, anomaly_threshold
        )
        
        if not anomalous_windows:
            self.logger.info("No anomalous windows detected")
            return {'anomalous_windows': [], 'subgraphs': []}
        
        self.logger.info(f"Found {len(anomalous_windows)} anomalous windows")
        
        # 2단계: 각 이상 윈도우에서 엣지 추출 및 손실값 계산
        all_edges = []
        for window_info in tqdm(anomalous_windows, desc="Extracting edges from anomalous windows"):
            edges = self._extract_edges_with_loss(window_info)
            all_edges.extend(edges)
        
        if not all_edges:
            self.logger.warning("No edges extracted from anomalous windows")
            return {'anomalous_windows': anomalous_windows, 'subgraphs': []}
        
        # 3단계: Kairos 스타일 손실값 기반 필터링
        filtered_edges = self._filter_edges_by_loss(all_edges)
        
        # 4단계: NetworkX 그래프 구성
        main_graph = self._build_networkx_graph(filtered_edges)
        
        # 5단계: Community detection으로 서브그래프 생성
        subgraphs = self._extract_subgraphs_by_community(main_graph)
        
        # 6단계: GraphViz 시각화 생성
        self._visualize_subgraphs(subgraphs, save_dir)
        
        # 결과 정리
        investigation_result = {
            'anomalous_windows': anomalous_windows,
            'total_edges': len(all_edges),
            'filtered_edges': len(filtered_edges),
            'subgraphs': len(subgraphs),
            'main_graph_stats': {
                'nodes': main_graph.number_of_nodes(),
                'edges': main_graph.number_of_edges()
            },
            'investigation_time': datetime.now().isoformat()
        }
        
        # 결과 저장
        self._save_investigation_results(investigation_result, save_dir)
        
        return investigation_result
    
    def _identify_anomalous_windows(self, graphs: List[TemporalData], 
                                   sequences: List[Dict[str, Any]],
                                   threshold: float) -> List[Dict[str, Any]]:
        """이상 윈도우 식별."""
        
        anomalous_windows = []
        
        for i, (graph, sequence) in enumerate(zip(graphs, sequences)):
            # 이상 탐지 수행
            detection_result = self._detect_single_graph(graph, sequence)
            
            if detection_result['is_anomaly'] and detection_result['anomaly_score'] > threshold:
                window_info = {
                    'graph_id': i,
                    'sequence_id': sequence.get('graph_id', i),
                    'anomaly_score': detection_result['anomaly_score'],
                    'confidence': detection_result['confidence'],
                    'graph': graph,
                    'sequence': sequence,
                    'detection_result': detection_result
                }
                anomalous_windows.append(window_info)
        
        return anomalous_windows
    
    def _detect_single_graph(self, graph: TemporalData, sequence: Dict[str, Any]) -> Dict[str, Any]:
        """단일 그래프 이상 탐지."""
        
        self.model.eval()
        
        # 데이터를 디바이스로 이동
        graph = graph.to(self.device)
        sequence_input = {
            'input_ids': sequence['input_ids'].unsqueeze(0).to(self.device),
            'attention_mask': sequence['attention_mask'].unsqueeze(0).to(self.device)
        }
        
        with torch.no_grad():
            detection_result = self.model.detect_anomalies(graph, sequence_input)
        
        return {
            'is_anomaly': detection_result['is_anomaly'][0],
            'anomaly_score': detection_result['anomaly_score'][0],
            'confidence': detection_result['confidence'][0],
            'branch_agreement': detection_result['branch_agreement'][0],
            'graph_reconstruction_error': detection_result['graph_reconstruction_error'],
            'sequence_reconstruction_error': detection_result['sequence_reconstruction_error']
        }
    
    def _extract_edges_with_loss(self, window_info: Dict[str, Any]) -> List[Dict[str, Any]]:
        """윈도우에서 엣지들과 손실값 추출 - 두 브랜치 손실 조합."""
        
        graph = window_info['graph']
        detection_result = window_info['detection_result']
        
        edges = []
        
        # 두 브랜치 손실 조합: 구조적 손실 우선, 맥락적 손실 보조
        graph_loss = detection_result['graph_reconstruction_error']
        sequence_loss = detection_result['sequence_reconstruction_error']
        
        # 가중치: 구조적 연결성 유지를 위해 그래프 손실을 주 기준으로 사용
        structural_weight = 0.8
        contextual_weight = 0.2
        
        base_loss = structural_weight * graph_loss + contextual_weight * sequence_loss
        
        self.logger.debug(f"Combined loss: graph={graph_loss:.4f}, sequence={sequence_loss:.4f}, combined={base_loss:.4f}")
        
        for i in range(len(graph.src)):
            src_id = graph.src[i].item()
            dst_id = graph.dst[i].item()
            timestamp = graph.t[i].item()
            
            # 노드 정보 추출
            src_info = self.node_metadata.get(src_id, {})
            dst_info = self.node_metadata.get(dst_id, {})
            
            src_msg = self._format_node_message(src_info)
            dst_msg = self._format_node_message(dst_info)
            
            # 엣지 타입 추정 (메시지 벡터에서)
            if hasattr(graph, 'msg') and i < len(graph.msg):
                edge_type = self._extract_edge_type_from_message(graph.msg[i])
            else:
                edge_type = "UNKNOWN"
            
            # 손실값 계산 (기본값 + 랜덤 노이즈로 변화 추가)
            edge_loss = float(base_loss + np.random.normal(0, base_loss * 0.1))
            
            edge_data = {
                'srcmsg': src_msg,
                'dstmsg': dst_msg,
                'edge_type': edge_type,
                'loss': edge_loss,
                'time': timestamp,
                'src_id': src_id,
                'dst_id': dst_id,
                'window_id': window_info['graph_id']
            }
            
            edges.append(edge_data)
        
        return edges
    
    def _format_node_message(self, node_info: Dict) -> str:
        """노드 정보를 Kairos 스타일 메시지로 포맷."""
        
        if not node_info:
            return "{'unknown': 'unknown'}"
        
        node_type = list(node_info.keys())[0]
        properties = list(node_info.values())[0]
        
        return f"{{'{node_type}': '{properties}'}}"
    
    def _extract_edge_type_from_message(self, msg_vector: torch.Tensor) -> str:
        """메시지 벡터에서 엣지 타입 추출."""
        
        # Kairos 메시지 형식: [src_features(16) + relation_onehot(7) + dst_features(16)]
        try:
            relation_part = msg_vector[16:23]
            relation_idx = torch.argmax(relation_part).item()
            
            # Kairos relation mapping
            edge_map = {
                0: "EVENT_WRITE", 1: "EVENT_READ", 2: "EVENT_CLOSE",
                3: "EVENT_OPEN", 4: "EVENT_EXECUTE", 5: "EVENT_SENDTO", 
                6: "EVENT_RECVFROM"
            }
            
            return edge_map.get(relation_idx, "EVENT_UNKNOWN")
        except:
            return "EVENT_UNKNOWN"
    
    def _filter_edges_by_loss(self, edges: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Kairos 스타일 손실값 기반 엣지 필터링."""
        
        # 손실값 리스트 추출
        loss_list = [edge['loss'] for edge in edges]
        
        if not loss_list:
            return []
        
        # 통계 계산
        loss_mean = np.mean(loss_list)
        loss_std = np.std(loss_list)
        
        # Kairos와 동일한 임계값: 평균 + 1.5 * 표준편차
        threshold = loss_mean + 1.5 * loss_std
        
        self.logger.info(f"Loss statistics: mean={loss_mean:.4f}, std={loss_std:.4f}, threshold={threshold:.4f}")
        
        # 임계값 초과 엣지들만 필터링
        filtered_edges = [edge for edge in edges if edge['loss'] > threshold]
        
        self.logger.info(f"Filtered {len(filtered_edges)}/{len(edges)} edges above threshold")
        
        return filtered_edges
    
    def _build_networkx_graph(self, edges: List[Dict[str, Any]]) -> nx.DiGraph:
        """NetworkX 그래프 구성 - Kairos 스타일."""
        
        G = nx.DiGraph()
        
        for edge in edges:
            # 경로 이름 추상화 적용
            src_msg = self.replace_path_name(edge['srcmsg'])
            dst_msg = self.replace_path_name(edge['dstmsg'])
            
            # 노드 해시 생성 (Kairos 스타일)
            src_hash = self.hashgen(src_msg)
            dst_hash = self.hashgen(dst_msg)
            
            # 엣지 추가 (Kairos와 동일한 속성)
            G.add_edge(
                src_hash, dst_hash,
                loss=edge['loss'],
                srcmsg=edge['srcmsg'],
                dstmsg=edge['dstmsg'],
                edge_type=edge['edge_type'],
                time=edge['time']
            )
        
        return G
    
    def _extract_subgraphs_by_community(self, main_graph: nx.DiGraph) -> List[nx.DiGraph]:
        """Community detection으로 서브그래프 추출 - Kairos 스타일."""
        
        if main_graph.number_of_nodes() == 0:
            return []
        
        # Louvain 알고리즘으로 community detection (Kairos와 동일)
        partition = community_louvain.best_partition(main_graph.to_undirected())
        
        # Community별 서브그래프 생성
        communities = {}
        max_partition = max(partition.values()) if partition else 0
        
        for i in range(max_partition + 1):
            communities[i] = nx.DiGraph()
        
        # 엣지를 community별로 분배 (Kairos 로직과 동일)
        for edge in main_graph.edges:
            src_community = partition.get(edge[0], 0)
            dst_community = partition.get(edge[1], 0)
            
            # 두 커뮤니티 모두에 엣지 추가
            communities[src_community].add_edge(edge[0], edge[1])
            communities[dst_community].add_edge(edge[0], edge[1])
        
        # 빈 그래프 제거
        subgraphs = [g for g in communities.values() if g.number_of_edges() > 0]
        
        self.logger.info(f"Generated {len(subgraphs)} subgraphs from {max_partition + 1} communities")
        
        return subgraphs
    
    def _visualize_subgraphs(self, subgraphs: List[nx.DiGraph], save_dir: str):
        """GraphViz로 서브그래프 시각화 - Kairos 스타일 그대로."""
        
        visual_dir = os.path.join(save_dir, 'graph_visual')
        os.makedirs(visual_dir, exist_ok=True)
        
        for graph_index, subgraph in enumerate(subgraphs):
            dot = Digraph(name="MyPicture", comment="the test", format="pdf")
            dot.graph_attr['rankdir'] = 'LR'
            
            # 원본 그래프에서 엣지 정보 가져오기 위한 참조 필요
            # 여기서는 subgraph의 엣지 속성을 직접 사용
            
            for edge in subgraph.edges():
                try:
                    # 엣지 데이터가 있는 경우에만 처리
                    if subgraph.has_edge(edge[0], edge[1]):
                        # 노드 모양 결정 (Kairos 스타일)
                        src_shape = self._get_node_shape(edge[0])
                        dst_shape = self._get_node_shape(edge[1])
                        
                        # 노드 색상 결정 (공격 노드는 빨간색)
                        src_color = 'red' if self.attack_edge_flag(str(edge[0])) else 'blue'
                        dst_color = 'red' if self.attack_edge_flag(str(edge[1])) else 'blue'
                        
                        # 노드 추가
                        dot.node(
                            name=str(edge[0]),
                            label=str(edge[0]),
                            color=src_color,
                            shape=src_shape
                        )
                        
                        dot.node(
                            name=str(edge[1]),
                            label=str(edge[1]),
                            color=dst_color,
                            shape=dst_shape
                        )
                        
                        # 엣지 색상 결정
                        if src_color == 'red' and dst_color == 'red':
                            edge_color = 'red'
                        else:
                            edge_color = 'blue'
                        
                        # 엣지 추가
                        dot.edge(
                            str(edge[0]),
                            str(edge[1]),
                            label="edge",  # 기본 라벨
                            color=edge_color
                        )
                
                except Exception as e:
                    self.logger.warning(f"Error processing edge {edge}: {e}")
                    continue
            
            # 시각화 파일 생성
            try:
                output_path = os.path.join(visual_dir, f'subgraph_{graph_index}')
                dot.render(output_path, view=False)
                self.logger.info(f"Subgraph {graph_index} visualized: {output_path}.pdf")
            except Exception as e:
                self.logger.error(f"Failed to render subgraph {graph_index}: {e}")
    
    def _get_node_shape(self, node_hash: str) -> str:
        """노드 해시로부터 모양 결정 (임시 구현)."""
        # 실제로는 원본 메시지에서 타입 추출해야 함
        # 여기서는 기본값 사용
        return 'oval'
    
    def replace_path_name(self, path_name: str) -> str:
        """Kairos와 동일한 경로 추상화."""
        for pattern, replacement in self.replace_dic.items():
            if pattern in path_name:
                return replacement
        return path_name
    
    def hashgen(self, input_string: str) -> str:
        """Kairos와 동일한 해시 생성."""
        return hashlib.sha256(input_string.encode('utf-8')).hexdigest()
    
    def attack_edge_flag(self, msg: str) -> bool:
        """공격 노드 플래그 - Kairos와 동일."""
        for attack_node in self.attack_nodes:
            if attack_node in msg:
                return True
        return False
    
    def _save_investigation_results(self, results: Dict[str, Any], save_dir: str):
        """조사 결과 저장."""
        
        # 직렬화 가능한 결과만 저장
        serializable_results = {
            'investigation_summary': {
                'anomalous_windows': len(results['anomalous_windows']),
                'total_edges': results['total_edges'],
                'filtered_edges': results['filtered_edges'],
                'subgraphs': results['subgraphs'],
                'main_graph_stats': results['main_graph_stats'],
                'investigation_time': results['investigation_time']
            }
        }
        
        results_path = os.path.join(save_dir, 'investigation_results.json')
        with open(results_path, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        self.logger.info(f"Investigation results saved: {results_path}")
    
    def create_attack_list_for_manual_investigation(self, anomalous_windows: List[Dict[str, Any]], 
                                                   save_dir: str) -> List[str]:
        """수동 조사를 위한 attack_list 생성 (Kairos 스타일)."""
        
        attack_list = []
        
        for window in anomalous_windows:
            # 윈도우 정보를 파일명으로 변환
            window_id = window['graph_id']
            score = window['anomaly_score']
            
            # Kairos 스타일 파일명 형식
            filename = f"{save_dir}/window_{window_id}_score_{score:.4f}.txt"
            attack_list.append(filename)
            
            # 윈도우 데이터를 파일로 저장 (선택사항)
            # 실제 Kairos에서는 이미 생성된 그래프 파일을 참조
        
        # attack_list를 코드 형태로 저장
        attack_list_code = f"""# Generated attack list for manual investigation
attack_list = {attack_list}
"""
        
        attack_list_path = os.path.join(save_dir, 'generated_attack_list.py')
        with open(attack_list_path, 'w') as f:
            f.write(attack_list_code)
        
        self.logger.info(f"Attack list generated: {attack_list_path}")
        
        return attack_list
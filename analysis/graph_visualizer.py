"""Graph visualization module for CrossGuard V2 - Kairos style GraphViz rendering."""

import os
import logging
from graphviz import Digraph
import networkx as nx
from typing import Dict, Any, Optional
import hashlib


class GraphVisualizer:
    """Kairos 스타일 그래프 시각화."""
    
    def __init__(self, node_metadata: Dict[int, Dict]):
        """
        Args:
            node_metadata: 노드 메타데이터
        """
        self.node_metadata = node_metadata
        self.logger = logging.getLogger(__name__)
        
        # CADETS E3 공격 노드들 (Kairos와 동일)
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
    
    def visualize_subgraph(self, graph: nx.DiGraph, output_path: str, 
                          metadata: Optional[Dict[str, Any]] = None):
        """서브그래프 시각화 - Kairos 스타일."""
        
        dot = Digraph(name="CrossGuardSubgraph", comment="Suspicious subgraph", format="pdf")
        dot.graph_attr['rankdir'] = 'LR'
        dot.graph_attr['dpi'] = '300'
        
        # 제목 추가
        if metadata:
            title = f"Suspicious Subgraph\\nNodes: {metadata.get('num_nodes', 'N/A')} | Edges: {metadata.get('num_edges', 'N/A')}"
            if 'window_info' in metadata:
                title += f"\\nAnomaly Score: {metadata['window_info'].get('avg_anomaly_score', 'N/A'):.4f}"
            dot.attr(label=title, labelloc='t', fontsize='16')
        
        # 노드와 엣지 추가
        for edge in graph.edges(data=True):
            src, dst, edge_data = edge
            
            # 소스 노드
            src_shape, src_msg = self._get_node_attributes(src, graph)
            src_color = 'red' if self._is_attack_node(src_msg) else 'blue'
            
            dot.node(
                name=str(src),
                label=self._create_node_label(src_msg),
                color=src_color,
                shape=src_shape,
                fontsize='10'
            )
            
            # 대상 노드  
            dst_shape, dst_msg = self._get_node_attributes(dst, graph)
            dst_color = 'red' if self._is_attack_node(dst_msg) else 'blue'
            
            dot.node(
                name=str(dst),
                label=self._create_node_label(dst_msg),
                color=dst_color,
                shape=dst_shape,
                fontsize='10'
            )
            
            # 엣지
            edge_color = 'red' if (src_color == 'red' and dst_color == 'red') else 'blue'
            edge_label = edge_data.get('edge_type', 'UNKNOWN')
            
            dot.edge(
                str(src),
                str(dst),
                label=edge_label,
                color=edge_color,
                fontsize='8'
            )
        
        # 렌더링
        try:
            dot.render(output_path, view=False)
            self.logger.info(f"Subgraph visualization saved: {output_path}.pdf")
        except Exception as e:
            self.logger.error(f"Failed to render subgraph: {e}")
    
    def _get_node_attributes(self, node_id, graph: nx.DiGraph) -> tuple:
        """노드 속성 가져오기."""
        
        # 그래프 노드 데이터에서 정보 추출
        node_data = graph.nodes.get(node_id, {})
        
        if 'srcmsg' in node_data:
            node_msg = node_data['srcmsg']
        elif 'dstmsg' in node_data:
            node_msg = node_data['dstmsg']
        else:
            node_msg = str(node_id)
        
        # 노드 타입에 따른 모양 결정 (Kairos 스타일)
        if "'subject':" in node_msg:
            shape = 'box'
        elif "'file':" in node_msg:
            shape = 'oval'
        elif "'netflow':" in node_msg:
            shape = 'diamond'
        else:
            shape = 'oval'  # 기본값
        
        return shape, node_msg
    
    def _create_node_label(self, node_msg: str) -> str:
        """노드 라벨 생성."""
        
        # 메시지에서 실제 내용 추출
        if "'" in node_msg and ':' in node_msg:
            try:
                # {'type': 'content'} 형식에서 content 추출
                content = node_msg.split("':")[-1].strip(" }'\"")
                
                # 긴 경로 축약
                if len(content) > 50:
                    content = "..." + content[-47:]
                
                return content
            except:
                pass
        
        # 긴 텍스트 축약
        if len(node_msg) > 50:
            return "..." + node_msg[-47:]
        
        return node_msg
    
    def _is_attack_node(self, node_msg: str) -> bool:
        """공격 노드 여부 확인 - Kairos와 동일한 로직."""
        
        for attack_node in self.attack_nodes:
            if attack_node in node_msg:
                return True
        return False
    
    def create_attack_path_visualization(self, attack_path: Dict[str, Any], 
                                       output_path: str):
        """공격 경로 시각화."""
        
        dot = Digraph(name="AttackPath", comment="Attack path visualization", format="pdf")
        dot.graph_attr['rankdir'] = 'TB'
        dot.graph_attr['dpi'] = '300'
        
        # 제목
        path_length = attack_path.get('path_length', 0)
        source = attack_path.get('source', 'Unknown')
        target = attack_path.get('target', 'Unknown')
        
        dot.attr(
            label=f"Attack Path\\nLength: {path_length} | {source} → {target}",
            labelloc='t',
            fontsize='16'
        )
        
        # 경로 노드들 연결
        path_nodes = attack_path.get('path', [])
        
        for i, node in enumerate(path_nodes):
            # 노드 속성
            if i == 0:
                color = 'green'  # 시작점
                shape = 'box'
            elif i == len(path_nodes) - 1:
                color = 'red'    # 끝점
                shape = 'box'
            else:
                color = 'blue'   # 중간점
                shape = 'oval'
            
            dot.node(
                name=str(node),
                label=f"Node {node}",
                color=color,
                shape=shape
            )
            
            # 엣지 (다음 노드와 연결)
            if i < len(path_nodes) - 1:
                dot.edge(str(node), str(path_nodes[i + 1]), color='black')
        
        # 렌더링
        try:
            dot.render(output_path, view=False)
            self.logger.info(f"Attack path visualization saved: {output_path}.pdf")
        except Exception as e:
            self.logger.error(f"Failed to render attack path: {e}")
    
    def create_overview_visualization(self, investigation_results: Dict[str, Any],
                                    output_path: str):
        """조사 결과 오버뷰 시각화."""
        
        dot = Digraph(name="InvestigationOverview", comment="Investigation overview", format="pdf")
        dot.graph_attr['rankdir'] = 'TB'
        dot.graph_attr['dpi'] = '300'
        
        # 요약 정보
        summary = investigation_results.get('investigation_summary', {})
        
        title = f"CrossGuard V2 Investigation Overview\\n"
        title += f"Anomalous Windows: {summary.get('anomalous_graphs', 0)}\\n"
        title += f"Subgraphs: {summary.get('extracted_subgraphs', 0)}\\n" 
        title += f"Attack Paths: {summary.get('attack_paths_found', 0)}"
        
        dot.attr(label=title, labelloc='t', fontsize='16')
        
        # 통계 노드 생성
        anomalous_count = summary.get('anomalous_graphs', 0)
        normal_count = summary.get('total_graphs', 0) - anomalous_count
        
        if anomalous_count > 0:
            dot.node('anomalous', f'Anomalous\\nWindows\\n{anomalous_count}', 
                    color='red', shape='box', style='filled', fillcolor='lightcoral')
        
        if normal_count > 0:
            dot.node('normal', f'Normal\\nWindows\\n{normal_count}',
                    color='green', shape='box', style='filled', fillcolor='lightgreen')
        
        subgraph_count = summary.get('extracted_subgraphs', 0)
        if subgraph_count > 0:
            dot.node('subgraphs', f'Extracted\\nSubgraphs\\n{subgraph_count}',
                    color='blue', shape='diamond', style='filled', fillcolor='lightblue')
            
            if anomalous_count > 0:
                dot.edge('anomalous', 'subgraphs', label='extraction')
        
        # 렌더링
        try:
            dot.render(output_path, view=False)
            self.logger.info(f"Overview visualization saved: {output_path}.pdf")
        except Exception as e:
            self.logger.error(f"Failed to render overview: {e}")
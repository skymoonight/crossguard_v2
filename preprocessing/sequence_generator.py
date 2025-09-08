"""Sequence generation from CADETS temporal graphs for CrossGuard V2."""

import torch
from torch_geometric.data import TemporalData
from typing import List, Dict, Any, Tuple, Optional
import logging
from collections import defaultdict
import numpy as np


class SequenceGenerator:
    """Generate semantic sequences from CADETS temporal graphs for transformer input."""
    
    def __init__(self, security_extractor, config):
        """Initialize sequence generator.
        
        Args:
            security_extractor: CADETSSecurityFeatureExtractor instance
            config: Configuration with vocabulary and sequence settings
        """
        self.security_extractor = security_extractor
        self.config = config
        
        # Build vocabulary based on actual CADETS patterns
        self.vocab = self._build_cadets_vocabulary()
        self.token_to_id = {token: idx for idx, token in enumerate(self.vocab)}
        self.id_to_token = {idx: token for token, idx in self.token_to_id.items()}
        
        # Special tokens
        self.pad_token = "[PAD]"
        self.unk_token = "[UNK]"
        self.cls_token = "[CLS]"
        self.sep_token = "[SEP]"
        
        # Sequence configuration
        self.max_seq_length = config.seq_max_length
        
        logging.info(f"SequenceGenerator initialized with vocabulary size: {len(self.vocab)}")
    
    def _build_cadets_vocabulary(self) -> List[str]:
        """Build vocabulary based on actual CADETS E3 data patterns."""
        vocab = []
        
        # Special tokens
        vocab.extend(["[PAD]", "[UNK]", "[CLS]", "[SEP]"])
        
        # Event types (from actual CADETS data frequency analysis)
        event_types = [
            "EVENT_READ", "EVENT_CLOSE", "EVENT_FCNTL", "EVENT_MMAP", "EVENT_OPEN",
            "EVENT_LSEEK", "EVENT_MODIFY_PROCESS", "EVENT_CREATE_OBJECT", "EVENT_WRITE",
            "EVENT_FORK", "EVENT_EXIT", "EVENT_EXECUTE", "EVENT_CHANGE_PRINCIPAL",
            "EVENT_CONNECT", "EVENT_RECVFROM", "EVENT_SENDTO", "EVENT_ACCEPT",
            "EVENT_UNLINK", "EVENT_MODIFY_FILE_ATTRIBUTES", "EVENT_RENAME", "EVENT_LOGIN",
            "EVENT_MPROTECT", "EVENT_RECVMSG", "EVENT_LINK", "EVENT_TRUNCATE",
            "EVENT_SENDMSG", "EVENT_FLOWS_TO", "EVENT_SIGNAL", "EVENT_OTHER"
        ]
        vocab.extend(event_types)
        
        # Node types
        node_types = ["subject", "file", "netflow"]
        vocab.extend(node_types)
        
        # Direction indicators
        vocab.extend(["→", "↔"])
        
        # Common programs (from actual CADETS frequency analysis)
        common_programs = [
            "lsof", "python2.7", "find", "vmstat", "pkg", "top", "sleep", "bash",
            "imapd", "sh", "date", "sshd", "head", "local", "cron", "master",
            "mv", "wget", "pickup", "xz", "cat", "ps", "netstat", "grep",
            "awk", "sed", "tail", "cp", "rm", "chmod", "chown", "sudo", "su"
        ]
        vocab.extend([f"EXEC:{prog}" for prog in common_programs])
        
        # File path components (from actual CADETS paths)
        path_components = [
            "bin", "usr", "etc", "var", "home", "root", "lib", "tmp", "dev",
            "proc", "sys", "sbin", "local", "spool", "log", "run", "mail",
            "postfix", "ssh", "cron", "passwd", "shadow", "hosts", "libmap.conf"
        ]
        vocab.extend([f"PATH:{comp}" for comp in path_components])
        
        # Network components
        network_components = [
            "10.0", "192.168", "127.0", "172.16", "external",
            "port_22", "port_80", "port_443", "port_53", "port_25",
            "suspicious_port", "internal", "outbound", "inbound"
        ]
        vocab.extend([f"NET:{comp}" for comp in network_components])
        
        # Security features (based on actual analysis)
        security_features = [
            "privilege_escalation", "system_file_access", "external_connection",
            "data_exfiltration", "persistence_creation", "kernel_access",
            "unusual_time", "rapid_access", "process_injection", "defense_evasion",
            "suspicious_exec", "file_perm_change", "service_abuse", "python_anomaly",
            "event_anomaly"
        ]
        vocab.extend([f"SEC:{feat}" for feat in security_features])
        
        # Temporal structure tokens for daily and window processing
        temporal_tokens = [
            "[DAY_START]", "[DAY_END]", "[HOUR_START]", "[HOUR_END]", "[HOUR_EMPTY]",
            "[WINDOW_START]", "[WINDOW_END]", "[TRUNCATED]"
        ]
        vocab.extend(temporal_tokens)
        
        # Time indicators
        time_indicators = [
            "morning", "afternoon", "evening", "night", "weekend", "weekday",
            "business_hours", "off_hours", "rapid", "burst", "slow"
        ]
        vocab.extend([f"TIME:{time}" for time in time_indicators])
        
        # FreeBSD/CADETS specific
        freebsd_specific = [
            "freebsd", "jail", "kqueue", "dtrace", "aue_", "socket", "mmap",
            "signal", "fcntl", "lseek", "truncate", "unlink", "rename"
        ]
        vocab.extend([f"BSD:{item}" for item in freebsd_specific])
        
        # 동적 토큰 패턴들 (시퀀스 생성에서 사용)
        dynamic_patterns = []
        
        # Event count patterns: [EVENT_READ_1] ~ [EVENT_READ_99]
        for event_type in ["EVENT_READ", "EVENT_WRITE", "EVENT_EXECUTE", "EVENT_OPEN", "EVENT_CLOSE", 
                          "EVENT_SENDTO", "EVENT_RECVFROM", "EVENT_OTHER"]:
            for count in [1, 2, 3, 4, 5, 10, 20, 50, 99]:
                dynamic_patterns.append(f"[{event_type}_{count}]")
        
        # Subject/File/Network patterns
        for i in range(100):  # [SUBJ_process_0] ~ [SUBJ_process_99]
            dynamic_patterns.append(f"[SUBJ_process_{i}]")
            dynamic_patterns.append(f"[FILE__path_file_{i}]") 
            dynamic_patterns.append(f"[NET_10.0.0.{i}_80]")
        
        # Activity level tokens
        dynamic_patterns.extend(["[HIGH_ACTIVITY]", "[MEDIUM_ACTIVITY]", "[LOW_ACTIVITY]"])
        
        # Event flow patterns
        for src in ["subject", "file", "netflow"]:
            for dst in ["subject", "file", "netflow"]:
                for event in ["READ", "WRITE", "EXECUTE"]:
                    dynamic_patterns.append(f"[EVENT_{event}_{src}_{dst}]")
        
        vocab.extend(dynamic_patterns)
        
        return vocab
    
    def graph_to_sequence(self, temporal_graph: TemporalData, 
                         node_metadata: Dict[int, Dict]) -> List[str]:
        """Convert temporal graph to semantic token sequence.
        
        Args:
            temporal_graph: PyTorch Geometric TemporalData
            node_metadata: Node ID to metadata mapping (from Kairos)
            
        Returns:
            List of semantic tokens representing the temporal sequence
        """
        # Extract events and sort by timestamp
        events = []
        for i in range(len(temporal_graph.src)):
            events.append({
                'src': temporal_graph.src[i].item(),
                'dst': temporal_graph.dst[i].item(),
                'timestamp': temporal_graph.t[i].item(),
                'message': temporal_graph.msg[i] if hasattr(temporal_graph, 'msg') else None
            })
        
        # Sort by timestamp
        events.sort(key=lambda x: x['timestamp'])
        
        # Determine if this is a daily graph (large number of events) or window graph
        is_daily_graph = len(events) > 10000  # Threshold for daily vs window
        
        if is_daily_graph:
            # Process as daily graph with compression
            sequence_tokens = self._process_daily_events(events, node_metadata)
        else:
            # Process as 15-minute window
            sequence_tokens = self._process_window_events(events, node_metadata)
        
        return sequence_tokens
    
    def _process_daily_events(self, events: List[Dict], node_metadata: Dict[int, Dict]) -> List[str]:
        """Process events from daily graph with hierarchical compression."""
        # Group events by hour
        hourly_events = defaultdict(list)
        for event in events:
            hour = event['timestamp'] // (60 * 60 * 1000000000)  # Convert ns to hour
            hourly_events[hour].append(event)
        
        # Generate compressed daily sequence
        daily_tokens = ["[DAY_START]"]
        
        for hour in sorted(hourly_events.keys()):
            hour_summary = self._summarize_hourly_events(hourly_events[hour], node_metadata)
            daily_tokens.extend(hour_summary)
        
        daily_tokens.append("[DAY_END]")
        
        # Truncate if too long
        max_daily_length = getattr(self.config, 'daily_seq_max_length', 2048)
        if len(daily_tokens) > max_daily_length:
            daily_tokens = daily_tokens[:max_daily_length-1] + ["[TRUNCATED]"]
        
        return daily_tokens
    
    def _process_window_events(self, events: List[Dict], node_metadata: Dict[int, Dict]) -> List[str]:
        """Process events from 15-minute window."""
        sequence_tokens = ["[WINDOW_START]"]
        
        for event in events[:500]:  # Limit events per window
            tokens = self._event_to_tokens(event, node_metadata)
            sequence_tokens.extend(tokens)
        
        sequence_tokens.append("[WINDOW_END]")
        
        # Truncate if needed
        if len(sequence_tokens) > self.max_seq_length - 2:
            sequence_tokens = sequence_tokens[:self.max_seq_length - 2] + ["[TRUNCATED]"]
        
        return sequence_tokens
    
    def _summarize_hourly_events(self, events: List[Dict], node_metadata: Dict[int, Dict]) -> List[str]:
        """Generate detailed tokens from hourly events for better Transformer learning."""
        if not events:
            return ["[HOUR_EMPTY]"]
        
        # Count event types, subjects, and files
        event_counts = defaultdict(int)
        subject_activities = defaultdict(int)
        file_operations = defaultdict(int)
        network_activities = defaultdict(int)
        
        # Collect individual events for detailed tokenization
        detailed_events = []
        
        for event in events:
            # Get event type from message vector or infer
            event_type = self._infer_event_type(event.get('message'))
            if event_type:
                event_counts[event_type] += 1
            
            # Track subject and file activities
            src_node = node_metadata.get(event['src'], {})
            dst_node = node_metadata.get(event['dst'], {})
            
            if 'subject' in src_node:
                subj_name = self._get_node_properties(src_node)[:30]
                subject_activities[subj_name] += 1
                
            if 'file' in dst_node:
                file_name = self._get_node_properties(dst_node)[:30]
                file_operations[file_name] += 1
                
            if 'netflow' in dst_node:
                net_info = self._get_node_properties(dst_node)[:30]
                network_activities[net_info] += 1
            
            # Store event details for individual token generation
            detailed_events.append({
                'type': event_type,
                'src_type': self._get_node_type(src_node),
                'dst_type': self._get_node_type(dst_node),
                'src_info': self._get_node_properties(src_node)[:20] if src_node else '',
                'dst_info': self._get_node_properties(dst_node)[:20] if dst_node else '',
                'timestamp': event['timestamp']
            })
        
        # Generate detailed summary tokens
        summary = ["[HOUR_START]"]
        
        # 1. Event type distribution (expanded from 3 to 8 types)
        for event_type, count in sorted(event_counts.items(), key=lambda x: x[1], reverse=True)[:8]:
            if count > 0:
                summary.append(f"[{event_type}_{min(count, 99)}]")
        
        # 2. Top subjects (expanded from 2 to 5)
        for subject, count in sorted(subject_activities.items(), key=lambda x: x[1], reverse=True)[:5]:
            if count > 1:  # Only include active subjects
                clean_subject = subject.replace(' ', '_').replace('/', '_')[:20]
                summary.append(f"[SUBJ_{clean_subject}]")
        
        # 3. Top files (expanded from 2 to 5)
        for file_path, count in sorted(file_operations.items(), key=lambda x: x[1], reverse=True)[:5]:
            if count > 1:  # Only include frequently accessed files
                clean_path = file_path.replace(' ', '_').replace('/', '_')[:20]
                summary.append(f"[FILE_{clean_path}]")
        
        # 4. Network activities (new addition)
        for net_info, count in sorted(network_activities.items(), key=lambda x: x[1], reverse=True)[:3]:
            if count > 0:
                clean_net = net_info.replace(' ', '_').replace(':', '_')[:20]
                summary.append(f"[NET_{clean_net}]")
        
        # 5. Individual event patterns (new addition for richer sequences)
        # Sample some individual events to provide fine-grained patterns
        if len(detailed_events) > 10:
            # Sample events at different time points
            sample_indices = [0, len(detailed_events)//4, len(detailed_events)//2, 
                            3*len(detailed_events)//4, len(detailed_events)-1]
            
            for i in sample_indices:
                if i < len(detailed_events):
                    event = detailed_events[i]
                    if event['type'] and event['src_type'] and event['dst_type']:
                        # Create individual event token
                        event_token = f"[{event['type']}_{event['src_type']}_{event['dst_type']}]"
                        summary.append(event_token)
        
        # 6. Temporal patterns (new addition)
        if len(events) > 100:
            summary.append("[HIGH_ACTIVITY]")
        elif len(events) > 50:
            summary.append("[MEDIUM_ACTIVITY]")
        else:
            summary.append("[LOW_ACTIVITY]")
        
        summary.append("[HOUR_END]")
        
        # Ensure we have a reasonable number of tokens (target: 20-50 per hour)
        return summary

    def generate_augmented_sequences_from_graph(self, graph, node_metadata: Dict[int, Dict]) -> List[List[str]]:
        """Generate multiple sequences from a subgraph using DFS/BFS augmentation."""
        if not hasattr(graph, 'src') or len(graph.src) == 0:
            return [["[EMPTY_GRAPH]"]]
        
        # Convert graph to adjacency structure
        adj_list = defaultdict(list)
        edge_data = {}
        
        for i in range(len(graph.src)):
            src = graph.src[i].item()
            dst = graph.dst[i].item()
            timestamp = graph.t[i].item() if hasattr(graph, 't') else 0
            
            adj_list[src].append(dst)
            edge_data[(src, dst)] = {
                'timestamp': timestamp,
                'message': graph.msg[i] if hasattr(graph, 'msg') else None
            }
        
        # Find important starting nodes (high degree nodes)
        node_degrees = defaultdict(int)
        for src in adj_list:
            node_degrees[src] += len(adj_list[src])
            for dst in adj_list[src]:
                node_degrees[dst] += 1
        
        # Select top nodes as starting points
        start_nodes = sorted(node_degrees.keys(), key=lambda x: node_degrees[x], reverse=True)[:3]
        
        sequences = []
        
        # Generate DFS and BFS sequences from each starting node
        for start_node in start_nodes:
            # DFS sequence
            dfs_sequence = self._generate_dfs_sequence(start_node, adj_list, edge_data, node_metadata)
            if dfs_sequence:
                sequences.append(dfs_sequence)
            
            # BFS sequence  
            bfs_sequence = self._generate_bfs_sequence(start_node, adj_list, edge_data, node_metadata)
            if bfs_sequence:
                sequences.append(bfs_sequence)
        
        return sequences if sequences else [["[EMPTY_TRAVERSAL]"]]
    
    def _generate_dfs_sequence(self, start_node: int, adj_list: Dict, edge_data: Dict, 
                              node_metadata: Dict[int, Dict], max_length: int = 200) -> List[str]:
        """Generate sequence using Depth-First Search."""
        sequence = ["[DFS_START]"]
        visited = set()
        stack = [start_node]
        
        while stack and len(sequence) < max_length:
            node = stack.pop()
            if node in visited:
                continue
                
            visited.add(node)
            
            # Add node token
            node_token = self._node_to_token(node, node_metadata)
            sequence.append(node_token)
            
            # Add outgoing edges (in reverse order for DFS)
            neighbors = list(adj_list.get(node, []))
            neighbors.reverse()
            
            for neighbor in neighbors:
                if neighbor not in visited:
                    # Add edge token
                    edge_token = self._edge_to_token(node, neighbor, edge_data, node_metadata)
                    sequence.append(edge_token)
                    stack.append(neighbor)
        
        sequence.append("[DFS_END]")
        return sequence[:self.max_seq_length]
    
    def _generate_bfs_sequence(self, start_node: int, adj_list: Dict, edge_data: Dict,
                              node_metadata: Dict[int, Dict], max_length: int = 200) -> List[str]:
        """Generate sequence using Breadth-First Search."""
        from collections import deque
        
        sequence = ["[BFS_START]"]
        visited = set()
        queue = deque([start_node])
        
        while queue and len(sequence) < max_length:
            node = queue.popleft()
            if node in visited:
                continue
                
            visited.add(node)
            
            # Add node token
            node_token = self._node_to_token(node, node_metadata)
            sequence.append(node_token)
            
            # Add outgoing edges (in order for BFS)
            for neighbor in adj_list.get(node, []):
                if neighbor not in visited:
                    # Add edge token
                    edge_token = self._edge_to_token(node, neighbor, edge_data, node_metadata)
                    sequence.append(edge_token)
                    queue.append(neighbor)
        
        sequence.append("[BFS_END]")
        return sequence[:self.max_seq_length]
    
    def _node_to_token(self, node_id: int, node_metadata: Dict[int, Dict]) -> str:
        """Convert node to token representation."""
        if node_id not in node_metadata:
            return f"[NODE_{node_id}]"
        
        node_data = node_metadata[node_id]
        node_props = self._get_node_properties(node_data)
        return f"[NODE_{node_props[:30]}]"
    
    def _edge_to_token(self, src: int, dst: int, edge_data: Dict, node_metadata: Dict[int, Dict]) -> str:
        """Convert edge to token representation."""
        edge_info = edge_data.get((src, dst), {})
        timestamp = edge_info.get('timestamp', 0)
        
        # Simple edge representation
        src_type = self._get_node_type_from_metadata(src, node_metadata)
        dst_type = self._get_node_type_from_metadata(dst, node_metadata)
        
        return f"[EDGE_{src_type}_TO_{dst_type}]"
    
    def _get_node_type_from_metadata(self, node_id: int, node_metadata: Dict[int, Dict]) -> str:
        """Get node type from metadata."""
        if node_id not in node_metadata:
            return "UNK"
        
        node_data = node_metadata[node_id]
        if 'subject' in node_data:
            return "PROC"
        elif 'file' in node_data:
            return "FILE"
        elif 'netflow' in node_data:
            return "NET"
        else:
            return "UNK"
        
    def _get_original_sequence_tokens(self, events: List[Dict], node_metadata: Dict[int, Dict]) -> List[str]:
        """Original sequence generation for compatibility."""
        sequence_tokens = []
        for event in events:
            tokens = self._event_to_tokens(event, node_metadata)
            sequence_tokens.extend(tokens)
        
        # Truncate if too long
        if len(sequence_tokens) > self.max_seq_length - 2:
            sequence_tokens = sequence_tokens[:self.max_seq_length - 2]
        
        # Add special tokens
        final_sequence = [self.cls_token] + sequence_tokens + [self.sep_token]
        
        return final_sequence
    
    def _event_to_tokens(self, event: Dict, node_metadata: Dict[int, Dict]) -> List[str]:
        """Convert single event to semantic tokens.
        
        Args:
            event: Event dictionary with src, dst, timestamp, message
            node_metadata: Node metadata from Kairos preprocessing
            
        Returns:
            List of tokens representing this event
        """
        tokens = []
        
        # Get node information
        src_info = node_metadata.get(event['src'], {})
        dst_info = node_metadata.get(event['dst'], {})
        
        # Extract node types and properties
        src_type = self._get_node_type(src_info)
        dst_type = self._get_node_type(dst_info)
        src_props = self._get_node_properties(src_info)
        dst_props = self._get_node_properties(dst_info)
        
        # Infer event type from message vector (Kairos style)
        event_type = self._infer_event_type(event.get('message'))
        
        # Basic structure token
        if event_type:
            tokens.append(event_type)
        
        # Node type flow
        tokens.append(f"{src_type}→{dst_type}")
        
        # Add program information if available
        if src_type == "subject":
            program = self._extract_program(src_props)
            if program:
                tokens.append(f"EXEC:{program}")
        
        # Add path information if available
        if dst_type == "file":
            path_tokens = self._extract_path_tokens(dst_props)
            tokens.extend(path_tokens)
        elif dst_type == "netflow":
            net_tokens = self._extract_network_tokens(dst_props)
            tokens.extend(net_tokens)
        
        # Add security features
        security_features = self._analyze_security_features(
            src_type, src_props, dst_type, dst_props, event_type, event['timestamp']
        )
        tokens.extend(security_features)
        
        # Add temporal features
        time_features = self._analyze_temporal_features(event['timestamp'])
        tokens.extend(time_features)
        
        return tokens
    
    def _get_node_type(self, node_info: Dict) -> str:
        """Extract node type from Kairos node info."""
        # Kairos stores node info as {node_type: properties}
        if 'subject' in node_info:
            return 'subject'
        elif 'file' in node_info:
            return 'file'
        elif 'netflow' in node_info:
            return 'netflow'
        else:
            return 'unknown'
    
    def _get_node_properties(self, node_info: Dict) -> str:
        """Extract node properties from Kairos node info."""
        for node_type, properties in node_info.items():
            return properties
        return ""
    
    def _infer_event_type(self, message_vector: Optional[torch.Tensor]) -> Optional[str]:
        """Infer event type from Kairos message vector."""
        if message_vector is None:
            return None
        
        # Kairos message format: [src_features(16) + relation_onehot(7) + dst_features(16)]
        # Extract relation one-hot (positions 16-22)
        try:
            relation_part = message_vector[16:23]
            relation_idx = torch.argmax(relation_part).item()
            
            # Map to actual CADETS event types (based on Kairos config)
            event_map = {
                0: "EVENT_WRITE", 1: "EVENT_READ", 2: "EVENT_CLOSE",
                3: "EVENT_OPEN", 4: "EVENT_EXECUTE", 5: "EVENT_SENDTO",
                6: "EVENT_RECVFROM"
            }
            
            return event_map.get(relation_idx, "EVENT_UNKNOWN")
        except:
            return None
    
    def _extract_program(self, properties: str) -> Optional[str]:
        """Extract program name from subject properties."""
        # Common programs from CADETS analysis
        common_programs = [
            "lsof", "python2.7", "find", "vmstat", "pkg", "top", "bash",
            "imapd", "sh", "sshd", "cron", "master", "pickup"
        ]
        
        for program in common_programs:
            if program in properties:
                return program
        
        # Extract from path
        if '/' in properties:
            program = properties.split('/')[-1]
            return program if program else None
        
        return properties if properties else None
    
    def _extract_path_tokens(self, file_path: str) -> List[str]:
        """Extract semantic path tokens from file path."""
        tokens = []
        
        if not file_path or file_path == '<unknown>':
            return tokens
        
        # System directories
        if file_path.startswith('/bin/'):
            tokens.append("PATH:bin")
        elif file_path.startswith('/usr/bin/'):
            tokens.append("PATH:usr")
            tokens.append("PATH:bin")
        elif file_path.startswith('/etc/'):
            tokens.append("PATH:etc")
        elif file_path.startswith('/var/'):
            tokens.append("PATH:var")
        elif file_path.startswith('/home/') or file_path.startswith('/usr/home/'):
            tokens.append("PATH:home")
        elif file_path.startswith('/root/'):
            tokens.append("PATH:root")
        
        # Specific files
        if 'passwd' in file_path:
            tokens.append("PATH:passwd")
        elif 'shadow' in file_path:
            tokens.append("PATH:shadow")
        elif 'hosts' in file_path:
            tokens.append("PATH:hosts")
        elif 'libmap.conf' in file_path:
            tokens.append("PATH:libmap.conf")
        elif '.cshrc' in file_path or '.profile' in file_path:
            tokens.append("PATH:shell_config")
        
        return tokens
    
    def _extract_network_tokens(self, net_properties: str) -> List[str]:
        """Extract network semantic tokens."""
        tokens = []
        
        if ':' in net_properties:
            ip, port = net_properties.split(':', 1)
            
            # IP classification
            if ip.startswith('10.0.'):
                tokens.append("NET:10.0")
            elif ip.startswith('192.168.'):
                tokens.append("NET:192.168")
            elif ip.startswith('127.0.'):
                tokens.append("NET:127.0")
            else:
                tokens.append("NET:external")
            
            # Port classification
            try:
                port_num = int(port)
                if port_num == 22:
                    tokens.append("NET:port_22")
                elif port_num == 80:
                    tokens.append("NET:port_80")
                elif port_num == 443:
                    tokens.append("NET:port_443")
                elif port_num == 53:
                    tokens.append("NET:port_53")
                elif port_num in [4444, 5555, 6666, 7777, 8888, 9999]:
                    tokens.append("NET:suspicious_port")
            except:
                pass
        
        return tokens
    
    def _analyze_security_features(self, src_type: str, src_props: str, 
                                  dst_type: str, dst_props: str, 
                                  event_type: str, timestamp: int) -> List[str]:
        """Analyze security features and return active feature tokens."""
        tokens = []
        
        # Create mock event data for security extractor
        event_data = {
            'type': event_type,
            'timestampNanos': timestamp,
            'predicateObjectPath': {'string': dst_props} if dst_type == 'file' else None,
            'properties': {
                'map': {
                    'exec': src_props if src_type == 'subject' else '',
                    'ppid': '1',  # Default
                    'fd': '0'     # Default
                }
            }
        }
        
        try:
            security_features = self.security_extractor.extract_features(event_data)
            
            # Add tokens for active security features (threshold > 0.5)
            for feature_name, score in security_features.items():
                if score > 0.5:
                    # Map feature names to vocabulary tokens
                    feature_token = f"SEC:{feature_name.replace('_', '_')}"
                    if feature_token in self.token_to_id:
                        tokens.append(feature_token)
        except:
            pass
        
        return tokens
    
    def _analyze_temporal_features(self, timestamp: int) -> List[str]:
        """Analyze temporal features of the event."""
        tokens = []
        
        try:
            from datetime import datetime
            import pytz
            
            # Convert to datetime
            dt = datetime.fromtimestamp(timestamp / 1000000000, tz=pytz.timezone('US/Eastern'))
            hour = dt.hour
            
            # Time of day
            if 6 <= hour < 12:
                tokens.append("TIME:morning")
            elif 12 <= hour < 18:
                tokens.append("TIME:afternoon")
            elif 18 <= hour < 22:
                tokens.append("TIME:evening")
            else:
                tokens.append("TIME:night")
                tokens.append("TIME:off_hours")
            
            # Business hours
            if 9 <= hour <= 17 and dt.weekday() < 5:
                tokens.append("TIME:business_hours")
            else:
                tokens.append("TIME:off_hours")
            
            # Weekend
            if dt.weekday() >= 5:
                tokens.append("TIME:weekend")
            else:
                tokens.append("TIME:weekday")
                
        except:
            pass
        
        return tokens
    
    def tokenize_sequence(self, sequence_tokens: List[str]) -> List[str]:
        """Convert token sequence to string tokens (no padding, no integer conversion).
        
        동적 패딩을 위해 실제 토큰만 반환하고 패딩은 모델에서 처리.
        """
        # 실제 토큰만 반환 (패딩 제거, 최대 길이로만 자름)
        return sequence_tokens[:self.max_seq_length]
    
    def process_temporal_graph(self, temporal_graph: TemporalData, 
                              node_metadata: Dict[int, Dict]) -> Dict[str, Any]:
        """Process temporal graph into sequence format.
        
        Args:
            temporal_graph: PyTorch Geometric TemporalData
            node_metadata: Node metadata from Kairos
            
        Returns:
            Dictionary with sequence tokens and IDs
        """
        # Generate semantic sequence
        sequence_tokens = self.graph_to_sequence(temporal_graph, node_metadata)
        
        # Convert to token IDs
        token_ids = self.tokenize_sequence(sequence_tokens)
        
        # Create attention mask
        attention_mask = [1 if token_id != self.token_to_id[self.pad_token] else 0 
                         for token_id in token_ids]
        
        return {
            'sequence_tokens': sequence_tokens,
            'input_ids': torch.tensor(token_ids, dtype=torch.long),
            'attention_mask': torch.tensor(attention_mask, dtype=torch.long),
            'sequence_length': len([t for t in sequence_tokens if t != self.pad_token])
        }
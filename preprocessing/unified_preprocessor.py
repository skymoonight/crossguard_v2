"""Unified preprocessing pipeline for CrossGuard V2 combining graph and sequence generation."""

import os
import logging
import pickle
import json
from typing import Dict, List, Any, Tuple, Optional
import torch
from torch_geometric.data import TemporalData
from datetime import datetime
from .kairos_adapter import KairosStylePreprocessor
from .security_features import CADETSSecurityFeatureExtractor
from .sequence_generator import SequenceGenerator


class UnifiedPreprocessor:
    """Unified preprocessing pipeline that generates both graph and sequence data for CrossGuard V2."""
    
    def __init__(self, data_config):
        """Initialize unified preprocessor.
        
        Args:
            data_config: DataConfig instance with all configuration settings
        """
        self.config = data_config
        
        # Initialize components
        self.kairos_preprocessor = KairosStylePreprocessor(data_config)
        self.security_extractor = CADETSSecurityFeatureExtractor(data_config)
        self.sequence_generator = SequenceGenerator(self.security_extractor, data_config)
        
        # Paths for saving processed data
        self.processed_data_path = data_config.processed_data_path
        self.graph_data_path = data_config.graph_data_path
        
        # Ensure directories exist (처리된 데이터 경로의 부모 디렉토리 생성)
        os.makedirs(os.path.dirname(self.processed_data_path), exist_ok=True)
        os.makedirs(self.graph_data_path, exist_ok=True)
        
        # Checkpoint paths
        self.checkpoint_dir = os.path.join(os.path.dirname(self.processed_data_path), 'checkpoints')
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.checkpoint_file = os.path.join(self.checkpoint_dir, 'preprocessing_checkpoint.json')
        
        logging.info("UnifiedPreprocessor initialized successfully")
    
    def preprocess_all(self, force_rebuild: bool = False, resume: bool = True) -> Dict[str, Any]:
        """Run complete preprocessing pipeline with checkpoint support.
        
        Args:
            force_rebuild: If True, rebuild all data even if cache exists
            resume: If True, resume from checkpoint if available
            
        Returns:
            Dictionary containing all preprocessed data
        """
        logging.info("Starting unified preprocessing pipeline")
        
        # Check for checkpoint first (resume takes priority over cache)
        checkpoint = None
        if resume and os.path.exists(self.checkpoint_file):
            checkpoint = self._load_checkpoint()
            logging.info(f"Resuming from checkpoint: Step {checkpoint['step']}, Graph {checkpoint.get('current_graph', 0)}")
        
        # Check if cached data exists (only if not resuming from checkpoint)
        cache_path = os.path.join(self.processed_data_path, "crossguard_v2_cache.pkl")
        if not force_rebuild and checkpoint is None and os.path.exists(cache_path):
            logging.info("Loading cached preprocessed data")
            return self._load_cached_data(cache_path)
        
        # Step 1: Kairos-style graph preprocessing
        if checkpoint is None or checkpoint['step'] < 1:
            logging.info("Step 1: Running Kairos-style graph preprocessing")
            temporal_graphs = self.kairos_preprocessor.process_all_data()
            
            if not temporal_graphs:
                raise ValueError("No temporal graphs generated from Kairos preprocessing")
            
            # Save temporal graphs and checkpoint
            self._save_temporal_graphs(temporal_graphs)
            self._save_checkpoint({'step': 1, 'temporal_graphs': len(temporal_graphs)})
        else:
            logging.info("Step 1: Loading temporal graphs from previous run")
            temporal_graphs = self._load_temporal_graphs_from_disk()
        
        # Step 2: Get node metadata for sequence generation
        if checkpoint is None or checkpoint['step'] < 2:
            logging.info("Step 2: Extracting node metadata for sequence generation")
            node_metadata = self._extract_node_metadata()
            
            # Save node metadata to disk (checkpoint)
            self._save_node_metadata(node_metadata)
            
            # Also save in node_features.pkl format for compatibility
            self._save_node_features_pkl(node_metadata)
            
            self._save_checkpoint({'step': 2, 'temporal_graphs': len(temporal_graphs)})
        else:
            logging.info("Step 2: Loading node metadata from checkpoint")
            node_metadata = self._load_node_metadata()
        
        # Step 3: Generate sequences from temporal graphs
        if checkpoint is None or checkpoint['step'] < 3:
            logging.info("Step 3: Generating sequences from temporal graphs")
            start_idx = checkpoint.get('current_graph', 0) if checkpoint and checkpoint['step'] == 2.5 else 0
            sequence_data = self._generate_sequences_from_graphs_with_checkpoint(temporal_graphs, node_metadata, start_idx)
            
            # Save checkpoint
            self._save_checkpoint({'step': 3, 'temporal_graphs': len(temporal_graphs)})
        else:
            logging.info("Step 3: Loading sequence data from checkpoint")
            sequence_data = self._load_sequence_data()
        
        # Step 4: Create unified dataset
        logging.info("Step 4: Creating unified dataset")
        unified_data = self._create_unified_dataset(temporal_graphs, sequence_data, node_metadata)
        
        # Step 5: Cache results
        logging.info("Step 5: Caching preprocessed data")
        self._save_cached_data(unified_data, cache_path)
        
        # Clear checkpoint after successful completion
        self._clear_checkpoint()
        
        logging.info("Unified preprocessing pipeline completed successfully")
        return unified_data
    
    def _extract_node_metadata(self) -> Dict[int, Dict]:
        """Extract node metadata from Kairos preprocessing for sequence generation."""
        logging.info("Extracting node metadata from database")
        
        # Get database cursor
        cur = self.kairos_preprocessor.cur
        
        # Get node mappings
        cur.execute("SELECT * FROM node2id ORDER BY index_id")
        rows = cur.fetchall()
        
        node_metadata = {}
        for hash_id, node_type, properties, index_id in rows:
            node_metadata[index_id] = {node_type: properties}
        
        logging.info(f"Extracted metadata for {len(node_metadata)} nodes")
        return node_metadata
    
    def _generate_sequences_from_graphs(self, temporal_graphs: List[TemporalData], 
                                       node_metadata: Dict[int, Dict]) -> List[Dict[str, Any]]:
        """Generate sequences from temporal graphs using the sequence generator."""
        logging.info("Generating sequences from temporal graphs")
        
        sequence_data = []
        for i, graph in enumerate(temporal_graphs):
            logging.info(f"Processing graph {i+1}/{len(temporal_graphs)}")
            
            # Generate sequence data for this graph
            seq_result = self.sequence_generator.process_temporal_graph(graph, node_metadata)
            
            # Add graph metadata
            seq_result['graph_id'] = i
            seq_result['num_edges'] = len(graph.src)
            seq_result['time_range'] = (graph.t.min().item(), graph.t.max().item())
            
            sequence_data.append(seq_result)
        
        logging.info(f"Generated sequences for {len(sequence_data)} graphs")
        return sequence_data
    
    def _generate_sequences_from_graphs_with_checkpoint(self, temporal_graphs: List[TemporalData], 
                                                       node_metadata: Dict[int, Dict],
                                                       start_idx: int = 0) -> List[Dict[str, Any]]:
        """Generate sequences from temporal graphs with checkpoint support."""
        logging.info(f"Generating sequences from temporal graphs (starting from graph {start_idx})")
        
        # Load previously processed sequences if resuming
        sequence_data = []
        if start_idx > 0:
            sequence_data = self._load_partial_sequence_data(start_idx)
            logging.info(f"Loaded {len(sequence_data)} previously processed sequences")
        
        for i in range(start_idx, len(temporal_graphs)):
            logging.info(f"Processing graph {i+1}/{len(temporal_graphs)}")
            
            # Generate sequence data for this graph
            seq_result = self.sequence_generator.process_temporal_graph(temporal_graphs[i], node_metadata)
            
            # Add graph metadata
            seq_result['graph_id'] = i
            seq_result['num_edges'] = len(temporal_graphs[i].src)
            seq_result['time_range'] = (temporal_graphs[i].t.min().item(), temporal_graphs[i].t.max().item())
            
            sequence_data.append(seq_result)
            
            # Save checkpoint every 100 graphs
            if (i + 1) % 100 == 0:
                self._save_partial_sequence_data(sequence_data)
                self._save_checkpoint({'step': 2.5, 'current_graph': i + 1, 'temporal_graphs': len(temporal_graphs)})
                logging.info(f"Checkpoint saved at graph {i+1}")
        
        # Final save
        self._save_sequence_data(sequence_data)
        
        logging.info(f"Generated sequences for {len(sequence_data)} graphs")
        return sequence_data
    
    def _create_kairos_style_dataset(self, train_graphs: List[TemporalData], 
                                    test_graphs: List[TemporalData],
                                    train_sequences: List[Dict[str, Any]] = None,
                                    test_sequences: List[Dict[str, Any]] = None,
                                    node_metadata: Dict[int, Dict] = None) -> Dict[str, Any]:
        """Create dataset following original KAIROS methodology.
        
        Args:
            train_graphs: Daily graphs for days 2-4
            test_graphs: 15-minute sliding windows for days 6-7
            train_sequences: Optional sequence data for training
            test_sequences: Optional sequence data for testing
        """
        logging.info("Creating KAIROS-style dataset")
        
        # Prepare training data
        if train_sequences is None:
            train_sequences = [{'sequence': [], 'metadata': {}} for _ in train_graphs]
        
        # Prepare testing data  
        if test_sequences is None:
            test_sequences = [{'sequence': [], 'metadata': {}} for _ in test_graphs]
            
        # Label test data based on attack periods
        attack_periods = [
            # 4월 6일 공격 (original KAIROS focus)
            (1523012460000000000, 1523015280000000000),  # 11:21-12:08
            (1523022000000000000, 1523023920000000000),  # 14:40-15:02
        ]
        
        test_labels = []
        for graph in test_graphs:
            if hasattr(graph, 't') and len(graph.t) > 0:
                min_time = graph.t.min().item()
                max_time = graph.t.max().item()
                
                # Check if window overlaps with attack periods
                is_attack = False
                for attack_start, attack_end in attack_periods:
                    if min_time <= attack_end and max_time >= attack_start:
                        is_attack = True
                        break
                
                test_labels.append(1 if is_attack else 0)
            else:
                test_labels.append(0)  # Default to normal
        
        dataset = {
            'train': {
                'graphs': train_graphs,
                'sequences': train_sequences,
                'labels': [0] * len(train_graphs)  # All training data is normal
            },
            'test': {
                'graphs': test_graphs, 
                'sequences': test_sequences,
                'labels': test_labels
            },
            'node_metadata': node_metadata or {},
            'attack_periods': attack_periods,
            'split_method': 'kairos_style'
        }
        
        logging.info(f"KAIROS dataset: {len(train_graphs)} train, {len(test_graphs)} test")
        logging.info(f"Test labels: {sum(test_labels)} attack, {len(test_labels) - sum(test_labels)} normal")
        
        return dataset
    
    def preprocess_kairos_style(self, force_rebuild: bool = False) -> Dict[str, Any]:
        """Complete KAIROS-style preprocessing pipeline with checkpoints and cache."""
        logging.info("Starting KAIROS-style preprocessing")
        
        # Check for existing cache first
        cache_path = os.path.join(self.config.processed_data_path, "kairos_style_cache.pkl")
        if not force_rebuild and os.path.exists(cache_path):
            logging.info("Loading cached KAIROS-style data")
            try:
                return self._load_cached_data(cache_path)
            except Exception as e:
                logging.warning(f"Failed to load cache, rebuilding: {e}")
        
        # Check for checkpoint
        checkpoint_path = os.path.join(self.config.processed_data_path, "checkpoints", "kairos_preprocessing_checkpoint.json")
        checkpoint = self._load_kairos_checkpoint(checkpoint_path)
        
        # Initialize preprocessor
        from .kairos_adapter import KairosStylePreprocessor
        preprocessor = KairosStylePreprocessor(self.config)
        
        # Step 0: Process raw data to database (NetFlow, Subject, File, Events)
        if not checkpoint.get('raw_data_processed', False):
            # DB에 데이터가 이미 존재하는지 확인
            if self._check_db_data_exists(preprocessor):
                logging.info("DB data already exists, skipping raw data processing")
                checkpoint['raw_data_processed'] = True
                self._save_kairos_checkpoint(checkpoint_path, checkpoint)
            else:
                logging.info("Processing raw data to database")
                logging.info("1. NetFlow 노드 처리: 네트워크 연결 정보 추출 및 저장")
                logging.info("2. Subject 노드 처리: 프로세스 실행 정보 추출 및 저장") 
                logging.info("3. File 노드 처리: 파일 시스템 접근 정보 추출 및 저장")
                logging.info("4. Event 처리: 시간순 이벤트 관계 추출 및 저장")
                
                preprocessor.process_all_data()  # This populates the database
                
                # Save checkpoint
                checkpoint['raw_data_processed'] = True
                self._save_kairos_checkpoint(checkpoint_path, checkpoint)
                logging.info("Raw data processing completed")
        else:
            logging.info("Raw data already processed, skipping to graph generation")
        
        train_graphs = None
        test_graphs = None
        train_sequences = None
        test_sequences = None
        
        # Step 1: Build training graphs (time windows instead of daily)
        if not checkpoint.get('train_graphs_completed', False):
            logging.info("Building training graphs (1-hour time windows for days 2-4)")
            train_graphs = preprocessor.build_kairos_style_graphs(mode='train')
            
            # Save checkpoint
            checkpoint['train_graphs_completed'] = True
            checkpoint['train_graphs_count'] = len(train_graphs)
            self._save_kairos_checkpoint(checkpoint_path, checkpoint)
            logging.info(f"Training graphs completed: {len(train_graphs)} time window graphs")
        else:
            logging.info("Training graphs already completed, loading from checkpoint")
            train_graphs = preprocessor.build_kairos_style_graphs(mode='train')
        
        # Step 2: Build testing graphs
        if not checkpoint.get('test_graphs_completed', False):
            logging.info("Building testing graphs (15-minute sliding windows for days 6-7)")
            test_graphs = preprocessor.build_kairos_style_graphs(mode='test')
            
            # Save checkpoint
            checkpoint['test_graphs_completed'] = True
            checkpoint['test_graphs_count'] = len(test_graphs)
            self._save_kairos_checkpoint(checkpoint_path, checkpoint)
            logging.info(f"Testing graphs completed: {len(test_graphs)} graphs")
        else:
            logging.info("Testing graphs already completed, loading from checkpoint")
            test_graphs = preprocessor.build_kairos_style_graphs(mode='test')
        
        # Step 3: Generate training data with 1:1 graph-sequence matching
        if not checkpoint.get('train_sequences_completed', False):
            logging.info("Generating training data with graph-sequence pairs")
            
            # Load node metadata for sequence generation
            node_metadata = {}
            try:
                import pickle
                node_features_path = os.path.join(self.config.processed_data_path, "node_features.pkl")
                with open(node_features_path, 'rb') as f:
                    cached_data = pickle.load(f)
                    node_metadata = cached_data.get('nodeid2msg', {})
                logging.info(f"Loaded {len(node_metadata)} node metadata entries")
            except Exception as e:
                logging.warning(f"Failed to load node metadata: {e}")
            
            # Generate matched graph-sequence pairs
            train_data_pairs = []
            total_pairs = 0
            
            for i, graph in enumerate(train_graphs):
                # 1. Generate basic sequence from this graph
                basic_tokens = self.sequence_generator.graph_to_sequence(graph, node_metadata)
                train_data_pairs.append({
                    'graph': graph,
                    'sequence': basic_tokens,
                    'metadata': {
                        'type': 'basic',
                        'graph_id': i,
                        'window_id': getattr(graph, 'window_id', f'window_{i}')
                    }
                })
                total_pairs += 1
                
                # 2. Generate augmented sequences from this same graph
                augmented_sequences = self.sequence_generator.generate_augmented_sequences_from_graph(
                    graph, node_metadata
                )
                
                for j, aug_tokens in enumerate(augmented_sequences):
                    train_data_pairs.append({
                        'graph': graph,  # Same graph matched with each sequence
                        'sequence': aug_tokens,
                        'metadata': {
                            'type': 'augmented',
                            'graph_id': i,
                            'seq_id': j,
                            'window_id': getattr(graph, 'window_id', f'window_{i}')
                        }
                    })
                    total_pairs += 1
                
                if (i + 1) % 10 == 0:  # Log every 10 graphs
                    logging.info(f"Processed {i+1}/{len(train_graphs)} time window graphs, "
                               f"generated {total_pairs} graph-sequence pairs so far")
            
            # Store as train_sequences for compatibility but with graph references
            train_sequences = train_data_pairs
            
            # Save checkpoint
            checkpoint['train_sequences_completed'] = True
            self._save_kairos_checkpoint(checkpoint_path, checkpoint)
            logging.info(f"Training data completed: {len(train_sequences)} total graph-sequence pairs "
                        f"from {len(train_graphs)} time window graphs")
        else:
            logging.info("Training sequences already completed, regenerating...")
            # Load node metadata
            node_metadata = {}
            try:
                import pickle
                node_features_path = os.path.join(self.config.processed_data_path, "node_features.pkl")
                with open(node_features_path, 'rb') as f:
                    cached_data = pickle.load(f)
                    node_metadata = cached_data.get('nodeid2msg', {})
            except Exception as e:
                logging.warning(f"Failed to load node metadata: {e}")

            train_data_pairs = []
            for i, graph in enumerate(train_graphs):
                # Basic sequence
                basic_tokens = self.sequence_generator.graph_to_sequence(graph, node_metadata)
                train_data_pairs.append({
                    'graph': graph,
                    'sequence': basic_tokens,
                    'metadata': {'type': 'basic', 'graph_id': i}
                })
                
                # Augmented sequences
                augmented_sequences = self.sequence_generator.generate_augmented_sequences_from_graph(
                    graph, node_metadata
                )
                for j, aug_tokens in enumerate(augmented_sequences):
                    train_data_pairs.append({
                        'graph': graph,
                        'sequence': aug_tokens,
                        'metadata': {'type': 'augmented', 'graph_id': i, 'seq_id': j}
                    })
            
            train_sequences = train_data_pairs
        
        # Step 4: Generate testing sequences
        if not checkpoint.get('test_sequences_completed', False):
            logging.info("Generating testing sequences")
            test_sequences = []
            for i, graph in enumerate(test_graphs):
                # 15-minute windows use standard processing
                tokens = self.sequence_generator.graph_to_sequence(graph, {})
                seq_data = {
                    'sequence': tokens,
                    'length': len(tokens),
                    'metadata': {'type': 'window'}
                }
                test_sequences.append(seq_data)
                
                if (i + 1) % 50 == 0:  # Log every 50 sequences
                    logging.info(f"Testing sequence {i+1}/{len(test_graphs)} generated")
            
            # Save checkpoint
            checkpoint['test_sequences_completed'] = True
            self._save_kairos_checkpoint(checkpoint_path, checkpoint)
            logging.info(f"Testing sequences completed: {len(test_sequences)} sequences")
        else:
            logging.info("Testing sequences already completed, regenerating...")
            test_sequences = []
            for graph in test_graphs:
                tokens = self.sequence_generator.graph_to_sequence(graph, {})
                seq_data = {'sequence': tokens, 'length': len(tokens), 'metadata': {'type': 'window'}}
                test_sequences.append(seq_data)
        
        # Step 5: Create final dataset
        logging.info("Creating time window-based dataset")
        dataset = self._create_time_window_dataset(
            train_data_pairs=train_sequences,  # train_sequences는 이제 graph-sequence pairs
            test_graphs=test_graphs,
            test_sequences=test_sequences
        )
        
        # Add vocabulary information
        dataset['vocab_info'] = {
            'token_to_id': self.sequence_generator.token_to_id,
            'id_to_token': self.sequence_generator.id_to_token,
            'vocab_size': len(self.sequence_generator.vocab),
            'max_seq_length': getattr(self.config, 'seq_max_length', 512),
            'pad_token_id': self.sequence_generator.token_to_id[self.sequence_generator.pad_token]
        }
        
        # Save final cache
        logging.info("Saving final dataset to cache")
        self._save_cached_data(dataset, cache_path)
        
        # Clear checkpoint on successful completion
        if os.path.exists(checkpoint_path):
            os.remove(checkpoint_path)
            logging.info("KAIROS preprocessing checkpoint cleared")
        
        logging.info(f"KAIROS-style preprocessing complete: {len(train_graphs)} train, {len(test_graphs)} test")
        return dataset
    
    def _create_time_window_dataset(self, train_data_pairs: List[Dict], 
                                   test_graphs: List[TemporalData],
                                   test_sequences: List[Dict]) -> Dict[str, Any]:
        """Create time window-based dataset structure."""
        logging.info("Creating time window-based dataset")
        
        # Train data는 이미 graph-sequence pairs로 구성됨
        train_data = train_data_pairs
        
        # Test data는 기존 방식 유지 (호환성)
        test_labels = []
        for graph in test_graphs:
            # Attack period labeling logic (기존과 동일)
            attack_periods = [
                (1523012460000000000, 1523015280000000000),  # 4월 6일 11:21-12:08
                (1523022000000000000, 1523023920000000000),  # 4월 6일 14:40-15:02
            ]
            
            is_attack = False
            if hasattr(graph, 't') and len(graph.t) > 0:
                min_time = graph.t.min().item()
                max_time = graph.t.max().item()
                
                for attack_start, attack_end in attack_periods:
                    if min_time <= attack_end and max_time >= attack_start:
                        is_attack = True
                        break
            
            test_labels.append(1 if is_attack else 0)
        
        dataset = {
            'train': train_data,  # New structure: List of {'graph': graph, 'sequence': tokens, 'metadata': dict}
            'test': {
                'graphs': test_graphs,
                'sequences': test_sequences,
                'labels': test_labels
            }
        }
        
        logging.info(f"Time window dataset created: {len(train_data)} train pairs, {len(test_graphs)} test graphs")
        return dataset
    
    def _check_db_data_exists(self, preprocessor) -> bool:
        """DB에 데이터가 이미 존재하는지 확인."""
        try:
            preprocessor.init_database()
            
            # node2id 테이블에 데이터가 있는지 확인
            preprocessor.cur.execute("SELECT COUNT(*) FROM node2id")
            node_count = preprocessor.cur.fetchone()[0]
            
            # event_table에 데이터가 있는지 확인
            preprocessor.cur.execute("SELECT COUNT(*) FROM event_table")
            event_count = preprocessor.cur.fetchone()[0]
            
            logging.info(f"DB check: {node_count} nodes, {event_count} events")
            
            # 둘 다 데이터가 있으면 True
            return node_count > 0 and event_count > 0
            
        except Exception as e:
            logging.warning(f"DB check failed: {e}")
            return False
    
    def _load_kairos_checkpoint(self, checkpoint_path: str) -> Dict[str, Any]:
        """Load KAIROS preprocessing checkpoint."""
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        
        if os.path.exists(checkpoint_path):
            try:
                with open(checkpoint_path, 'r') as f:
                    checkpoint = json.load(f)
                logging.info(f"Loaded KAIROS checkpoint: {checkpoint}")
                return checkpoint
            except Exception as e:
                logging.warning(f"Failed to load checkpoint: {e}")
        
        # Return empty checkpoint
        return {
            'raw_data_processed': False,
            'train_graphs_completed': False,
            'test_graphs_completed': False,
            'train_sequences_completed': False,
            'test_sequences_completed': False,
            'created_at': datetime.now().isoformat()
        }
    
    def _save_kairos_checkpoint(self, checkpoint_path: str, checkpoint: Dict[str, Any]):
        """Save KAIROS preprocessing checkpoint."""
        try:
            os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
            checkpoint['updated_at'] = datetime.now().isoformat()
            
            with open(checkpoint_path, 'w') as f:
                json.dump(checkpoint, f, indent=2)
            logging.info(f"Saved KAIROS checkpoint: {checkpoint_path}")
        except Exception as e:
            logging.error(f"Failed to save checkpoint: {e}")
    
    def _compute_dataset_statistics(self, temporal_graphs: List[TemporalData], 
                                   sequence_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Compute dataset statistics for analysis and debugging."""
        
        # Graph statistics
        num_nodes = []
        num_edges = []
        edge_types = set()
        
        for graph in temporal_graphs:
            num_edges.append(len(graph.src))
            unique_nodes = set(graph.src.tolist() + graph.dst.tolist())
            num_nodes.append(len(unique_nodes))
        
        # Sequence statistics
        sequence_lengths = []
        vocab_usage = {}
        
        for seq_data in sequence_data:
            sequence_lengths.append(seq_data['sequence_length'])
            
            # Count token usage
            for token in seq_data['sequence_tokens']:
                vocab_usage[token] = vocab_usage.get(token, 0) + 1
        
        stats = {
            'graph_stats': {
                'total_graphs': len(temporal_graphs),
                'avg_nodes_per_graph': sum(num_nodes) / len(num_nodes) if num_nodes else 0,
                'avg_edges_per_graph': sum(num_edges) / len(num_edges) if num_edges else 0,
                'max_nodes': max(num_nodes) if num_nodes else 0,
                'max_edges': max(num_edges) if num_edges else 0
            },
            'sequence_stats': {
                'total_sequences': len(sequence_data),
                'avg_sequence_length': sum(sequence_lengths) / len(sequence_lengths) if sequence_lengths else 0,
                'max_sequence_length': max(sequence_lengths) if sequence_lengths else 0,
                'vocab_size': len(vocab_usage),
                'most_common_tokens': sorted(vocab_usage.items(), key=lambda x: x[1], reverse=True)[:20]
            }
        }
        
        return stats
    
    def _save_checkpoint(self, checkpoint_data: Dict[str, Any]):
        """Save checkpoint data to disk."""
        with open(self.checkpoint_file, 'w') as f:
            json.dump(checkpoint_data, f)
        logging.info(f"Checkpoint saved: {checkpoint_data}")
    
    def _load_checkpoint(self) -> Optional[Dict[str, Any]]:
        """Load checkpoint data from disk."""
        try:
            with open(self.checkpoint_file, 'r') as f:
                return json.load(f)
        except Exception as e:
            logging.warning(f"Failed to load checkpoint: {e}")
            return None
    
    def _clear_checkpoint(self):
        """Clear checkpoint file after successful completion."""
        if os.path.exists(self.checkpoint_file):
            os.remove(self.checkpoint_file)
            logging.info("Checkpoint cleared")
    
    def _save_temporal_graphs(self, graphs: List[TemporalData]):
        """Save temporal graphs to disk for checkpoint recovery."""
        graph_file = os.path.join(self.checkpoint_dir, 'temporal_graphs.pkl')
        with open(graph_file, 'wb') as f:
            pickle.dump(graphs, f)
        logging.info(f"Saved {len(graphs)} temporal graphs to checkpoint")
    
    def _load_temporal_graphs_from_disk(self) -> List[TemporalData]:
        """Load temporal graphs from checkpoint."""
        graph_file = os.path.join(self.checkpoint_dir, 'temporal_graphs.pkl')
        with open(graph_file, 'rb') as f:
            return pickle.load(f)
    
    def _save_node_metadata(self, metadata: Dict[int, Dict]):
        """Save node metadata to disk for checkpoint recovery."""
        metadata_file = os.path.join(self.checkpoint_dir, 'node_metadata.pkl')
        with open(metadata_file, 'wb') as f:
            pickle.dump(metadata, f)
        logging.info(f"Saved metadata for {len(metadata)} nodes to checkpoint")
    
    def _save_node_features_pkl(self, node_metadata: Dict[int, Dict]):
        """Save node metadata in node_features.pkl format for compatibility."""
        node_features_path = os.path.join(self.data_config.processed_data_path, 'node_features.pkl')
        
        # Create compatible format expected by sequence generator
        compatible_data = {
            'nodeid2msg': node_metadata,
            'node_features': {},  # Empty for now, can be populated if needed
            'metadata_count': len(node_metadata)
        }
        
        with open(node_features_path, 'wb') as f:
            pickle.dump(compatible_data, f)
        
        logging.info(f"Saved node_features.pkl with {len(node_metadata)} nodes for sequence generation")
    
    def _load_node_metadata(self) -> Dict[int, Dict]:
        """Load node metadata from checkpoint."""
        metadata_file = os.path.join(self.checkpoint_dir, 'node_metadata.pkl')
        with open(metadata_file, 'rb') as f:
            return pickle.load(f)
    
    def _save_sequence_data(self, sequence_data: List[Dict[str, Any]]):
        """Save sequence data to disk for checkpoint recovery."""
        seq_file = os.path.join(self.checkpoint_dir, 'sequence_data.pkl')
        with open(seq_file, 'wb') as f:
            pickle.dump(sequence_data, f)
        logging.info(f"Saved {len(sequence_data)} sequences to checkpoint")
    
    def _save_partial_sequence_data(self, sequence_data: List[Dict[str, Any]]):
        """Save partial sequence data during processing."""
        seq_file = os.path.join(self.checkpoint_dir, 'partial_sequence_data.pkl')
        with open(seq_file, 'wb') as f:
            pickle.dump(sequence_data, f)
    
    def _load_sequence_data(self) -> List[Dict[str, Any]]:
        """Load sequence data from checkpoint."""
        seq_file = os.path.join(self.checkpoint_dir, 'sequence_data.pkl')
        with open(seq_file, 'rb') as f:
            return pickle.load(f)
    
    def _load_partial_sequence_data(self, expected_count: int) -> List[Dict[str, Any]]:
        """Load partial sequence data from checkpoint."""
        seq_file = os.path.join(self.checkpoint_dir, 'partial_sequence_data.pkl')
        if os.path.exists(seq_file):
            with open(seq_file, 'rb') as f:
                data = pickle.load(f)
                if len(data) >= expected_count:
                    return data[:expected_count]
        return []
    
    def _save_cached_data(self, unified_data: Dict[str, Any], cache_path: str):
        """Save preprocessed data to cache."""
        try:
            with open(cache_path, 'wb') as f:
                pickle.dump(unified_data, f)
            logging.info(f"Cached data saved to {cache_path}")
        except Exception as e:
            logging.error(f"Failed to save cache: {e}")
    
    def _load_cached_data(self, cache_path: str) -> Dict[str, Any]:
        """Load preprocessed data from cache."""
        try:
            with open(cache_path, 'rb') as f:
                unified_data = pickle.load(f)
            logging.info(f"Cached data loaded from {cache_path}")
            return unified_data
        except Exception as e:
            logging.error(f"Failed to load cache: {e}")
            raise
    
    def get_data_loaders(self, unified_data: Dict[str, Any], batch_size: int = 32) -> Dict[str, Any]:
        """Create data loaders for training and testing.
        
        Args:
            unified_data: Output from preprocess_all()
            batch_size: Batch size for data loaders
            
        Returns:
            Dictionary with train and test data loaders
        """
        from torch.utils.data import DataLoader, TensorDataset
        
        # Prepare training data
        train_graph_list = unified_data['train']['graphs']
        train_seq_list = unified_data['train']['sequences']
        
        # Prepare test data
        test_graph_list = unified_data['test']['graphs']
        test_seq_list = unified_data['test']['sequences']
        
        # Convert sequences to tensors
        train_input_ids = torch.stack([seq['input_ids'] for seq in train_seq_list])
        train_attention_masks = torch.stack([seq['attention_mask'] for seq in train_seq_list])
        
        test_input_ids = torch.stack([seq['input_ids'] for seq in test_seq_list])
        test_attention_masks = torch.stack([seq['attention_mask'] for seq in test_seq_list])
        
        # Create datasets
        train_dataset = TensorDataset(train_input_ids, train_attention_masks)
        test_dataset = TensorDataset(test_input_ids, test_attention_masks)
        
        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        return {
            'train_loader': train_loader,
            'test_loader': test_loader,
            'train_graphs': train_graph_list,
            'test_graphs': test_graph_list,
            'vocab_info': unified_data['vocab_info']
        }
    
    def preview_data(self, unified_data: Dict[str, Any], num_samples: int = 3):
        """Preview the preprocessed data for debugging and analysis."""
        print("=== CrossGuard V2 Preprocessed Data Preview ===\n")
        
        # Dataset overview
        print("Dataset Overview:")
        print(f"  Training samples: {unified_data['train']['num_samples']}")
        print(f"  Test samples: {unified_data['test']['num_samples']}")
        print(f"  Vocabulary size: {unified_data['vocab_info']['vocab_size']}")
        print(f"  Max sequence length: {unified_data['vocab_info']['max_seq_length']}")
        
        # Statistics
        stats = unified_data['statistics']
        print(f"\nGraph Statistics:")
        print(f"  Average nodes per graph: {stats['graphs']['avg_nodes']:.1f}")
        print(f"  Average edges per graph: {stats['graphs']['avg_edges']:.1f}")
        print(f"  Max edges: {stats['graphs']['max_edges']}")
        
        print(f"\nSequence Statistics:")
        print(f"  Average sequence length: {stats['sequences']['avg_length']:.1f}")
        print(f"  Max sequence length: {stats['sequences']['max_length']}")
        
        # Sample data
        print(f"\nSample Training Data (first {num_samples}):")
        for i in range(min(num_samples, len(unified_data['train']['sequences']))):
            seq_data = unified_data['train']['sequences'][i]
            graph_data = unified_data['train']['graphs'][i]
            
            print(f"\nSample {i+1}:")
            print(f"  Graph edges: {len(graph_data.src)}")
            print(f"  Sequence length: {seq_data['sequence_length']}")
            print(f"  Sample tokens: {seq_data['sequence_tokens'][:10]}...")
        
        # Most common tokens
        print(f"\nMost Common Tokens:")
        for token, count in stats['sequences']['most_common_tokens'][:10]:
            print(f"  {token}: {count}")
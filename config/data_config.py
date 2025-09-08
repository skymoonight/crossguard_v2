"""Data configuration for CrossGuard V2."""

import os
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class DataConfig:
    """Configuration for data processing and loading."""
    
    # Paths
    raw_data_path: str = os.path.join(os.path.dirname(__file__), "../dataset/cadets-e3")
    processed_data_path: str = os.path.join(os.path.dirname(__file__), "../data/processed")
    graph_data_path: str = os.path.join(os.path.dirname(__file__), "../data/graphs")
    
    # Database settings (Kairos compatible)
    db_config: dict = None
    
    # PostgreSQL connection parameters
    db_host: str = "localhost"
    db_name: str = "tc_cadet_dataset_db"
    db_user: str = "user"
    db_password: str = "crossguard123"
    db_port: str = "5432"
    
    # Time window settings (matching Kairos)
    time_window_size: int = 900  # 15 minutes in seconds
    time_window_ns: int = 900 * 1000000000  # 15 minutes in nanoseconds
    
    # Node and edge types from CADETS
    node_types: List[str] = None
    edge_types: List[str] = None
    
    # Feature dimensions (Kairos compatible)
    node_feat_dim: int = 16  # Kairos uses 16-d feature hashing
    edge_feat_dim: int = 100
    
    # Security features
    max_security_features: int = 20  # Reduced from DeepICS's 156
    essential_security_features: List[str] = None
    
    # Data split
    normal_days: List[int] = None
    test_days: List[int] = None
    val_split: float = 0.2
    
    # Preprocessing
    max_nodes_per_window: int = 50000
    max_edges_per_window: int = 100000
    
    # Sequence generation settings
    seq_max_length: int = 512
    vocab_size: int = 5000  # Estimated vocabulary size
    
    def __post_init__(self):
        """Initialize default values after dataclass creation."""
        if self.db_config is None:
            self.db_config = {
                'database': 'crossguard_v2_db',
                'host': '/var/run/postgresql/',
                'user': 'postgres',
                'password': 'postgres',
                'port': '5432'
            }
        
        if self.node_types is None:
            self.node_types = ['subject', 'file', 'netflow']
        
        if self.edge_types is None:
            self.edge_types = [
                'EVENT_CLOSE', 'EVENT_OPEN', 'EVENT_READ', 'EVENT_WRITE',
                'EVENT_EXECUTE', 'EVENT_RECVFROM', 'EVENT_RECVMSG',
                'EVENT_SENDMSG', 'EVENT_SENDTO'
            ]
        
        if self.essential_security_features is None:
            # CADETS E3 specific security features based on actual data analysis
            self.essential_security_features = [
                # Core security threats (based on actual patterns)
                'privilege_escalation',        # Root access, setuid, chmod patterns
                'system_file_access',         # Access to /etc/, /bin/, /var/ etc
                'external_connection',         # SENDTO/RECVFROM to external IPs
                'data_exfiltration',          # File reads + network transfers
                'persistence_creation',       # Writing to .cshrc, .profile, crontab
                
                # CADETS-specific patterns (found in actual data)
                'kernel_access',              # kernel_mem.txt, /dev/kmem access
                'unusual_time_activity',      # Off-hours activity (10PM-6AM)
                'rapid_file_access',          # lsof/find accessing sensitive areas
                'process_injection',          # MMAP, MODIFY_PROCESS, SIGNAL events
                'defense_evasion',           # Log tampering, config modification
                
                # Program-specific anomalies (based on frequency analysis)
                'suspicious_program_execution', # Rare programs or unusual locations
                'file_permission_changes',     # EVENT_MODIFY_FILE_ATTRIBUTES
                'network_service_abuse',       # sshd/imapd accessing wrong files
                'python_script_anomaly',       # python2.7 unusual behavior
                'event_sequence_anomaly'       # Rare event types (MPROTECT, FLOWS_TO)
            ]
        
        if self.normal_days is None:
            # Based on actual CADETS E3 attack timeline
            # Normal data: April 1-5 (before first attack on April 6 11:21)
            self.normal_days = [1, 2, 3, 4, 5]  # Days 1-5 for training/validation
        
        if self.test_days is None:
            # Attack data: April 6, 11, 12, 13 (actual attack days)
            # Plus surrounding days for comprehensive evaluation  
            self.test_days = [6, 7, 8, 9, 10, 11, 12, 13]  # Attack period
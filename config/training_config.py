"""Training configuration for CrossGuard V2."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class TrainingConfig:
    """Configuration for training the CrossGuard V2 model."""
    
    # Training settings
    num_epochs: int = 50
    learning_rate: float = 1e-4  # Conservative for unsupervised learning
    weight_decay: float = 1e-5
    gradient_clip_norm: float = 1.0
    
    # Batch settings
    batch_size: int = 32
    accumulate_grad_batches: int = 4  # Effective batch size = 128
    
    # Loss settings (unsupervised)
    sequence_reconstruction_weight: float = 0.4
    edge_prediction_weight: float = 0.4
    node_score_weight: float = 0.2
    
    # Optimizer settings
    optimizer: str = "adamw"
    betas: tuple = (0.9, 0.999)
    eps: float = 1e-8
    
    # Scheduler settings
    scheduler: str = "cosine_with_warmup"
    warmup_steps: int = 1000
    max_steps: Optional[int] = None  # Will be calculated based on data
    
    # Early stopping
    patience: int = 10
    min_delta: float = 1e-4
    monitor: str = "val_total_loss"
    
    # Validation
    val_check_interval: float = 1.0  # Check every epoch
    val_split: float = 0.2
    
    # Logging and checkpointing
    log_every_n_steps: int = 100
    save_top_k: int = 3
    save_last: bool = True
    checkpoint_dir: str = "data/models/checkpoints"
    
    # Memory management (for TGN)
    memory_backup_frequency: int = 1000  # Backup memory every N steps
    memory_reset_frequency: int = 10000  # Reset memory every N steps
    detach_memory_frequency: int = 100   # Detach gradients every N steps
    
    # Anomaly detection evaluation
    eval_metrics: list = None
    threshold_search_range: tuple = (0.5, 3.0)  # For anomaly threshold
    threshold_search_steps: int = 50
    
    # Mixed precision training
    use_amp: bool = True  # Automatic Mixed Precision
    
    # Distributed training
    accelerator: str = "auto"  # "gpu", "cpu", "auto"
    devices: str = "auto"      # Number of devices
    strategy: str = "auto"     # DDP strategy
    
    # Reproducibility
    deterministic: bool = True
    benchmark: bool = False
    
    # Data loading
    num_workers: int = 4
    pin_memory: bool = True
    persistent_workers: bool = True
    
    def __post_init__(self):
        """Initialize default values after dataclass creation."""
        if self.eval_metrics is None:
            self.eval_metrics = [
                "reconstruction_loss",
                "prediction_loss", 
                "total_loss",
                "anomaly_precision",
                "anomaly_recall",
                "anomaly_f1"
            ]
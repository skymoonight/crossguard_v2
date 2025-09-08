"""CrossGuard V2 Trainer - Unsupervised training with dual-branch architecture."""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import GradScaler, autocast
import os
import time
import logging
import json
import pickle
from typing import Dict, Any, Optional, List, Tuple
import numpy as np
from tqdm import tqdm
import wandb

from models.crossguard_v2 import CrossGuardV2
from config.model_config import ModelConfig
from config.data_config import DataConfig
from .data_loader import CrossGuardDataLoader, ContrastiveSampler, TemporalSampler


class CrossGuardTrainer:
    """CrossGuard V2 학습 트레이너."""
    
    def __init__(self, model: CrossGuardV2, model_config: ModelConfig, 
                 data_config: DataConfig, device: str = 'cuda',
                 gradient_accumulation_steps: int = 1):
        """
        Args:
            model: CrossGuard V2 모델
            model_config: 모델 설정
            data_config: 데이터 설정
            device: 학습 디바이스
            gradient_accumulation_steps: 그래디언트 누적 스텝 수
        """
        self.model = model.to(device)
        self.model_config = model_config
        self.data_config = data_config
        self.device = device
        self.gradient_accumulation_steps = gradient_accumulation_steps
        
        # 옵티마이저 설정
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=model_config.learning_rate,
            weight_decay=model_config.weight_decay,
            eps=model_config.eps if hasattr(model_config, 'eps') else 1e-8
        )
        
        # 스케줄러 설정
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', patience=5, factor=0.5
        )
        
        # Mixed Precision 스케일러 (GPU일 때만)
        self.scaler = GradScaler() if device == 'cuda' else None
        self.use_amp = device == 'cuda'
        
        # 학습 상태
        self.current_epoch = 0
        self.best_loss = float('inf')
        self.patience_counter = 0
        
        # 로깅
        self.logger = logging.getLogger(__name__)
        self.writer = None  # TensorBoard writer
        self.use_wandb = False
        
        # 메트릭 추적
        self.train_metrics = []
        self.val_metrics = []
        
        # 체크포인트 디렉토리
        self.checkpoint_dir = os.path.join('checkpoints', 'crossguard_v2')
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.training_checkpoint_file = os.path.join(self.checkpoint_dir, 'training_checkpoint.json')
        self.intermediate_results_dir = os.path.join(self.checkpoint_dir, 'intermediate_results')
        os.makedirs(self.intermediate_results_dir, exist_ok=True)
        
    def setup_logging(self, log_dir: str, use_tensorboard: bool = True, 
                     use_wandb: bool = False, wandb_project: str = "crossguard_v2"):
        """로깅 설정."""
        os.makedirs(log_dir, exist_ok=True)
        
        # TensorBoard 설정
        if use_tensorboard:
            self.writer = SummaryWriter(log_dir=os.path.join(log_dir, 'tensorboard'))
        
        # Weights & Biases 설정
        if use_wandb:
            wandb.init(
                project=wandb_project,
                config={
                    'model_config': self.model_config.to_dict(),
                    'data_config': {
                        'seq_max_length': self.data_config.seq_max_length,
                        'time_window_ns': self.data_config.time_window_ns,
                        'security_features': len(self.data_config.essential_security_features)
                    }
                }
            )
            self.use_wandb = True
    
    def train_epoch(self, data_loader: CrossGuardDataLoader, resume_batch: int = 0) -> Dict[str, float]:
        """시간창 기반 순차적 학습."""
        self.model.train()
        
        # 새로운 데이터 구조에서 데이터셋 직접 사용
        train_dataset = data_loader.train_dataset
        
        epoch_losses = {
            'total_loss': 0.0,
            'reconstruction_loss': 0.0,
            'consistency_loss': 0.0,
            'anomaly_consistency_loss': 0.0
        }
        
        self.optimizer.zero_grad()
        
        # 새로운 구조: 각 배치가 (그래프 1개 + 여러 시퀀스)
        self.logger.info(f"Training with {len(train_dataset)} graph groups")
        
        accumulated_loss = 0.0
        accumulation_counter = 0
        num_batches = 0
        
        for batch_idx in tqdm(range(len(train_dataset)), desc=f"Epoch {self.current_epoch}", unit='batch'):
            batch_item = train_dataset[batch_idx]
            graph = batch_item['graph']
            sequence = batch_item['sequence']  # 단일 시퀀스
            graph_id = batch_item['graph_id']
            
            self.logger.debug(f"Processing graph {graph_id} with sequence length {len(sequence)}")
            
            # 개별 (그래프, 시퀀스) 쌍 처리
            sequence_data = {'input_ids': sequence}
            results = self.model.forward(
                graph_data=graph,
                sequence_data=sequence_data,
                return_detailed=False
            )
            
            # 배치 손실 계산 (results는 이제 단일 딕셔너리)
            batch_loss = results.get('total_loss', 0)
            batch_loss_components = {}
            for key in epoch_losses.keys():
                value = results.get(key, 0)
                batch_loss_components[key] = value.item() if hasattr(value, 'item') else value
            
            # total_loss도 tensor에서 float로 변환 (NaN 문제 해결)
            batch_loss_components['total_loss'] = batch_loss.item() if hasattr(batch_loss, 'item') else batch_loss
            
            # Gradient accumulation
            scaled_loss = batch_loss / self.gradient_accumulation_steps
            accumulated_loss += batch_loss.item()
            
            if self.use_amp:
                self.scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            
            accumulation_counter += 1
            
            if accumulation_counter % self.gradient_accumulation_steps == 0:
                if self.use_amp:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.optimizer.step()
                
                self.optimizer.zero_grad()
                accumulated_loss = 0.0
            
            # 손실 누적
            for key, value in batch_loss_components.items():
                epoch_losses[key] += value
            num_batches += 1
        
        # 에폭 평균 계산
        for key in epoch_losses:
            epoch_losses[key] /= num_batches
        
        return epoch_losses

    def validate_epoch(self, data_loader: CrossGuardDataLoader) -> Dict[str, float]:
        """검증 에폭."""
        self.model.eval()
        test_loader = data_loader.get_test_loader()
        
        epoch_losses = {
            'total_loss': 0.0,
            'reconstruction_loss': 0.0,
            'consistency_loss': 0.0,
            'anomaly_consistency_loss': 0.0
        }
        
        anomaly_scores = []
        reconstruction_errors = []
        num_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(test_loader, 
                            desc="Validation",
                            unit='batch',
                            ncols=100,
                            leave=False):
                batch = self._move_batch_to_device(batch)
                
                # 순전파 (검증 모드)
                total_loss, loss_components = self._forward_batch(batch)
                
                # 손실 누적
                for key, value in loss_components.items():
                    if key in epoch_losses:
                        epoch_losses[key] += value
                num_batches += 1
                
                # 이상 점수 수집 (임계값 업데이트용)
                for i, graph in enumerate(batch['graphs']):
                    seq_data = {
                        'input_ids': batch['sequences']['input_ids'][i:i+1],
                        'attention_mask': batch['sequences']['attention_mask'][i:i+1]
                    }
                    
                    detection_result = self.model.detect_anomalies(graph, seq_data)
                    anomaly_scores.extend(detection_result['anomaly_score'])
                    reconstruction_errors.append(
                        detection_result['graph_reconstruction_error'] + 
                        detection_result['sequence_reconstruction_error']
                    )
        
        # 에폭 평균 계산
        for key in epoch_losses:
            epoch_losses[key] /= num_batches
        
        # 이상 탐지 임계값 업데이트
        if anomaly_scores:
            anomaly_tensor = torch.tensor(anomaly_scores)
            self.model.update_threshold(anomaly_tensor, percentile=95.0)
        
        # 추가 메트릭
        epoch_losses['avg_anomaly_score'] = np.mean(anomaly_scores) if anomaly_scores else 0.0
        epoch_losses['avg_reconstruction_error'] = np.mean(reconstruction_errors) if reconstruction_errors else 0.0
        epoch_losses['anomaly_threshold'] = self.model.anomaly_threshold.item()
        
        return epoch_losses
    
    def _forward_batch(self, batch: Dict[str, Any]) -> Tuple[torch.Tensor, Dict[str, float]]:
        """배치 순전파 - 그래프별 그룹 처리."""
        loss_components = {
            'total_loss': 0.0,
            'reconstruction_loss': 0.0,
            'consistency_loss': 0.0,
            'contrastive_loss': 0.0,
            'anomaly_consistency_loss': 0.0
        }
        
        # 새로운 그룹화된 데이터 구조 처리
        if batch.get('is_grouped', False):
            # Train data - 그래프별 그룹 처리
            total_loss = 0.0
            num_groups = 0
            
            for group in batch['groups']:
                graph = group['graph']
                raw_sequences = group['sequences']  # List of token sequences (raw strings)
                
                # Mixed Precision 순전파 - forward_batch에 raw sequences 전달
                if self.use_amp:
                    with autocast():
                        outputs = self.model.forward_batch(graph, raw_sequences)
                else:
                    outputs = self.model.forward_batch(graph, raw_sequences)
                
                # 그룹별 손실 누적
                group_total_loss = outputs['total_loss']
                total_loss += group_total_loss
                num_groups += 1
                
                # 손실 컴포넌트 누적
                for key in loss_components:
                    if key in outputs:
                        value = outputs[key]
                        loss_components[key] += value.item() if torch.is_tensor(value) else value
            
            # 배치 평균
            total_loss /= num_groups
            for key in loss_components:
                loss_components[key] /= num_groups
            
            loss_components['total_loss'] = total_loss.item()
            
        else:
            # Test data - 기존 방식 유지
            total_loss = 0.0
            batch_size = len(batch['graphs'])
            
            for i in range(batch_size):
                graph = batch['graphs'][i]
                seq_data = {
                    'input_ids': batch['sequences']['input_ids'][i:i+1],
                    'attention_mask': batch['sequences']['attention_mask'][i:i+1]
                }
                
                # Mixed Precision 순전파
                if self.use_amp:
                    with autocast():
                        outputs = self.model(graph, seq_data)
                else:
                    outputs = self.model(graph, seq_data)
                
                # 손실 누적
                sample_total_loss = outputs['total_loss']
                total_loss += sample_total_loss
                
                # 손실 컴포넌트 누적
                for key in loss_components:
                    if key in outputs:
                        loss_components[key] += outputs[key].item() if torch.is_tensor(outputs[key]) else outputs[key]
            
            # 배치 평균
            total_loss /= batch_size
            for key in loss_components:
                loss_components[key] /= batch_size
            
            loss_components['total_loss'] = total_loss.item()
        
        return total_loss, loss_components
    
    def _move_batch_to_device(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """배치를 학습 디바이스로 이동 - 그룹화된 데이터 구조 지원."""
        if batch.get('is_grouped', False):
            # Train data - 그룹별 데이터 이동 (raw sequences는 이동 불필요)
            moved_groups = []
            for group in batch['groups']:
                moved_group = {
                    'graph': group['graph'].to(self.device),
                    'sequences': group['sequences'],  # Raw token sequences - 이동 불필요
                    'graph_id': group['graph_id'],
                    'num_sequences': group['num_sequences']
                }
                moved_groups.append(moved_group)
            
            return {
                'groups': moved_groups,
                'batch_size': batch['batch_size'],
                'is_grouped': True
            }
        else:
            # Test data - 기존 방식
            graphs = [graph.to(self.device) for graph in batch['graphs']]
            
            sequences = {
                'input_ids': batch['sequences']['input_ids'].to(self.device),
                'attention_mask': batch['sequences']['attention_mask'].to(self.device),
                'sequence_lengths': batch['sequences']['sequence_lengths']
            }
            
            result = {
                'graphs': graphs,
                'sequences': sequences,
                'graph_ids': batch['graph_ids'],
                'batch_size': batch['batch_size'],
                'is_grouped': False
            }
            
            # 레이블이 있으면 포함
            if 'labels' in batch:
                result['labels'] = batch['labels'].to(self.device)
                
            return result
    
    def _log_batch_metrics(self, batch_idx: int, loss_components: Dict[str, float]):
        """배치 메트릭 로깅."""
        step = self.current_epoch * 1000 + batch_idx  # 대략적인 글로벌 스텝
        
        if self.writer:
            for key, value in loss_components.items():
                self.writer.add_scalar(f'batch/{key}', value, step)
        
        if self.use_wandb:
            wandb.log({f'batch/{key}': value for key, value in loss_components.items()}, step=step)
    
    def _log_epoch_metrics(self, epoch: int, train_metrics: Dict[str, float], 
                          val_metrics: Dict[str, float]):
        """에폭 메트릭 로깅."""
        # 콘솔 로깅
        self.logger.info(f"Epoch {epoch}")
        self.logger.info(f"Train - Total: {train_metrics['total_loss']:.4f}, " +
                        f"Recon: {train_metrics['reconstruction_loss']:.4f}, " +
                        f"Consist: {train_metrics['consistency_loss']:.4f}")
        self.logger.info(f"Val   - Total: {val_metrics.get('total_loss', 0):.4f}, " +
                        f"Recon: {val_metrics.get('reconstruction_loss', 0):.4f}, " +
                        f"Threshold: {val_metrics.get('anomaly_threshold', 0.5):.4f}")
        
        # TensorBoard 로깅
        if self.writer:
            for key, value in train_metrics.items():
                self.writer.add_scalar(f'train/{key}', value, epoch)
            for key, value in val_metrics.items():
                self.writer.add_scalar(f'val/{key}', value, epoch)
            
            # 학습률 로깅
            self.writer.add_scalar('lr', self.optimizer.param_groups[0]['lr'], epoch)
        
        # Weights & Biases 로깅
        if self.use_wandb:
            log_dict = {}
            log_dict.update({f'train/{k}': v for k, v in train_metrics.items()})
            log_dict.update({f'val/{k}': v for k, v in val_metrics.items()})
            log_dict['lr'] = self.optimizer.param_groups[0]['lr']
            wandb.log(log_dict, step=epoch)
    
    def train(self, data_loader: CrossGuardDataLoader, num_epochs: int,
              save_dir: str, save_every: int = 10, resume: bool = True) -> Dict[str, List[float]]:
        """전체 학습 실행 with checkpoint support."""
        self.logger.info("Starting CrossGuard V2 training")
        self.logger.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        # 체크포인트에서 복원 시도
        start_epoch = 0
        resume_batch = 0
        if resume:
            checkpoint = self._load_training_checkpoint()
            if checkpoint:
                start_epoch = checkpoint['epoch']
                resume_batch = checkpoint.get('batch_idx', 0)
                self.logger.info(f"Resuming from epoch {start_epoch}, batch {resume_batch}")
        
        os.makedirs(save_dir, exist_ok=True)
        
        training_history = {
            'train_loss': [],
            'val_loss': [],
            'train_reconstruction': [],
            'val_reconstruction': [],
            'anomaly_threshold': []
        }
        
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            
            # 학습
            train_metrics = self.train_epoch(data_loader)
            
            # 검증 (validation 데이터가 있는 경우만)
            val_loader = data_loader.get_val_loader()
            if val_loader is not None:
                val_metrics = self.validate_epoch(data_loader)
                monitor_loss = val_metrics['total_loss']
            else:
                # validation이 없으면 train loss로 모니터링
                val_metrics = train_metrics.copy()
                val_metrics = {f"val_{k}" if not k.startswith('val_') else k: v for k, v in val_metrics.items()}
                monitor_loss = train_metrics['total_loss']
            
            # 스케줄러 업데이트
            self.scheduler.step(monitor_loss)
            
            # 메트릭 저장
            training_history['train_loss'].append(train_metrics['total_loss'])
            training_history['val_loss'].append(val_metrics.get('total_loss', train_metrics['total_loss']))
            training_history['train_reconstruction'].append(train_metrics['reconstruction_loss'])
            training_history['val_reconstruction'].append(val_metrics.get('reconstruction_loss', train_metrics['reconstruction_loss']))
            training_history['anomaly_threshold'].append(val_metrics.get('anomaly_threshold', 0.5))
            
            # 로깅
            self._log_epoch_metrics(epoch, train_metrics, val_metrics)
            
            # 최고 모델 저장 (NaN 체크 추가)
            if not (torch.isnan(torch.tensor(monitor_loss)) or torch.isinf(torch.tensor(monitor_loss))):
                if monitor_loss < self.best_loss:
                    self.best_loss = monitor_loss
                    self.patience_counter = 0
                    
                    best_model_path = os.path.join(save_dir, 'best_model.pt')
                    self.save_checkpoint(best_model_path, epoch, val_metrics)
                    self.logger.info(f"New best model saved: {monitor_loss:.4f}")
                else:
                    self.patience_counter += 1
            else:
                self.logger.warning(f"Monitor loss is NaN/Inf: {monitor_loss}, skipping best model update")
            
            # 정기 저장
            if (epoch + 1) % save_every == 0:
                checkpoint_path = os.path.join(save_dir, f'checkpoint_epoch_{epoch+1}.pt')
                self.save_checkpoint(checkpoint_path, epoch, val_metrics)
            
            # Early stopping
            if self.patience_counter >= self.model_config.patience:
                self.logger.info(f"Early stopping at epoch {epoch}")
                break
        
        # 최종 모델 저장
        final_model_path = os.path.join(save_dir, 'final_model.pt')
        self.save_checkpoint(final_model_path, epoch, val_metrics)
        
        # 학습 기록 저장
        history_path = os.path.join(save_dir, 'training_history.pt')
        torch.save(training_history, history_path)
        
        self.logger.info("Training completed")
        
        if self.writer:
            self.writer.close()
        
        return training_history
    
    def save_checkpoint(self, path: str, epoch: int, metrics: Dict[str, float]):
        """체크포인트 저장."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_loss': self.best_loss,
            'metrics': metrics,
            'model_config': self.model_config.to_dict(),
            'anomaly_threshold': self.model.anomaly_threshold.item()
        }
        
        torch.save(checkpoint, path)
    
    def load_checkpoint(self, path: str) -> Dict[str, Any]:
        """체크포인트 로드."""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.current_epoch = checkpoint['epoch']
        self.best_loss = checkpoint['best_loss']
        
        self.logger.info(f"Checkpoint loaded from epoch {self.current_epoch}")
        
        return checkpoint
    
    def _save_training_checkpoint(self, batch_idx: int):
        """Save training checkpoint with current state."""
        checkpoint_data = {
            'epoch': self.current_epoch,
            'batch_idx': batch_idx,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_loss': self.best_loss,
            'patience_counter': self.patience_counter
        }
        
        with open(self.training_checkpoint_file, 'w') as f:
            # Save only non-tensor data to JSON
            json_data = {
                'epoch': self.current_epoch,
                'batch_idx': batch_idx,
                'best_loss': self.best_loss,
                'patience_counter': self.patience_counter
            }
            json.dump(json_data, f)
        
        # Save model states separately
        model_checkpoint_path = os.path.join(self.checkpoint_dir, f'model_checkpoint_epoch_{self.current_epoch}.pt')
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict()
        }, model_checkpoint_path)
    
    def _load_training_checkpoint(self) -> Optional[Dict[str, Any]]:
        """Load training checkpoint if available."""
        if not os.path.exists(self.training_checkpoint_file):
            return None
        
        try:
            with open(self.training_checkpoint_file, 'r') as f:
                checkpoint_data = json.load(f)
            
            # Load model states
            model_checkpoint_path = os.path.join(self.checkpoint_dir, f'model_checkpoint_epoch_{checkpoint_data["epoch"]}.pt')
            if os.path.exists(model_checkpoint_path):
                model_checkpoint = torch.load(model_checkpoint_path, map_location=self.device)
                
                self.model.load_state_dict(model_checkpoint['model_state_dict'])
                self.optimizer.load_state_dict(model_checkpoint['optimizer_state_dict'])
                self.scheduler.load_state_dict(model_checkpoint['scheduler_state_dict'])
                
                self.current_epoch = checkpoint_data['epoch']
                self.best_loss = checkpoint_data['best_loss']
                self.patience_counter = checkpoint_data['patience_counter']
                
                self.logger.info(f"Training checkpoint loaded from epoch {self.current_epoch}, batch {checkpoint_data['batch_idx']}")
                return checkpoint_data
            
        except Exception as e:
            self.logger.warning(f"Failed to load training checkpoint: {e}")
        
        return None
    
    def _clear_training_checkpoint(self):
        """Clear training checkpoint after successful completion."""
        if os.path.exists(self.training_checkpoint_file):
            os.remove(self.training_checkpoint_file)
        
        # Remove intermediate results
        import shutil
        if os.path.exists(self.intermediate_results_dir):
            shutil.rmtree(self.intermediate_results_dir)
            os.makedirs(self.intermediate_results_dir, exist_ok=True)
        
        self.logger.info("Training checkpoints cleared")
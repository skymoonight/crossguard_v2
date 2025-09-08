"""CrossGuard V2 Evaluator - Comprehensive evaluation metrics and analysis."""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, confusion_matrix
from sklearn.manifold import TSNE
from typing import Dict, List, Any, Tuple, Optional
import pandas as pd
import os
from tqdm import tqdm

from models.crossguard_v2 import CrossGuardV2
from .data_loader import CrossGuardDataLoader


class CrossGuardEvaluator:
    """CrossGuard V2 평가기."""
    
    def __init__(self, model: CrossGuardV2, device: str = 'cuda'):
        """
        Args:
            model: 평가할 CrossGuard V2 모델
            device: 평가 디바이스
        """
        self.model = model.to(device)
        self.device = device
        
    def evaluate_model(self, data_loader: CrossGuardDataLoader, 
                      threshold_percentiles: List[float] = [90, 95, 99],
                      save_dir: Optional[str] = None) -> Dict[str, Any]:
        """포괄적인 모델 평가."""
        self.model.eval()
        
        results = {
            'reconstruction_metrics': {},
            'anomaly_detection_metrics': {},
            'branch_analysis': {},
            'embedding_analysis': {},
            'threshold_analysis': {}
        }
        
        # 데이터 수집
        all_data = self._collect_evaluation_data(data_loader)
        
        # 1. 재구성 성능 평가
        results['reconstruction_metrics'] = self._evaluate_reconstruction(all_data)
        
        # 2. 이상 탐지 성능 평가
        results['anomaly_detection_metrics'] = self._evaluate_anomaly_detection(
            all_data, threshold_percentiles
        )
        
        # 3. 브랜치별 분석
        results['branch_analysis'] = self._analyze_branches(all_data)
        
        # 4. 임베딩 분석
        results['embedding_analysis'] = self._analyze_embeddings(all_data)
        
        # 5. 임계값 분석
        results['threshold_analysis'] = self._analyze_thresholds(all_data, threshold_percentiles)
        
        # 6. 시각화 생성 (save_dir이 제공된 경우)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            self._generate_visualizations(all_data, results, save_dir)
        
        return results
    
    def _collect_evaluation_data(self, data_loader: CrossGuardDataLoader) -> Dict[str, List]:
        """평가용 데이터 수집."""
        test_loader = data_loader.get_test_loader()
        
        data = {
            'anomaly_scores': [],
            'global_scores': [],
            'graph_embeddings': [],
            'sequence_embeddings': [],
            'fused_embeddings': [],
            'graph_reconstruction_errors': [],
            'sequence_reconstruction_errors': [],
            'branch_agreements': [],
            'feature_scores': [],
            'confidence_scores': [],
            'graph_ids': []
        }
        
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Collecting evaluation data"):
                batch = self._move_batch_to_device(batch)
                
                for i, graph in enumerate(batch['graphs']):
                    seq_data = {
                        'input_ids': batch['sequences']['input_ids'][i:i+1],
                        'attention_mask': batch['sequences']['attention_mask'][i:i+1]
                    }
                    
                    # 모델 출력
                    outputs = self.model(graph, seq_data, return_detailed=True)
                    detection_result = self.model.detect_anomalies(graph, seq_data)
                    
                    # 데이터 수집
                    data['anomaly_scores'].extend(detection_result['anomaly_score'])
                    data['global_scores'].extend(detection_result['anomaly_score'])
                    data['graph_embeddings'].append(outputs['graph_outputs']['graph_embedding'].cpu())
                    data['sequence_embeddings'].append(outputs['sequence_outputs']['sequence_embedding'].cpu())
                    data['fused_embeddings'].append(outputs['fused_embedding'].cpu())
                    data['graph_reconstruction_errors'].append(detection_result['graph_reconstruction_error'])
                    data['sequence_reconstruction_errors'].append(detection_result['sequence_reconstruction_error'])
                    data['branch_agreements'].extend(detection_result['branch_agreement'])
                    data['feature_scores'].append(detection_result['feature_scores'])
                    data['confidence_scores'].extend(detection_result['confidence'])
                    data['graph_ids'].extend([batch['graph_ids'][i]])
        
        return data
    
    def _move_batch_to_device(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """배치를 디바이스로 이동."""
        graphs = [graph.to(self.device) for graph in batch['graphs']]
        sequences = {
            'input_ids': batch['sequences']['input_ids'].to(self.device),
            'attention_mask': batch['sequences']['attention_mask'].to(self.device),
            'sequence_lengths': batch['sequences']['sequence_lengths']
        }
        
        return {
            'graphs': graphs,
            'sequences': sequences,
            'graph_ids': batch['graph_ids'],
            'batch_size': batch['batch_size']
        }
    
    def _evaluate_reconstruction(self, data: Dict[str, List]) -> Dict[str, float]:
        """재구성 성능 평가."""
        graph_errors = np.array(data['graph_reconstruction_errors'])
        sequence_errors = np.array(data['sequence_reconstruction_errors'])
        
        metrics = {
            'graph_reconstruction_mean': float(np.mean(graph_errors)),
            'graph_reconstruction_std': float(np.std(graph_errors)),
            'graph_reconstruction_median': float(np.median(graph_errors)),
            'sequence_reconstruction_mean': float(np.mean(sequence_errors)),
            'sequence_reconstruction_std': float(np.std(sequence_errors)),
            'sequence_reconstruction_median': float(np.median(sequence_errors)),
            'total_reconstruction_mean': float(np.mean(graph_errors + sequence_errors)),
            'reconstruction_correlation': float(np.corrcoef(graph_errors, sequence_errors)[0, 1])
        }
        
        return metrics
    
    def _evaluate_anomaly_detection(self, data: Dict[str, List], 
                                   threshold_percentiles: List[float]) -> Dict[str, Any]:
        """이상 탐지 성능 평가."""
        scores = np.array(data['anomaly_scores'])
        
        metrics = {}
        
        # 각 임계값에 대한 성능
        for percentile in threshold_percentiles:
            threshold = np.percentile(scores, percentile)
            predictions = scores > threshold
            
            # 기본 통계
            anomaly_rate = np.mean(predictions)
            
            metrics[f'threshold_{percentile}'] = {
                'threshold_value': float(threshold),
                'anomaly_rate': float(anomaly_rate),
                'num_anomalies': int(np.sum(predictions))
            }
        
        # 분포 통계
        metrics['score_statistics'] = {
            'mean': float(np.mean(scores)),
            'std': float(np.std(scores)),
            'median': float(np.median(scores)),
            'min': float(np.min(scores)),
            'max': float(np.max(scores)),
            'percentile_95': float(np.percentile(scores, 95)),
            'percentile_99': float(np.percentile(scores, 99))
        }
        
        return metrics
    
    def _analyze_branches(self, data: Dict[str, List]) -> Dict[str, Any]:
        """브랜치별 분석."""
        agreements = np.array(data['branch_agreements'])
        graph_errors = np.array(data['graph_reconstruction_errors'])
        sequence_errors = np.array(data['sequence_reconstruction_errors'])
        
        analysis = {
            'branch_agreement_stats': {
                'mean': float(np.mean(agreements)),
                'std': float(np.std(agreements)),
                'median': float(np.median(agreements)),
                'low_agreement_rate': float(np.mean(agreements < 0.5))  # 낮은 합의 비율
            },
            
            'reconstruction_comparison': {
                'graph_better_rate': float(np.mean(graph_errors < sequence_errors)),
                'sequence_better_rate': float(np.mean(sequence_errors < graph_errors)),
                'similar_rate': float(np.mean(np.abs(graph_errors - sequence_errors) < 0.1))
            },
            
            'agreement_correlation': {
                'with_graph_error': float(np.corrcoef(agreements, graph_errors)[0, 1]),
                'with_sequence_error': float(np.corrcoef(agreements, sequence_errors)[0, 1])
            }
        }
        
        return analysis
    
    def _analyze_embeddings(self, data: Dict[str, List]) -> Dict[str, Any]:
        """임베딩 분석."""
        # 임베딩 텐서 수집
        graph_embs = torch.stack(data['graph_embeddings'])
        sequence_embs = torch.stack(data['sequence_embeddings'])
        fused_embs = torch.stack(data['fused_embeddings'])
        
        analysis = {
            'embedding_similarities': {
                'graph_sequence_similarity': float(torch.mean(
                    torch.cosine_similarity(graph_embs, sequence_embs, dim=1)
                )),
                'graph_fused_similarity': float(torch.mean(
                    torch.cosine_similarity(graph_embs, fused_embs, dim=1)
                )),
                'sequence_fused_similarity': float(torch.mean(
                    torch.cosine_similarity(sequence_embs, fused_embs, dim=1)
                ))
            },
            
            'embedding_norms': {
                'graph_norm_mean': float(torch.mean(torch.norm(graph_embs, dim=1))),
                'sequence_norm_mean': float(torch.mean(torch.norm(sequence_embs, dim=1))),
                'fused_norm_mean': float(torch.mean(torch.norm(fused_embs, dim=1)))
            },
            
            'embedding_diversity': {
                'graph_std': float(torch.mean(torch.std(graph_embs, dim=0))),
                'sequence_std': float(torch.mean(torch.std(sequence_embs, dim=0))),
                'fused_std': float(torch.mean(torch.std(fused_embs, dim=0)))
            }
        }
        
        return analysis
    
    def _analyze_thresholds(self, data: Dict[str, List], 
                           threshold_percentiles: List[float]) -> Dict[str, Any]:
        """임계값 분석."""
        scores = np.array(data['anomaly_scores'])
        confidence_scores = np.array(data['confidence_scores'])
        
        analysis = {
            'optimal_thresholds': {},
            'confidence_analysis': {}
        }
        
        # 각 임계값에서의 신뢰도 분석
        for percentile in threshold_percentiles:
            threshold = np.percentile(scores, percentile)
            predictions = scores > threshold
            
            # 예측된 이상치들의 신뢰도
            if np.any(predictions):
                anomaly_confidence = np.mean(confidence_scores[predictions])
                normal_confidence = np.mean(confidence_scores[~predictions])
            else:
                anomaly_confidence = 0.0
                normal_confidence = np.mean(confidence_scores)
            
            analysis['optimal_thresholds'][f'percentile_{percentile}'] = {
                'threshold': float(threshold),
                'anomaly_confidence': float(anomaly_confidence),
                'normal_confidence': float(normal_confidence),
                'confidence_separation': float(anomaly_confidence - normal_confidence)
            }
        
        # 전반적인 신뢰도 분석
        analysis['confidence_analysis'] = {
            'mean_confidence': float(np.mean(confidence_scores)),
            'std_confidence': float(np.std(confidence_scores)),
            'high_confidence_rate': float(np.mean(confidence_scores > 0.8)),
            'low_confidence_rate': float(np.mean(confidence_scores < 0.3))
        }
        
        return analysis
    
    def _generate_visualizations(self, data: Dict[str, List], 
                               results: Dict[str, Any], save_dir: str):
        """시각화 생성."""
        plt.style.use('seaborn-v0_8')
        
        # 1. 이상 점수 분포
        self._plot_anomaly_score_distribution(data, save_dir)
        
        # 2. 재구성 오류 비교
        self._plot_reconstruction_comparison(data, save_dir)
        
        # 3. 브랜치 합의 분석
        self._plot_branch_agreement_analysis(data, save_dir)
        
        # 4. 임베딩 t-SNE
        self._plot_embedding_tsne(data, save_dir)
        
        # 5. 특징별 이상 점수
        self._plot_feature_scores(data, save_dir)
        
        # 6. 신뢰도 분석
        self._plot_confidence_analysis(data, save_dir)
    
    def _plot_anomaly_score_distribution(self, data: Dict[str, List], save_dir: str):
        """이상 점수 분포 시각화."""
        scores = np.array(data['anomaly_scores'])
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # 히스토그램
        ax1.hist(scores, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        ax1.axvline(np.percentile(scores, 95), color='red', linestyle='--', 
                   label='95th percentile')
        ax1.axvline(np.percentile(scores, 99), color='orange', linestyle='--', 
                   label='99th percentile')
        ax1.set_xlabel('Anomaly Score')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Anomaly Score Distribution')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 박스플롯
        ax2.boxplot(scores, vert=True)
        ax2.set_ylabel('Anomaly Score')
        ax2.set_title('Anomaly Score Box Plot')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'anomaly_score_distribution.png'), dpi=300)
        plt.close()
    
    def _plot_reconstruction_comparison(self, data: Dict[str, List], save_dir: str):
        """재구성 오류 비교 시각화."""
        graph_errors = np.array(data['graph_reconstruction_errors'])
        sequence_errors = np.array(data['sequence_reconstruction_errors'])
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # 산점도
        ax1.scatter(graph_errors, sequence_errors, alpha=0.6, s=20)
        ax1.plot([0, max(graph_errors.max(), sequence_errors.max())], 
                [0, max(graph_errors.max(), sequence_errors.max())], 
                'r--', label='y=x')
        ax1.set_xlabel('Graph Reconstruction Error')
        ax1.set_ylabel('Sequence Reconstruction Error')
        ax1.set_title('Reconstruction Error Comparison')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 분포 비교
        ax2.hist(graph_errors, bins=30, alpha=0.5, label='Graph', color='blue')
        ax2.hist(sequence_errors, bins=30, alpha=0.5, label='Sequence', color='red')
        ax2.set_xlabel('Reconstruction Error')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Reconstruction Error Distributions')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'reconstruction_comparison.png'), dpi=300)
        plt.close()
    
    def _plot_branch_agreement_analysis(self, data: Dict[str, List], save_dir: str):
        """브랜치 합의 분석 시각화."""
        agreements = np.array(data['branch_agreements'])
        anomaly_scores = np.array(data['anomaly_scores'])
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # 합의도 분포
        ax1.hist(agreements, bins=30, alpha=0.7, color='green', edgecolor='black')
        ax1.axvline(np.mean(agreements), color='red', linestyle='-', 
                   label=f'Mean: {np.mean(agreements):.3f}')
        ax1.axvline(0.5, color='orange', linestyle='--', label='Low Agreement Threshold')
        ax1.set_xlabel('Branch Agreement')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Branch Agreement Distribution')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 합의도 vs 이상 점수
        ax2.scatter(agreements, anomaly_scores, alpha=0.6, s=20)
        ax2.set_xlabel('Branch Agreement')
        ax2.set_ylabel('Anomaly Score')
        ax2.set_title('Agreement vs Anomaly Score')
        ax2.grid(True, alpha=0.3)
        
        # 상관관계 표시
        correlation = np.corrcoef(agreements, anomaly_scores)[0, 1]
        ax2.text(0.05, 0.95, f'Correlation: {correlation:.3f}', 
                transform=ax2.transAxes, bbox=dict(boxstyle="round", facecolor='white'))
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'branch_agreement_analysis.png'), dpi=300)
        plt.close()
    
    def _plot_embedding_tsne(self, data: Dict[str, List], save_dir: str):
        """임베딩 t-SNE 시각화."""
        # 샘플 수 제한 (t-SNE 성능 고려)
        max_samples = 1000
        if len(data['graph_embeddings']) > max_samples:
            indices = np.random.choice(len(data['graph_embeddings']), max_samples, replace=False)
            graph_embs = torch.stack([data['graph_embeddings'][i] for i in indices])
            sequence_embs = torch.stack([data['sequence_embeddings'][i] for i in indices])
            fused_embs = torch.stack([data['fused_embeddings'][i] for i in indices])
        else:
            graph_embs = torch.stack(data['graph_embeddings'])
            sequence_embs = torch.stack(data['sequence_embeddings'])
            fused_embs = torch.stack(data['fused_embeddings'])
        
        # t-SNE 변환
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        
        # 각 임베딩에 대해 t-SNE 적용
        graph_tsne = tsne.fit_transform(graph_embs.numpy())
        sequence_tsne = tsne.fit_transform(sequence_embs.numpy())
        fused_tsne = tsne.fit_transform(fused_embs.numpy())
        
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))
        
        # 그래프 임베딩
        scatter1 = ax1.scatter(graph_tsne[:, 0], graph_tsne[:, 1], 
                              c=range(len(graph_tsne)), cmap='viridis', alpha=0.7, s=20)
        ax1.set_title('Graph Embeddings (t-SNE)')
        ax1.set_xlabel('t-SNE 1')
        ax1.set_ylabel('t-SNE 2')
        
        # 시퀀스 임베딩
        scatter2 = ax2.scatter(sequence_tsne[:, 0], sequence_tsne[:, 1], 
                              c=range(len(sequence_tsne)), cmap='plasma', alpha=0.7, s=20)
        ax2.set_title('Sequence Embeddings (t-SNE)')
        ax2.set_xlabel('t-SNE 1')
        ax2.set_ylabel('t-SNE 2')
        
        # 융합 임베딩
        scatter3 = ax3.scatter(fused_tsne[:, 0], fused_tsne[:, 1], 
                              c=range(len(fused_tsne)), cmap='coolwarm', alpha=0.7, s=20)
        ax3.set_title('Fused Embeddings (t-SNE)')
        ax3.set_xlabel('t-SNE 1')
        ax3.set_ylabel('t-SNE 2')
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'embedding_tsne.png'), dpi=300)
        plt.close()
    
    def _plot_feature_scores(self, data: Dict[str, List], save_dir: str):
        """특징별 이상 점수 시각화."""
        if not data['feature_scores']:
            return
        
        feature_scores = np.array(data['feature_scores'])  # [n_samples, n_features]
        
        # 특징별 평균 점수
        mean_scores = np.mean(feature_scores, axis=0)
        feature_names = [f'Feature {i+1}' for i in range(len(mean_scores))]
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        
        # 특징별 평균 점수 바차트
        bars = ax1.bar(range(len(mean_scores)), mean_scores, color='skyblue', edgecolor='black')
        ax1.set_xlabel('Security Features')
        ax1.set_ylabel('Average Anomaly Score')
        ax1.set_title('Average Anomaly Score by Security Feature')
        ax1.set_xticks(range(len(mean_scores)))
        ax1.set_xticklabels(feature_names, rotation=45, ha='right')
        ax1.grid(True, alpha=0.3)
        
        # 가장 높은 점수 특징들 하이라이트
        top_features = np.argsort(mean_scores)[-5:]
        for i in top_features:
            bars[i].set_color('red')
            bars[i].set_alpha(0.8)
        
        # 특징 점수 히트맵 (샘플 수 제한)
        max_samples = 100
        if len(feature_scores) > max_samples:
            sample_indices = np.random.choice(len(feature_scores), max_samples, replace=False)
            heatmap_data = feature_scores[sample_indices]
        else:
            heatmap_data = feature_scores
        
        im = ax2.imshow(heatmap_data.T, cmap='YlOrRd', aspect='auto')
        ax2.set_xlabel('Samples')
        ax2.set_ylabel('Security Features')
        ax2.set_title('Feature Scores Heatmap')
        ax2.set_yticks(range(len(feature_names)))
        ax2.set_yticklabels(feature_names)
        
        # 컬러바 추가
        plt.colorbar(im, ax=ax2)
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'feature_scores.png'), dpi=300)
        plt.close()
    
    def _plot_confidence_analysis(self, data: Dict[str, List], save_dir: str):
        """신뢰도 분석 시각화."""
        confidence_scores = np.array(data['confidence_scores'])
        anomaly_scores = np.array(data['anomaly_scores'])
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # 신뢰도 분포
        ax1.hist(confidence_scores, bins=30, alpha=0.7, color='purple', edgecolor='black')
        ax1.axvline(np.mean(confidence_scores), color='red', linestyle='-', 
                   label=f'Mean: {np.mean(confidence_scores):.3f}')
        ax1.set_xlabel('Confidence Score')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Confidence Score Distribution')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 신뢰도 vs 이상 점수
        ax2.scatter(confidence_scores, anomaly_scores, alpha=0.6, s=20)
        ax2.set_xlabel('Confidence Score')
        ax2.set_ylabel('Anomaly Score')
        ax2.set_title('Confidence vs Anomaly Score')
        ax2.grid(True, alpha=0.3)
        
        # 상관관계 표시
        correlation = np.corrcoef(confidence_scores, anomaly_scores)[0, 1]
        ax2.text(0.05, 0.95, f'Correlation: {correlation:.3f}', 
                transform=ax2.transAxes, bbox=dict(boxstyle="round", facecolor='white'))
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'confidence_analysis.png'), dpi=300)
        plt.close()
    
    def generate_evaluation_report(self, results: Dict[str, Any], 
                                 save_path: str) -> str:
        """평가 보고서 생성."""
        report = []
        report.append("# CrossGuard V2 Evaluation Report\n")
        report.append(f"Generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        
        # 재구성 메트릭
        recon = results['reconstruction_metrics']
        report.append("## Reconstruction Performance")
        report.append(f"- Graph Reconstruction Error: {recon['graph_reconstruction_mean']:.4f} ± {recon['graph_reconstruction_std']:.4f}")
        report.append(f"- Sequence Reconstruction Error: {recon['sequence_reconstruction_mean']:.4f} ± {recon['sequence_reconstruction_std']:.4f}")
        report.append(f"- Reconstruction Correlation: {recon['reconstruction_correlation']:.4f}\n")
        
        # 이상 탐지 메트릭
        anomaly = results['anomaly_detection_metrics']
        report.append("## Anomaly Detection Performance")
        stats = anomaly['score_statistics']
        report.append(f"- Average Anomaly Score: {stats['mean']:.4f} ± {stats['std']:.4f}")
        report.append(f"- Score Range: [{stats['min']:.4f}, {stats['max']:.4f}]")
        
        for key, value in anomaly.items():
            if key.startswith('threshold_'):
                percentile = key.split('_')[1]
                report.append(f"- {percentile}th Percentile Threshold: {value['threshold_value']:.4f} ({value['anomaly_rate']:.2%} anomaly rate)")
        report.append("")
        
        # 브랜치 분석
        branch = results['branch_analysis']
        report.append("## Branch Analysis")
        agreement_stats = branch['branch_agreement_stats']
        report.append(f"- Average Branch Agreement: {agreement_stats['mean']:.4f} ± {agreement_stats['std']:.4f}")
        report.append(f"- Low Agreement Rate: {agreement_stats['low_agreement_rate']:.2%}")
        
        recon_comp = branch['reconstruction_comparison']
        report.append(f"- Graph Better Rate: {recon_comp['graph_better_rate']:.2%}")
        report.append(f"- Sequence Better Rate: {recon_comp['sequence_better_rate']:.2%}")
        report.append(f"- Similar Performance Rate: {recon_comp['similar_rate']:.2%}\n")
        
        # 임베딩 분석
        embedding = results['embedding_analysis']
        report.append("## Embedding Analysis")
        similarities = embedding['embedding_similarities']
        report.append(f"- Graph-Sequence Similarity: {similarities['graph_sequence_similarity']:.4f}")
        report.append(f"- Graph-Fused Similarity: {similarities['graph_fused_similarity']:.4f}")
        report.append(f"- Sequence-Fused Similarity: {similarities['sequence_fused_similarity']:.4f}\n")
        
        # 신뢰도 분석
        confidence = results['threshold_analysis']['confidence_analysis']
        report.append("## Confidence Analysis")
        report.append(f"- Average Confidence: {confidence['mean_confidence']:.4f}")
        report.append(f"- High Confidence Rate (>0.8): {confidence['high_confidence_rate']:.2%}")
        report.append(f"- Low Confidence Rate (<0.3): {confidence['low_confidence_rate']:.2%}")
        
        # 보고서 저장
        report_text = "\n".join(report)
        with open(save_path, 'w') as f:
            f.write(report_text)
        
        return report_text
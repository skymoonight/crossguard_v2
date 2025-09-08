"""Main training script for CrossGuard V2."""

import os
import sys
import argparse
import logging
import torch
import json
from datetime import datetime

from config import DataConfig, ModelConfig
from models import CrossGuardV2
from preprocessing import UnifiedPreprocessor
from training import CrossGuardDataLoader, CrossGuardTrainer, CrossGuardEvaluator


def setup_logging(log_dir: str, level: str = "INFO"):
    """로깅 설정."""
    os.makedirs(log_dir, exist_ok=True)
    
    log_file = os.path.join(log_dir, 'training.log')
    
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    return logging.getLogger(__name__)


def main():
    """메인 학습 함수."""
    parser = argparse.ArgumentParser(description='CrossGuard V2 Training')
    
    # 데이터 관련 인자
    parser.add_argument('--data-path', type=str, required=True,
                       help='CADETS E3 데이터셋 경로')
    parser.add_argument('--cache-path', type=str, default=None,
                       help='전처리된 데이터 캐시 경로')
    parser.add_argument('--force-preprocess', action='store_true',
                       help='전처리 강제 재실행')
    
    # 모델 관련 인자
    parser.add_argument('--model-config', type=str, default=None,
                       help='모델 설정 JSON 파일 경로')
    parser.add_argument('--fusion-method', type=str, default='attention',
                       choices=['attention', 'gated', 'concat'],
                       help='크로스 모달 융합 방법')
    parser.add_argument('--hidden-dim', type=int, default=256,
                       help='융합 레이어 은닉 차원')
    
    # 학습 관련 인자
    parser.add_argument('--epochs', type=int, default=100,
                       help='학습 에폭 수')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='배치 크기')
    parser.add_argument('--gradient-accumulation-steps', type=int, default=4,
                       help='그래디언트 누적 스텝 수 (메모리 절약)')
    parser.add_argument('--learning-rate', type=float, default=0.0001,
                       help='학습률')
    parser.add_argument('--weight-decay', type=float, default=0.01,
                       help='가중치 감쇠')
    parser.add_argument('--patience', type=int, default=10,
                       help='Early stopping patience')
    
    # 출력 관련 인자
    parser.add_argument('--output-dir', type=str, required=True,
                       help='출력 디렉토리')
    parser.add_argument('--experiment-name', type=str, default=None,
                       help='실험 이름')
    parser.add_argument('--save-every', type=int, default=10,
                       help='모델 저장 주기')
    
    # 로깅 관련 인자
    parser.add_argument('--log-level', type=str, default='INFO',
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       help='로깅 레벨')
    parser.add_argument('--use-tensorboard', action='store_true',
                       help='TensorBoard 사용')
    parser.add_argument('--use-wandb', action='store_true',
                       help='Weights & Biases 사용')
    parser.add_argument('--wandb-project', type=str, default='crossguard_v2',
                       help='W&B 프로젝트 이름')
    
    # 디바이스 관련 인자
    parser.add_argument('--device', type=str, default='auto',
                       help='학습 디바이스 (auto, cpu, cuda)')
    parser.add_argument('--num-workers', type=int, default=4,
                       help='데이터 로더 워커 수')
    
    # 평가 관련 인자
    parser.add_argument('--evaluate-only', action='store_true',
                       help='학습 없이 평가만 수행')
    parser.add_argument('--checkpoint-path', type=str, default=None,
                       help='평가용 체크포인트 경로')
    
    args = parser.parse_args()
    
    # 디바이스 설정
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    
    print(f"Using device: {device}")
    if args.gradient_accumulation_steps > 1:
        print(f"Gradient accumulation steps: {args.gradient_accumulation_steps}")
        print(f"Effective batch size: {args.batch_size * args.gradient_accumulation_steps}")
    
    # 실험 디렉토리 설정
    if args.experiment_name:
        experiment_dir = os.path.join(args.output_dir, args.experiment_name)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        experiment_dir = os.path.join(args.output_dir, f"crossguard_v2_{timestamp}")
    
    os.makedirs(experiment_dir, exist_ok=True)
    
    # 로깅 설정
    logger = setup_logging(experiment_dir, args.log_level)
    logger.info("=== CrossGuard V2 Training Started ===")
    logger.info(f"Experiment directory: {experiment_dir}")
    logger.info(f"Arguments: {vars(args)}")
    
    try:
        # 1. 데이터 설정 및 전처리
        logger.info("Step 1: Data preprocessing")
        data_config = DataConfig()
        data_config.raw_data_path = args.data_path
        
        # cache_path는 별도로 사용, processed_data_path는 디렉토리 경로 유지
        cache_path = args.cache_path if args.cache_path else os.path.join(data_config.processed_data_path, "kairos_style_cache.pkl")
        
        # 전처리 실행
        preprocessor = UnifiedPreprocessor(data_config)
        
        # 캐시가 이미 있으면 직접 로드
        if not args.force_preprocess and os.path.exists(cache_path):
            logger.info(f"Loading existing cache from {cache_path}")
            import pickle
            with open(cache_path, 'rb') as f:
                unified_data = pickle.load(f)
        else:
            unified_data = preprocessor.preprocess_kairos_style(force_rebuild=args.force_preprocess)
        
        # Updated data structure handling
        logger.info(f"Training pairs: {len(unified_data['train'])}")
        logger.info(f"Test graphs: {len(unified_data['test']['graphs'])}")
        logger.info(f"Test sequences: {len(unified_data['test']['sequences'])}")
        logger.info(f"Test labels: {len(unified_data['test']['labels'])}")
        logger.info(f"Vocabulary size: {unified_data['vocab_info']['vocab_size']}")
        
        # 2. 모델 설정
        logger.info("Step 2: Model configuration")
        if args.model_config:
            with open(args.model_config, 'r') as f:
                model_config_dict = json.load(f)
            model_config = ModelConfig(**model_config_dict)
        else:
            model_config = ModelConfig()
        
        # 명령행 인자로 설정 오버라이드
        model_config.fusion_method = args.fusion_method
        model_config.fusion_hidden_dim = args.hidden_dim
        model_config.learning_rate = args.learning_rate
        model_config.weight_decay = args.weight_decay
        model_config.max_epochs = args.epochs
        model_config.patience = args.patience
        model_config.transformer_vocab_size = unified_data['vocab_info']['vocab_size']
        
        # KAIROS 스타일 데이터에 맞게 배치 크기 조정
        # 시간창 기반 데이터이므로 일반 배치 크기 사용
        model_config.batch_size = args.batch_size
        logger.info(f"Using batch_size={args.batch_size} for time window training data")
        
        # 설정 저장
        config_save_path = os.path.join(experiment_dir, 'model_config.json')
        with open(config_save_path, 'w') as f:
            config_dict = model_config.to_dict()
            config_dict['gradient_accumulation_steps'] = args.gradient_accumulation_steps
            config_dict['effective_batch_size'] = model_config.batch_size * args.gradient_accumulation_steps
            json.dump(config_dict, f, indent=2)
        
        # 3. 모델 초기화
        logger.info("Step 3: Model initialization")
        model = CrossGuardV2(model_config, data_config)
        model_summary = model.get_model_summary()
        
        logger.info(f"Total parameters: {model_summary['total_parameters']:,}")
        logger.info(f"TGN parameters: {model_summary['tgn_branch_parameters']:,}")
        logger.info(f"Transformer parameters: {model_summary['transformer_branch_parameters']:,}")
        logger.info(f"Fusion parameters: {model_summary['fusion_parameters']:,}")
        
        # 4. 데이터 로더 생성
        logger.info("Step 4: Data loader creation")
        data_loader = CrossGuardDataLoader(
            unified_data, 
            batch_size=model_config.batch_size,  # 조정된 배치 크기 사용
            num_workers=args.num_workers
        )
        
        data_info = data_loader.get_data_info()
        logger.info(f"Data loader info: {data_info}")
        
        # 5. 평가만 수행하는 경우
        if args.evaluate_only:
            logger.info("Step 5: Evaluation only")
            if not args.checkpoint_path:
                raise ValueError("Checkpoint path required for evaluation")
            
            evaluator = CrossGuardEvaluator(model, device)
            
            # 체크포인트 로드
            checkpoint = torch.load(args.checkpoint_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            logger.info(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
            
            # 평가 실행
            eval_dir = os.path.join(experiment_dir, 'evaluation')
            results = evaluator.evaluate_model(data_loader, save_dir=eval_dir)
            
            # 보고서 생성
            report_path = os.path.join(eval_dir, 'evaluation_report.md')
            report = evaluator.generate_evaluation_report(results, report_path)
            logger.info(f"Evaluation report saved: {report_path}")
            
            return
        
        # 6. 트레이너 설정 및 학습
        logger.info("Step 5: Training setup")
        
        trainer = CrossGuardTrainer(model, model_config, data_config, device,
                                  gradient_accumulation_steps=args.gradient_accumulation_steps)
        
        # 모델을 디바이스로 이동한 후 vocab 정보 설정 (디바이스 이동 후에 설정해야 함)
        trainer.model.set_vocab_info(unified_data['vocab_info'])
        logger.info("Vocab info set to model")
        
        # 로깅 설정
        trainer.setup_logging(
            log_dir=experiment_dir,
            use_tensorboard=args.use_tensorboard,
            use_wandb=args.use_wandb,
            wandb_project=args.wandb_project
        )
        
        # 체크포인트 로드 (재시작하는 경우)
        if args.checkpoint_path:
            checkpoint = trainer.load_checkpoint(args.checkpoint_path)
            logger.info(f"Resumed from epoch {checkpoint['epoch']}")
        
        # 학습 실행
        logger.info("Step 6: Training execution")
        training_history = trainer.train(
            data_loader=data_loader,
            num_epochs=args.epochs,
            save_dir=experiment_dir,
            save_every=args.save_every
        )
        
        logger.info("Training completed successfully")
        
        # 7. 최종 평가
        logger.info("Step 7: Final evaluation")
        evaluator = CrossGuardEvaluator(model, device)
        
        eval_dir = os.path.join(experiment_dir, 'final_evaluation')
        results = evaluator.evaluate_model(data_loader, save_dir=eval_dir)
        
        # 평가 보고서 생성
        report_path = os.path.join(eval_dir, 'final_evaluation_report.md')
        report = evaluator.generate_evaluation_report(results, report_path)
        
        logger.info("=== CrossGuard V2 Training Completed Successfully ===")
        logger.info(f"Results saved in: {experiment_dir}")
        logger.info(f"Best validation loss: {trainer.best_loss:.4f}")
        logger.info(f"Final evaluation report: {report_path}")
        
        # 결과 요약 출력
        print("\n=== Training Summary ===")
        print(f"Experiment: {experiment_dir}")
        print(f"Best validation loss: {trainer.best_loss:.4f}")
        print(f"Total epochs: {trainer.current_epoch + 1}")
        print(f"Model parameters: {model_summary['total_parameters']:,}")
        print(f"Final evaluation: {report_path}")
        
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
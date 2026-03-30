#!/usr/bin/env python3

"""Entry point for training and evaluation."""
import argparse
import os
import sys
import json
import random
import numpy as np
import torch
from datetime import datetime
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def set_random_seed(seed=42):
    """Set random seed."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
from training.config import Config
from training.trainer import MultiSensorTrainer
from training.data_loader import create_multi_sensor_data_loaders
from models.KFilterNet_multifusion import KFilterNet_multifusion
from models.KFilterNet_multifusion_stepInput import KFilterNet_multifusion_stepInput

def parse_args():
    """Parse args."""
    parser = argparse.ArgumentParser(description='Train Multi-Sensor Kalman Filter Network')
    parser.add_argument('--model_type', type=str, default='KFilterNet_multifusion', choices=['KFilterNet_multifusion', 'KFilterNet_multifusion_stepInput'], help='Model type for multi-sensor fusion')
    parser.add_argument('--epochs', type=int, default=150, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--device', type=str, default='cpu', help='Device: auto, cuda, cpu')
    parser.add_argument('--force_regenerate', action='store_true', help='Force regenerate training data')
    parser.add_argument('--train_samples', type=int, default=5000, help='Number of training samples')
    parser.add_argument('--val_samples', type=int, default=1000, help='Number of validation samples')
    parser.add_argument('--test_samples', type=int, default=2000, help='Number of test samples')
    parser.add_argument('--dataset_name', type=str, default='multi_ca_only', choices=['multi_complex_noise', 'multi_fixed_noise', 'multi_ca_only'], help='Dataset name for multi-sensor fusion')
    parser.add_argument('--max_sensors', type=int, default=4, help='Maximum number of sensors')
    parser.add_argument('--min_sensors', type=int, default=1, help='Minimum number of sensors')
    parser.add_argument('--hidden_dim', type=int, default=128, help='Hidden dimension')
    parser.add_argument('--num_layers', type=int, default=3, help='Number of layers')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    parser.add_argument('--output_dir', type=str, default='outputs', help='Output directory')
    parser.add_argument('--experiment_name', type=str, default=None, help='Experiment name (auto-generated if not provided)')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    parser.add_argument('--eval_only', action='store_true', help='Only run evaluation')
    parser.add_argument('--model_path', type=str, default=None, help='Path to model for evaluation')
    return parser.parse_args()

def create_config(args):
    """Create config."""
    config = Config()
    config.training.epochs = args.epochs
    config.training.batch_size = args.batch_size
    config.training.learning_rate = args.learning_rate
    config.training.device = args.device
    config.data.force_regenerate = args.force_regenerate
    config.data.train_samples = args.train_samples
    config.data.val_samples = args.val_samples
    config.data.test_samples = args.test_samples
    config.data.dataset_name = args.dataset_name
    config.data.max_sensors = args.max_sensors
    config.data.min_sensors = args.min_sensors
    config.model.model_type = args.model_type
    config.model.hidden_dim = args.hidden_dim
    config.model.num_layers = args.num_layers
    config.model.dropout = args.dropout
    if args.experiment_name is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        args.experiment_name = f'{args.model_type}_S{args.max_sensors}_{timestamp}'
    config.training.output_dir = os.path.join(args.output_dir, args.experiment_name)
    return (config, args)

def create_model(config):
    """Create model."""
    if config.model.model_type == 'KFilterNet_multifusion':
        model = KFilterNet_multifusion(config)
    elif config.model.model_type == 'KFilterNet_multifusion_stepInput':
        model = KFilterNet_multifusion_stepInput(config)
    else:
        raise ValueError(f'Unknown model type: {config.model.model_type}')
    return model

def setup_device(device_str):
    """Setup device."""
    if device_str == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = device_str
    if device == 'cuda' and (not torch.cuda.is_available()):
        print('CUDA not available, falling back to CPU')
        device = 'cpu'
    return device

def main():
    """Main."""
    args = parse_args()
    config, args = create_config(args)
    set_random_seed(42)
    device = setup_device(args.device)
    config.training.device = device
    print('=' * 80)
    print('Multi-Sensor Kalman Filter Network Training Configuration')
    print('=' * 80)
    print(f'Model Type: {config.model.model_type}')
    print(f'Dataset Name: {config.data.dataset_name}')
    print(f'Motion Modes: {config.data.motion_modes}')
    print(f'Device: {device}')
    print(f'Max Sensors: {config.data.max_sensors}')
    print(f'Min Sensors: {config.data.min_sensors}')
    print(f'Sensor Dropout Prob: {config.data.sensor_dropout_prob}')
    print(f'Data Augmentation: {config.data.enable_data_augmentation}')
    print(f'Enable Impulse Noise: {config.data.enable_impulse_noise}')
    print(f'Enable Correlated Noise: {config.data.enable_correlated_noise}')
    print(f'Epochs: {config.training.epochs}')
    print(f'Batch Size: {config.training.batch_size}')
    print(f'Learning Rate: {config.training.learning_rate}')
    print(f'Output Dir: {config.training.output_dir}')
    print('=' * 80)
    os.makedirs(config.training.output_dir, exist_ok=True)
    config_path = os.path.join(config.training.output_dir, 'config.yaml')
    config.save_yaml(config_path)
    print('\nCreating data loaders...')
    train_loader, val_loader, test_loader = create_multi_sensor_data_loaders(config, force_regenerate=config.data.force_regenerate, data_augmentation=config.data.enable_data_augmentation)
    print('Creating model...')
    model = create_model(config)
    total_params = sum((p.numel() for p in model.parameters()))
    trainable_params = sum((p.numel() for p in model.parameters() if p.requires_grad))
    print(f'Model Parameters: {total_params:,} (Trainable: {trainable_params:,})')
    trainer = MultiSensorTrainer(config, model, device=device)
    if args.eval_only:
        if args.model_path and os.path.exists(args.model_path):
            trainer.load_checkpoint(args.model_path)
            print(f'Loaded model from {args.model_path}')
        elif os.path.exists(trainer.best_model_path):
            trainer.load_checkpoint(trainer.best_model_path)
            print(f'Loaded best model from {trainer.best_model_path}')
        print('\nRunning evaluation...')
        test_results = trainer.evaluate(test_loader)
        results_path = os.path.join(config.training.output_dir, 'evaluation_results.json')
        with open(results_path, 'w') as f:
            json.dump(test_results, f, indent=2)
        print(f'Evaluation results saved to {results_path}')
        return
    if args.resume:
        if os.path.exists(args.resume):
            trainer.load_checkpoint(args.resume)
            print(f'Resumed training from {args.resume}')
        else:
            print(f'Warning: Checkpoint {args.resume} not found, starting from scratch')
    try:
        print('\nStarting training...')
        train_history, val_history = trainer.train(train_loader, val_loader)
        print('\nTraining completed successfully!')
        print(f'Results saved to: {config.training.output_dir}')
        plot_path = os.path.join(config.training.output_dir, 'training_history.png')
        trainer.plot_training_history(save_path=plot_path)
        print('\nEvaluating best model on test set...')
        test_results = trainer.evaluate(test_loader)
        final_config = {'model_type': config.model.model_type, 'total_params': total_params, 'trainable_params': trainable_params, 'max_sensors': config.data.max_sensors, 'min_sensors': config.data.min_sensors, 'sensor_dropout_prob': config.data.sensor_dropout_prob, 'data_augmentation': config.data.enable_data_augmentation, 'final_train_loss': train_history['total_loss'][-1] if train_history['total_loss'] else None, 'final_val_loss': val_history['total_loss'][-1] if val_history['total_loss'] else None, 'best_val_loss': trainer.best_val_loss, 'epochs_completed': trainer.current_epoch + 1, 'test_results': test_results}
        with open(os.path.join(config.training.output_dir, 'final_results.json'), 'w') as f:
            json.dump(final_config, f, indent=2)
        print(f'Final results saved to {config.training.output_dir}')
    except KeyboardInterrupt:
        print('\nTraining interrupted by user')
        trainer.save_checkpoint(is_best=False)
        print(f'Interrupted checkpoint saved to {config.training.output_dir}')
    except Exception as e:
        print(f'\nTraining failed with error: {str(e)}')
        import traceback
        traceback.print_exc()
        trainer.save_checkpoint(is_best=False)
        print(f'Error checkpoint saved to {config.training.output_dir}')
        raise
if __name__ == '__main__':
    main()

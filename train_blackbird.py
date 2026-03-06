"""
Training script for Blackbird dataset
Usage: python train_blackbird.py [--device cuda:0] [--load_ckpt]
"""
import sys
import os

# Run training with Blackbird configuration
if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Train AirIMU on Blackbird dataset')
    parser.add_argument('--device', type=str, default='cuda:0', help='Device to use (cuda:0 or cpu)')
    parser.add_argument('--load_ckpt', action='store_true', help='Load checkpoint if exists')
    parser.add_argument('--log', action='store_true', default=True, help='Enable wandb logging')
    
    args = parser.parse_args()
    
    # Build command
    cmd_args = [
        'python', 'train.py',
        '--config', 'configs/exp/Blackbird/codenet.conf',
        '--device', args.device
    ]
    
    if args.load_ckpt:
        cmd_args.append('--load_ckpt')
    
    if not args.log:
        cmd_args.append('--log')
    
    print("=" * 60)
    print("Training AirIMU on Blackbird Dataset")
    print("=" * 60)
    print(f"Command: {' '.join(cmd_args)}")
    print("=" * 60)
    
    # Execute training
    os.system(' '.join(cmd_args))

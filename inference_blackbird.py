"""
Inference script for Blackbird dataset
Usage: python inference_blackbird.py [--device cuda:0] [--seqlen 1000]
"""
import sys
import os

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Run inference on Blackbird dataset')
    parser.add_argument('--device', type=str, default='cuda:0', help='Device to use')
    parser.add_argument('--seqlen', type=int, default=1000, help='Sequence length')
    parser.add_argument('--load', type=str, default=None, help='Checkpoint name (default: best_model.ckpt)')
    
    args = parser.parse_args()
    
    cmd_args = [
        'python', 'inference.py',
        '--config', 'configs/exp/Blackbird/codenet.conf',
        '--device', args.device,
        '--seqlen', str(args.seqlen)
    ]
    
    if args.load:
        cmd_args.extend(['--load', args.load])
    
    print("=" * 60)
    print("Running Inference on Blackbird Dataset")
    print("=" * 60)
    print(f"Command: {' '.join(cmd_args)}")
    print("=" * 60)
    
    os.system(' '.join(cmd_args))

"""
Evaluation script for Blackbird dataset
Usage: python eval_blackbird.py [--device cuda:0] [--seqlen 1000]
"""
import sys
import os

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate on Blackbird dataset')
    parser.add_argument('--device', type=str, default='cuda:0', help='Device to use')
    parser.add_argument('--seqlen', type=int, default=1000, help='Sequence length')
    parser.add_argument('--gtrot', action='store_true', default=True, help='Use GT rotation')
    parser.add_argument('--gtinit', action='store_true', default=True, help='Use GT init state')
    
    args = parser.parse_args()
    
    cmd_args = [
        'python', 'eval.py',
        '--config', 'configs/exp/Blackbird/codenet.conf',
        '--device', args.device,
        '--seqlen', str(args.seqlen)
    ]
    
    if not args.gtrot:
        cmd_args.append('--gtrot')
    
    if not args.gtinit:
        cmd_args.append('--gtinit')
    
    print("=" * 60)
    print("Evaluating on Blackbird Dataset")
    print("=" * 60)
    print(f"Command: {' '.join(cmd_args)}")
    print("=" * 60)
    
    os.system(' '.join(cmd_args))

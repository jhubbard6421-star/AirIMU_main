"""
Test script for Blackbird dataset loader
"""
import sys
import os
sys.path.insert(0, os.path.abspath('.'))

import torch
from datasets import Blackbird

# Test loading a single sequence
print("=" * 60)
print("Testing Blackbird Dataset Loader")
print("=" * 60)

data_root = "./data/Blackbird"
data_name = "seq_00"

print(f"\nLoading sequence: {data_name}")
seq = Blackbird(data_root, data_name, interpolate=True)

print(f"\nSequence length: {seq.get_length()}")
print(f"Data keys: {list(seq.data.keys())}")

# Check data shapes
print("\n" + "=" * 60)
print("Data Shapes:")
print("=" * 60)
for key in ['time', 'acc', 'gyro', 'dt', 'gt_translation', 'gt_orientation', 'velocity']:
    if key in seq.data:
        data = seq.data[key]
        if hasattr(data, 'shape'):
            print(f"{key:20s}: {data.shape}")
        else:
            print(f"{key:20s}: {type(data)}")

# Check data ranges
print("\n" + "=" * 60)
print("Data Statistics:")
print("=" * 60)
print(f"Time range: {seq.data['time'][0]:.3f} - {seq.data['time'][-1]:.3f} seconds")
print(f"Duration: {(seq.data['time'][-1] - seq.data['time'][0]):.3f} seconds")
print(f"Acc range: [{seq.data['acc'].min():.3f}, {seq.data['acc'].max():.3f}] m/s^2")
print(f"Gyro range: [{seq.data['gyro'].min():.3f}, {seq.data['gyro'].max():.3f}] rad/s")
print(f"Position range: [{seq.data['gt_translation'].min():.3f}, {seq.data['gt_translation'].max():.3f}] m")
print(f"Velocity range: [{seq.data['velocity'].min():.3f}, {seq.data['velocity'].max():.3f}] m/s")

# Test with dataset wrapper
print("\n" + "=" * 60)
print("Testing with SeqeuncesDataset:")
print("=" * 60)

from pyhocon import ConfigFactory
from datasets import SeqeuncesDataset
import torch.utils.data as Data

config_path = "configs/datasets/Blackbird/Blackbird_1000.conf"
if os.path.exists(config_path):
    conf = ConfigFactory.parse_file(config_path)
    
    print("\nCreating training dataset...")
    train_dataset = SeqeuncesDataset(data_set_config=conf.train)
    print(f"Training dataset length: {len(train_dataset)}")
    
    print("\nCreating evaluation dataset...")
    eval_dataset = SeqeuncesDataset(data_set_config=conf.eval)
    print(f"Evaluation dataset length: {len(eval_dataset)}")
    
    # Test getting a sample
    print("\nTesting data sample:")
    sample = train_dataset[0]
    for key in ['acc', 'gyro', 'dt', 'gt_pos', 'gt_rot', 'gt_vel']:
        if key in sample:
            print(f"{key:15s}: {sample[key].shape}")
    
    print("\n" + "=" * 60)
    print("Blackbird dataset loader test PASSED!")
    print("=" * 60)
else:
    print(f"Config file not found: {config_path}")

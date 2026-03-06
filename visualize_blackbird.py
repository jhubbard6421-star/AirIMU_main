"""
Standalone visualization script for Blackbird trajectory results
Visualizes predicted trajectory vs ground truth after running inference

Usage:
    python visualize_blackbird.py --exp experiments/Blackbird/codenet --seqlen 1000
"""
import os
import sys
import argparse
import torch
import numpy as np
import pypose as pp
import torch.utils.data as Data
from pyhocon import ConfigFactory

sys.path.insert(0, os.path.abspath('.'))

from datasets import SeqInfDataset, SeqDataset, imu_seq_collate
from utils import CPU_Unpickler, integrate
from utils.visualize_state import visualize_trajectory, visualize_rotations, visualize_state_error

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Visualize Blackbird trajectory results')
    parser.add_argument('--exp', type=str, default='experiments/Blackbird/codenet', 
                        help='Experiment directory containing net_output.pickle')
    parser.add_argument('--seqlen', type=int, default=1000, help='Sequence length')
    parser.add_argument('--device', type=str, default='cpu', help='Device to use')
    parser.add_argument('--savedir', type=str, default='./result/blackbird_viz', 
                        help='Directory to save visualizations')
    parser.add_argument('--usegtrot', action='store_true', help='Use GT rotation for gravity compensation')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Blackbird Trajectory Visualization")
    print("=" * 60)
    
    # Load configuration
    config = ConfigFactory.parse_file('configs/datasets/Blackbird/Blackbird_1000.conf')
    dataset_conf = config.inference
    
    # Load network output
    net_result_path = os.path.join(args.exp, 'net_output.pickle')
    if not os.path.isfile(net_result_path):
        print(f"ERROR: Network output not found: {net_result_path}")
        print("Please run inference first:")
        print(f"  python inference.py --config configs/exp/Blackbird/codenet.conf --seqlen {args.seqlen}")
        sys.exit(1)
    
    print(f"\nLoading network output from: {net_result_path}")
    with open(net_result_path, 'rb') as handle:
        inference_state_load = CPU_Unpickler(handle).load()
    
    # Create output directory
    os.makedirs(args.savedir, exist_ok=True)
    print(f"Saving visualizations to: {args.savedir}\n")
    
    # Process each sequence
    for data_conf in dataset_conf.data_list:
        for data_name in data_conf.data_drive:
            if data_name not in inference_state_load:
                print(f"Skipping {data_name} (not in inference results)")
                continue
            
            print(f"\nProcessing: {data_name}")
            print("-" * 60)
            
            # Load dataset
            dataset = SeqDataset(
                data_conf.data_root, data_name, args.device, 
                name=data_conf.name, duration=args.seqlen, 
                step_size=args.seqlen, drop_last=False, conf=dataset_conf
            )
            loader = Data.DataLoader(dataset=dataset, batch_size=1, 
                                    collate_fn=imu_seq_collate, shuffle=False, drop_last=False)
            
            init = dataset.get_init_value()
            gravity = dataset.get_gravity()
            
            # Integrate raw IMU
            integrator_raw = pp.module.IMUPreintegrator(
                init['pos'], init['rot'], init['vel'], gravity=gravity, reset=False
            ).to(args.device).double()
            
            outstate = integrate(
                integrator_raw, loader, init, 
                device=args.device, gtinit=False, save_full_traj=True,
                use_gt_rot=args.usegtrot
            )
            
            # Integrate corrected IMU
            inference_state = inference_state_load[data_name]
            dataset_inf = SeqInfDataset(
                data_conf.data_root, data_name, inference_state, 
                device=args.device, name=data_conf.name,
                duration=args.seqlen, step_size=args.seqlen, drop_last=False, conf=dataset_conf
            )
            infloader = Data.DataLoader(dataset=dataset_inf, batch_size=1, 
                                       collate_fn=imu_seq_collate, shuffle=False, drop_last=True)
            
            integrator_inf = pp.module.IMUPreintegrator(
                init['pos'], init['rot'], init['vel'], gravity=gravity, reset=False
            ).to(args.device).double()
            
            infstate = integrate(
                integrator_inf, infloader, init, 
                device=args.device, gtinit=False, save_full_traj=True,
                use_gt_rot=args.usegtrot
            )
            
            # Compute errors
            pos_err_raw = outstate['pos_dist'][0].mean().item()
            pos_err_air = infstate['pos_dist'][0].mean().item()
            rot_err_raw = outstate['rot_dist'][0].mean().item() * 180 / np.pi
            rot_err_air = infstate['rot_dist'][0].mean().item() * 180 / np.pi
            
            print(f"Position Error - Raw: {pos_err_raw:.3f}m, AirIMU: {pos_err_air:.3f}m")
            print(f"Rotation Error - Raw: {rot_err_raw:.3f}°, AirIMU: {rot_err_air:.3f}°")
            
            # Generate visualizations
            print(f"Generating trajectory plots...")
            visualize_trajectory(data_name, args.savedir, outstate, infstate)
            
            print(f"Generating orientation plots...")
            visualize_rotations(
                data_name, 
                outstate['orientations_gt'][0], 
                outstate['orientations'][0], 
                infstate['orientations'][0], 
                save_folder=args.savedir
            )
            
            print(f"✓ Saved visualizations for {data_name}")
    
    print("\n" + "=" * 60)
    print(f"Visualization complete! Check: {args.savedir}")
    print("=" * 60)
    print("\nGenerated files:")
    print("  - *_trajectory_xy.png  (2D trajectory, top view)")
    print("  - *_trajectory_xz.png  (2D trajectory, side view)")
    print("  - *_trajectory_yz.png  (2D trajectory, front view)")
    print("  - *_trajectory_3d.png  (3D trajectory)")
    print("  - *_orientation_compare.png  (Roll/Pitch/Yaw comparison)")

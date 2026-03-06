import os
import torch
import numpy as np
import pypose as pp
from utils import qinterp
from .dataset import Sequence

class Blackbird(Sequence):
    """
    Blackbird dataset loader
    IMU data: timestamp(us), wx, wy, wz, ax, ay, az (body frame)
    GT poses: timestamp(us), x, y, z, qw, qx, qy, qz (NED frame)
    """
    def __init__(self, data_root, data_name, interpolate=True, calib=False, **kwargs):
        super(Blackbird, self).__init__()
        (
            self.data_root, self.data_name,
            self.data,
            self.ts,
            self.targets,
            self.orientations,
            self.gt_pos,
            self.gt_ori,
        ) = (data_root, data_name, dict(), None, None, None, None, None)
        
        self.gravity = torch.tensor([0., 0., 9.81007], dtype=torch.float64)
        
        data_path = os.path.join(data_root, data_name)
        self.load_imu(data_path)
        self.load_gt(data_path)
        
        # Interpolate GT to IMU timestamps
        if interpolate:
            t_start = np.max([self.data['gt_time'][0], self.data['time'][0]])
            t_end = np.min([self.data['gt_time'][-1], self.data['time'][-1]])
            
            idx_start_imu = np.searchsorted(self.data['time'], t_start)
            idx_start_gt = np.searchsorted(self.data['gt_time'], t_start)
            
            idx_end_imu = np.searchsorted(self.data['time'], t_end, 'right')
            idx_end_gt = np.searchsorted(self.data['gt_time'], t_end, 'right')
            
            for k in ['gt_time', 'pos', 'quat']:
                self.data[k] = self.data[k][idx_start_gt:idx_end_gt]
            
            for k in ['time', 'acc', 'gyro']:
                self.data[k] = self.data[k][idx_start_imu:idx_end_imu]
            
            # Interpolate GT to IMU timestamps
            self.data["gt_orientation"] = self.interp_rot(self.data['time'], self.data['gt_time'], self.data['quat'])
            self.data["gt_translation"] = self.interp_xyz(self.data['time'], self.data['gt_time'], self.data['pos'])
            
            # Compute velocity from positions
            self.data["velocity"] = self.compute_velocity(self.data["gt_translation"], self.data["time"])
        else:
            self.data["gt_orientation"] = pp.SO3(torch.tensor(self.data['quat']))
            self.data['gt_translation'] = torch.tensor(self.data['pos'])
            self.data["velocity"] = self.compute_velocity(self.data["gt_translation"], self.data["time"])
        
        # Convert time to torch tensors
        self.data["time"] = torch.tensor(self.data["time"])
        self.data["gt_time"] = torch.tensor(self.data["gt_time"])
        self.data['dt'] = (self.data["time"][1:] - self.data["time"][:-1])[:,None]
        self.data["mask"] = torch.ones(self.data["time"].shape[0], dtype=torch.bool)
        
        # Convert IMU data to torch tensors
        self.data["gyro"] = torch.tensor(self.data["gyro"])
        self.data["acc"] = torch.tensor(self.data["acc"])
        
        print(f"loaded: {data_path}, calib: {calib}, interpolate: {interpolate}, length: {self.get_length()}")
    
    def get_length(self):
        return self.data['time'].shape[0]
    
    def load_imu(self, folder):
        """Load IMU data: timestamp(us), wx, wy, wz, ax, ay, az"""
        imu_data = np.loadtxt(os.path.join(folder, "imu_data.csv"), dtype=float, delimiter=',')
        self.data["time"] = imu_data[:, 0] / 1e6  # Convert microseconds to seconds
        self.data["gyro"] = imu_data[:, 1:4]  # wx, wy, wz [rad/s]
        self.data["acc"] = imu_data[:, 4:7]   # ax, ay, az [m/s^2]
    
    def load_gt(self, folder):
        """Load ground truth: timestamp(us), x, y, z, qw, qx, qy, qz"""
        gt_data = np.loadtxt(os.path.join(folder, "groundTruthPoses.csv"), dtype=float, delimiter=',')
        self.data["gt_time"] = gt_data[:, 0] / 1e6  # Convert microseconds to seconds
        self.data["pos"] = gt_data[:, 1:4]  # x, y, z
        # Convert qw, qx, qy, qz to x, y, z, w format for pypose
        quat_wxyz = gt_data[:, 4:8]  # qw, qx, qy, qz
        self.data['quat'] = np.zeros_like(quat_wxyz)
        self.data['quat'][:, 0] = quat_wxyz[:, 0]  # w
        self.data['quat'][:, 1:4] = quat_wxyz[:, 1:4]  # x, y, z
    
    def interp_rot(self, time, opt_time, quat):
        """Interpolate rotation using quaternion interpolation"""
        imu_dt = torch.Tensor(time - opt_time[0])
        gt_dt = torch.Tensor(opt_time - opt_time[0])
        
        quat = torch.tensor(quat)
        quat = qinterp(quat, gt_dt, imu_dt).double()
        
        # Convert w,x,y,z to x,y,z,w for pypose SO3
        rot = torch.zeros_like(quat)
        rot[:, 3] = quat[:, 0]  # w
        rot[:, :3] = quat[:, 1:]  # x, y, z
        
        return pp.SO3(rot)
    
    def interp_xyz(self, time, opt_time, xyz):
        """Interpolate position"""
        intep_x = np.interp(time, xp=opt_time, fp=xyz[:, 0])
        intep_y = np.interp(time, xp=opt_time, fp=xyz[:, 1])
        intep_z = np.interp(time, xp=opt_time, fp=xyz[:, 2])
        
        inte_xyz = np.stack([intep_x, intep_y, intep_z]).transpose()
        return torch.tensor(inte_xyz)
    
    def compute_velocity(self, positions, timestamps):
        """Compute velocity from positions using finite differences"""
        vel = torch.zeros_like(positions)
        if len(positions) > 1:
            dt = timestamps[1:] - timestamps[:-1]
            dt = dt[:, None] if dt.ndim == 1 else dt
            vel[:-1] = (positions[1:] - positions[:-1]) / dt
            vel[-1] = vel[-2]  # Copy last velocity
        return vel

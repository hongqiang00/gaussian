import torch
import numpy as np
from scene.cameras import Camera
from utils.graphics_utils import getWorld2View2

class RegisteredCamera(Camera):
    def __init__(self, colmap_id, R, T, FoVx, FoVy, image, gt_alpha_mask,
                 image_name, uid, data_device, is_source, outline_mask,
                 registration_R=None, registration_T=None):
        # 输入的R,T是从世界坐标系到相机坐标系的变换
        # 为了进行配准变换，我们需要先转换到世界坐标系表示，进行变换后再转回相机坐标系
        
        # 如果提供了配准参数，则应用变换
        # if registration_R is not None and registration_T is not None:
        #     # 确保配准参数是torch tensor
        #     if isinstance(registration_R, np.ndarray):
        #         reg_R = torch.from_numpy(registration_R).float()
        #     else:
        #         reg_R = registration_R.float() if torch.is_tensor(registration_R) else torch.eye(3).float()
                
        #     if isinstance(registration_T, np.ndarray):
        #         reg_T = torch.from_numpy(registration_T).float()
        #     else:
        #         reg_T = registration_T.float() if torch.is_tensor(registration_T) else torch.zeros(3).float()
            
        #     # 确保在同一个设备上并移到CUDA
        #     if not reg_R.is_cuda:
        #         reg_R = reg_R.cuda()
        #     if not reg_T.is_cuda:
        #         reg_T = reg_T.cuda()
                
        #     # 输入的R,T表示世界到相机的变换
        #     # 先转换为相机到世界的变换
        #     R_world_to_cam = torch.from_numpy(R).float().cuda() if isinstance(R, np.ndarray) else R.float().cuda()
        #     T_world_to_cam = torch.from_numpy(T).float().cuda() if isinstance(T, np.ndarray) else T.float().cuda()
            
        #     # 构建世界到相机的4x4变换矩阵
        #     world_to_cam = torch.eye(4, device=R_world_to_cam.device, dtype=torch.float32)
        #     world_to_cam[:3, :3] = R_world_to_cam
        #     world_to_cam[:3, 3] = T_world_to_cam
            
        #     # 转换为相机到世界的变换
        #     cam_to_world = torch.inverse(world_to_cam)
            
        #     # 构建配准变换矩阵（从配准坐标系到目标坐标系）
        #     registration_transform = torch.eye(4, device=reg_R.device, dtype=torch.float32)
        #     registration_transform[:3, :3] = reg_R
        #     registration_transform[:3, 3] = reg_T
            
        #     # 应用配准变换：新相机位姿 = 相机到世界 × 配准变换
        #     # 这表示将配准坐标系中的点先变换到世界坐标系，再变换到相机坐标系
        #     new_cam_to_world = torch.matmul(registration_transform,cam_to_world)
            
        #     # 转换回世界到相机的表示
        #     new_world_to_cam = torch.inverse(new_cam_to_world)
            
        #     # 更新相机参数
        #     R = new_world_to_cam[:3, :3].detach().cpu().numpy()
        #     T = new_world_to_cam[:3, 3].detach().cpu().numpy()
        
        # 调用父类构造函数，确保传递所有必需的参数
        super().__init__(colmap_id=colmap_id, R=R, T=T, FoVx=FoVx, FoVy=FoVy, 
                         image=image, gt_alpha_mask=gt_alpha_mask,
                         image_name=image_name, uid=uid, 
                         trans=np.array([0.0, 0.0, 0.0]), scale=1.0, 
                         data_device=data_device, is_source=is_source, 
                         outline_mask=outline_mask)
        self.registration_R = registration_R
        self.registration_T = registration_T
        # print(f"Registered Camera: {self.registration_R,self.registration_T}")
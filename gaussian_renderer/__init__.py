#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import math
import numpy as np
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene.gaussian_model import GaussianModel
from utils.sh_utils import eval_sh

def render(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, override_color = None):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
    # print(f"Rendering camera: {type(viewpoint_camera)}, image_name: {getattr(viewpoint_camera, 'image_name', 'unknown')}")
    # print(f"Has registration_R: {hasattr(viewpoint_camera, 'registration_R')}")
    # if hasattr(viewpoint_camera, 'registration_R'):
    #     print(f"Registration_R is None: {viewpoint_camera.registration_R is None}")

    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass
 
    # 动态应用配准变换（如果相机支持）
    if hasattr(viewpoint_camera, 'registration_R') and hasattr(viewpoint_camera, 'registration_T') and \
       viewpoint_camera.registration_R is not None and viewpoint_camera.registration_T is not None:

        # 获取配准参数
        reg_R = pc.registration_R
        reg_T = pc.registration_T
        print(f"registration_transform: {reg_R,reg_T}")        
        # reg_R = torch.eye(3, dtype=torch.float32).cuda()
        # reg_T = torch.zeros(3, dtype=torch.float32).cuda()        
        # 如果是numpy数组，转换为tensor
        if isinstance(reg_R, np.ndarray):
            reg_R = torch.from_numpy(reg_R).float().cuda()
        if isinstance(reg_T, np.ndarray):
            reg_T = torch.from_numpy(reg_T).float().cuda()
            
        # 构建配准变换矩阵
        registration_transform = torch.cat([
            torch.cat([reg_R, reg_T.unsqueeze(1)], dim=1),
            torch.tensor([[0, 0, 0, 1]], device=reg_R.device, dtype=reg_R.dtype)
        ], dim=0)
    
        # print(f"registration_transform: {registration_transform}")
        world_view_transform = torch.matmul(registration_transform,viewpoint_camera.world_view_transform)
        projmatrix = torch.matmul(world_view_transform,viewpoint_camera.projection_matrix)  
    else:
        # 使用原始的相机参数
        world_view_transform = viewpoint_camera.world_view_transform
        projmatrix = viewpoint_camera.full_proj_transform

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=world_view_transform,
        projmatrix=projmatrix,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz
    means2D = screenspace_points
    opacity = pc.get_opacity

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        scales = pc.get_scaling
        rotations = pc.get_rotation

    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    shs = None
    colors_precomp = None
    if override_color is None:
        if pipe.convert_SHs_python:
            shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree+1)**2)
            dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1))
            dir_pp_normalized = dir_pp/dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            shs = pc.get_features
    else:
        colors_precomp = override_color

    # Rasterize visible Gaussians to image, obtain their radii (on screen). 
    rendered_image, radii = rasterizer(
        means3D = means3D,
        means2D = means2D,
        shs = shs,
        colors_precomp = colors_precomp,
        opacities = opacity,
        scales = scales,
        rotations = rotations,
        cov3D_precomp = cov3D_precomp)

    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    return {"render": rendered_image,
            "viewspace_points": screenspace_points,
            "visibility_filter" : radii > 0,
            "radii": radii}
# ... existing code ...

def render_with_transform(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, 
                         transform_matrix=None, scaling_modifier = 1.0, separate_sh = False, 
                         override_color = None, use_trained_exp=False):
    """
    Render the scene with an additional transformation matrix applied to the camera.
    
    Background tensor (bg_color) must be on GPU!
    """
    
    # Apply transformation if provided
    if transform_matrix is not None:
        # Save original matrices
        original_world_view = viewpoint_camera.world_view_transform.clone()
        original_full_proj = viewpoint_camera.full_proj_transform.clone()
        original_camera_center = viewpoint_camera.camera_center.clone()
        
        # Apply transformation
        w2v = viewpoint_camera.world_view_transform.transpose(0, 1).cpu().numpy()
        transformed_w2v = transform_matrix @ w2v
        viewpoint_camera.world_view_transform = torch.from_numpy(transformed_w2v.transpose()).float().cuda()
        viewpoint_camera.full_proj_transform = (viewpoint_camera.world_view_transform.unsqueeze(0).bmm(
            viewpoint_camera.projection_matrix.unsqueeze(0))).squeeze(0)
        viewpoint_camera.camera_center = viewpoint_camera.world_view_transform.inverse()[3, :3]
    
    # Call standard render function
    result = render(viewpoint_camera, pc, pipe, bg_color, scaling_modifier, separate_sh, override_color, use_trained_exp)
    
    # Restore original matrices if transformation was applied
    if transform_matrix is not None:
        viewpoint_camera.world_view_transform = original_world_view
        viewpoint_camera.full_proj_transform = original_full_proj
        viewpoint_camera.camera_center = original_camera_center
    
    return result

# ... existing code ...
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

import os
import torch
from random import randint
from utils.loss_utils import l1_loss, ssim
from gaussian_renderer import render, render_with_transform
import sys
from scene import Scene
from scene.gaussian_model import GaussianModel
from utils.general_utils import safe_state
import uuid
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, OptimizationParams
import numpy as np
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False
def transform_camera_pose(camera, transformation_matrix):
    """
    Apply transformation matrix to camera pose
    """
    # Get current world to view matrix
    w2v = camera.world_view_transform.transpose(0, 1).cpu().numpy()
    
    # Apply transformation
    transformed_w2v = transformation_matrix @ w2v
    
    # Convert back to torch and update camera
    camera.world_view_transform = torch.from_numpy(transformed_w2v.transpose()).float().cuda()
    camera.full_proj_transform = (camera.world_view_transform.unsqueeze(0).bmm(camera.projection_matrix.unsqueeze(0))).squeeze(0)
    
    # Update camera center
    camera.camera_center = camera.world_view_transform.inverse()[3, :3]

def registration(source_path_a, source_path_b, model_path_a, model_path_b, initial_transform, opt, pipe):
    """
    Main registration function
    """
    print("Setting up registration...")
    
    # Load model A (to be registered)
    gaussians_a = GaussianModel(opt.sh_degree)
    scene_a = Scene(ModelParams(None, source_path=source_path_a, model_path=model_path_a), gaussians_a, load_iteration=-1, shuffle=False)
    
    # Load model B (reference)
    gaussians_b = GaussianModel(opt.sh_degree)
    scene_b = Scene(ModelParams(None, source_path=source_path_b, model_path=model_path_b), gaussians_b, load_iteration=-1, shuffle=False)
    
    # Setup optimizer for Q (refinement transformation)
    # Initialize Q as identity matrix
    Q = torch.eye(4, requires_grad=True, device="cuda")
    optimizer = torch.optim.Adam([Q], lr=opt.position_lr_init)
    
    # Background color
    bg_color = [1, 1, 1] if opt.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    
    # Prepare camera lists
    cameras_a = scene_a.getTrainCameras()
    cameras_b = scene_b.getTrainCameras()
    
    # Ensure same number of cameras
    assert len(cameras_a) == len(cameras_b), "Number of cameras in both models must match"
    
    # Training loop
    print("Starting registration optimization...")
    progress_bar = tqdm(range(opt.iterations), desc="Registration progress")
    ema_loss_for_log = 0.0
    
    for iteration in range(1, opt.iterations + 1):
        # Select a random camera
        rand_idx = randint(0, len(cameras_a) - 1)
        camera_a = cameras_a[rand_idx]
        camera_b = cameras_b[rand_idx]
        
        # Combine initial transformation T with current refinement Q
        current_transform = initial_transform @ Q.detach().cpu().numpy()
        
        # Render both scenes
        render_a = render_with_transform(camera_a, gaussians_a, pipe, background, current_transform)
        render_b = render(camera_b, gaussians_b, pipe, background)
        
        # Extract images
        image_a = render_a["render"]
        image_b = render_b["render"]
        
        # Calculate loss
        Ll1 = l1_loss(image_a, image_b)
        ssim_loss = ssim(image_a, image_b)
        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_loss)
        
        # Backpropagate
        loss.backward()
        
        # Update Q
        optimizer.step()
        optimizer.zero_grad()
        
        # Update progress bar
        with torch.no_grad():
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()
        
        # Logging
        if iteration % 1000 == 0:
            print(f"\n[ITER {iteration}] Loss: {loss.item():.6f}")
            print(f"Current Q matrix:\n{Q.detach().cpu().numpy()}")
    
    # Save final transformation
    final_transform = Q.detach().cpu().numpy()
    np.save(os.path.join(model_path_a, "refinement_transform.npy"), final_transform)
    total_transform = initial_transform @ final_transform
    np.save(os.path.join(model_path_a, "total_transform.npy"), total_transform)
    print(f"Refinement transformation matrix saved to {os.path.join(model_path_a, 'refinement_transform.npy')}")
    print(f"Total transformation matrix saved to {os.path.join(model_path_a, 'total_transform.npy')}")
    print(f"Final Q matrix:\n{final_transform}")
    
    return final_transform

def prepare_output_and_logger(args):    
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])
        
    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="3DGS Registration Script")
    lp = ModelParams(parser, sentinel=True)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    
    # Add registration specific arguments
    parser.add_argument('--model_path_a', type=str, required=True, help="Path to model A")
    parser.add_argument('--model_path_b', type=str, required=True, help="Path to model B")
    parser.add_argument('--source_path_a', type=str, required=True, help="Source path for model A")
    parser.add_argument('--source_path_b', type=str, required=True, help="Source path for model B")
    parser.add_argument('--transform_matrix', type=str, required=True, 
                        help="Path to initial transformation matrix (4x4 numpy array)")
    parser.add_argument("--iterations", type=int, default=7000)
    parser.add_argument("--lambda_dssim", type=float, default=0.2)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7_000])
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(sys.argv[1:])
    
    # Load initial transformation matrix
    initial_transform = np.load(args.transform_matrix)
    
    print("Starting 3DGS Registration")
    print(f"Model A: {args.model_path_a}")
    print(f"Model B: {args.model_path_b}")
    print(f"Initial transformation:\n{initial_transform}")

    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Start registration
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    registration(
        args.source_path_a, 
        args.source_path_b,
        args.model_path_a, 
        args.model_path_b, 
        initial_transform,
        op.extract(args), 
        pp.extract(args), 
        args.test_iterations, 
        args.save_iterations
    )

    # All done
    print("\nRegistration complete.")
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
from scene import Scene
import os
from tqdm import tqdm
from os import makedirs
from gaussian_renderer import render
import torchvision
from utils.general_utils import safe_state
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel
from PIL import Image
import torchvision.transforms as transforms
from loss_evaluate import calculate_losses, calculate_avg_loss
transform = transforms.Compose([
    transforms.ToTensor()
])


def render_set(model_path, name, iteration, views, gaussians, pipeline, background):
    render_path = os.path.join(model_path, name, "ours_{}".format(iteration), "renders")
    gts_path = os.path.join(model_path, name, "ours_{}".format(iteration), "gt")

    makedirs(render_path, exist_ok=True)
    makedirs(gts_path, exist_ok=True)
    results = []
    for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
        rendering = render(view, gaussians, pipeline, background)["render"]
        gt = view.original_image[0:3, :, :]
        torchvision.utils.save_image(rendering, os.path.join(render_path, '{0:05d}'.format(idx) + ".png"))
        torchvision.utils.save_image(gt, os.path.join(gts_path, '{0:05d}'.format(idx) + ".png"))

        gt_image = Image.open(os.path.join(gts_path, '{0:05d}'.format(idx) + ".png")).convert("RGB")
        render_image = Image.open(os.path.join(render_path, '{0:05d}'.format(idx) + ".png")).convert("RGB")
        render_tensor = transform(render_image).to("cuda")
        gt_tensor = transform(gt_image).to("cuda")
        mask_tensor=view.mask.to(torch.device("cuda")).expand_as(render_tensor)
        l1_loss,ssim_value=calculate_losses(render_tensor, gt_tensor, mask_tensor)
        results.append({
        "image_file": view.image_name,
        "l1_loss": l1_loss.item(),
        "ssim": ssim_value.item()
        })
    calculate_avg_loss(results)
def render_sets(dataset : ModelParams, dataset2 : ModelParams,iteration : int, pipeline : PipelineParams, skip_train : bool, skip_test : bool):
    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree)
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)
        if dataset2 is not None:
            scene2 = Scene(dataset2, gaussians, load_iteration=iteration, shuffle=False)
        bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
        # bg_color = [1, 1, 1]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        if not skip_train:
             if dataset2 is not None:
                render_set(dataset.model_path, "train", scene.loaded_iter, scene2.getTrainCameras(), gaussians, pipeline, background)
             else:
                render_set(dataset.model_path, "train", scene.loaded_iter, scene.getTrainCameras(), gaussians, pipeline, background)
        if not skip_test:
             render_set(dataset.model_path, "test", scene.loaded_iter, scene.getTestCameras(), gaussians, pipeline, background)

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--m2", type=str, default=None)
    args,args2 = get_combined_args(parser)
    print("Rendering " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)
    if args2 is not None:
        safe_state(args2.quiet)
    if args2 is not None:
        extracted_params2 = model.extract(args2)
    else:
        extracted_params2 = None
    render_sets(model.extract(args),extracted_params2, args.iteration, pipeline.extract(args), args.skip_train, args.skip_test)
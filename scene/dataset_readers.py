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
import sys
from PIL import Image, ImageDraw
from typing import NamedTuple
from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text, qvec2rotmat, \
    read_extrinsics_binary, read_intrinsics_binary, read_points3D_binary, read_points3D_text
from utils.graphics_utils import getWorld2View2, focal2fov, fov2focal
import numpy as np
import json
from pathlib import Path
from plyfile import PlyData, PlyElement
from utils.sh_utils import SH2RGB
from scene.gaussian_model import BasicPointCloud
from scipy.spatial.transform import Rotation as Ro
from vis_inputply import visualize_registration

class CameraInfo(NamedTuple):
    uid: int
    R: np.array
    T: np.array
    FovY: np.array
    FovX: np.array
    image: np.array
    image_mask: np.array
    image_path: str
    image_name: str
    width: int
    height: int
    is_source: bool
    outline_mask: np.array

class SceneInfo(NamedTuple):
    point_cloud: BasicPointCloud
    train_cameras: list
    test_cameras: list
    nerf_normalization: dict
    ply_path: str

def getNerfppNorm(cam_info):
    def get_center_and_diag(cam_centers):
        cam_centers = np.hstack(cam_centers)
        avg_cam_center = np.mean(cam_centers, axis=1, keepdims=True)
        center = avg_cam_center
        dist = np.linalg.norm(cam_centers - center, axis=0, keepdims=True)
        diagonal = np.max(dist)
        return center.flatten(), diagonal

    cam_centers = []

    for cam in cam_info:
        W2C = getWorld2View2(cam.R, cam.T)
        C2W = np.linalg.inv(W2C)
        cam_centers.append(C2W[:3, 3:4])

    center, diagonal = get_center_and_diag(cam_centers)
    radius = diagonal * 1.1

    translate = -center

    return {"translate": translate, "radius": radius}

def readColmapCameras(cam_extrinsics, cam_intrinsics, folder_path):
    cam_infos = []
    for idx, key in enumerate(cam_extrinsics):
        sys.stdout.write('\r')
        # the exact output you're looking for:
        sys.stdout.write("Reading camera {}/{}".format(idx+1, len(cam_extrinsics)))
        sys.stdout.flush()

        extr = cam_extrinsics[key]#图像数据
        intr = cam_intrinsics[extr.camera_id]

        height = intr.height
        width = intr.width
        uid = intr.id
        R = np.transpose(qvec2rotmat(extr.qvec))
        T = np.array(extr.tvec)

        if intr.model=="SIMPLE_PINHOLE":
            focal_length_x = intr.params[0]
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
        elif intr.model=="PINHOLE":
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[1]
            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)
        else:
            assert False, "Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!"

        image_path = os.path.join(folder_path,'images', os.path.basename(extr.name))
        image_name = os.path.basename(image_path).split(".")[0]
        image = Image.open(image_path)
        image_w, image_h = image.size
        mask_path = os.path.join(folder_path,'mask_bin',f"mask_{idx:04d}.bin")
        # mask_path="hello"
        mask = None
        if os.path.exists(mask_path):
            with open(mask_path, 'rb') as file:
                mask_data = np.fromfile(file, dtype=np.uint8)
                if image_h*image_w == len(mask_data):
                    mask=mask_data.reshape(image_h,image_w)
        else:
            mask_path=os.path.join(folder_path,'mask',f"{idx:04d}.json")
            if os.path.exists(mask_path):
                with open(mask_path, 'r') as file:
                    json_data = json.load(file)
                # mask = np.zeros((height, width), dtype=np.uint8)
                # polygon_points = [(int(x), int(y)) for x, y in json_data["shapes"][0]["points"]]

                # img = Image.new('L', (width, height), 0)
                # draw = ImageDraw.Draw(img)
                # draw.polygon(polygon_points, outline=1, fill=1)
                # mask = np.array(img)
                mask = np.zeros((height, width), dtype=np.uint8)

                # 创建一个新图像
                img = Image.new('L', (width, height), 0)
                draw = ImageDraw.Draw(img)

                # 遍历 shapes 列表，提取 label 不为 outline 的 points
                for shape in json_data["shapes"]:
                    if shape["label"] != "outline":
                        polygon_points = [(int(x), int(y)) for x, y in shape["points"]]
                        draw.polygon(polygon_points, outline=1, fill=1)

                # 将图像转换为 NumPy 数组
                mask = np.array(img) 

        cam_info = CameraInfo(uid=uid, R=R, T=T, FovY=FovY, FovX=FovX, image=image,image_mask=mask,
                              image_path=image_path, image_name=image_name, width=width, height=height,is_source=False,outline_mask=None)
        cam_infos.append(cam_info)
    sys.stdout.write('\n')
    return cam_infos


def readColmapCameras_2(cam_extrinsics, cam_intrinsics, folder_path, cam_transform_matrix):
    cam_infos = []
    T_total = cam_transform_matrix
    for idx, key in enumerate(cam_extrinsics):
        # if(idx%3<1):
        #     continue  
        # if idx not in [16, 17, 18, 26]:
        #     continue
        sys.stdout.write('\r')
        # the exact output you're looking for:
        sys.stdout.write("Reading camera {}/{}".format(idx+1, len(cam_extrinsics)))
        sys.stdout.flush()

        extr = cam_extrinsics[key]#图像数据
        intr = cam_intrinsics[extr.camera_id]

        height = intr.height
        width = intr.width
        uid = intr.id
        #############################################################
        #转换坐标表示
        R = np.transpose(qvec2rotmat(extr.qvec))
        t = -np.matmul(R,  np.array(extr.tvec))
        transformation_matrix = np.eye(4)
        transformation_matrix[:3, :3] = R
        transformation_matrix[:3, 3] = t
        transformation_matrix=T_total@transformation_matrix
        R=transformation_matrix[:3, :3]
        t=transformation_matrix[:3, 3]

        R = np.linalg.inv(R)
        t = -np.matmul(R,t)
            
        #############################################################
        R = np.transpose(R)
        T = np.array(t)

        if intr.model=="SIMPLE_PINHOLE":
            focal_length_x = intr.params[0]
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
        elif intr.model=="PINHOLE":
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[1]
            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)
        else:
            assert False, "Colmap camera model not handled: only undistorted datasets (PINHOLE or SIMPLE_PINHOLE cameras) supported!"

        image_path = os.path.join(folder_path,'images', os.path.basename(extr.name))
        image_name = os.path.basename(image_path).split(".")[0]
        image = Image.open(image_path)
        image_w, image_h = image.size
        mask_path = os.path.join(folder_path,'mask_bin',f"mask_{idx:04d}.bin")
        # mask_path="hello"
        mask = None
        if os.path.exists(mask_path):
            print("mask exists")
            with open(mask_path, 'rb') as file:
                mask_data = np.fromfile(file, dtype=np.uint8)
                if image_h*image_w == len(mask_data):
                    mask=mask_data.reshape(image_h,image_w)
        else:
            mask_path=os.path.join(folder_path,'mask',f"{idx:04d}.json")
            with open(mask_path, 'r') as file:
                json_data = json.load(file)
            # mask = np.zeros((height, width), dtype=np.uint8)
            # polygon_points = [(int(x), int(y)) for x, y in json_data["shapes"][0]["points"]]
            # img = Image.new('L', (width, height), 0)
            # draw = ImageDraw.Draw(img)
            # draw.polygon(polygon_points, outline=1, fill=1)
            # mask = np.array(img)
            mask = None
            mask_b=None
            # 创建一个新图像
            img = Image.new('L', (width, height), 0)
            draw = ImageDraw.Draw(img)
            img_b = Image.new('L', (width, height), 0)
            draw_b = ImageDraw.Draw(img_b)
            # 遍历 shapes 列表，提取 label 不为 outline 的 points
            for shape in json_data["shapes"]:
                if shape["label"] != "outline":
                    polygon_points = [(int(x), int(y)) for x, y in shape["points"]]
                    draw.polygon(polygon_points, outline=1, fill=1)
                else:
                    polygon_points = [(int(x), int(y)) for x, y in shape["points"]]
                    draw_b.polygon(polygon_points, outline=1, fill=1)
                    mask_b = np.array(img_b)
            # 将图像转换为 NumPy 数组
            mask = np.array(img)  
                     


        cam_info = CameraInfo(uid=uid, R=R, T=T, FovY=FovY, FovX=FovX, image=image,image_mask=mask,
                              image_path=image_path, image_name=image_name, width=width, height=height,is_source=True,outline_mask=mask_b)
        cam_infos.append(cam_info)
    sys.stdout.write('\n')
    print(f"source cam infos:{len(cam_infos)} \n")
    return cam_infos

def fetchPly(path):
    plydata = PlyData.read(path)
    vertices = plydata['vertex']
    positions = np.vstack([vertices['x'], vertices['y'], vertices['z']]).T
    colors = np.vstack([vertices['red'], vertices['green'], vertices['blue']]).T / 255.0
    normals = np.vstack([vertices['nx'], vertices['ny'], vertices['nz']]).T
    return BasicPointCloud(points=positions, colors=colors, normals=normals)

def storePly(path, xyz, rgb):
    # Define the dtype for the structured array
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
            ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
            ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
    
    normals = np.zeros_like(xyz)

    elements = np.empty(xyz.shape[0], dtype=dtype)
    attributes = np.concatenate((xyz, normals, rgb), axis=1)
    elements[:] = list(map(tuple, attributes))

    # Create the PlyData object and write to file
    vertex_element = PlyElement.describe(elements, 'vertex')
    ply_data = PlyData([vertex_element])
    ply_data.write(path)

def readColmapSceneInfo(path, images, eval, llffhold=8):
    combine_folder = os.path.join(path, "combine")
    source_data_folder = os.path.join(path, "data","source")
    target_data_folder = os.path.join(path, "data","target")
    target_render_folder=os.path.join(path, "render","target")
    source_render_folder=os.path.join(path, "render","source")
    if os.path.exists(combine_folder) and os.path.exists(source_data_folder) and os.path.exists(target_data_folder):

        cam_infos_unsorted = []
        try:
            cameras_extrinsic_file = os.path.join(source_data_folder, "sparse/0", "images.bin")
            cameras_intrinsic_file = os.path.join(source_data_folder, "sparse/0", "cameras.bin")
            cam_extrinsics = read_extrinsics_binary(cameras_extrinsic_file)
            cam_intrinsics = read_intrinsics_binary(cameras_intrinsic_file)
        except:
            pass
        cam_transform_matrix=visualize_registration(target_render_folder,source_render_folder,source_data_folder)
        # 使用 extend() 方法将 readColmapCameras 返回的结果展开并添加到 cam_infos_unsorted 列表中
        cam_infos_unsorted.extend(readColmapCameras_2(
            cam_extrinsics=cam_extrinsics,
            cam_intrinsics=cam_intrinsics,
            folder_path=source_data_folder,cam_transform_matrix=cam_transform_matrix
        ))

        try:
            cameras_extrinsic_file = os.path.join(target_data_folder, "sparse/0", "images.bin")
            cameras_intrinsic_file = os.path.join(target_data_folder, "sparse/0", "cameras.bin")
            cam_extrinsics = read_extrinsics_binary(cameras_extrinsic_file)
            cam_intrinsics = read_intrinsics_binary(cameras_intrinsic_file)
        except:
            pass

        # 使用 extend() 方法将 readColmapCameras 返回的结果展开并添加到 cam_infos_unsorted 列表中
        cam_infos_unsorted.extend(readColmapCameras(
            cam_extrinsics=cam_extrinsics,
            cam_intrinsics=cam_intrinsics,
            folder_path=target_data_folder
        ))

        # print(cam_infos_unsorted) 
        cam_infos = sorted(cam_infos_unsorted.copy(), key = lambda x : x.image_name)

        ply_path = os.path.join(target_data_folder, "sparse/0/points3D.ply")
        bin_path = os.path.join(target_data_folder, "sparse/0/points3D.bin")
        txt_path = os.path.join(target_data_folder, "sparse/0/points3D.txt")
        if not os.path.exists(ply_path):
            print("Converting point3d.bin to .ply, will happen only the first time you open the scene.")
            try:
                xyz, rgb, _ = read_points3D_binary(bin_path)
            except:
                xyz, rgb, _ = read_points3D_text(txt_path)
            storePly(ply_path, xyz, rgb)
        try:
            pcd = fetchPly(ply_path)
        except:
            pcd = None     
    else:
        try:
            cameras_extrinsic_file = os.path.join(path, "sparse/0", "images.bin")
            cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.bin")
            cam_extrinsics = read_extrinsics_binary(cameras_extrinsic_file)
            cam_intrinsics = read_intrinsics_binary(cameras_intrinsic_file)
        except:
            cameras_extrinsic_file = os.path.join(path, "sparse/0", "images.txt")
            cameras_intrinsic_file = os.path.join(path, "sparse/0", "cameras.txt")
            cam_extrinsics = read_extrinsics_text(cameras_extrinsic_file)
            cam_intrinsics = read_intrinsics_text(cameras_intrinsic_file)

        reading_dir = "images" if images == None else images
        cam_infos_unsorted = readColmapCameras(cam_extrinsics=cam_extrinsics, cam_intrinsics=cam_intrinsics, folder_path=path)
        cam_infos = sorted(cam_infos_unsorted.copy(), key = lambda x : x.image_name)

        ply_path = os.path.join(path, "sparse/0/points3D.ply")
        bin_path = os.path.join(path, "sparse/0/points3D.bin")
        txt_path = os.path.join(path, "sparse/0/points3D.txt")
        if not os.path.exists(ply_path):
            print("Converting point3d.bin to .ply, will happen only the first time you open the scene.")
            try:
                xyz, rgb, _ = read_points3D_binary(bin_path)
            except:
                xyz, rgb, _ = read_points3D_text(txt_path)
            storePly(ply_path, xyz, rgb)
        try:
            pcd = fetchPly(ply_path)
        except:
            pcd = None



    if eval:
        train_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold != 0]
        test_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold == 0]
    else:
        train_cam_infos = cam_infos
        test_cam_infos = []

    nerf_normalization = getNerfppNorm(train_cam_infos)



    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=ply_path)
    return scene_info

def readCamerasFromTransforms(path, transformsfile, white_background, extension=".png"):
    cam_infos = []

    with open(os.path.join(path, transformsfile)) as json_file:
        contents = json.load(json_file)
        fovx = contents["camera_angle_x"]

        frames = contents["frames"]
        for idx, frame in enumerate(frames):
            cam_name = os.path.join(path, frame["file_path"] + extension)

            # NeRF 'transform_matrix' is a camera-to-world transform
            c2w = np.array(frame["transform_matrix"])
            # change from OpenGL/Blender camera axes (Y up, Z back) to COLMAP (Y down, Z forward)
            c2w[:3, 1:3] *= -1

            # get the world-to-camera transform and set R, T
            w2c = np.linalg.inv(c2w)
            R = np.transpose(w2c[:3,:3])  # R is stored transposed due to 'glm' in CUDA code
            T = w2c[:3, 3]

            image_path = os.path.join(path, cam_name)
            image_name = Path(cam_name).stem
            image = Image.open(image_path)

            im_data = np.array(image.convert("RGBA"))

            bg = np.array([1,1,1]) if white_background else np.array([0, 0, 0])

            norm_data = im_data / 255.0
            arr = norm_data[:,:,:3] * norm_data[:, :, 3:4] + bg * (1 - norm_data[:, :, 3:4])
            image = Image.fromarray(np.array(arr*255.0, dtype=np.byte), "RGB")

            fovy = focal2fov(fov2focal(fovx, image.size[0]), image.size[1])
            FovY = fovy 
            FovX = fovx

            cam_infos.append(CameraInfo(uid=idx, R=R, T=T, FovY=FovY, FovX=FovX, image=image,
                            image_path=image_path, image_name=image_name, width=image.size[0], height=image.size[1]))
            
    return cam_infos

def readNerfSyntheticInfo(path, white_background, eval, extension=".png"):
    print("Reading Training Transforms")
    train_cam_infos = readCamerasFromTransforms(path, "transforms_train.json", white_background, extension)
    print("Reading Test Transforms")
    test_cam_infos = readCamerasFromTransforms(path, "transforms_test.json", white_background, extension)
    
    if not eval:
        train_cam_infos.extend(test_cam_infos)
        test_cam_infos = []

    nerf_normalization = getNerfppNorm(train_cam_infos)

    ply_path = os.path.join(path, "points3d.ply")
    if not os.path.exists(ply_path):
        # Since this data set has no colmap data, we start with random points
        num_pts = 100_000
        print(f"Generating random point cloud ({num_pts})...")
        
        # We create random points inside the bounds of the synthetic Blender scenes
        xyz = np.random.random((num_pts, 3)) * 2.6 - 1.3
        shs = np.random.random((num_pts, 3)) / 255.0
        pcd = BasicPointCloud(points=xyz, colors=SH2RGB(shs), normals=np.zeros((num_pts, 3)))

        storePly(ply_path, xyz, SH2RGB(shs) * 255)
    try:
        pcd = fetchPly(ply_path)
    except:
        pcd = None

    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=ply_path)
    return scene_info


def readcamfromTf(path,cameras_file_json, images_folder):
    cam_infos = []


    with open(cameras_file_json) as json_file:
        contents = json.load(json_file)
        for idx, frame in enumerate(contents):
            # 提取并转换平移分量
            translation = [-frame['translation']['y'], -frame['translation']['z'], frame['translation']['x']]
            
            # 提取并调整四元数顺序
            quaternion = [frame['rotation']['y'], frame['rotation']['z'], frame['rotation']['x'], frame['rotation']['w']]
            
            # 计算旋转矩阵
            rotation_matrix = qvec2rotmat(quaternion)
            
            # 构建齐次变换矩阵
            transformation_matrix = np.eye(4)
            transformation_matrix[:3, :3] = rotation_matrix
            transformation_matrix[:3, 3] = translation
            
            # 绕Y轴旋转180度的变换矩阵
            rotation_y_180 = np.eye(4)
            rotation_y_180[:3, :3] = Ro.from_euler('y', 180, degrees=True).as_matrix()
            
            # 应用绕Y轴旋转180度的变换
            pose = transformation_matrix @ rotation_y_180
            
            # 逆变换得到新的旋转和平移
            R = np.linalg.inv(pose[:3, :3])
            T = -np.matmul(R, pose[:3, 3])
           

            fx = 554.254691191187 
            fy = 554.254691191187 
            width = 640
            height = 480
            img_name = frame['imagename']

            # 计算相机的旋转矩阵 R 和平移向量 T
            # R = (qvec2rotmat(rotation))
            # T = np.array(position)
            # 计算视场角 FovY 和 FovX
            FovY = focal2fov(fx, height)
            FovX = focal2fov(fy, width)

            # 图像路径
            image_path = os.path.join(images_folder, img_name)
            image = Image.open(image_path)

            mask_path = os.path.join(path,f"mask_bin/mask_{idx:04d}.bin")
             # mask_path="hello"
            mask = None
            if os.path.exists(mask_path):
                print("mask exists")
                with open(mask_path, 'rb') as file:
                    mask_data = np.fromfile(file, dtype=np.uint8)
                    if width*height == len(mask_data):
                        mask=mask_data.reshape(height,width)

            cam_infos.append(CameraInfo(uid=idx, R=R, T=T, FovY=FovY, FovX=FovX, image=image,image_mask=mask,
                            image_path=image_path, image_name=img_name, width=image.size[0], height=image.size[1]))

    return cam_infos

def readTfdenceInfo(path, images, eval,llffhold=8):
    try:
        cameras_file_json = os.path.join(path, "sparse", "cam.json")
    except:
        pass

    reading_dir = "images" if images == None else images
    cam_infos_unsorted = readcamfromTf(path,cameras_file_json, images_folder=os.path.join(path, reading_dir))
    cam_infos = sorted(cam_infos_unsorted.copy(), key = lambda x : x.image_name)

    if eval:
        train_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold != 0]
        test_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold == 0]
    else:
        train_cam_infos = cam_infos
        test_cam_infos = []

    nerf_normalization = getNerfppNorm(train_cam_infos)

    ply_path = os.path.join(path, "sparse/points3D.ply")

    if not os.path.exists(ply_path):
        # Since this data set has no colmap data, we start with random points
        num_pts = 1_000
        print(f"Generating random point cloud ({num_pts})...")
        
        # We create random points inside the bounds of the synthetic Blender scenes
        xyz = np.random.random((num_pts, 3)) * 0.4 - 0.2
        shs = np.random.random((num_pts, 3)) / 255.0
        pcd = BasicPointCloud(points=xyz, colors=SH2RGB(shs), normals=np.zeros((num_pts, 3)))

        storePly(ply_path, xyz, SH2RGB(shs) * 255)
    try:
        pcd = fetchPly(ply_path)
    except:
        pcd = None

    
    scene_info = SceneInfo(point_cloud=pcd,
                           train_cameras=train_cam_infos,
                           test_cameras=test_cam_infos,
                           nerf_normalization=nerf_normalization,
                           ply_path=ply_path)
    return scene_info

sceneLoadTypeCallbacks = {
    "Colmap": readColmapSceneInfo,
    "Blender" : readNerfSyntheticInfo,
    "RobotTf" : readTfdenceInfo
}
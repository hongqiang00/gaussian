import numpy as np
import open3d as o3d
from plyfile import PlyData, PlyElement
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # 解除注释以使用3D绘图
import copy,os,sys
from scipy.spatial.transform import Rotation as RO
from scene.colmap_loader import read_extrinsics_binary, qvec2rotmat 


# 定义两个点云文件的路径
inputply_path_desk = './tand/desk_coke/point_cloud/iteration_30000/point_cloud.ply'
inputply_path_robot = './tand/robot_coke/point_cloud/iteration_30000/point_cloud.ply'

def read_ply(path):
    plydata = PlyData.read(path)
    data = plydata['vertex'].data
    xyz = np.column_stack((data['x'], data['y'], data['z']))
    return xyz

def center_point_cloud(pcd):
    centroid = np.mean(pcd.points, axis=0)
    pcd.points = o3d.utility.Vector3dVector(pcd.points - centroid)
    return pcd, centroid

# def visualize_point_cloud(pcd1, pcd2):
#     # 设置点云1的颜色为蓝色
#     pcd1.paint_uniform_color([0, 0, 1])
    
#     # 设置点云2的颜色为红色
#     pcd2.paint_uniform_color([1, 0, 0])

#     # 创建坐标轴网格
#     # coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1, origin=[0, 0, 0])
   
#     o3d.visualization.draw_geometries([pcd1, pcd2])
def visualize_point_cloud(vis, pcd1=None, pcd2=None,pointsize=0.5):

    # 设置点云1的颜色为蓝色
    if pcd1 is not None:
        pcd1.paint_uniform_color([0, 0, 1])
        vis.add_geometry(pcd1)
    # 设置点云2的颜色为红色
    if pcd2 is not None:
        pcd2.paint_uniform_color([1, 0, 0])
        vis.add_geometry(pcd2)
    #  创建坐标轴网格
    coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5, origin=[0, 0, 0])
    vis.add_geometry(coordinate_frame)
    vis.get_render_option().point_size = pointsize 
def preprocess_point_cloud(pcd):
    # 创建点云的副本
    pcd_copy = copy.deepcopy(pcd)
    
    # 对副本进行预处理
    pcd_copy, centroid = center_point_cloud(pcd_copy)
    pcd_copy = filter_point_cloud(pcd_copy)
    pcd_copy = downsample_point_cloud(pcd_copy)
    pcd_copy.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))  # 添加法线估计
    
    return pcd_copy, centroid

def scale_point_cloud(pcd, scale_factor):
    pcd.points = o3d.utility.Vector3dVector(np.asarray(pcd.points) * scale_factor)
    return pcd

def icp_registration(source, target, max_correspondence_distance=0.02, max_iteration=100):
    # 使用ICP算法进行配准
    result_icp = o3d.pipelines.registration.registration_icp(
        source, target, max_correspondence_distance=max_correspondence_distance,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=max_iteration))
    return result_icp.transformation, result_icp.fitness, result_icp.inlier_rmse

def filter_point_cloud(pcd, nb_neighbors=20, std_ratio=2.0):
    cl, ind = pcd.remove_statistical_outlier(nb_neighbors=nb_neighbors, std_ratio=std_ratio)
    pcd_filtered = pcd.select_by_index(ind)
    return pcd_filtered

def downsample_point_cloud(pcd, voxel_size=0.002):
    pcd_down = pcd.voxel_down_sample(voxel_size=voxel_size)
    return pcd_down
def calculate_rmse(pcd1, pcd2):
    # 计算两个点云之间的均方根误差
    distances = pcd1.compute_point_cloud_distance(pcd2)
    rmse = np.sqrt(np.mean(np.array(distances) ** 2))
    return rmse
def estimate_scale_factor(pcd1, pcd2):
    centroid1 = np.mean(np.asarray(pcd1.points), axis=0)
    centroid2 = np.mean(np.asarray(pcd2.points), axis=0)
    dist1 = np.linalg.norm(np.asarray(pcd1.points) - centroid1, axis=1)
    dist2 = np.linalg.norm(np.asarray(pcd2.points) - centroid2, axis=1)
    scale_factor = np.mean(dist1) / np.mean(dist2)
    return scale_factor
# 定义平移矩阵
def translation_matrix(centroid):
    T = np.eye(4)
    T[:3, 3] = -centroid
    return T

# 定义缩放矩阵
def scaling_matrix(scale_factor):
    S = np.eye(4)
    S[:3, :3] *= scale_factor
    return S

# 定义逆平移矩阵
def inverse_translation_matrix(centroid):
    T_inv = np.eye(4)
    T_inv[:3, 3] = centroid
    return T_inv


def read_extrinsics_text(file_path, T_total):
    images = []
    with open(file_path, mode='r') as file:
        for line in file:
            parts = line.strip().split()
            if not parts:  # 忽略空行
                continue
            if len(parts) == 10:  # 确保每行有10个元素
                image_id, qw, qx, qy, qz, tx, ty, tz, camera_id, name = parts
                quaternion = [qx, qy, qz, qw]
                rotation = RO.from_quat(quaternion)
                R = rotation.as_matrix().T  # 使用转置矩阵代替逆矩阵
                t = -np.matmul(R,  [float(tx), float(ty), float(tz)])
                ###########################################################################
                
                transformation_matrix = np.eye(4)
                transformation_matrix[:3, :3] = R
                transformation_matrix[:3, 3] = t
                transformation_matrix=T_total@transformation_matrix
                R=transformation_matrix[:3, :3]
                t=transformation_matrix[:3, 3]
                ###########################################################################
                images.append({
                    'image_id': int(image_id),
                    'R': R,
                    't': t,
                    'camera_id': int(camera_id),
                    'name': name
                })
    return images

def readColmapCameras(cam_extrinsics,T_total):
    images = []
    for idx, key in enumerate(cam_extrinsics):
        sys.stdout.write('\r')
        # the exact output you're looking for:
        sys.stdout.write("Reading camera {}/{}".format(idx+1, len(cam_extrinsics)))
        sys.stdout.flush()

        extr = cam_extrinsics[key]#图像数据
   
        R = np.transpose(qvec2rotmat(extr.qvec))
        # t = np.array(extr.tvec)
        t = -np.matmul(R,  np.array(extr.tvec))
        ###########################################################################
        
        transformation_matrix = np.eye(4)
        transformation_matrix[:3, :3] = R
        transformation_matrix[:3, 3] = t
        transformation_matrix=T_total@transformation_matrix
        R=transformation_matrix[:3, :3]
        t=transformation_matrix[:3, 3]
        ###########################################################################
        images.append({
            'image_id': int(extr.id),
            'R': R,
            't': t,
            'camera_id': int(extr.camera_id),
            'name': extr.name
        })

    return images

def readColmapCamerasSource(cam_extrinsics):
    images = []
    for idx, key in enumerate(cam_extrinsics):
        sys.stdout.write('\r')
        # the exact output you're looking for:
        sys.stdout.write("Reading camera {}/{}".format(idx+1, len(cam_extrinsics)))
        sys.stdout.flush()

        extr = cam_extrinsics[key]#图像数据
   
        R = np.transpose(qvec2rotmat(extr.qvec))
        # t = np.array(extr.tvec)
        t = -np.matmul(R,  np.array(extr.tvec))
        images.append({
            'image_id': int(extr.id),
            'R': R,
            't': t,
            'camera_id': int(extr.camera_id),
            'name': extr.name
        })

    return images

def write_extrinsics_text(file_path, images):
    with open(file_path, mode='w') as file:
        for img in images:
            image_id = img['image_id']
            R = img['R']
            t = img['t']
            camera_id = img['camera_id']
            name = img['name']

            R = np.linalg.inv(R)
            t = -np.matmul(R,t)   

            # 将旋转矩阵 R 转换为四元数
            rotation = RO.from_matrix(R)
            quaternion = rotation.as_quat()
            qx, qy, qz, qw = quaternion
            
            # 写入新的行
            file.write(f"{image_id} {qw} {qx} {qy} {qz} {t[0]} {t[1]} {t[2]} {camera_id} {name}\n\n")

def create_coordinate_frame(size=0.05):
    """Create a coordinate frame (XYZ axes) of specified size."""
    mesh_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=size)
    return mesh_frame

def visualize_camera_poses(images=None,images_2=None):
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="Camera Poses")

    # # Add world coordinate frame
    # world_frame = create_coordinate_frame(size=0.2)
    # vis.add_geometry(world_frame)
    if images is not None:
        for img in images:
            t = img['t']
            R = img['R']

            # Create a coordinate frame for the camera
            cam_frame = create_coordinate_frame(size=0.2)
            cam_frame.translate(t)
            cam_frame.rotate(R)
            vis.add_geometry(cam_frame)
    if images_2 is not None:
        for img in images_2:
            t = img['t']
            R = img['R']
            cam_frame_2 = create_coordinate_frame(size=0.03)
            cam_frame_2.translate(t)
            cam_frame_2.rotate(R)
            vis.add_geometry(cam_frame_2)

    # vis.run()  # Run the visualizer
    # vis.destroy_window()
    return vis

def creat_window(images1=None,images2=None,pcd1=None,pcd2= None):
    vis = visualize_camera_poses(images1,images2)
    visualize_point_cloud(vis,pcd1,pcd2,pointsize=1)
    vis.create_window(window_name="Camera Poses", width=1920, height=1080)
    vis.capture_screen_image("output.png", do_render=True)

    vis.run()
    vis.destroy_window()


def plot_results(results):
    scale_factors = [result[0] for result in results]
    fitness_values = [result[1] for result in results]
    inlier_rmse_values = [result[2] for result in results]
    rmse_values = [result[3] for result in results]

    plt.figure(figsize=(12, 8))

    plt.subplot(2, 2, 1)
    plt.plot(scale_factors, fitness_values, marker='o')
    plt.title('Fitness vs Scale Factor')
    plt.xlabel('Scale Factor')
    plt.ylabel('Fitness')

    plt.subplot(2, 2, 2)
    plt.plot(scale_factors, inlier_rmse_values, marker='o', color='orange')
    plt.title('Inlier RMSE vs Scale Factor')
    plt.xlabel('Scale Factor')
    plt.ylabel('Inlier RMSE')

    plt.subplot(2, 2, 3)
    plt.plot(scale_factors, rmse_values, marker='o', color='green')
    plt.title('RMSE vs Scale Factor')
    plt.xlabel('Scale Factor')
    plt.ylabel('RMSE')

    plt.tight_layout()
    plt.savefig("results_plot.png")  # 保存图表到文件
    plt.show()

def registrate_pointcloud(inputply_path_target,inputply_path_source,rotation_matrix):
    # 读取两个点云文件
    xyz_target = read_ply(inputply_path_target)
    xyz_source = read_ply(inputply_path_source)

    # 创建Open3D点云对象
    pcd_desk_source = o3d.geometry.PointCloud()
    pcd_desk_source.points = o3d.utility.Vector3dVector(xyz_target)

    pcd_robot_source = o3d.geometry.PointCloud()
    pcd_robot_source.points = o3d.utility.Vector3dVector(xyz_source)

    # 预处理点云数据
    pcd_desk, centroid_desk = preprocess_point_cloud(pcd_desk_source)
    pcd_robot, centroid_robot = preprocess_point_cloud(pcd_robot_source)


    # 计算尺度因子（假设desk_coke的尺度为基准）
    # scale_factor = np.max(np.linalg.norm(pcd_desk.points, axis=1)) / np.max(np.linalg.norm(pcd_robot.points, axis=1))

    # 估算缩放因子
    scale_factor = estimate_scale_factor(pcd_desk, pcd_robot)
    print(scale_factor)

    # 测试不同的scale_factor
    scale_factors = np.arange(scale_factor-1, scale_factor+1, 0.1)
    results = []

    for scale_factor in scale_factors:
        pcd_robot_scaled = copy.deepcopy(pcd_robot)
        pcd_robot_scaled = scale_point_cloud(pcd_robot_scaled, scale_factor)
        # rotation_matrix = RO.from_euler('z', 90, degrees=True).as_matrix()
        # 将旋转矩阵转换为 4x4 变换矩阵
        rotation_matrix_4x4 = np.eye(4)
        rotation_matrix_4x4[:3, :3] = rotation_matrix
        pcd_robot_scaled.transform(rotation_matrix_4x4)
        transformation, fitness, inlier_rmse = icp_registration(pcd_robot_scaled, pcd_desk, max_correspondence_distance=0.05, max_iteration=200)
        pcd_robot_scaled.transform(transformation)
        rmse = calculate_rmse(pcd_robot_scaled, pcd_desk)
        results.append((scale_factor, fitness, inlier_rmse, rmse))

    # 打印结果
    for scale_factor, fitness, inlier_rmse, rmse in results:
        print(f"Scale Factor: {scale_factor}, Fitness: {fitness}, Inlier RMSE: {inlier_rmse}, RMSE: {rmse}")


    # 可视化最佳配准结果
    best_result = min(results, key=lambda x: x[2])  # 根据RMSE选择最佳结果
    best_scale_factor, best_fitness, best_inlier_rmse, best_rmse = best_result
    print(f"Best Result: Scale Factor: {best_scale_factor}, Fitness: {best_fitness}, Inlier RMSE: {best_inlier_rmse}, RMSE: {best_rmse}")

    pcd_robot_best_scaled = scale_point_cloud(copy.deepcopy(pcd_robot), best_scale_factor)

    coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5, origin=[0, 0, 0])
    o3d.visualization.draw_geometries([pcd_robot_best_scaled,pcd_desk,coordinate_frame])
    
    pcd_robot_best_scaled.transform(rotation_matrix_4x4)
    o3d.visualization.draw_geometries([pcd_robot_best_scaled,pcd_desk,coordinate_frame])
    # creat_window(pcd1=pcd_robot_best_scaled,pcd2=pcd_desk)
    transformation_icp, _, _ = icp_registration(pcd_robot_best_scaled, pcd_desk, max_correspondence_distance=0.05, max_iteration=200)
    pcd_robot_best_scaled.transform(transformation_icp)
    # visualize_point_cloud(pcd_desk, pcd_robot_best_scaled)
    # o3d.visualization.draw_geometries([pcd_robot_best_scaled,pcd_desk])

    # 获取变换矩阵
    T_translate = translation_matrix(centroid_robot)
    S = scaling_matrix(best_scale_factor)
    T_icp = transformation_icp
    T_inverse_translate = inverse_translation_matrix(centroid_desk)

    # 累积变换矩阵
    T_total = T_inverse_translate @ T_icp @ rotation_matrix_4x4 @ S @ T_translate
    print("Total Transformation Matrix:",T_total)

    # 应用完整变换矩阵到原始点云
    pcd_robot_transformed = copy.deepcopy(pcd_robot_source)
    pcd_robot_transformed.transform(T_total)

    # # 可视化结果
    # visualize_point_cloud(pcd_desk_source, pcd_robot_transformed)
    cameras_extrinsic_source_bin=os.path.join("./gauss_data/coke/data/target","sparse/0/images.bin")
    cameras_extrinsic_source_bin_s=os.path.join("./gauss_data/coke/data/source","sparse/0/images.bin")
    cam_extrinsics_target = read_extrinsics_binary(cameras_extrinsic_source_bin)
    cam_extrinsics_source = read_extrinsics_binary(cameras_extrinsic_source_bin_s)
    
    images_data_target = readColmapCamerasSource(cam_extrinsics_target)
    images_data_source = readColmapCameras(cam_extrinsics_source,T_total)
    # creat_window(images_data_target,images_data_source,pcd_robot_transformed,pcd_desk_source)
    # creat_window(pcd1=pcd_robot_source,pcd2=pcd_desk_source)
    creat_window(pcd1=pcd_robot_transformed,pcd2=pcd_desk_source)
    # 绘制结果图表
    plot_results(results)
    return T_total,pcd_desk_source,pcd_robot_transformed,pcd_robot,pcd_desk




def visualize_registration(target_path,source_path,bin_path):
    target_ply_path=os.path.join(target_path,"point_cloud/iteration_30000/point_cloud.ply")
    source_ply_path=os.path.join(source_path,"point_cloud/iteration_30000/point_cloud.ply")
    cameras_extrinsic_source_bin=os.path.join(bin_path,"sparse/0/images.bin")
    # 获取 target_path 的上一级文件夹目录
    parent_target_path = os.path.dirname(os.path.dirname(target_path))
    mode_name=os.path.basename(parent_target_path)
    # cameras_intrinsic_file=os.path.join(path,"cameras.txt")

    # images_data  = read_extrinsics_text(cameras_extrinsic_file)
    # write_extrinsics_text(os.path.join(path,"c_images.txt"), images_data)
    rotation_dic={
        'car':RO.from_euler('z', 90, degrees=True).as_matrix(),
        'milk':RO.from_euler('x', 90, degrees=True).as_matrix(),
        'gamepad':RO.from_euler('x', 180, degrees=True).as_matrix(),
        'coke':RO.from_euler('x', -50, degrees=True).as_matrix(),
        'cup':RO.from_euler('x', -60, degrees=True).as_matrix(),
        'stapler':RO.from_euler('yz', [180,-90], degrees=True).as_matrix(),
        'cube_real':RO.from_euler('zxy', [100,40,-135], degrees=True).as_matrix(),
        'milk_real':RO.from_euler('z',-90, degrees=True).as_matrix(),
        'cup_real_green':RO.from_euler('zx', [-100,-60], degrees=True).as_matrix(),
        'cup_real_red':RO.from_euler('zyx', [-90,180,25], degrees=True).as_matrix(),
        'gamepad_real':RO.from_euler('xz', [-150,100], degrees=True).as_matrix(),
    }
    T_total,pcd_desk_source,pcd_robot_tranfromed,pcd_r,pcd_d=registrate_pointcloud(target_ply_path,source_ply_path,rotation_matrix=rotation_dic[mode_name])
    cam_extrinsics = read_extrinsics_binary(cameras_extrinsic_source_bin)

    images_data = readColmapCameras(cam_extrinsics,T_total)

    # 初始化并配置可视化器
    # vis = visualize_camera_poses(images_data)

    # 将点云添加到可视化器中
    # visualize_point_cloud(vis,pcd_desk_source,pcd_robot_tranfromed)

    # 运行可视化器
    # vis.run()
    # vis.destroy_window()
    return T_total

if __name__ == '__main__':
    target_ply_path="./gauss_data/car/render/target"
    source_ply_path="./gauss_data/car/render/source"
    bin_path="./gauss_data/car/data/target"
    visualize_registration(target_ply_path,source_ply_path,bin_path)
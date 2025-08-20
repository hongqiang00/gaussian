import numpy as np
from plyfile import PlyData
import open3d as o3d
def extract_gaussian_centers_from_ply(ply_file_path):
    # 读取 PLY 文件
    ply_data = PlyData.read(ply_file_path)
    
    # 获取顶点元素
    vertex_element = ply_data['vertex']
    
    # 获取所有属性名称
    attributes = vertex_element.data.dtype.names

    # 检查是否包含坐标属性
    if 'x' in attributes and 'y' in attributes and 'z' in attributes:
        # 提取坐标数据
        x = vertex_element.data['x']
        y = vertex_element.data['y']
        z = vertex_element.data['z']
        
        # 组合成中心点坐标数组
        centers = np.column_stack((x, y, z))
        
        return centers
    else:
        raise ValueError("PLY 文件中没有找到坐标属性 x, y, z")


def visualize_point_cloud_with_open3d(centers, output_file):
    # 创建点云对象
    pcd = o3d.geometry.PointCloud()
    
    # 将 numpy 数组转换为 open3d 的点云格式
    pcd.points = o3d.utility.Vector3dVector(centers)
    
    # 可视化点云
    vis = o3d.visualization.Visualizer()
    vis.create_window()
    vis.add_geometry(pcd)
    vis.run()
    # 保存点云图像到文件
    # 渲染并保存图像
    vis.poll_events()
    vis.update_renderer()
    vis.capture_screen_image(output_file)
    vis.destroy_window()
    print(f"点云图像已保存到 {output_file}")

# 示例用法
ply_file_path = './gauss_data/coke/combine/point_cloud/iteration_7000/point_cloud.ply'
output_file = 'output_point_cloud.png'
centers = extract_gaussian_centers_from_ply(ply_file_path)

visualize_point_cloud_with_open3d(centers, output_file)
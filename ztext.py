import numpy as np
from plyfile import PlyData, PlyElement
from sklearn.cluster import DBSCAN
import os
import matplotlib.pyplot as plt
# from mpl_toolkits.mplot3d import Axes3D

def read_ply(path):
    plydata = PlyData.read(path)
    data = plydata['vertex'].data
    xyz = np.column_stack((data['x'], data['y'], data['z']))
    return xyz, data

def save_ply(data, path):
    dtype_full = [(attribute, 'f4') for attribute in data.dtype.names]
    elements = np.empty(data.shape[0], dtype=dtype_full)
    elements[:] = data
    el = PlyElement.describe(elements, 'vertex')
    PlyData([el]).write(path)

def cluster_gaussians_dbscan(xyz, eps=0.5, min_samples=5):
    dbscan = DBSCAN(eps=eps, min_samples=min_samples).fit(xyz)
    labels = dbscan.labels_
    return labels

def calculate_cluster_centers(xyz, labels):
    centers = []
    unique_labels = np.unique(labels)
    for label in unique_labels:
        if label == -1:  # -1 表示噪声点
            continue
        cluster_xyz = xyz[labels == label]
        center = np.mean(cluster_xyz, axis=0)
        centers.append(center)
    return np.array(centers)

def visualize_clusters_and_centers(xyz, labels, centers, output_path):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    # 绘制所有点
    ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], c=labels, cmap='viridis', marker='o', s=5)

    # 绘制聚类中心点
    ax.scatter(centers[:, 0], centers[:, 1], centers[:, 2], c='red', marker='x', s=100, label='Cluster Centers')

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.legend()
    plt.show()
    # plt.savefig(output_path)
    plt.close(fig)

def main(input_path, output_dir, eps=0.5, min_samples=5):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    xyz, data = read_ply(input_path)
    labels = cluster_gaussians_dbscan(xyz, eps, min_samples)

    centers = calculate_cluster_centers(xyz, labels)

    unique_labels = np.unique(labels)
    for label in unique_labels:
        if label == -1:  # -1 表示噪声点
            continue
        cluster_data = data[labels == label]
        output_path = os.path.join(output_dir, f'cluster_{label}.ply')
        save_ply(cluster_data, output_path)

    # 可视化聚类和中心点
    visualization_output_path = os.path.join(output_dir, 'clusters_with_centers.png')
    visualize_clusters_and_centers(xyz, labels, centers, visualization_output_path)

if __name__ == "__main__":
    input_path = './tand/robot_coke/point_cloud/iteration_30000/point_cloud.ply'
    output_dir = './tand/robot_coke/point_cloud/iteration_30000/claster_gaussians/'
    eps = 0.002  # 设置邻域半径
    min_samples = 50  # 设置最小样本数
    main(input_path, output_dir, eps, min_samples)
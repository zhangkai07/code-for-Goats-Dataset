import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号


def read_ply_xyz_rgb_labels(file_path, data_name, high_label_threshold=6, high_ratio=0.005, low_ratio=0.05):
    """
    通过文本解析方式读取PLY文件中的xyz坐标、RGB颜色和标签

    参数:
        file_path: PLY文件路径

    返回:
        data: 字典，包含'xyz'、'rgb'和'labels'三个键值对
    """
    with open(file_path, 'r') as f:
        lines = f.readlines()

    # 找到数据起始位置（跳过文件头）
    header_end = -1
    vertex_count = 0
    for i, line in enumerate(lines):
        line = line.strip()
        if line.startswith('element vertex'):
            # 获取点的总数
            vertex_count = int(line.split()[-1])
        elif line == 'end_header':
            header_end = i + 1
            break

    if header_end == -1 or vertex_count == 0:
        print("错误：无法解析PLY文件头")
        return None

    # 读取所有点数据（从header_end开始，共vertex_count行）
    data_lines = lines[header_end:header_end + vertex_count]

    # 初始化数组
    xyz = np.zeros((vertex_count, 3), dtype=np.float32)
    rgb = np.zeros((vertex_count, 3), dtype=np.float32)
    labels = np.zeros(vertex_count, dtype=np.int32).reshape(-1, 1)

    # 解析每一行数据
    for idx, line in enumerate(data_lines):
        # 分割数据（处理可能的多个空格）
        parts = list(map(float, line.strip().split()))

        # 按照你的格式：x y z red green blue label
        xyz[idx] = parts[0:3]  # 前3列：坐标
        rgb[idx] = np.array(parts[3:6])   # 中间3列：RGB（归一化到0-1）
        labels[idx] = int(parts[6])  # 最后1列：标签

    print(f"成功读取 {vertex_count} 个点")
    print(f"坐标 shape: {xyz.shape}")
    print(f"RGB颜色 shape: {rgb.shape}")
    print(f"标签 shape: {labels.shape}")
    xyz_rgb_labels = np.concatenate((xyz, rgb, labels), axis=1)
    print(xyz_rgb_labels.shape)

    # 区分高标签和低标签数据
    high_label_mask = labels >= high_label_threshold
    low_label_mask = ~high_label_mask

    high_indices = np.where(high_label_mask)[0]
    low_indices = np.where(low_label_mask)[0]

    # 计算需要保留的数量
    high_keep = max(1, int(len(high_indices) * high_ratio))  # 至少保留1个点
    low_keep = max(1, int(len(low_indices) * low_ratio))

    # 随机采样保留的点
    np.random.seed(42)  # 固定随机种子，确保结果可复现
    high_sampled = np.random.choice(high_indices, high_keep, replace=False)
    low_sampled = np.random.choice(low_indices, low_keep, replace=False)

    # 合并采样结果
    all_sampled = np.unique(np.concatenate([high_sampled, low_sampled]))
    print('稀疏化数据:',xyz_rgb_labels[all_sampled].shape)
    xyz_rgb_labels_pd = pd.DataFrame(xyz_rgb_labels[all_sampled], )
    xyz_rgb_labels_pd.to_csv(os.path.join(save_path, data_name.split('.')[0] + '.csv'), header=False, index=False)


def data_Sparse():
    path = 'E:\point_cloud_data\Sheep\point_cloud\\'

    get_path_num = os.listdir(os.path.join(path))
    for i in get_path_num:
        for j in os.listdir(os.path.join(path, i)):
            if os.path.isfile(os.path.join(path, i, j)) == True:
                if j == '8_2.ply' or  j == '8_3.ply':
                    print(os.path.join(path, i, j))
                    read_ply_xyz_rgb_labels(os.path.join(path, i, j), j)
                    # print(points.shape)
                    # print(colors.shape)


if __name__ == '__main__':
    save_path = 'E:\point_cloud_data\Sheep\\sparse\\'
    os.makedirs(save_path, exist_ok=True)
    data_Sparse()  # 显示标签

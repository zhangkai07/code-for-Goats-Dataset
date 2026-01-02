import os
import numpy as np
import matplotlib.pyplot as plt
import warnings
import open3d as o3d
import pandas as pd

warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号


def save_pointcloud_screenshot(geometries, save_path, width=1600, height=1200):
    vis = o3d.visualization.Visualizer()
    # 创建窗口时设置边框为0
    vis.create_window(visible=False, width=width, height=height, window_name="PointCloud")

    # 添加所有几何对象
    for g in geometries:
        vis.add_geometry(g)

    # 获取视图控制器并调整视角以确保内容充满窗口
    ctr = vis.get_view_control()
    ctr.set_zoom(0.4)  # 适当缩放以避免内容边缘被截断

    # 设置渲染参数
    opt = vis.get_render_option()
    opt.background_color = [256, 256, 256]  # 背景设为黑色，可根据需要修改
    opt.show_coordinate_frame = False  # 不显示坐标系
    opt.point_size = 5 # 调整点大小，确保清晰可见

    # 更新渲染
    vis.update_geometry(None)
    vis.poll_events()
    vis.update_renderer()

    # 关键设置：捕获border_width=0` 去除白边
    vis.capture_screen_image(save_path, do_render=True)
    vis.destroy_window()

# 十六进制颜色转换为 open3d 可用的 [0, 1] 范围 RGB 函数
def hex_to_rgb(hex_color):
    hex_color = hex_color.lstrip('#')
    if len(hex_color) == 6:
        r = int(hex_color[0:2], 16) / 255.0
        g = int(hex_color[2:4], 16) / 255.0
        b = int(hex_color[4:6], 16) / 255.0
        return [r, g, b]
    else:
        raise ValueError("Invalid hex color format, should be #RRGGBB")




def get_real_image():
    path = '..//data//sheep//'
    path_image = 'pic_show/'

    # color_list = [
    #     [1, 0, 0],  # 红色
    #     [0, 0, 0],  # 黑色 (注意：可能和背景融合)
    #     [1, 1, 0],  # 黄色
    #     [0, 1, 0.5],  # 青绿色
    #     [0.33, 1, 1],  # 浅蓝色
    #     [0.5, 0.8, 0.2],  # 黄绿色
    #     [0.6, 0.4, 1],  # 紫色
    #     [0, 0.6, 0.2],  # 深绿色
    #     [0, 0.6, 1]  # 深绿色
    # ]

    color_hex_list = {
        "头": "#0000FF",
        "左耳": "#00BE40",
        "右耳": "#005BA3",
        "身体": "#1CFF00",
        "前腿": "#7CFF00",
        "后腿": "#DBFF00",
        "尾部": "#FFC200",
        "地面": "#FF6200",
        "背景": "#FF0200"
    }
    # 转换为 open3d 可用的 [0, 1] 范围 RGB 列表
    color_list = [hex_to_rgb(hex_color) for hex_color in color_hex_list.values()]


    os.makedirs(path_image, exist_ok=True)
    get_path = os.listdir(os.path.join(path))
    for i, gp in enumerate(get_path):
        if gp.split('.')[-1] == 'txt':
            source_data = np.loadtxt(os.path.join(path, gp))


            label = source_data[:, -1]

            if gp in os.listdir(path):

                print(i, gp)

                get_pointdata = []
                for ii in range(9):
                    point_cloud = o3d.geometry.PointCloud()
                    point_cloud.points = o3d.utility.Vector3dVector(source_data[label == ii, :3])  #
                    point_cloud.paint_uniform_color(color_list[ii])  # 为点云赋予颜色
                    R1 = point_cloud.get_rotation_matrix_from_xyz((1, 0.8, 2.6))
                    # R1 = point_cloud.get_rotation_matrix_from_xyz((2.7, 0.8, 1.1))

                    point_cloud.rotate(R1, center=(0, 0, 0))
                    get_pointdata.append(point_cloud)
                # 如果想查看效果，可用可视化窗口
                # o3d.visualization.draw_geometries(get_pointdata)
                save_path = os.path.join(path_image, f'real_{gp.split(".")[0]}.png')
                save_pointcloud_screenshot(get_pointdata, save_path)

def get_real_image2():
    path = 'E:\point_cloud_data\Sheep\sparse//'
    path_image = './real_data_show/'

    # color_list = [
    #     [1, 0, 0],  # 红色
    #     [0, 0, 0],  # 黑色 (注意：可能和背景融合)
    #     [1, 1, 0],  # 黄色
    #     [0, 1, 0.5],  # 青绿色
    #     [0.33, 1, 1],  # 浅蓝色
    #     [0.5, 0.8, 0.2],  # 黄绿色
    #     [0.6, 0.4, 1],  # 紫色
    #     [0, 0.6, 0.2],  # 深绿色
    #     [0, 0.6, 1]  # 深绿色
    # ]

    color_hex_list = {
        "头": "#0000FF",
        "左耳": "#00BE40",
        "右耳": "#005BA3",
        "身体": "#1CFF00",
        "前腿": "#7CFF00",
        "后腿": "#DBFF00",
        "尾部": "#FFC200",
        "地面": "#FF6200",
        "背景": "#FF0200"
    }
    # 转换为 open3d 可用的 [0, 1] 范围 RGB 列表
    color_list = [hex_to_rgb(hex_color) for hex_color in color_hex_list.values()]


    os.makedirs(path_image, exist_ok=True)
    get_path = os.listdir(os.path.join(path))
    for i, gp in enumerate(get_path):
        if gp.split('.')[-1] == 'csv' and '8_2.csv' == gp or '8_3.csv' == gp:
            print(gp)
            source_data = pd.read_csv(os.path.join(path, gp), header=None).values


            label = source_data[:, -1]

            if gp in os.listdir(path):

                print(i, gp)

                get_pointdata = []
                for ii in range(9):
                    point_cloud = o3d.geometry.PointCloud()
                    point_cloud.points = o3d.utility.Vector3dVector(source_data[label == ii, :3])  #
                    point_cloud.paint_uniform_color(color_list[ii])  # 为点云赋予颜色
                    # R1 = point_cloud.get_rotation_matrix_from_xyz((1, 0.8, 2.6))
                    R1 = point_cloud.get_rotation_matrix_from_xyz((1, 1.5, 2.6))
                    # R1 = point_cloud.get_rotation_matrix_from_xyz((2.7, 0.8, 1.1))

                    point_cloud.rotate(R1, center=(0, 0, 0))
                    get_pointdata.append(point_cloud)
                # 如果想查看效果，可用可视化窗口
                # o3d.visualization.draw_geometries(get_pointdata)
                save_path = os.path.join(path_image, f'real_{gp.split(".")[0]}.png')
                save_pointcloud_screenshot(get_pointdata, save_path)

def get_real_image3():
    path = './sheep_test1//data_csv//'
    path_image = './data_csv_show/'

    # color_list = [
    #     [1, 0, 0],  # 红色
    #     [0, 0, 0],  # 黑色 (注意：可能和背景融合)
    #     [1, 1, 0],  # 黄色
    #     [0, 1, 0.5],  # 青绿色
    #     [0.33, 1, 1],  # 浅蓝色
    #     [0.5, 0.8, 0.2],  # 黄绿色
    #     [0.6, 0.4, 1],  # 紫色
    #     [0, 0.6, 0.2],  # 深绿色
    #     [0, 0.6, 1]  # 深绿色
    # ]

    color_hex_list = {
        "头": "#0000FF",
        "左耳": "#00BE40",
        "右耳": "#005BA3",
        "身体": "#1CFF00",
        "前腿": "#7CFF00",
        "后腿": "#DBFF00",
        "尾部": "#FFC200",
        "地面": "#FF6200",
        "背景": "#FF0200"
    }
    # 转换为 open3d 可用的 [0, 1] 范围 RGB 列表
    color_list = [hex_to_rgb(hex_color) for hex_color in color_hex_list.values()]


    os.makedirs(path_image, exist_ok=True)
    get_path = os.listdir(os.path.join(path))
    for i, gp in enumerate(get_path):
        if gp.split('.')[-1] == 'csv':
            source_data = pd.read_csv(os.path.join(path, gp), header=None,sep=' ').values

            label = source_data[:, -1]

            if gp in os.listdir(path):

                print(i, gp)

                get_pointdata = []
                for ii in range(9):
                    point_cloud = o3d.geometry.PointCloud()
                    point_cloud.points = o3d.utility.Vector3dVector(source_data[label == ii, :3])  #
                    point_cloud.paint_uniform_color(color_list[ii])  # 为点云赋予颜色
                    R1 = point_cloud.get_rotation_matrix_from_xyz((1, 0.8, 2.6))
                    # R1 = point_cloud.get_rotation_matrix_from_xyz((2.7, 0.8, 1.1))

                    point_cloud.rotate(R1, center=(0, 0, 0))
                    get_pointdata.append(point_cloud)
                # 如果想查看效果，可用可视化窗口
                # o3d.visualization.draw_geometries(get_pointdata)
                save_path = os.path.join(path_image, f'real_{gp.split(".")[0]}.png')
                save_pointcloud_screenshot(get_pointdata, save_path)


if __name__ == '__main__':
    # get_real_image()  # 显示标签
    get_real_image2()  # 显示稀疏后的数据和标签
    get_real_image3()  # 显示处理完之后的数据

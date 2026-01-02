

import os

import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings('ignore')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
# import open3d as o3d
# from sklearn.model_selection import train_test_split
# from collections import Counter

plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号


def main(filename, ii):
    print('测试目标: ', filename, ii)

    data_all = pd.read_csv(filename, header=None).values
    # print(data_all.shape)
    label = np.array(data_all[:, -1], dtype=int)
    # pig = data_all[:, :-1]

    index_no_0 = data_all[label == 0]
    index_no_1 = data_all[label == 1]
    index_no_2 = data_all[label == 2]
    index_no_3 = data_all[label == 3]
    index_no_4 = data_all[label == 4]
    index_no_5 = data_all[label == 5]
    index_no_6 = data_all[label == 6]
    index_no_7 = data_all[label == 7]
    index_no_8 = data_all[label == 8]

    # X_train, X_test, y_train, y_test = train_test_split(pig[:,:-1], pig[:,-1])
    nums = 512

    get_index_0 = np.linspace(0, len(index_no_0)-1, nums - 64, dtype=int) # 头部
    get_index_1 = np.linspace(0, len(index_no_1)-1, nums - 64, dtype=int) # 左耳
    get_index_2 = np.linspace(0, len(index_no_2)-1, nums , dtype=int) # 右耳
    get_index_3 = np.linspace(0, len(index_no_3)-1, nums - 64, dtype=int) # 身体
    get_index_4 = np.linspace(0, len(index_no_4)-1, nums - 64, dtype=int) # 前腿
    get_index_5 = np.linspace(0, len(index_no_5)-1, nums - 64, dtype=int) # 后腿
    get_index_6 = np.linspace(0, len(index_no_6)-1, nums , dtype=int) # 尾部
    get_index_7 = np.linspace(0, len(index_no_7)-1, nums - 256 , dtype=int) # 地面
    get_index_8 = np.linspace(0, len(index_no_8)-1, nums + 320 + 256 - 512, dtype=int) # 背景
    # print(get_index_0.shape, get_index_1.shape)
    # print(index_no_0.shape, index_no_1.shape)
    # print(label)
    get_0 = index_no_0[get_index_0]
    get_1 = index_no_1[get_index_1]
    get_2 = index_no_2[get_index_2]
    get_3 = index_no_3[get_index_3]
    get_4 = index_no_4[get_index_4]
    get_5 = index_no_5[get_index_5]
    get_6 = index_no_6[get_index_6]
    get_7 = index_no_7[get_index_7]
    get_8 = index_no_8[get_index_8]
    # print(get_0.shape, get_1.shape)

    data_pd = pd.DataFrame(np.vstack((get_0, get_1, get_2, get_3, get_4, get_5, get_6, get_7, get_8)))
    # print(os.path.join(save_path2, ii))
    # print(data_pd.values.shape)
    # exit()
    iis = ii.split('.')[0]
    data_pd.to_csv(os.path.join(save_path2, iis + '.txt'), header=None, index=False, sep=' ')
    data_pd.to_csv(os.path.join(save_path3, ii), header=None, index=False, sep=' ')

    data_pd_valus = data_pd.values
    # 生成随机点云数据
    np.random.seed(42)
    x = data_pd_valus[:, 1]
    y = data_pd_valus[:, 0] * -1
    z = data_pd_valus[:, 2] * -1
    labels = data_pd_valus[:, -1]


    # 创建 3D 散点图
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(x, y, z, c=labels, cmap='plasma', s=4)

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    plt.title(f'cattle_{ii}')
    plt.savefig(os.path.join(save_path, ii.split('.')[0]), bbox_inches='tight', dpi=300)

    # plt.show()
    # np.savetxt(os.path.join(save_path, ii),np.vstack((get_0, get_1)), fmt='%6f')
    # CC = Counter(index_no_0)



if __name__ == '__main__':

 
    '''
    羊
    '''
    
    # filename = '../data/pig//'
    filename = 'E:\point_cloud_data\Sheep\sparse//'
    save_path = './/sheep_test1//pic//'
    save_path2 = './/sheep_test1//data//'
    save_path3 = './/sheep_test1//data_csv//'
    os.makedirs(save_path, exist_ok=True)
    os.makedirs(save_path2, exist_ok=True)
    os.makedirs(save_path3, exist_ok=True)

    for ii in os.listdir(os.path.join(filename)):
        print(os.path.join(filename, ii))
        if 'csv' in ii:
            main(os.path.join(filename, ii), ii)

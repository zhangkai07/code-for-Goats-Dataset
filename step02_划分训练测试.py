#!/usr/bin/env python
# -*- coding: utf-8 -*-
# time: 2024/12/16 13:12
# file: step01_数据降采样.py
# author: ZK
# email: 541295859@qq.com
from opcode import opname

import numpy as np

import os

import numpy as np
import pandas as pd
import warnings


warnings.filterwarnings('ignore')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

import json

def save_json(openfile, data):

    with open(openfile, 'w') as file:
        json.dump(data, file)

def split_cow():

    
    '''
    牛
    '''
    filename = './sheep_test1/data/'
    save_path = './/sheep_test1/train_test_split/'
    os.makedirs(save_path, exist_ok = True)

    data_list = os.listdir(os.path.join(filename)) 
    # data_train_list = []
    # for ii in range(1, 21): # 20
    #     for jj in range(3, 11): # 8
    #         data_train_list.extend([f'pig/{ii}_{jj}_1'])

    # data_val_list = [f'pig/{i}_2_1' for i in range(1, 21)]
    # data_test_list = [f'pig/{i}_1_1' for i in range(1, 21)]

    # print(len(data_train_list), len(data_test_list), len(data_val_list))
    # save_json(os.path.join(save_path, 'shuffled_train_file_list.json'), data_train_list)
    # save_json(os.path.join(save_path, 'shuffled_val_file_list.json'), data_val_list)
    # save_json(os.path.join(save_path, 'shuffled_test_file_list.json'), data_test_list)

    data_list2 = np.array([f'pig/{xx.split(".")[0]}' for xx in data_list])
    
    X_train, X_, _, _ = train_test_split(data_list2, data_list2, train_size=0.7)

    X_test, X_val, _, _ = train_test_split(X_, X_, train_size=0.5)

    save_json(os.path.join(save_path, 'shuffled_train_file_list.json'), X_train.tolist())
    save_json(os.path.join(save_path, 'shuffled_val_file_list.json'), X_val.tolist())
    save_json(os.path.join(save_path, 'shuffled_test_file_list.json'), X_test.tolist())


if __name__ == '__main__':
    split_cow()

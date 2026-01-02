import os
import torch
from torch import nn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

import torch.utils.data
import torch.nn.functional as F

def set_seed(seed=32):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    # torch.backends.cudnn.deterministic = True
def draw_curve(curve, save_path):
    print(curve)
    # epoch,instance_acc, class_acc, best_instance_acc, best_class_acc
    idx = ["epoch", "instance_acc", "class_acc", "best_instance_acc", "best_class_acc"]
    for i in range(1, 5):
        plt.plot(curve[:, i], label=idx[i])
    plt.legend()
    plt.savefig(os.path.join(save_path , "loss.png"), dpi=300, bbox_inches='tight')
    # plt.show()
    plt.close()

def feature_transform_reguliarzer(trans):
    d = trans.size()[1]
    I = torch.eye(d)[None, :, :]
    if trans.is_cuda:
        I = I.cuda()
    loss = torch.mean(torch.norm(torch.bmm(trans, trans.transpose(2, 1)) - I, dim=(1, 2)))
    return loss


class get_loss(torch.nn.Module):
    def __init__(self, mat_diff_loss_scale=0.001):
        super(get_loss, self).__init__()
        self.mat_diff_loss_scale = mat_diff_loss_scale

    def forward(self, pred, target, trans_feat):
        loss = F.nll_loss(pred, target)
        mat_diff_loss = feature_transform_reguliarzer(trans_feat)

        total_loss = loss + mat_diff_loss * self.mat_diff_loss_scale
        return total_loss
    

class get_loss2(nn.Module):
    def __init__(self):
        super(get_loss2, self).__init__()

    def forward(self, pred, target):
        total_loss = F.nll_loss(pred, target)

        return total_loss

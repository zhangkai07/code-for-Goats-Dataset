from models.PointMLP_part_segmentation import PointMLP
from models.PCT_seg import PCTSeg, PCT, Segmentation
from models.pointnet_part_seg import pointnet_parg_seg 
from models.pointnet2_part_seg_ssg import pointnet2_part_seg_ssg
from models.PointCNN import POINTCNN_SEG
from models.pointNext.pointnext import PointNeXt 
from models.GACNet import GACNet
from models.DGCNN import DGCNN_partseg  

from models.GACNet import GACNet  

import torch   
import torch.nn.functional as F

def getmodel(strss, batchsize, number_class, number_point):
    if strss == 'PointNet':
        # B, C, point_n
        return pointnet_parg_seg( part_num=number_class, normal_channel=False)
    elif strss == 'PointNetpp':
        # B, C, point_n
        return pointnet2_part_seg_ssg(num_classes=number_class, normal_channel=False)
    elif strss == 'PointCNN':
        # B, C, point_n
        return POINTCNN_SEG(batch=batchsize, number_of_point=number_point, num_classes = number_class)
    elif strss == 'PCT':
        # B, C, point_n
        return PCTSeg(npoints=number_point,  part_num=number_class)
 
    elif strss == 'PointMLP':
        # B, 3, point_n
        # B, feature, point_n
        return PointMLP(num_classes=number_class, points=number_point,)
 
    elif strss == 'GACNet':
        # B, 3, point_n
        # B, feature, point_n
        return GACNet(npoint = number_point, num_classes=number_class)
        
    elif strss == 'DGCNN':
        # B, 3, point_n
        # B, feature, point_n
        return DGCNN_partseg(k=24, emb_dims=number_point, seg_num_all=number_class)
    
    elif strss == 'PointNext':
        # B, 3, point_n
        # B, feature, point_n
        return PointNeXt(num_class=number_class, in_channel = 3,) 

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

class get_loss2(torch.nn.Module):
    def __init__(self):
        super(get_loss2, self).__init__()

    def forward(self, pred, target):
        total_loss = F.nll_loss(pred, target)
        return total_loss
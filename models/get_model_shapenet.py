from models.DGCNN import DGCNN_partseg
from models.PointMLP_part_segmentation import PointMLP
from models.PCT_seg import PCTSeg, PCT, Segmentation
# from models.D3_GCN import D3_GCN_segmentation_shapenet
from models.pointnet_part_seg import pointnet_parg_seg
from models.PointMamba.pt_mamba import pointmamba
from models.pointnet2_part_seg_ssg import pointnet2_part_seg_ssg
from models.GACNet import GACNet
from models.PointCNN import POINTCNN_SEG
from models.pointNext.pointnext import PointNeXt
from models.pointTransformer_Hengshuang.PointTransformer import PointTransformerSeg
from models.pointnet2_msg_DQ import pointnetpp_msg_DQ

from models.PointMamba.pt_mamba import pointmamba
from models.PoinTramba.point_mamba import Point_mamba
import torch 
from torch.autograd import Variable
import torch.nn.functional as F

def getmodel(strss, batchsize, number_class, number_point):
    if strss == 'PointNet':
        # B, C, point_n
        return pointnet_parg_seg( part_num=number_class, normal_channel=False).cuda() 
    elif strss == 'PointNetpp':
        # B, C, point_n
        return pointnet2_part_seg_ssg(num_classes=number_class, normal_channel=False).cuda()  
    elif strss == 'PointCNN':
        # B, C, point_n
        return POINTCNN_SEG(batch=batchsize, number_of_point=number_point, num_classes = number_class).cuda()
    elif strss == 'PCT':
        # B, C, point_n
        return PCTSeg(npoints=number_point,  part_num=number_class).to('cuda')
    elif strss == 'Point_TransformerV1':
        # B, point_n, C
        return  PointTransformerSeg(num_point=number_point,  num_class=number_class, input_dim=3).cuda()
    elif strss == 'GCANet':
        # B, 3, point_n
        # B, feature, point_n
        return  GACNet(npoint=number_point,num_classes=number_class).cuda() 
    
    elif strss == 'DGCNN':
        # B, 3, point_n
        # B, feature, point_n
        return DGCNN_partseg(k=24, emb_dims=1024, seg_num_all=number_class).cuda()  
    
    elif strss == 'PointMLP':
        # B, 3, point_n
        # B, feature, point_n
        return PointMLP(num_classes=number_class, points=number_point,).cuda() 
    
    elif strss == 'PointNext':
        # B, 3, point_n
        # B, feature, point_n
        return PointNeXt(num_class=number_class, in_channel = 3,).cuda()  
        
    elif strss == 'PointMamba':
        # B, 3, point_n
        # B, feature, point_n
        return pointmamba(cls_dim=number_class).cuda()
    elif strss == 'pointnet2_seg_DQ':
        # B, C, point_n
        return pointnetpp_msg_DQ(num_classes=number_class, normal_channel=True).cuda()  
    elif strss == 'PoinTramba':
        # B, 3, point_n
        # B, feature, point_n
        return Point_mamba(cls_dim=number_class).cuda() 
    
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
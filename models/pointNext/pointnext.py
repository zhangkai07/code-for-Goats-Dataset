import torch.nn as nn
from .FeatureExtractorPart.pointnext import Stage, FeaturePropagation, Head
import torch.nn.functional as F

class PointNeXt(nn.Module):
    """
    PointNeXt语义分割模型特征提取部分
    """

    def __init__(self, num_class=50, in_channel = 3,normal=True, npoint = [512, 128, 32, 8],radius_list = [[0.1, 0.2], [0.2, 0.4, 0.4], [0.4, 0.8], [0.8, 1.6]],nsample_list= [[16, 16], [16, 16, 16], [16, 16], [8, 8]],expansion=4, head= [512, 256]):
        super().__init__()
        self.type = 'segmentation'
        self.num_class = num_class
        self.coor_dim = in_channel
        self.normal = normal
        self.width = 32

        self.mlp = nn.Conv1d(in_channels=self.coor_dim  , out_channels=self.width, kernel_size=1)
        self.stage = nn.ModuleList()

        for i in range(len(npoint)):
            self.stage.append(
                Stage(
                    npoint=npoint[i], radius_list=radius_list[i], nsample_list=nsample_list[i],
                    in_channel=self.width, expansion=expansion, coor_dim=self.coor_dim
                )
            )
            self.width *= 2

        if self.type == 'segmentation':
            self.decoder = nn.ModuleList()
            for i in range(len(npoint)):
                self.decoder.append(
                    FeaturePropagation(in_channel=[self.width, self.width // 2], mlp=[self.width // 2, self.width // 2],
                                       coor_dim=self.coor_dim)
                )
                self.width = self.width // 2

        self.head = Head(in_channel=self.width, mlp=head, num_class=self.num_class, task_type=self.type)

    def forward(self, l0_xyz, l0_points):
        # l0_xyz, l0_points = x[:, :self.coor_dim, :], x[:, :self.coor_dim + self.coor_dim * self.normal, :]

        l0_points = self.mlp(l0_points)

        record = [[l0_xyz, l0_points]]
        for stage in self.stage:
            record.append(list(stage(*record[-1])))
        if self.type == 'segmentation':
            for i, decoder in enumerate(self.decoder):
                record[-i-2][1] = decoder(record[-i-2][0], record[-i-1][0], record[-i-2][1], record[-i-1][1])
            points_cls = self.head(record[0][1])

        else:
            points_cls = self.head(record[-1][1])
        
        points_cls = F.log_softmax(points_cls, dim=1)
        points_cls = points_cls.permute(0, 2, 1)
        return points_cls
    
if __name__ == '__main__':
    import torch 

    data =  torch.rand(2, 3, 1024).cuda()
    datax = torch.rand(2, 3, 1024).cuda()

    model = PointNeXt(num_class=50, in_channel = 3, ).cuda()
    out = model(data,datax )  # [2,2048,50]
    print(out.shape)

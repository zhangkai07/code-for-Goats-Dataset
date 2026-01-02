import argparse
import os
import torch
import datetime
import logging
import sys
import shutil
import provider
import numpy as np

from pathlib import Path
from tqdm import tqdm
from ShapeNetDataLoader import PartNormalDataset
from utils import *
from get_model_shapenet import *




BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = BASE_DIR
sys.path.append(os.path.join(ROOT_DIR, 'models'))


seg_classes = {'sheep': [0, 1, 2, 3 , 4, 5, 6, 7, 8], }


seg_label_to_cat = {}  # {0:Airplane, 1:Airplane, ...49:Table}
for cat in seg_classes.keys():
    for label in seg_classes[cat]:
        seg_label_to_cat[label] = cat



def inplace_relu(m):
    classname = m.__class__.__name__
    if classname.find('ReLU') != -1:
        m.inplace=True

def to_categorical(y, num_classes,device):
    """ 1-hot encodes a tensor """
    new_y = torch.eye(num_classes)[y.cpu().data.numpy(),]
    if (y.is_cuda):
        return new_y.to(device)
    return new_y

def weight_init(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_normal_(m.weight)
        # nn.init.constant_(m.bias, 0)
    # 也可以判断是否为conv2d，使用相应的初始化方式
    elif isinstance(m, nn.Conv1d):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
    # 是否为批归一化层
    elif isinstance(m, nn.BatchNorm1d):
        nn.init.constant_(m.weight, 0.01)
        # nn.init.constant_(m.bias, 0)

    # elif isinstance(m, nn.LayerNorm):
    #     nn.init.constant_(m.weight, 0.01)


def parse_args(model_name):
    parser = argparse.ArgumentParser('Model')
    parser.add_argument('--model', type=str, default=model_name, help='model name')
    parser.add_argument('--batch_size', type=int, default=4, help='batch Size during training')
    parser.add_argument('--epoch', default=150, type=int, help='epoch to run')
    parser.add_argument('--learning_rate', default=0.00001, type=float, help='initial learning rate')
    parser.add_argument('--gpu', type=str, default='0', help='specify GPU devices')
    parser.add_argument('--optimizer', type=str, default='Adam', help='Adam or SGD')
    parser.add_argument('--log_dir', type=str, default='seg3', help='log path')
    parser.add_argument('--decay_rate', type=float, default=1e-4, help='weight decay')
    parser.add_argument('--npoint', type=int, default=1024*4, help='point Number')
    parser.add_argument('--use_normals', action='store_true', default=True, help='use normals')
    parser.add_argument('--step_size', type=int, default=20, help='decay step for lr decay')
    parser.add_argument('--lr_decay', type=float, default=0.5, help='decay rate for lr decay')
    parser.add_argument('--num_classes', type=int, default=2,  help='part_num for lr decay')

    return parser.parse_args()


def main(model_name):

    args = parse_args(model_name)
    def log_string(str):
        logger.info(str)
        print(str)

    '''HYPER PARAMETER'''
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


    exp_dir = Path('./log/')
    exp_dir.mkdir(exist_ok=True)

    exp_dir = exp_dir.joinpath(args.log_dir)
    exp_dir.mkdir(exist_ok=True)
    checkpoints_dir = exp_dir.joinpath(f'checkpoints/{args.model}')
    os.makedirs(checkpoints_dir, exist_ok=True)
    log_dir = exp_dir.joinpath('logs/')
    log_dir.mkdir(exist_ok=True)


    
    logger = logging.getLogger("Model")
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler = logging.FileHandler('%s/%s.txt' % (log_dir, args.model))
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    log_string('PARAMETER ...')
    log_string(args)

    root = './sheep_test1/'

    # print(os.path.dirname(os.path.abspath(__file__))) # 输出当前路径的绝对路径
    # exit()

    TRAIN_DATASET = PartNormalDataset(root=root, npoints=args.npoint, split='trainval', normal_channel=args.use_normals)
    trainDataLoader = torch.utils.data.DataLoader(TRAIN_DATASET, batch_size=args.batch_size, shuffle=True, drop_last=True)
    TEST_DATASET = PartNormalDataset(root=root, npoints=args.npoint, split='test', normal_channel=args.use_normals)
    testDataLoader = torch.utils.data.DataLoader(TEST_DATASET, batch_size=args.batch_size, shuffle=False)
    log_string("The number of training pig is: %d" % len(TRAIN_DATASET))
    log_string("The number of test pig is: %d" % len(TEST_DATASET))

    num_classes = 1
    num_part = 9
    
    classifier = getmodel(strss=args.model, batchsize =args.batch_size, number_class = num_part, number_point=args.npoint)

    
    if args.model in  ['PointNet','PointNetpp' ]:
        criterion = get_loss()
    else:
        criterion = get_loss2()

    classifier.apply(weight_init).to(device)

    def weights_init(m):
        classname = m.__class__.__name__
        if classname.find('Conv2d') != -1:
            torch.nn.init.xavier_normal_(m.weight.data)
            # torch.nn.init.constant_(m.bias.pig, 0.0)
        elif classname.find('Linear') != -1:
            torch.nn.init.xavier_normal_(m.weight.data)
            # torch.nn.init.constant_(m.bias.pig, 0.0)

    try:
        checkpoint = torch.load(str(exp_dir) + f'/checkpoints/{args.model}/best_model.pth')
        start_epoch = checkpoint['epoch']
        classifier.load_state_dict(checkpoint['model_state_dict'])
        log_string('Use pretrain model')
    except:
        log_string('No existing model, starting training from scratch...')
        start_epoch = 0
        classifier = classifier.apply(weights_init)
    start_epoch = 0
    if args.optimizer == 'Adam':
        optimizer = torch.optim.AdamW(
            classifier.parameters(),
            lr=args.learning_rate,
            betas=(0.9, 0.999),
            eps=1e-08,
            weight_decay=args.decay_rate
        )
    else:
        optimizer = torch.optim.SGD(classifier.parameters(), lr=args.learning_rate, momentum=0.9)

    def bn_momentum_adjust(m, momentum):
        if isinstance(m, torch.nn.BatchNorm2d) or isinstance(m, torch.nn.BatchNorm1d):
            m.momentum = momentum

    LEARNING_RATE_CLIP = 1e-5
    MOMENTUM_ORIGINAL = 0.1
    MOMENTUM_DECCAY = 0.5
    MOMENTUM_DECCAY_STEP = args.step_size

    best_acc = 0
    global_epoch = 0
    best_class_avg_iou = 0
    best_inctance_avg_iou = 0

    for epoch in range(start_epoch, args.epoch):
        mean_correct = []

        log_string('Epoch %d (%d/%s):' % (global_epoch + 1, epoch + 1, args.epoch))
        # '''Adjust learning rate and BN momentum'''
        lr = max(args.learning_rate * (args.lr_decay ** (epoch // args.step_size)), LEARNING_RATE_CLIP)
        log_string('Learning rate:%f' % lr)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        momentum = MOMENTUM_ORIGINAL * (MOMENTUM_DECCAY ** (epoch // MOMENTUM_DECCAY_STEP))
        if momentum < 0.01:
            momentum = 0.01
        print('BN momentum updated to: %f' % momentum)
        classifier = classifier.apply(lambda x: bn_momentum_adjust(x, momentum))
        classifier = classifier.train()

        '''learning one epoch'''
        for i, (points, label, target) in tqdm(enumerate(trainDataLoader), total=len(trainDataLoader), smoothing=0.9):
            optimizer.zero_grad()

            points = points.data.numpy()
            # print(points.shape)
            points_feature = torch.Tensor(points)[:, :, 3:6].float().to(device)
            points[:, :, 0:3] = provider.random_scale_point_cloud(points[:, :, 0:3])
            points[:, :, 0:3] = provider.shift_point_cloud(points[:, :, 0:3])
            points0 = torch.Tensor(points.copy()).to(device)
            points = torch.Tensor(points[:, :, 0:3])
            points, label, target = points.float().to(device), label.float().to(device), target.long().to(device)
            points = points.transpose(2, 1)
            points0 = points0.transpose(2, 1)
            points_feature = points_feature.transpose(2, 1)
       
            if args.model in ['PointNet', 'PointNetpp']:
                seg_pred, trans_feat = classifier(points, to_categorical(label, num_classes, device))
            elif args.model in [ 'PointNext', 'GACNet', 'PointNeXt_QG']:
                seg_pred = classifier(points, points_feature)
            elif args.model in ['PointMamba']:
                seg_pred = classifier(points, label)
            elif args.model in ['pointnet2_seg_DQ','pointnetpp_msg_ZHS', 'pointnetpp_ssg_ZHS']:

                seg_pred, _ = classifier(points0,to_categorical(label, num_classes, device).squeeze(dim=1))
            elif args.model in ['PointCNN', 'Point_TransformerV1']:
                points = points.transpose(2, 1)
                seg_pred = classifier(points)
            elif args.model in ['PointMLP']:
                seg_pred = classifier(points, points_feature,  to_categorical(label, num_classes, device))
            elif args.model in ['DGCNN', 'PCT']:
                seg_pred = classifier(points, to_categorical(label, num_classes, device))
            else: 
                seg_pred = classifier(points, to_categorical(label, num_classes, device))

            target = target.view(-1, 1)[:, 0]
            seg_pred = seg_pred.contiguous().view(-1, num_part) 
            pred_choice =  seg_pred.data.max(1)[1]
  
            correct = pred_choice.eq(target.data).cpu().sum()

            mean_correct.append(correct.item() / (args.batch_size * args.npoint))
            if args.model in  ['PointNet','PointNetpp', ]:
                loss = criterion(seg_pred, target, trans_feat)
            else:
                loss = criterion(seg_pred, target)
            # loss = criterion(seg_pred, target, trans_feat)
            loss.backward()
            optimizer.step()

        train_instance_acc = np.mean(mean_correct)
        log_string('Train accuracy is: %.5f' % train_instance_acc)

        with torch.no_grad():
            test_metrics = {}
            total_correct = 0
            total_seen = 0
            total_seen_class = [0 for _ in range(num_part)]
            total_correct_class = [0 for _ in range(num_part)]
            shape_ious = {cat: [] for cat in seg_classes.keys()}
            seg_label_to_cat = {}  # {0:Airplane, 1:Airplane, ...49:Table}

            for cat in seg_classes.keys():
                for label in seg_classes[cat]:
                    seg_label_to_cat[label] = cat

            classifier = classifier.eval()

            for batch_id, (points_s, label, target) in tqdm(enumerate(testDataLoader), total=len(testDataLoader), smoothing=0.9):
                cur_batch_size, NUM_POINT, _  = points_s.size()
                points, label, target = points_s[:, :, 0:3].float().to(device), label.float().to(device), target.long().to(device)
                points_feature = torch.Tensor(points_s)[:, :, 3:6].float().to(device)

                points = points.transpose(2, 1)
                points_s = points_s.transpose(2, 1).to(device)
                # points_s = points_s.to(device)
                points_feature = points_feature.transpose(2, 1)

                if args.model in ['PointNet', 'PointNetpp' ]:
                    seg_pred, _ = classifier(points, to_categorical(label, num_classes, device))
                elif args.model in [ 'PointNext', 'GACNet', 'PointNeXt_QG']:
                    seg_pred = classifier(points, points_feature)
                elif args.model in ['PointMamba']:
                    seg_pred = classifier(points, label)
                elif args.model in ['pointnet2_seg_DQ','pointnetpp_msg_ZHS','pointnetpp_ssg_ZHS']:
                    seg_pred, _ = classifier(points_s, to_categorical(label,num_classes, device).squeeze(dim=1))
                elif args.model in ['PointCNN','Point_TransformerV1']:
                    points = points.transpose(2, 1)
                    seg_pred = classifier(points)
                elif args.model in ['PointMLP' ]: 
                    seg_pred = classifier(points, points_feature,  to_categorical(label, num_classes, device))
                elif args.model in ['DGCNN', 'PCT']:
                    seg_pred = classifier(points, to_categorical(label,num_classes, device)) 
                else: 
                    seg_pred = classifier(points, to_categorical(label, num_classes, device))

                cur_pred_val = seg_pred.cpu().data.numpy()
                cur_pred_val_logits = cur_pred_val
                cur_pred_val = np.zeros((cur_batch_size, NUM_POINT)).astype(np.int32)
                target = target.cpu().data.numpy()
                
                for i in range(cur_batch_size):
                    cat = seg_label_to_cat[target[i, 0]]
                    logits = cur_pred_val_logits[i, :, :] 
                    cur_pred_val[i, :] = np.argmax(logits[:, seg_classes[cat]], 1) + seg_classes[cat][0]

                correct = np.sum(cur_pred_val == target)
                total_correct += correct
                total_seen += (cur_batch_size * NUM_POINT)

                for l in range(num_part):
                    total_seen_class[l] += np.sum(target == l)
                    total_correct_class[l] += (np.sum((cur_pred_val == l) & (target == l)))

                for i in range(cur_batch_size):
                    segp = cur_pred_val[i, :]
                    segl = target[i, :]
                    cat = seg_label_to_cat[segl[0]]
                    part_ious = [0.0 for _ in range(len(seg_classes[cat]))]
                    for l in seg_classes[cat]:
                        if (np.sum(segl == l) == 0) and (
                                np.sum(segp == l) == 0):  # part is not present, no prediction as well
                            part_ious[l - seg_classes[cat][0]] = 1.0
                        else:
                            part_ious[l - seg_classes[cat][0]] = np.sum((segl == l) & (segp == l)) / float(
                                np.sum((segl == l) | (segp == l)))
                    shape_ious[cat].append(np.mean(part_ious))

            all_shape_ious = []
            for cat in shape_ious.keys():
                for iou in shape_ious[cat]:
                    all_shape_ious.append(iou)
                shape_ious[cat] = np.mean(shape_ious[cat])
            mean_shape_ious = np.mean(list(shape_ious.values()))
            test_metrics['accuracy'] = total_correct / float(total_seen)
            test_metrics['class_avg_accuracy'] = np.mean(
                np.array(total_correct_class) / np.array(total_seen_class, dtype=float))
            for cat in sorted(shape_ious.keys()):
                log_string('eval mIoU of %s %f' % (cat + ' ' * (14 - len(cat)), shape_ious[cat]))
            test_metrics['class_avg_iou'] = mean_shape_ious
            test_metrics['inctance_avg_iou'] = np.mean(all_shape_ious)

        log_string('Epoch %d test Accuracy: %f  Class avg mIOU: %f   Inctance avg mIOU: %f' % (
            epoch + 1, test_metrics['accuracy'], test_metrics['class_avg_iou'], test_metrics['inctance_avg_iou']))
        if (test_metrics['inctance_avg_iou'] >= best_inctance_avg_iou):
            logger.info('Save model...')
            savepath = str(checkpoints_dir) + '/best_model.pth'
            log_string('Saving at %s' % savepath)
            state = {
                'epoch': epoch,
                'train_acc': train_instance_acc,
                'test_acc': test_metrics['accuracy'],
                'class_avg_iou': test_metrics['class_avg_iou'],
                'inctance_avg_iou': test_metrics['inctance_avg_iou'],
                'model_state_dict': classifier.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }
            torch.save(state, savepath)
            log_string('Saving model....')

        if test_metrics['accuracy'] > best_acc:
            best_acc = test_metrics['accuracy']
        if test_metrics['class_avg_iou'] > best_class_avg_iou:
            best_class_avg_iou = test_metrics['class_avg_iou']
        if test_metrics['inctance_avg_iou'] > best_inctance_avg_iou:
            best_inctance_avg_iou = test_metrics['inctance_avg_iou']
        print('Best accuracy is: %.5f' % best_acc)
        print('Best class avg mIOU is: %.5f' % best_class_avg_iou)
        print('Best inctance avg mIOU is: %.5f' % best_inctance_avg_iou)
        log_string('Best accuracy is: %.5f' % best_acc)
        log_string('Best class avg mIOU is: %.5f' % best_class_avg_iou)
        log_string('Best inctance avg mIOU is: %.5f' % best_inctance_avg_iou)
        global_epoch += 1


if __name__ == '__main__':
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    set_seed(42)
    # model_list = ['PointNet','PointNetpp','PointCNN','Point_TransformerV1','PointMLP','PointNext','PointMamba', 'GACNet','pointnet2_seg_DQ', 'pointnetpp_msg_ZHS','pointnetpp_ssg_ZHS']
    

    # model_list = ['PointNet','PointNetpp','Point_TransformerV1','PointNext', 'PointNeXt_QG'] # 
    model_list = ['PointNeXt_QG',] # 
    for model_names in model_list:
        main(model_names)

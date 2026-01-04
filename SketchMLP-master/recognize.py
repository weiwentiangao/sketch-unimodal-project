import os
import pickle
import time
from Dataset import get_dataloader
import torch
import numpy as np
import torch.nn as nn
from Utils import save_checkpoint, load_checkpoint, draw_three, off2abs
from Networks5 import net
from Hyper_params import hp
from tensorboardX import SummaryWriter
import torch.optim as optim
import random
from metrics import AverageMeter, accuracy
from tqdm.auto import tqdm
from Utils import get_cosine_schedule_with_warmup
from SketchUtils import SketchUtil
import torchvision.transforms as transforms
from PIL import Image

seed = 1010
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)

# 定义用于处理生成数据的数据集类
class GeneratedSketchDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.img_urls = []
        self.coordinate_urls = []
        self.labels = []
        self.label_map = {}  # 用于映射类别名称到标签ID
        
        # 获取所有类别目录
        categories = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
        
        # 获取原始QuickDraw414k数据集的类别索引映射
        original_label_map = self.get_original_label_map()
        
        # 为每个类别分配标签ID（使用原始模型的索引）
        for category in categories:
            if category in original_label_map:
                self.label_map[category] = original_label_map[category]
                category_dir = os.path.join(data_dir, category)
                
                # 获取该类别下所有npy文件
                for file_name in os.listdir(category_dir):
                    if file_name.endswith('.npy'):
                        # 由于我们不需要实际的图像文件，只需要坐标数据
                        # 我们可以生成一个虚拟的图像路径
                        self.img_urls.append(os.path.join(category_dir, file_name.replace('.npy', '.png')))
                        self.coordinate_urls.append(os.path.join(category_dir, file_name))
                        self.labels.append(original_label_map[category])
            else:
                print(f"Warning: Category '{category}' not found in original QuickDraw414k dataset!")
        
        print(f'Total Generated Samples: {len(self.labels)}')
        print(f'Categories: {categories}')
        print(f'Label Map: {self.label_map}')
        
        # 获取图像变换
        self.transform = self.get_transform()
    
    def get_original_label_map(self):
        """
        获取原始QuickDraw414k数据集的类别索引映射
        通过扫描原始数据集的test目录来确定类别索引
        """
        original_label_map = {}
        
        # 原始数据集的test目录路径
        original_test_dir = 'Data/QuickDraw414k/coordinate_files/test'
        
        # 获取所有类别目录并排序
        original_categories = sorted([d for d in os.listdir(original_test_dir) if os.path.isdir(os.path.join(original_test_dir, d))])
        
        # 为每个类别分配索引（与data_processing.ipynb中的方式一致）
        for idx, category in enumerate(original_categories):
            # 转换为小写并去除下划线，以便与生成数据的类别名称匹配
            normalized_category = category.lower().replace('_', '')
            original_label_map[normalized_category] = idx
        
        return original_label_map
    
    def get_transform(self):
        transform_list = []
        transform_list.extend([
            transforms.ToTensor(), 
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        return transforms.Compose(transform_list)
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, item):
        coordinate_url = self.coordinate_urls[item]
        label = self.labels[item]
        
        # 加载坐标数据
        seq = np.load(coordinate_url, encoding='latin1', allow_pickle=True)
        
        for row in seq:
            if row[2] == 0:
                row[2] = 1
            elif row[2] == 1:
                row[2] = 0
        
        # 确保数据格式正确
        if seq.dtype == 'object':
            seq = seq[0]
        
        # 如果序列长度不足100，进行填充
        if seq.shape[0] < 100:
            padding = np.full((100 - seq.shape[0], 3), -1, dtype='float32')
            seq = np.concatenate((seq, padding), axis=0)
        # 如果序列长度超过100，进行截断
        elif seq.shape[0] > 100:
            seq = seq[:100, :]
        
        # 确保序列形状为(100, 3)
        seq = seq.astype('float32')[:100, :3]
        
        # 找到填充的位置
        index_neg = np.where(seq == -1)[0]
        
        # 转换偏移坐标为绝对坐标
        if len(index_neg) == 0:
            seq = off2abs(seq)
        else:
            seq[:index_neg[0], :] = off2abs(seq[:index_neg[0], :])
        
        # 生成图像
        img = draw_three(seq, stroke_flag=0)
        
        # 应用变换
        sketch_img = self.transform(img)
        
        # 归一化坐标
        seq[:, 0:2] = seq[:, 0:2] / 256
        
        # 返回样本
        sample = {'sketch_img': sketch_img, 'sketch_points': seq,
                  'sketch_label': label, 'seq_len': 100}
        return sample

# 定义训练器类
class trainer:
    def __init__(self, loss_f, model):
        self.loss_f = loss_f
        self.model = model
        self.iter = 0

    def valid_epoch(self, loader, epoch):
        self.model.eval()
        loader = tqdm(loader)
        losses = AverageMeter()
        top1 = AverageMeter()
        top5 = AverageMeter()

        print("\n************Evaluation*************")
        for batch_idx, (batch) in enumerate(loader):
            with torch.no_grad():
                imgs = batch['sketch_img']
                seqs = batch['sketch_points']
                labels = batch['sketch_label']
                if (len(hp.gpus) > 0):
                    batch_imgs, batch_seqs, batch_labels = imgs.cuda(), seqs.cuda(), labels.cuda()
                predicted, img_logsoftmax, seq_logsoftmax, cv_important = self.model(batch_imgs, batch_seqs)
                # 移除权重记录器的更新
                loss, mix_loss, img_loss, seq_loss = self.myloss(predicted, img_logsoftmax, seq_logsoftmax, batch_labels)
                loss = loss.detach().cpu().numpy()
                mix_loss = mix_loss.detach().cpu().numpy()
                img_loss = img_loss.detach().cpu().numpy()
                seq_loss = seq_loss.detach().cpu().numpy()
                losses.update(loss.item(), batch_imgs.size(0))

                err1, err5 = accuracy(predicted.data, batch_labels, topk=(1, 5))
                top1.update(err1.item(), batch_imgs.size(0))
                top5.update(err5.item(), batch_imgs.size(0))

        return top1.avg, top5.avg, losses.avg

    def myloss(self, predicted, img_ls, seq_ls, labels):
        mix_loss = self.loss_f(predicted, labels)
        img_loss = self.loss_f(img_ls, labels)
        seq_loss = self.loss_f(seq_ls, labels)
        loss = hp.mix_weight * mix_loss + hp.img_weight * img_loss + hp.seq_weight * seq_loss
        return loss, mix_loss, img_loss, seq_loss

    def run(self, test_loader):
        test_err1, test_err5, test_loss = self.valid_epoch(test_loader, 0)
        # 移除权重记录器的计算和打印
        print("\nval_loss:{:.4f} | err1:{:.4f} | err5:{:.4f}".format(test_loss, test_err1, test_err5))

# 主程序
if __name__ == '__main__':
    print("***********- READ DATA and processing-*************")
    
    # 加载生成的数据
    generated_data_dir = 'absolute_coords'
    dataset_Generated = GeneratedSketchDataset(generated_data_dir)
    
    # 创建数据加载器
    dataloader_Generated = torch.utils.data.DataLoader(
        dataset_Generated, 
        batch_size=1, 
        shuffle=False,
        num_workers=int(hp.nThreads)
    )

    print("***********- loading model -*************")
    if(len(hp.gpus)==0):#cpu
        model = net()
    elif(len(hp.gpus)==1):
        os.environ["CUDA_VISIBLE_DEVICES"] = str(hp.gpus[0])
        model = net().cuda()
    else:#multi gpus
        gpus = ','.join(str(i) for i in hp.gpus)
        os.environ["CUDA_VISIBLE_DEVICES"] = gpus
        model = net().cuda()
        gpus = [i for i in range(len(hp.gpus))]
        model = torch.nn.DataParallel(model, device_ids=gpus)

    print('load pretrain model')
    if hp.Dataset=='QuickDraw':
        model_name = 'QD'
    elif hp.Dataset == 'QuickDraw414k':
        model_name = 'QD414k'

    checkpoint = torch.load('./pretrain/'+model_name+'.pkl')['net_state_dict']
    model.load_state_dict(checkpoint)
    loss_f = nn.CrossEntropyLoss(label_smoothing=0.1)

    print('''***********- Evaluating Generated Data -*************''')
    params_total = sum(p.numel() for p in model.parameters())
    print("Number of parameter: %.2fM"%(params_total/1e6))
    Trainer = trainer(loss_f, model)
    Trainer.run(dataloader_Generated)
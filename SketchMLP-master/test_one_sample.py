import os
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
from Networks5 import net
from Hyper_params import hp
from Utils import draw_three, off2abs

# 设置随机种子
seed = 1010
torch.manual_seed(seed)
np.random.seed(seed)

# 加载模型
print("***********- loading model -*************")
if len(hp.gpus) == 0:  # cpu
    model = net()
elif len(hp.gpus) == 1:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(hp.gpus[0])
    model = net().cuda()
else:  # multi gpus
    gpus = ','.join(str(i) for i in hp.gpus)
    os.environ["CUDA_VISIBLE_DEVICES"] = gpus
    model = net().cuda()
    gpus = [i for i in range(len(hp.gpus))]
    model = torch.nn.DataParallel(model, device_ids=gpus)

# 加载预训练权重
if hp.Dataset == 'QuickDraw':
    model_name = 'QD'
elif hp.Dataset == 'QuickDraw414k':
    model_name = 'QD414k'

checkpoint = torch.load('./pretrain/' + model_name + '.pkl')['net_state_dict']
model.load_state_dict(checkpoint)
model.eval()

# 定义单个样本测试类
class SingleSampleTester:
    def __init__(self, model):
        self.model = model
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
    
    def get_category_names(self):
        """获取类别名称列表"""
        original_test_dir = 'Data/QuickDraw414k/coordinate_files/test'
        category_names = sorted([d for d in os.listdir(original_test_dir) if os.path.isdir(os.path.join(original_test_dir, d))])
        return category_names
    
    # 修复后的process_sample方法
    def process_sample(self, sample_path, is_generated=True):
        """处理单个样本，返回模型输入和可视化图像"""
        # 加载坐标数据
        seq = np.load(sample_path, encoding='latin1', allow_pickle=True)
        
        if is_generated:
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
        
        if len(index_neg) == 0:
            seq_abs = off2abs(seq)
            seq[:, 0:2] /= 256
        else:
            seq_abs = seq.copy()
            seq_abs[:index_neg[0], :] = off2abs(seq[:index_neg[0], :])
            seq[:index_neg[0], 0:2] /= 256
            # print(seq)
        
        # 生成图像
        img = draw_three(seq_abs, stroke_flag=0)
        
        # 图像变换
        img_tensor = self.transform(img).unsqueeze(0)
        
        seq_tensor = torch.tensor(seq).unsqueeze(0)
        # print(seq_tensor)
        # 移动到GPU（如果需要）
        if len(hp.gpus) > 0:
            img_tensor, seq_tensor = img_tensor.cuda(), seq_tensor.cuda()
        
        return img_tensor, seq_tensor, img, seq_abs
    
    def test_one_sample(self, category, sample_index="0000", is_generated=True):
        """测试单个样本"""
        print(f"***********- Testing sample: {category} -*************")
        print(f"Is generated sample: {is_generated}")
        
        # 获取类别名称列表
        category_names = self.get_category_names()
        print(f"Total categories: {len(category_names)}")
        
        # 获取真实标签索引
        true_label = category_names.index(category) if category in category_names else -1
        print(f"True label: {category} (index: {true_label})")
        
        # 确定样本路径
        if is_generated:
            sample_path = f'absolute_coords/{category}/{category}_{sample_index}.npy'
        else:
            sample_path = f'Data/QuickDraw414k/coordinate_files/test/{category}/{category}_{sample_index}.npy'
        
        print(f"Sample path: {sample_path}")
        print("-" * 70)
        
        # 处理样本
        img_tensor, seq_tensor, img, seq_abs = self.process_sample(sample_path, is_generated)
        print(f"Image shape: {img_tensor.shape}")
        print(f"Sequence shape: {seq_tensor.shape}")
        print("-" * 70)
        
        # 获取分类结果
        with torch.no_grad():
            predicted, img_ans, seq_ans, img_jdg = self.model(img_tensor, seq_tensor)
        
        # 获取预测概率
        probabilities = torch.nn.functional.softmax(predicted, dim=1).squeeze().cpu().numpy()
        
        # 获取top5结果
        topk = 5
        topk_indices = np.argsort(probabilities)[-topk:][::-1]
        topk_probs = probabilities[topk_indices]
        topk_names = [category_names[i] for i in topk_indices]
        
        # 显示分类结果
        print(f"***********- Classification Results -*************")
        print(f"True label: {category} (index: {true_label})")
        print("\nTop 5 predictions:")
        for i, (name, prob, idx) in enumerate(zip(topk_names, topk_probs, topk_indices)):
            print(f"  Top-{i+1}: {name} (index: {idx}) - Probability: {prob:.6f}")
        print("-" * 70)
        
        return topk_names, topk_probs, topk_indices, true_label

# 执行测试
if __name__ == "__main__":
    # 测试参数
    category = 'eye'  # 测试的类别
    sample_index = "0000"  # 测试的样本索引
    is_generated = True  # 是否测试生成样本
    
    # 创建测试器并运行
    tester = SingleSampleTester(model)
    tester.test_one_sample(category, sample_index, is_generated)
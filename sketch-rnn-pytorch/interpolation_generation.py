import numpy as np
import torch
from torch.autograd import Variable
import os
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# 导入原始超参数和模型
import sys
sys.path.append('.')
from sketch_rnn import HParams, EncoderRNN, DecoderRNN, data, labels, Nmax

hp = HParams()
use_cuda = torch.cuda.is_available()


class InterpolationGenerator:
    def __init__(self, encoder_path, decoder_path):
        """初始化生成器，加载训练好的模型"""
        print("Loading trained model...")
        
        if use_cuda:
            self.encoder = EncoderRNN().cuda()
            self.decoder = DecoderRNN().cuda()
        else:
            self.encoder = EncoderRNN()
            self.decoder = DecoderRNN()
        
        # 加载checkpoint
        self.encoder.load_state_dict(torch.load(encoder_path))
        self.decoder.load_state_dict(torch.load(decoder_path))
        
        # 设置为评估模式
        self.encoder.eval()
        self.decoder.eval()
        
        print("Model loaded successfully!")
    
    def prepare_sequence(self, seq):
        """准备输入序列"""
        len_seq = len(seq[:, 0])
        new_seq = np.zeros((Nmax, 5))
        new_seq[:len_seq, :2] = seq[:, :2]
        new_seq[:len_seq - 1, 2] = 1 - seq[:-1, 2]
        new_seq[:len_seq, 3] = seq[:, 2]
        new_seq[(len_seq - 1):, 4] = 1
        new_seq[len_seq - 1, 2:4] = 0
        return new_seq
    
    def encode_sketch(self, seq, class_id):
        """编码草图到潜在空间"""
        with torch.no_grad():
            new_seq = self.prepare_sequence(seq)
            
            if use_cuda:
                batch = Variable(torch.from_numpy(new_seq).cuda().float()).unsqueeze(1)
                class_label = torch.LongTensor([class_id]).cuda()
            else:
                batch = Variable(torch.from_numpy(new_seq).float()).unsqueeze(1)
                class_label = torch.LongTensor([class_id])
            
            z, mu, _ = self.encoder(batch, class_label, 1)
            return z, mu
    
    def decode_sketch(self, z, class_id):
        """从潜在向量解码生成草图"""
        with torch.no_grad():
            if use_cuda:
                class_label = torch.LongTensor([class_id]).cuda()
                sos = Variable(torch.Tensor([0, 0, 1, 0, 0]).view(1, 1, -1).cuda())
            else:
                class_label = torch.LongTensor([class_id])
                sos = Variable(torch.Tensor([0, 0, 1, 0, 0]).view(1, 1, -1))
            
            s = sos
            seq_x = []
            seq_y = []
            seq_z = []
            hidden_cell = None
            
            for i in range(Nmax):
                input = torch.cat([s, z.unsqueeze(0)], 2)
                
                pi, mu_x, mu_y, sigma_x, sigma_y, rho_xy, q, hidden, cell = \
                    self.decoder(input, class_label, z, hidden_cell)
                hidden_cell = (hidden, cell)
                
                s, dx, dy, pen_down, eos = self.sample_next_state(
                    pi, mu_x, mu_y, sigma_x, sigma_y, rho_xy, q
                )
                
                seq_x.append(dx)
                seq_y.append(dy)
                seq_z.append(pen_down)
                
                if eos:
                    break
            
            return np.stack([seq_x, seq_y, seq_z]).T
    
    def sample_next_state(self, pi, mu_x, mu_y, sigma_x, sigma_y, rho_xy, q):
        """从分布中采样下一个状态"""
        def adjust_temp(pi_pdf):
            pi_pdf = np.log(pi_pdf + 1e-10) / hp.temperature
            pi_pdf -= pi_pdf.max()
            pi_pdf = np.exp(pi_pdf)
            pi_pdf /= pi_pdf.sum()
            return pi_pdf
        
        pi_data = pi.data[0, 0, :].cpu().numpy()
        pi_data = adjust_temp(pi_data)
        pi_idx = np.random.choice(hp.M, p=pi_data)
        
        q_data = q.data[0, 0, :].cpu().numpy()
        q_data = adjust_temp(q_data)
        q_idx = np.random.choice(3, p=q_data)
        
        mu_x_val = mu_x.data[0, 0, pi_idx].item()
        mu_y_val = mu_y.data[0, 0, pi_idx].item()
        sigma_x_val = sigma_x.data[0, 0, pi_idx].item()
        sigma_y_val = sigma_y.data[0, 0, pi_idx].item()
        rho_xy_val = rho_xy.data[0, 0, pi_idx].item()
        
        mean = [mu_x_val, mu_y_val]
        sigma_x_val *= np.sqrt(hp.temperature)
        sigma_y_val *= np.sqrt(hp.temperature)
        cov = [[sigma_x_val ** 2, rho_xy_val * sigma_x_val * sigma_y_val],
               [rho_xy_val * sigma_x_val * sigma_y_val, sigma_y_val ** 2]]
        
        sample = np.random.multivariate_normal(mean, cov, 1)
        x, y = sample[0][0], sample[0][1]
        
        next_state = torch.zeros(5)
        next_state[0] = x
        next_state[1] = y
        next_state[q_idx + 2] = 1
        
        if use_cuda:
            return Variable(next_state.cuda()).view(1, 1, -1), x, y, q_idx == 1, q_idx == 2
        else:
            return Variable(next_state).view(1, 1, -1), x, y, q_idx == 1, q_idx == 2
    
    def interpolate_between_sketches(self, seq1, class1, seq2, class2, num_steps=10):
        """在两个草图之间插值"""
        print(f"\nInterpolating between {hp.categories[class1]} and {hp.categories[class2]}...")
        
        # 编码两个草图
        z1, mu1 = self.encode_sketch(seq1, class1)
        z2, mu2 = self.encode_sketch(seq2, class2)
        
        # 在潜在空间中插值
        interpolated_sketches = []
        alphas = np.linspace(0, 1, num_steps)
        
        for alpha in alphas:
            # 线性插值
            z_interp = (1 - alpha) * z1 + alpha * z2
            
            # 插值类别（使用较近的类别）
            class_interp = class1 if alpha < 0.5 else class2
            
            # 解码
            sketch_interp = self.decode_sketch(z_interp, class_interp)
            interpolated_sketches.append(sketch_interp)
        
        return interpolated_sketches, alphas
    
    def random_sampling(self, class_id, num_samples=5):
        """从标准正态分布随机采样生成草图"""
        print(f"\nGenerating {num_samples} random samples for {hp.categories[class_id]}...")
        
        samples = []
        for _ in range(num_samples):
            # 从标准正态分布采样
            if use_cuda:
                z = Variable(torch.randn(1, hp.Nz).cuda())
            else:
                z = Variable(torch.randn(1, hp.Nz))
            
            # 解码
            sketch = self.decode_sketch(z, class_id)
            samples.append(sketch)
        
        return samples
    
    def plot_sketch(self, ax, sequence, title=""):
        """在指定axes上绘制草图"""
        strokes = np.split(sequence, np.where(sequence[:, 2] > 0)[0] + 1)
        
        x_cumsum = np.cumsum(sequence[:, 0])
        y_cumsum = np.cumsum(sequence[:, 1])
        
        for stroke in strokes:
            if len(stroke) > 0:
                x = np.cumsum(stroke[:, 0])
                y = np.cumsum(stroke[:, 1])
                ax.plot(x, -y, 'k-', linewidth=2)
        
        ax.set_aspect('equal')
        ax.set_title(title)
        ax.axis('off')
    
    def visualize_interpolation(self, seq1, class1, seq2, class2, num_steps=10, save_path='./interpolation_results'):
        """可视化插值结果"""
        os.makedirs(save_path, exist_ok=True)
        
        # 执行插值
        interpolated_sketches, alphas = self.interpolate_between_sketches(
            seq1, class1, seq2, class2, num_steps
        )
        
        # 创建图形
        fig = plt.figure(figsize=(20, 4))
        gs = GridSpec(1, num_steps, figure=fig, wspace=0.1)
        
        for i, (sketch, alpha) in enumerate(zip(interpolated_sketches, alphas)):
            ax = fig.add_subplot(gs[0, i])
            category = hp.categories[class1] if alpha < 0.5 else hp.categories[class2]
            self.plot_sketch(ax, sketch, title=f'α={alpha:.2f}\n{category}')
        
        plt.suptitle(f'Interpolation: {hp.categories[class1]} → {hp.categories[class2]}', 
                     fontsize=16, y=1.02)
        
        filename = f'interpolation_{hp.categories[class1]}_to_{hp.categories[class2]}.png'
        plt.savefig(os.path.join(save_path, filename), dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Saved interpolation to {os.path.join(save_path, filename)}")
    
    def visualize_random_samples(self, class_id, num_samples=5, save_path='./interpolation_results'):
        """可视化随机采样结果"""
        os.makedirs(save_path, exist_ok=True)
        
        samples = self.random_sampling(class_id, num_samples)
        
        fig, axes = plt.subplots(1, num_samples, figsize=(4*num_samples, 4))
        if num_samples == 1:
            axes = [axes]
        
        for i, (ax, sketch) in enumerate(zip(axes, samples)):
            self.plot_sketch(ax, sketch, title=f'Sample {i+1}')
        
        plt.suptitle(f'Random Samples: {hp.categories[class_id]}', fontsize=16, y=1.02)
        
        filename = f'random_samples_{hp.categories[class_id]}.png'
        plt.savefig(os.path.join(save_path, filename), dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Saved random samples to {os.path.join(save_path, filename)}")
    
    def generate_interpolation_grid(self, num_interpolations=3, num_steps=10, save_path='./interpolation_results'):
        """生成多组插值示例"""
        os.makedirs(save_path, exist_ok=True)
        
        print(f"\n{'='*60}")
        print(f"Generating Interpolation Grid")
        print(f"{'='*60}\n")
        
        for i in range(num_interpolations):
            # 随机选择两个不同类别
            class1, class2 = np.random.choice(hp.num_classes, 2, replace=False)
            
            # 从每个类别中随机选择一个样本
            indices1 = np.where(labels == class1)[0]
            indices2 = np.where(labels == class2)[0]
            
            idx1 = np.random.choice(indices1)
            idx2 = np.random.choice(indices2)
            
            seq1 = data[idx1]
            seq2 = data[idx2]
            
            # 可视化插值
            self.visualize_interpolation(seq1, class1, seq2, class2, num_steps, save_path)
        
        print(f"\nGenerated {num_interpolations} interpolation examples")


if __name__ == "__main__":
    # 指定要使用的checkpoint
    encoder_path = './checkpoints/encoder_epoch_10000.pth'
    decoder_path = './checkpoints/decoder_epoch_10000.pth'
    
    # 检查文件是否存在
    if not os.path.exists(encoder_path) or not os.path.exists(decoder_path):
        print(f"Error: Checkpoint files not found!")
        print(f"Looking for:")
        print(f"  {encoder_path}")
        print(f"  {decoder_path}")
        exit(1)
    
    # 创建生成器
    generator = InterpolationGenerator(encoder_path, decoder_path)
    
    # 1. 生成插值网格（多组不同类别间的插值）
    generator.generate_interpolation_grid(num_interpolations=5, num_steps=10)
    
    # 2. 为每个类别生成随机样本
    for class_id in range(hp.num_classes):
        generator.visualize_random_samples(class_id, num_samples=5)
    
    print("\n" + "="*60)
    print("Interpolation generation completed!")
    print("Results saved to ./interpolation_results/")
    print("="*60)
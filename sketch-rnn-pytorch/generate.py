import numpy as np
import torch
from torch.autograd import Variable
import matplotlib.pyplot as plt
import os

# 导入原始超参数和模型
import sys
sys.path.append('.')
from sketch_rnn import HParams, EncoderRNN, DecoderRNN, data, labels, Nmax

hp = HParams()
hp.temperature = 0.3  # 降低温度提高生成质量
use_cuda = torch.cuda.is_available()


class SketchGenerator:
    """简化版：生成sketch_rnn风格序列，转换为绝对坐标并可视化"""
    
    def __init__(self, encoder_path, decoder_path):
        print("Loading trained model...")
        
        if use_cuda:
            self.encoder = EncoderRNN().cuda()
            self.decoder = DecoderRNN().cuda()
        else:
            self.encoder = EncoderRNN()
            self.decoder = DecoderRNN()
        
        self.encoder.load_state_dict(torch.load(encoder_path))
        self.decoder.load_state_dict(torch.load(decoder_path))
        
        self.encoder.train(False)
        self.decoder.train(False)
        
        print("Model loaded successfully!")
    
    def sample_bivariate_normal(self, mu_x, mu_y, sigma_x, sigma_y, rho_xy, greedy=False):
        """从双变量正态分布采样"""
        mu_x = mu_x.item()
        mu_y = mu_y.item()
        sigma_x = sigma_x.item()
        sigma_y = sigma_y.item()
        rho_xy = rho_xy.item()

        if greedy:
            return mu_x, mu_y
        
        mean = [mu_x, mu_y]
        sigma_x *= np.sqrt(hp.temperature)
        sigma_y *= np.sqrt(hp.temperature)
        cov = [[sigma_x * sigma_x, rho_xy * sigma_x * sigma_y],
               [rho_xy * sigma_x * sigma_y, sigma_y * sigma_y]]

        x = np.random.multivariate_normal(mean, cov, 1)
        return x[0][0], x[0][1]
    
    def sample_next_state(self, pi, mu_x, mu_y, sigma_x, sigma_y, rho_xy, q):
        """采样下一个状态"""
        def adjust_temp(pi_pdf):
            pi_pdf = np.log(pi_pdf) / hp.temperature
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
        
        mu_x_val = mu_x.data[0, 0, pi_idx]
        mu_y_val = mu_y.data[0, 0, pi_idx]
        sigma_x_val = sigma_x.data[0, 0, pi_idx]
        sigma_y_val = sigma_y.data[0, 0, pi_idx]
        rho_xy_val = rho_xy.data[0, 0, pi_idx]
        
        x, y = self.sample_bivariate_normal(mu_x_val, mu_y_val, sigma_x_val, 
                                           sigma_y_val, rho_xy_val, greedy=False)
        
        next_state = torch.zeros(5)
        next_state[0] = x
        next_state[1] = y
        next_state[q_idx + 2] = 1
        
        if use_cuda:
            return Variable(next_state.cuda()).view(1, 1, -1), x, y, q_idx == 1, q_idx == 2
        else:
            return Variable(next_state).view(1, 1, -1), x, y, q_idx == 1, q_idx == 2
    
    def generate_sequence(self, class_id, sample_idx=None):
        """
        生成序列（sketch_rnn风格）
        
        Returns:
            seq_x, seq_y, seq_z: 相对坐标序列
        """
        # 从指定类别中选择样本
        class_indices = np.where(labels == class_id)[0]
        if sample_idx is None:
            sample_idx = np.random.choice(class_indices)
        else:
            sample_idx = class_indices[sample_idx % len(class_indices)]
        
        # 准备输入
        seq = data[sample_idx]
        len_seq = len(seq[:, 0])
        new_seq = np.zeros((Nmax, 5))
        new_seq[:len_seq, :2] = seq[:, :2]
        new_seq[:len_seq - 1, 2] = 1 - seq[:-1, 2]
        new_seq[:len_seq, 3] = seq[:, 2]
        new_seq[(len_seq - 1):, 4] = 1
        new_seq[len_seq - 1, 2:4] = 0
        
        if use_cuda:
            batch = Variable(torch.from_numpy(new_seq).cuda().float()).unsqueeze(1)
            class_label = torch.LongTensor([class_id]).cuda()
            sos = Variable(torch.Tensor([0, 0, 1, 0, 0]).view(1, 1, -1).cuda())
        else:
            batch = Variable(torch.from_numpy(new_seq).float()).unsqueeze(1)
            class_label = torch.LongTensor([class_id])
            sos = Variable(torch.Tensor([0, 0, 1, 0, 0]).view(1, 1, -1))
        
        # Encode
        z, _, _ = self.encoder(batch, class_label, 1)
        
        # Decode
        s = sos
        seq_x = []
        seq_y = []
        seq_z = []
        hidden_cell = None
        
        for i in range(Nmax):
            input_tensor = torch.cat([s, z.unsqueeze(0)], 2)
            pi, mu_x, mu_y, sigma_x, sigma_y, rho_xy, q, hidden, cell = \
                self.decoder(input_tensor, class_label, z, hidden_cell)
            hidden_cell = (hidden, cell)
            
            s, dx, dy, pen_down, eos = self.sample_next_state(
                pi, mu_x, mu_y, sigma_x, sigma_y, rho_xy, q
            )
            
            seq_x.append(dx)
            seq_y.append(dy)
            seq_z.append(pen_down)
            
            if eos:
                break
        
        return seq_x, seq_y, seq_z, sample_idx
    
    def convert_to_absolute(self, seq_x, seq_y, seq_z):
        """
        将相对坐标转换为绝对坐标（0-255范围，左上角为原点）
        """
        # 1. 累加得到归一化的绝对坐标
        x_cumsum = np.cumsum(seq_x)
        y_cumsum = np.cumsum(seq_y)
        
        # 2. 找到边界
        min_x, max_x = x_cumsum.min(), x_cumsum.max()
        min_y, max_y = y_cumsum.min(), y_cumsum.max()
        
        # 3. 平移到原点
        x_shifted = x_cumsum - min_x
        y_shifted = y_cumsum - min_y
        
        # 4. 缩放到 [0, 255]，保持宽高比
        width = max_x - min_x
        height = max_y - min_y
        max_dim = max(width, height)
        
        if max_dim > 0:
            scale = 255.0 / max_dim
            x_scaled = x_shifted * scale
            y_scaled = y_shifted * scale
        else:
            x_scaled = x_shifted
            y_scaled = y_shifted
        
        # 5. 居中
        actual_width = x_scaled.max()
        actual_height = y_scaled.max()
        x_centered = x_scaled + (255 - actual_width) / 2
        y_centered = y_scaled + (255 - actual_height) / 2
        
        # 6. 确保在 [0, 255] 范围内并转换为整数
        x_final = np.clip(np.round(x_centered), 0, 255).astype(int)
        y_final = np.clip(np.round(y_centered), 0, 255).astype(int)
        
        # 7. 组合成 (seq_len, 3) 数组
        z_array = np.array(seq_z)
        sequence_absolute = np.stack([x_final, y_final, z_array]).T
        
        return sequence_absolute
    
    def draw_sketch_rnn_style(self, seq_x, seq_y, seq_z, category_name, save_path):
        """绘制sketch_rnn风格图像"""
        x_sample = np.cumsum(seq_x)
        y_sample = np.cumsum(seq_y)
        z_sample = np.array(seq_z)
        sequence = np.stack([x_sample, y_sample, z_sample]).T
        
        strokes = np.split(sequence, np.where(sequence[:, 2] > 0)[0] + 1)
        
        plt.figure(figsize=(6, 6))
        for s in strokes:
            if len(s) > 0:
                plt.plot(s[:, 0], -s[:, 1], 'k-', linewidth=2)
        
        plt.title(f'{category_name} - sketch_rnn style')
        plt.axis('equal')
        plt.grid(True, alpha=0.3)
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, format='jpeg', bbox_inches='tight', dpi=150)
        plt.close()
    
    def draw_absolute_coords(self, sequence_absolute, category_name, save_path):
        """绘制绝对坐标图像（0-255范围）"""
        strokes = np.split(sequence_absolute, np.where(sequence_absolute[:, 2] > 0)[0] + 1)
        
        plt.figure(figsize=(6, 6))
        for s in strokes:
            if len(s) > 0:
                plt.plot(s[:, 0], s[:, 1], 'k-', linewidth=2)
        
        plt.xlim(0, 255)
        plt.ylim(0, 255)
        plt.gca().invert_yaxis()  # y轴向下
        plt.title(f'{category_name} - Absolute coords (0-255)')
        plt.axis('equal')
        plt.grid(True, alpha=0.3)
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, format='jpeg', bbox_inches='tight', dpi=150)
        plt.close()
    
    def generate_single(self, class_id, sample_idx=None, save_dir='./generated'):
        """
        生成单张图（包含sketch_rnn风格和绝对坐标两种格式）
        """
        category_name = hp.categories[class_id]
        
        print(f"\n{'='*60}")
        print(f"Generating {category_name}...")
        print(f"{'='*60}")
        
        # 1. 生成序列
        seq_x, seq_y, seq_z, sample_idx = self.generate_sequence(class_id, sample_idx)
        print(f"Generated sequence length: {len(seq_x)}")
        
        # 2. 绘制sketch_rnn风格图像
        sketch_path = os.path.join(save_dir, 'sketch_rnn_style', category_name, 
                                   f'{category_name}_{sample_idx:04d}.jpg')
        self.draw_sketch_rnn_style(seq_x, seq_y, seq_z, category_name, sketch_path)
        print(f"Saved sketch_rnn style: {sketch_path}")
        
        # 3. 转换为绝对坐标
        sequence_absolute = self.convert_to_absolute(seq_x, seq_y, seq_z)
        
        # 4. 输出部分NPY内容用于检验
        print(f"\n--- NPY Array Preview (Absolute Coords 0-255) ---")
        print(f"Shape: {sequence_absolute.shape}")
        print(f"First 10 points:\n{sequence_absolute[:10]}")
        print(f"Last 5 points:\n{sequence_absolute[-5:]}")
        print(f"Coordinate range: x=[{sequence_absolute[:,0].min()}, {sequence_absolute[:,0].max()}], "
              f"y=[{sequence_absolute[:,1].min()}, {sequence_absolute[:,1].max()}]")
        
        # 5. 保存NPY文件
        npy_path = os.path.join(save_dir, 'absolute_coords', category_name, 
                               f'{category_name}_{sample_idx:04d}.npy')
        os.makedirs(os.path.dirname(npy_path), exist_ok=True)
        np.save(npy_path, sequence_absolute)
        print(f"Saved NPY: {npy_path}")
        
        # 6. 根据NPY绘制绝对坐标图像
        absolute_path = os.path.join(save_dir, 'absolute_coords', category_name, 
                                     f'{category_name}_{sample_idx:04d}.jpg')
        self.draw_absolute_coords(sequence_absolute, category_name, absolute_path)
        print(f"Saved absolute coords image: {absolute_path}")
        
        print(f"{'='*60}\n")
        
        return sequence_absolute
    
    def generate_batch(self, num_samples_per_class=10, save_dir='./generated'):
        """
        批量生成（为每个类别生成多张图）
        """
        print(f"\n{'='*80}")
        print(f"BATCH GENERATION")
        print(f"Samples per class: {num_samples_per_class}")
        print(f"Total classes: {hp.num_classes}")
        print(f"Total samples: {num_samples_per_class * hp.num_classes}")
        print(f"{'='*80}\n")
        
        for class_id in range(hp.num_classes):
            category_name = hp.categories[class_id]
            print(f"\n[{class_id+1}/{hp.num_classes}] Processing {category_name}...")
            
            for i in range(num_samples_per_class):
                # 生成序列
                seq_x, seq_y, seq_z, sample_idx = self.generate_sequence(class_id, i)
                
                # 绘制sketch_rnn风格
                sketch_path = os.path.join(save_dir, 'sketch_rnn_style', category_name, 
                                         f'{category_name}_{i:04d}.jpg')
                self.draw_sketch_rnn_style(seq_x, seq_y, seq_z, category_name, sketch_path)
                
                # 转换并保存绝对坐标
                sequence_absolute = self.convert_to_absolute(seq_x, seq_y, seq_z)
                
                npy_path = os.path.join(save_dir, 'absolute_coords', category_name, 
                                       f'{category_name}_{i:04d}.npy')
                os.makedirs(os.path.dirname(npy_path), exist_ok=True)
                np.save(npy_path, sequence_absolute)
                
                # 绘制绝对坐标图像
                absolute_path = os.path.join(save_dir, 'absolute_coords', category_name, 
                                           f'{category_name}_{i:04d}.jpg')
                self.draw_absolute_coords(sequence_absolute, category_name, absolute_path)
                
                print(f"  [{i+1}/{num_samples_per_class}] Generated {category_name}_{i:04d}")
        
        print(f"\n{'='*80}")
        print(f"BATCH GENERATION COMPLETED!")
        print(f"Output directories:")
        print(f"  - {save_dir}/sketch_rnn_style/  (Original style)")
        print(f"  - {save_dir}/absolute_coords/   (0-255 coords + NPY files)")
        print(f"{'='*80}\n")


if __name__ == "__main__":
    # 指定checkpoint路径
    encoder_path = './checkpoints/encoder_epoch_10000.pth'
    decoder_path = './checkpoints/decoder_epoch_10000.pth'
    
    if not os.path.exists(encoder_path) or not os.path.exists(decoder_path):
        print(f"Error: Checkpoint files not found!")
        exit(1)
    
    # 创建生成器
    generator = SketchGenerator(encoder_path, decoder_path)
    
    # 示例1: 生成单张图（查看NPY内容）
    # print("\n" + "="*80)
    # print("EXAMPLE 1: Generate single image with NPY preview")
    # print("="*80)
    # generator.generate_single(class_id=0, save_dir='./test_output')
    
    # 示例2: 批量生成
    print("\n" + "="*80)
    print("EXAMPLE 2: Batch generation")
    print("="*80)
    generator.generate_batch(num_samples_per_class=10, save_dir='./batch_output')
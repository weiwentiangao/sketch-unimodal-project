import numpy as np
import torch
from torch.autograd import Variable
import os
from collections import defaultdict
import matplotlib.pyplot as plt
from scipy.spatial.distance import euclidean
from fastdtw import fastdtw
import json

# 导入原始超参数和模型
import sys
sys.path.append('.')
from sketch_rnn import HParams, EncoderRNN, DecoderRNN, data, labels, Nmax

hp = HParams()
use_cuda = torch.cuda.is_available()


class SketchEvaluator:
    def __init__(self, encoder_path, decoder_path):
        """初始化评估器，加载训练好的模型"""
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
        return new_seq, len_seq
    
    def reconstruct_sequence(self, seq, class_id):
        """重建单个序列"""
        with torch.no_grad():
            # 准备输入
            new_seq, len_seq = self.prepare_sequence(seq)
            
            if use_cuda:
                batch = Variable(torch.from_numpy(new_seq).cuda().float()).unsqueeze(1)
                class_label = torch.LongTensor([class_id]).cuda()
            else:
                batch = Variable(torch.from_numpy(new_seq).float()).unsqueeze(1)
                class_label = torch.LongTensor([class_id])
            
            # 编码
            z, _, _ = self.encoder(batch, class_label, 1)
            
            # 解码生成
            if use_cuda:
                sos = Variable(torch.Tensor([0, 0, 1, 0, 0]).view(1, 1, -1).cuda())
            else:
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
                
                # 采样下一个状态
                s, dx, dy, pen_down, eos = self.sample_next_state(
                    pi, mu_x, mu_y, sigma_x, sigma_y, rho_xy, q
                )
                
                seq_x.append(dx)
                seq_y.append(dy)
                seq_z.append(pen_down)
                
                if eos:
                    break
            
            # 构建重建序列
            reconstructed = np.stack([seq_x, seq_y, seq_z]).T
            return reconstructed
    
    def sample_next_state(self, pi, mu_x, mu_y, sigma_x, sigma_y, rho_xy, q):
        """从分布中采样下一个状态"""
        def adjust_temp(pi_pdf):
            pi_pdf = np.log(pi_pdf + 1e-10) / hp.temperature
            pi_pdf -= pi_pdf.max()
            pi_pdf = np.exp(pi_pdf)
            pi_pdf /= pi_pdf.sum()
            return pi_pdf
        
        # 获取混合分量索引
        pi_data = pi.data[0, 0, :].cpu().numpy()
        pi_data = adjust_temp(pi_data)
        pi_idx = np.random.choice(hp.M, p=pi_data)
        
        # 获取笔状态
        q_data = q.data[0, 0, :].cpu().numpy()
        q_data = adjust_temp(q_data)
        q_idx = np.random.choice(3, p=q_data)
        
        # 获取混合参数
        mu_x_val = mu_x.data[0, 0, pi_idx].item()
        mu_y_val = mu_y.data[0, 0, pi_idx].item()
        sigma_x_val = sigma_x.data[0, 0, pi_idx].item()
        sigma_y_val = sigma_y.data[0, 0, pi_idx].item()
        rho_xy_val = rho_xy.data[0, 0, pi_idx].item()
        
        # 从双变量正态分布采样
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
    
    def euclidean_distance(self, seq1, seq2):
        """计算欧氏距离（实例级指标1）"""
        min_len = min(len(seq1), len(seq2))
        seq1_trim = seq1[:min_len, :2]  # 只比较 x, y 坐标
        seq2_trim = seq2[:min_len, :2]
        return np.mean(np.sqrt(np.sum((seq1_trim - seq2_trim) ** 2, axis=1)))
    
    def dtw_distance(self, seq1, seq2):
        """计算DTW距离（实例级指标2）"""
        try:
            distance, _ = fastdtw(seq1[:, :2], seq2[:, :2], dist=euclidean)
            return distance
        except:
            # 如果fastdtw失败，使用简单的欧氏距离
            return self.euclidean_distance(seq1, seq2)
    
    def stroke_count_difference(self, seq1, seq2):
        """笔画数差异（实例级指标3）"""
        strokes1 = np.sum(seq1[:, 2] > 0) if len(seq1) > 0 else 0
        strokes2 = np.sum(seq2[:, 2] > 0) if len(seq2) > 0 else 0
        return abs(strokes1 - strokes2)
    
    def evaluate_reconstruction(self, num_samples=100, save_dir='./evaluation_results'):
        """评估重建质量"""
        os.makedirs(save_dir, exist_ok=True)
        
        print(f"\n{'='*60}")
        print(f"Evaluating Reconstruction Quality on {num_samples} samples")
        print(f"{'='*60}\n")
        
        results = defaultdict(list)
        category_results = defaultdict(lambda: defaultdict(list))
        
        # 随机选择样本
        sample_indices = np.random.choice(len(data), num_samples, replace=False)
        
        for idx, sample_idx in enumerate(sample_indices):
            original = data[sample_idx]
            class_id = labels[sample_idx]
            category_name = hp.categories[class_id]
            
            # 重建序列
            reconstructed = self.reconstruct_sequence(original, class_id)
            
            # 转换为绝对坐标用于比较
            original_abs = np.copy(original)
            original_abs[:, 0] = np.cumsum(original[:, 0])
            original_abs[:, 1] = np.cumsum(original[:, 1])
            
            reconstructed_abs = np.copy(reconstructed)
            reconstructed_abs[:, 0] = np.cumsum(reconstructed[:, 0])
            reconstructed_abs[:, 1] = np.cumsum(reconstructed[:, 1])
            
            # 计算指标
            euclidean_dist = self.euclidean_distance(original_abs, reconstructed_abs)
            dtw_dist = self.dtw_distance(original_abs, reconstructed_abs)
            stroke_diff = self.stroke_count_difference(original, reconstructed)
            
            # 记录结果
            results['euclidean'].append(euclidean_dist)
            results['dtw'].append(dtw_dist)
            results['stroke_diff'].append(stroke_diff)
            
            category_results[category_name]['euclidean'].append(euclidean_dist)
            category_results[category_name]['dtw'].append(dtw_dist)
            category_results[category_name]['stroke_diff'].append(stroke_diff)
            
            if idx % 10 == 0:
                print(f"Processed {idx+1}/{num_samples} samples...")
        
        # 计算统计数据
        print(f"\n{'='*60}")
        print("Overall Results:")
        print(f"{'='*60}")
        print(f"Mean Euclidean Distance: {np.mean(results['euclidean']):.4f} ± {np.std(results['euclidean']):.4f}")
        print(f"Mean DTW Distance: {np.mean(results['dtw']):.4f} ± {np.std(results['dtw']):.4f}")
        print(f"Mean Stroke Count Difference: {np.mean(results['stroke_diff']):.2f} ± {np.std(results['stroke_diff']):.2f}")
        
        print(f"\n{'='*60}")
        print("Per-Category Results:")
        print(f"{'='*60}")
        for category in hp.categories:
            if category in category_results:
                print(f"\n{category.upper()}:")
                print(f"  Euclidean: {np.mean(category_results[category]['euclidean']):.4f}")
                print(f"  DTW: {np.mean(category_results[category]['dtw']):.4f}")
                print(f"  Stroke Diff: {np.mean(category_results[category]['stroke_diff']):.2f}")
        
        # 保存结果
        results_dict = {
            'overall': {
                'euclidean_mean': float(np.mean(results['euclidean'])),
                'euclidean_std': float(np.std(results['euclidean'])),
                'dtw_mean': float(np.mean(results['dtw'])),
                'dtw_std': float(np.std(results['dtw'])),
                'stroke_diff_mean': float(np.mean(results['stroke_diff'])),
                'stroke_diff_std': float(np.std(results['stroke_diff']))
            },
            'per_category': {}
        }
        
        for category in hp.categories:
            if category in category_results:
                results_dict['per_category'][category] = {
                    'euclidean_mean': float(np.mean(category_results[category]['euclidean'])),
                    'dtw_mean': float(np.mean(category_results[category]['dtw'])),
                    'stroke_diff_mean': float(np.mean(category_results[category]['stroke_diff']))
                }
        
        # 保存JSON
        with open(os.path.join(save_dir, 'reconstruction_metrics.json'), 'w') as f:
            json.dump(results_dict, f, indent=2)
        
        # 绘制结果图
        self.plot_evaluation_results(results, category_results, save_dir)
        
        print(f"\nResults saved to {save_dir}")
        return results_dict
    
    def plot_evaluation_results(self, results, category_results, save_dir):
        """可视化评估结果"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 1. 欧氏距离直方图
        axes[0, 0].hist(results['euclidean'], bins=30, alpha=0.7, color='blue', edgecolor='black')
        axes[0, 0].axvline(np.mean(results['euclidean']), color='red', linestyle='--', 
                           label=f'Mean: {np.mean(results["euclidean"]):.2f}')
        axes[0, 0].set_xlabel('Euclidean Distance')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].set_title('Distribution of Euclidean Distance')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. DTW距离直方图
        axes[0, 1].hist(results['dtw'], bins=30, alpha=0.7, color='green', edgecolor='black')
        axes[0, 1].axvline(np.mean(results['dtw']), color='red', linestyle='--',
                           label=f'Mean: {np.mean(results["dtw"]):.2f}')
        axes[0, 1].set_xlabel('DTW Distance')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].set_title('Distribution of DTW Distance')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. 各类别欧氏距离对比
        categories = list(category_results.keys())
        euclidean_means = [np.mean(category_results[cat]['euclidean']) for cat in categories]
        axes[1, 0].bar(categories, euclidean_means, alpha=0.7, color='skyblue', edgecolor='black')
        axes[1, 0].set_xlabel('Category')
        axes[1, 0].set_ylabel('Mean Euclidean Distance')
        axes[1, 0].set_title('Reconstruction Error by Category')
        axes[1, 0].tick_params(axis='x', rotation=45)
        axes[1, 0].grid(True, alpha=0.3, axis='y')
        
        # 4. 各类别DTW距离对比
        dtw_means = [np.mean(category_results[cat]['dtw']) for cat in categories]
        axes[1, 1].bar(categories, dtw_means, alpha=0.7, color='lightgreen', edgecolor='black')
        axes[1, 1].set_xlabel('Category')
        axes[1, 1].set_ylabel('Mean DTW Distance')
        axes[1, 1].set_title('DTW Distance by Category')
        axes[1, 1].tick_params(axis='x', rotation=45)
        axes[1, 1].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'evaluation_metrics.png'), dpi=150, bbox_inches='tight')
        plt.close()


if __name__ == "__main__":
    # 指定要评估的checkpoint
    encoder_path = './checkpoints/encoder_epoch_10000.pth'
    decoder_path = './checkpoints/decoder_epoch_10000.pth'
    
    # 检查文件是否存在
    if not os.path.exists(encoder_path) or not os.path.exists(decoder_path):
        print(f"Error: Checkpoint files not found!")
        print(f"Looking for:")
        print(f"  {encoder_path}")
        print(f"  {decoder_path}")
        exit(1)
    
    # 创建评估器
    evaluator = SketchEvaluator(encoder_path, decoder_path)
    
    # 评估重建质量
    results = evaluator.evaluate_reconstruction(num_samples=1000)
    
    print("\nEvaluation completed!")
import os
import numpy as np
import argparse
from Hyper_params import hp
from Utils import draw_three, off2abs


def save_sketch(category, sample_index="0000", save_path=None, generated=False):
    """
    保存generate_npy_data目录下指定类别的指定样本图像
    
    Args:
        category (str): 类别名称
        sample_index (str): 样本索引，格式为"0000"到"9999"
        save_path (str): 可选，保存图像的路径，如果不指定则使用默认路径
    """
    # 确定样本路径
    if generated:
        sample_path = f'absolute_coords/{category}/{category}_{sample_index}.npy'
    else:
        sample_path = f'Data/QuickDraw414k/coordinate_files/test/{category}/{category}_{sample_index}.npy'

    print(f"Loading sample from: {sample_path}")
    
    # 检查文件是否存在
    if not os.path.exists(sample_path):
        print(f"Error: File not found at {sample_path}")
        print(f"Please check if the category '{category}' and sample index '{sample_index}' are correct.")
        return
    
    # 加载坐标数据
    seq = np.load(sample_path, encoding='latin1', allow_pickle=True)
    
    if generated:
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
        # print(seq)
    # 如果序列长度超过100，进行截断
    elif seq.shape[0] > 100:
        seq = seq[:100, :]
    
    # 确保序列形状为(100, 3)
    seq = seq.astype('float32')[:100, :3]
    # print(seq)
    # 找到填充的位置
    index_neg = np.where(seq == -1)[0]

    if len(index_neg) == 0:
        seq_abs = off2abs(seq)
    else:
        seq_abs = seq.copy()
        seq_abs[:index_neg[0], :] = off2abs(seq[:index_neg[0], :])
    # print(seq_abs)
    
    # 生成图像
    img = draw_three(seq_abs, stroke_flag=0)
    
    # 显示图像信息
    print(f"Image size: {img.size}")
    print(f"Sequence length: {len(seq_abs)}")
    
    # 保存图像
    if save_path:
        # 确保保存目录存在
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        img.save(save_path)
        print(f"Image saved to: {save_path}")
    else:
        # 默认保存路径
        default_save_path = f'sketch_{category}_{sample_index}.png'
        img.save(default_save_path)
        print(f"Image saved to default path: {default_save_path}")
    
    return img


if __name__ == "__main__":
    # 创建命令行参数解析器
    parser = argparse.ArgumentParser(description='Save sketch image from generated_npy_data')
    parser.add_argument('--category', type=str, required=True, help='Category name (e.g., "apple", "butterfly")')
    parser.add_argument('--index', type=str, default="0000", help='Sample index (e.g., "0000", "0001")')
    parser.add_argument('--save', type=str, default=None, help='Optional: Path to save the image (e.g., "output/sketch.png")')
    parser.add_argument('--generated', type=bool, default=True)
    # 解析命令行参数
    args = parser.parse_args()
    
    # 保存指定的草图
    save_sketch(args.category, args.index, args.save, args.generated)
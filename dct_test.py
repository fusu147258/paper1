import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.fftpack import dct, idct

# 定义函数：将图像转换为频域
def dct_transform(image):
    """
    对图像的每个通道应用离散余弦变换 (DCT)
    """
    image = np.float32(image) / 255.0
    dct_channels = [dct(dct(channel.T, norm='ortho').T, norm='ortho') for channel in cv2.split(image)]
    return np.array(dct_channels)

# 定义函数：绘制频域热力图
def plot_frequency_heatmaps(clean_images, poison_images, output_dir):
    """
    绘制 clean 和 poison 图像的频域热力图
    """
    os.makedirs(output_dir, exist_ok=True)
    datasets = ['GTSRB', 'CIFAR-10', 'CelebA', 'ImageNet']
    fig, axes = plt.subplots(2, len(datasets), figsize=(20, 10))

    for idx, (clean_img, poison_img) in enumerate(zip(clean_images, poison_images)):
        # 转换为频域
        clean_dct = np.log1p(np.abs(dct_transform(clean_img)))
        poison_dct = np.log1p(np.abs(dct_transform(poison_img)))

        # 绘制 clean 图像的频域热力图
        ax = axes[0, idx]
        ax.imshow(clean_dct[0], cmap='viridis', aspect='auto')
        ax.set_title(f"{datasets[idx]} (Clean)")
        ax.axis('off')

        # 绘制 poison 图像的频域热力图
        ax = axes[1, idx]
        ax.imshow(poison_dct[0], cmap='viridis', aspect='auto')
        ax.set_title(f"{datasets[idx]} (Poison)")
        ax.axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'frequency_heatmaps.png'))
    print(f"Frequency heatmaps saved to {output_dir}")
    plt.show()

# 模拟加载 clean 和 poison 图像
def load_images(clean_dir, poison_dir, datasets):
    """
    从指定路径加载 clean 和 poison 图像
    """
    clean_images = []
    poison_images = []

    for dataset in datasets:
        clean_path = os.path.join(clean_dir, f"{dataset.lower()}_clean.png")
        poison_path = os.path.join(poison_dir, f"{dataset.lower()}_poison.png")

        clean_img = cv2.imread(clean_path, cv2.IMREAD_COLOR)
        poison_img = cv2.imread(poison_path, cv2.IMREAD_COLOR)

        clean_images.append(clean_img)
        poison_images.append(poison_img)

    return clean_images, poison_images

# 主函数
def main():
    clean_dir = "/home/WJ/iab/picture/bd/1Clean"  # 替换为 clean 图像文件夹路径
    poison_dir = "/home/WJ/iab/picture/bd/7Ours_bd"  # 替换为 poison 图像文件夹路径
    output_dir = "/home/WJ/iab/picture/output_heatmaps"  # 输出热力图路径

    datasets = ['GTSRB', 'CIFAR-10', 'CelebA', 'ImageNet']
    clean_images, poison_images = load_images(clean_dir, poison_dir, datasets)

    # 生成并保存频域热力图
    plot_frequency_heatmaps(clean_images, poison_images, output_dir)

if __name__ == "__main__":
    main()


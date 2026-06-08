import os
import shutil

import config
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from classifier_models import PreActResNet18, ResNet18
from dataloader import get_dataloader
from networks.models import Generator, NetC_MNIST
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
from utils import progress_bar
from DWT.DWT import noise_trigger,merge_N_HH,merge_gray_HH,noise_trigger_gray,merge_N_HL,merge_gray_HL,merge_N_LL,merge_N_LH
from sklearn.cluster import KMeans
from torchvision import transforms, utils
from PIL import Image
from train_no import create_bd,create_targets_bd
# 假设 config.get_arguments().parse_args() 返回的 opt 包含了必要的配置信息
opt = config.get_arguments().parse_args()

# 确保 opt.input_channel 有正确的值，若没有则默认设置为 3（RGB 图像）
opt.input_channel = opt.input_channel if opt.input_channel is not None else 3  # 默认3代表RGB输入图像

# 打印检查，确保配置参数正确
print(f"Input channel: {opt.input_channel}")
print(f"Device: {opt.device}")

# 初始化生成器 netG
netG = Generator(opt).to(opt.device)

# 1. 读取图片
input1 = "/home/WJ/iab/dog.png"
# input1 = "/home/WJ/iab/1111.png"
image = Image.open(input1).convert("RGB")

# 2. 定义预处理步骤：调整大小，转换为Tensor，并进行归一化
transform = transforms.Compose([
    transforms.Resize((32, 32)),       # 调整图片大小到 32x32
    transforms.ToTensor(),             # 转换为 Tensor，范围 [0, 1]
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # 归一化到 [-1, 1]
])

# 3. 应用转换
input_tensor = transform(image).unsqueeze(0)  # 增加 batch 维度，使形状为 (1, 3, 32, 32)

# 4. 将输入数据传递到设备上（GPU 或 CPU）
input_tensor = input_tensor.to(opt.device)
utils.save_image(input_tensor, "dog_32.png",normalize=True)
# 5. 通过网络生成输出
output = netG(input_tensor)
targets1=0
targets1 = torch.tensor(targets1, dtype=torch.long)
inputs_bd, targets_bd, patterns1, trigger1, clean_inputs_filtered = create_bd(input_tensor, targets1, netG,
                                                                       opt)
utils.save_image(inputs_bd, "dog_bd_lh.png",normalize=True)
# # 6. 保存输出图片
# utils.save_image(output, "dog3.png",normalize=True)
# coding:utf-8
import torch.nn as nn
from torchvision.utils import save_image
import torchvision.transforms as transforms

import config
from config import *
import torch
import os, cv2, torchvision
from PIL import Image
import numpy as np
from torchvision import transforms as trans
import torch
import numpy
from torch.nn import functional as F
import math
import torch
LL_b = 0.4
LH_b = 0.2
HL_b = 0.2
HH_b =  0.2
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
def dwt_init(x):
    x01 = x[:, :, 0::2, :] / 2
    x02 = x[:, :, 1::2, :] / 2
    x1 = x01[:, :, :, 0::2]
    x2 = x02[:, :, :, 0::2]
    x3 = x01[:, :, :, 1::2]
    x4 = x02[:, :, :, 1::2]
    x_LL = x1 + x2 + x3 + x4
    # print(x_LL.shape)
    x_HL = -x1 - x2 + x3 + x4
    x_LH = -x1 + x2 - x3 + x4
    x_HH = x1 - x2 - x3 + x4
    return torch.cat((x_LL, x_HL, x_LH, x_HH), 1)

def iwt_init(x):
    r = 2
    in_batch, in_channel, in_height, in_width = x.size()
    # print([in_batch, in_channel, in_height, in_width]) #[1, 12, 56, 56]
    out_batch, out_channel, out_height, out_width = in_batch, int(in_channel / (r ** 2)), r * in_height, r * in_width
    # print(out_batch, out_channel, out_height, out_width) #1 3 112 112
    x1 = x[:, 0:out_channel, :, :] / 2
    x2 = x[:, out_channel:out_channel * 2, :, :] / 2
    x3 = x[:, out_channel * 2:out_channel * 3, :, :] / 2
    x4 = x[:, out_channel * 3:out_channel * 4, :, :] / 2
    # print(x1.shape) #torch.Size([1, 3, 56, 56])
    # print(x2.shape) #torch.Size([1, 3, 56, 56])
    # print(x3.shape) #torch.Size([1, 3, 56, 56])
    # print(x4.shape) #torch.Size([1, 3, 56, 56])
    # h = torch.zeros([out_batch, out_channel, out_height, out_width]).float().cuda()
    h = torch.zeros([out_batch, out_channel, out_height, out_width]).float()

    h[:, :, 0::2, 0::2] = x1 - x2 - x3 + x4
    h[:, :, 1::2, 0::2] = x1 - x2 + x3 - x4
    h[:, :, 0::2, 1::2] = x1 + x2 - x3 - x4
    h[:, :, 1::2, 1::2] = x1 + x2 + x3 + x4
    return h

class DWT(nn.Module):
    def __init__(self):
        super(DWT, self).__init__()
        self.requires_grad = False

    def forward(self, x):
        return dwt_init(x)



class IWT(nn.Module):
    def __init__(self):
        super(IWT, self).__init__()
        self.requires_grad = False

    def forward(self, x):
        return iwt_init(x)

##rotation
def rotation(img_torch, angle):  # 定义一个旋转函数，输入为图像张量和旋转角度
    angle = -angle * math.pi / 180  # 将角度转换为弧度，并取相反数
    theta = torch.tensor([  # 创建变换矩阵
        [math.cos(angle), math.sin(-angle), 0],  # 第一行，表示x轴的旋转
        [math.sin(angle), math.cos(angle), 0]   # 第二行，表示y轴的旋转
    ], dtype=torch.float)  # 设置数据类型为浮点数
    grid = F.affine_grid(theta.unsqueeze(0), img_torch.unsqueeze(0).size(), align_corners=False)  # 创建仿射变换的网格
    output = F.grid_sample(img_torch.unsqueeze(0), grid, align_corners=False)  # 应用仿射变换，采样输出图像
    new_img_torch = output[0]  # 去掉批量维度，获取新图像张量
    return new_img_torch  # 返回旋转后的图像张量

# def noise_trigger(input_height):
#     tigger_image2 = Image.open('./DWT/3.JPEG')
#     transform = trans.Compose([
#         trans.Resize((input_height, input_height)),
#         trans.ToTensor()
#     ])
#     tigger_image2 = transform(tigger_image2)
#
#     return tigger_image2

def noise_trigger(input_height, i, opt, pattern_temps):

    file_name = "{}_{}_pattern{}.png".format(opt.dataset, opt.attack_mode, i)
    # 构造文件路径
    file_path = os.path.join(pattern_temps, file_name)

    # 检查文件是否存在
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File {file_path} does not exist.")
    tigger_image2 = Image.open(file_path)
    transform = trans.Compose([
        trans.Resize((input_height, input_height)),
        trans.ToTensor()
    ])
    tigger_image2 = transform(tigger_image2)

    # gray_temps = os.path.join(pattern_temps, "noise")
    # if not os.path.exists(gray_temps):
    #     os.makedirs(gray_temps)
    # file_name_2 = "pattern_noise{}.png".format(i)
    # file_path_2 = os.path.join(gray_temps, file_name_2)
    # torchvision.utils.save_image(tigger_image2, file_path_2)  # 注意：文件名中的i可能需要以避免冲突

    return tigger_image2


# def noise_trigger_gray(input_height):
#     # 打开指定路径的JPEG图像文件
#     tigger_image2 = Image.open('./DWT/3.JPEG')
#     # 定义一个图像转换操作序列
#     transform = trans.Compose([
#         # 调整图像大小为指定的输入高度和宽度
#         trans.Resize((input_height, input_height)),
#         # 将图像转换为灰度图像，输出通道为1
#         trans.Grayscale(num_output_channels=1),
#         # 将图像转换为Tensor格式
#         trans.ToTensor()
#     ])
#     # 应用转换操作，将图像处理成指定格式
#     tigger_image2 = transform(tigger_image2)
#     # 将处理后的图像保存到指定路径
#     torchvision.utils.save_image(tigger_image2, './back_tigger_HH.jpg')
#     # 返回处理后的图像
#     return tigger_image2
def noise_trigger_gray(input_height, i, opt, pattern_temps):
    # 构造文件名

    file_name = "{}_{}_pattern{}.png".format(opt.dataset, opt.attack_mode, i)
    # 构造文件路径
    file_path = os.path.join(pattern_temps, file_name)

    # 检查文件是否存在
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File {file_path} does not exist.")

        # 打开指定路径的JPEG图像文件（注意：这里应该是PNG，但您可能需要根据实际情况调整）
    tigger_image2 = Image.open(file_path)

    # 定义一个图像转换操作序列
    transform = trans.Compose([
        # 调整图像大小为指定的输入高度和宽度（注意：这里假设宽度也是input_height）
        trans.Resize((input_height, input_height)),
        # 将图像转换为灰度图像，输出通道为1
        trans.Grayscale(num_output_channels=1),
        # 将图像转换为Tensor格式
        trans.ToTensor()
    ])

    # 应用转换操作，将图像处理成指定格式
    tigger_image2 = transform(tigger_image2)
    # gray_temps = os.path.join(pattern_temps, "gray")
    # if not os.path.exists(gray_temps):
    #     os.makedirs(gray_temps)
    # file_name_2 = "pattern_gray{}.png".format(i)
    # file_path_2 = os.path.join(gray_temps, file_name_2)
    # torchvision.utils.save_image(tigger_image2,file_path_2)  # 注意：文件名中的i可能需要以避免冲突

    # 返回处理后的图像
    return tigger_image2

def merge_gray_HL(image1, tigger_image2):
    # torchvision.utils.save_image(image1, './back_tigger-1.jpg')
    image1 = (image1 - image1.min()) / (image1.max() - image1.min())
    image1 = image1 * 255
    tigger_image2=tigger_image2*255
    dwt = DWT()
    tigger_image2=dwt(tigger_image2)
    tigger_image2.to(device)
    image1 = dwt(image1).to(device)
    back_img = torch.zeros([1, 4, image1.size(2), image1.size(2)]).float().to(device)
    # LL
    back_img[:, 0, :] = image1[:, 0, :]
    HL_tigger1 = rotation(tigger_image2[:, 1, :], -5)
    HL_tigger2 = rotation(tigger_image2[:, 1, :], -10)
    HL_tigger3 = rotation(tigger_image2[:, 1, :], 5)
    HL_tigger4 = rotation(tigger_image2[:, 1, :], 10)
    tigger_image2[:, 1, :] = torch.mean(torch.stack([HL_tigger1, HL_tigger2, HL_tigger3, HL_tigger4]),
                                                       0).unsqueeze(0)
    back_img[:, 1, :] =torch.add((1 - HL_b) * image1[:, 1, :].squeeze(0) ,HL_b * tigger_image2[:,1,:].to(device).squeeze(0)) .unsqueeze(0)
    # # LH
    back_img[:, 2, :] = image1[:, 2, :]
    # HH
    back_img[:, 3, :] = image1[:, 3, :]
    iwt = IWT()
    back_img_tensor = iwt(back_img)
    back_img_tensor = back_img_tensor / 255
    # torchvision.utils.save_image(back_img_tensor, './back_tigger-2.jpg')
    back_img_tensor = torch.clamp(back_img_tensor, 0, 0.99)
    return back_img_tensor


def merge_gray_HH(image1, trigger_image2):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. 离散小波变换（直接处理标准化后的张量）
    dwt = DWT()  # 假定您已正确定义了 DWT 类
    trigger_image2 = dwt(trigger_image2).to(device)
    image1 = dwt(image1).to(device)

    # 2. 初始化 back_img 张量，大小与 image1 相同
    batch_size, C, H, W = image1.size()
    back_img = torch.zeros_like(image1).float().to(device)  # 初始化为和 image1 大小相同的张量
    num_channels_per_level = C // 4  # 假设有四个级别 (LL, LH, HL, HH)

    # 3. 只对 HH 部分进行融合，将 trigger_image2 的 HH 部分加入
    HH_b = 0.2  # 降低加权融合的比例，减少对高频部分的影响，保留更多细节
    back_img[:, num_channels_per_level * 3:num_channels_per_level * 4, :, :] = (
            (1 - HH_b) * image1[:, num_channels_per_level * 3:num_channels_per_level * 4, :, :] +
            HH_b * trigger_image2[:, num_channels_per_level * 3:num_channels_per_level * 4, :, :]
    )

    # 保留 LL, LH, HL 的部分
    back_img[:, 0 * num_channels_per_level:1 * num_channels_per_level, :, :] = image1[:,
                                                                               0 * num_channels_per_level:1 * num_channels_per_level,
                                                                               :, :]
    back_img[:, 1 * num_channels_per_level:2 * num_channels_per_level, :, :] = image1[:,
                                                                               1 * num_channels_per_level:2 * num_channels_per_level,
                                                                               :, :]
    back_img[:, 2 * num_channels_per_level:3 * num_channels_per_level, :, :] = image1[:,
                                                                               2 * num_channels_per_level:3 * num_channels_per_level,
                                                                               :, :]

    # 4. 逆离散小波变换
    iwt = IWT()  # 假定您已正确定义了 IWT 类
    back_img_tensor = iwt(back_img)

    # 5. 确保数值范围仍然符合模型训练的标准化范围
    # 这里假设原来的标准化范围在 [-1, 1] 或其他范围中，通常不需要再裁剪到 [0, 1]
    # 如果模型在训练时需要特定的范围，例如 [-1, 1] 或 [0, 1]，可以使用 clamp 操作
    # back_img_tensor = torch.clamp(back_img_tensor, -1, 1)  # 根据模型的实际需要调整数值范围

    # 6. 调整 HH 部分大小以匹配输出，用于可视化或其他目的
    hh_trigger = trigger_image2[:, num_channels_per_level * 3:num_channels_per_level * 4, :, :].clone()
    hh_trigger = F.interpolate(hh_trigger, size=(28, 28), mode='bilinear', align_corners=False)
    # hh_trigger = torch.clamp(hh_trigger, -1, 1)  # 根据模型的范围限制调整数值

    # 返回合成的图像和 HH 部分
    return back_img_tensor, hh_trigger


# def merge_gray_HH(image1, tigger_image2):
#     # 将输入图像 image1 和 tigger_image2 的像素值范围从 [0, 1] 扩展到 [0, 255]
#     image1 = image1 * 255
#     tigger_image2 = tigger_image2 * 255
#     # 创建 DWT（离散小波变换）对象
#     dwt = DWT()
#     # 对 tigger_image2 应用离散小波变换
#     tigger_image2 = dwt(tigger_image2)
#     # 将 tigger_image2 转移到指定设备（如 GPU）
#     tigger_image2.to(device)
#     # 对 image1 应用离散小波变换，并转移到指定设备
#     image1 = dwt(image1).to(device)
#
#     # 创建一个全零的张量，用于存储合成后的图像
#     # 张量的形状是 [1, 4, height, width]，其中 4 代表小波变换的 4 个子带（LL, LH, HL, HH）
#     back_img = torch.zeros([1, 4, image1.size(2), image1.size(2)]).float().to(device)
#
#     # 将 image1 的 LL 、 LH 和 HL 子带赋值到 back_img 中
#     back_img[:, 0, :] = image1[:, 0, :]
#     back_img[:, 1, :] = image1[:, 1, :]
#     back_img[:, 2, :] = image1[:, 2, :]
#
#     # 对 HH 子带进行加权合成，将 (1 - HL_b) * image1 的 HH 子带与 HL_b * tigger_image2 的 HH 子带合成
#     # 合成后的结果存储在 back_img 的 HH 子带中
#     hh_region = torch.add(
#         (1 - HL_b) * image1[:, 3, :].squeeze(0),
#         HL_b * tigger_image2[:, 3, :].to(device).squeeze(0)
#     ).unsqueeze(0)
#
#     # 将hh_region进行傅里叶变换
#     hh_region_fft = torch.fft.fft2(hh_region)
#
#     # 将图像也进行傅里叶变换
#     image1_fft = torch.fft.fft2(image1[:, 3, :].unsqueeze(0))
#
#     # 将hh_region的高频信息叠加到图像的频域表示
#     combined_fft = image1_fft + hh_region_fft
#
#     # 进行逆傅里叶变换
#     combined_img = torch.fft.ifft2(combined_fft).real
#
#     back_img[:, 3, :] = combined_img
#
#     # 创建 IWT（逆小波变换）对象
#     iwt = IWT()
#
#     # 对合成后的图像应用逆小波变换
#     back_img_tensor = iwt(back_img)
#
#     # 将逆变换后的图像像素值范围从 [0, 255] 缩放回 [0, 1]
#     back_img_tensor = back_img_tensor / 255
#
#     # 将像素值限制在 [0, 0.99] 范围内
#     back_img_tensor = torch.clamp(back_img_tensor, 0, 0.99)
#
#     # 返回合成后的图像张量
#     return back_img_tensor


# def merge_N_HH(image1, tigger_image2):
#     # 将图像从 [min_val, max_val] 归一化到 [0, 1]
#     image1 = (image1 - image1.min()) / (image1.max() - image1.min())
#     # tigger_image2 = (tigger_image2 - tigger_image2.min()) / (tigger_image2.max() - tigger_image2.min())
#
#     # 将图像放大到 [0, 255] 范围
#     image1 = image1 * 255
#     tigger_image2 = tigger_image2 * 255
#
#     dwt = DWT()  # 离散小波变换
#     tigger_image2 = dwt(tigger_image2).to(device)
#     image1 = dwt(image1).to(device)
#
#     back_img = torch.zeros([1, 12, image1.size(2), image1.size(2)]).float().to(device)
#     back_img[:, 0 * 3:0 * 3 + 3, :] = image1[:, 0 * 3:0 * 3 + 3, :]
#     # back_img[:, 1 * 3:1 * 3 + 3, :] = image1[:, 1 * 3:1 * 3 + 3, :]
#     back_img[:, 1 * 3:1 * 3 + 3, :] = image1[:, 1 * 3:1 * 3 + 3, :]
#     back_img[:, 2 * 3:2 * 3 + 3, :] = image1[:, 2 * 3:2 * 3 + 3, :]
#
#     # HH部分
#     hh = tigger_image2[:, 9:12, :].clone()  # 提取 tigger_image2 的 HH 部分
#     # back_img[:, 1 * 3:1 * 3 + 3, :] = torch.add(
#     #     (1 - HL_b) * image1[:, 3:6, :].squeeze(0),
#     #     HL_b * tigger_image2[:, 3:6, :].squeeze(0)
#     # ).unsqueeze(0)
#     # 将 HH 与 image1 的 HH 部分进行加权融合
#     back_img[:, 3 * 3:3 * 3 + 3, :] = torch.add(
#         (1 - HH_b) * image1[:, 9:12, :].squeeze(0),
#         HH_b * tigger_image2[:, 9:12, :].squeeze(0)
#     ).unsqueeze(0)
#
#     iwt = IWT()  # 逆离散小波变换
#     back_img_tensor = iwt(back_img)
#
#
#     # 将图像范围缩放回 [0, 1]
#     back_img_tensor = back_img_tensor / 255
#     back_img_tensor = torch.clamp(back_img_tensor, 0, 1)
#     hh = F.interpolate(hh, size=(32, 32), mode='bilinear', align_corners=False)
#     hh = hh/255
#     hh = torch.clamp(hh, 0, 1)
#
#     # 返回合成的图像和 HH 部分
#
#     return back_img_tensor, hh

# def merge_N_HH(image1, tigger_image2):
#     # 将图像从 [min_val, max_val] 归一化到 [0, 1]
#     image1 = (image1 - image1.min()) / (image1.max() - image1.min())
#     # tigger_image2 = (tigger_image2 - tigger_image2.min()) / (tigger_image2.max() - tigger_image2.min())
#
#     # 将图像放大到 [0, 255] 范围
#     image1 = image1 * 255
#     tigger_image2 = tigger_image2 * 255
#
#     dwt = DWT()  # 离散小波变换
#     tigger_image2 = dwt(tigger_image2).to(device)
#     image1 = dwt(image1).to(device)
#
#     back_img = torch.zeros([1, 12, image1.size(2), image1.size(2)]).float().to(device)
#     back_img[:, 0 * 3:0 * 3 + 3, :] = image1[:, 0 * 3:0 * 3 + 3, :]
#     # back_img[:, 1 * 3:1 * 3 + 3, :] = image1[:, 1 * 3:1 * 3 + 3, :]
#     back_img[:, 1 * 3:1 * 3 + 3, :] = image1[:, 1 * 3:1 * 3 + 3, :]
#     back_img[:, 2 * 3:2 * 3 + 3, :] = image1[:, 2 * 3:2 * 3 + 3, :]
#
#     # HH部分
#     hh = tigger_image2[:, 9:12, :].clone()  # 提取 tigger_image2 的 HH 部分
#     # back_img[:, 1 * 3:1 * 3 + 3, :] = torch.add(
#     #     (1 - HL_b) * image1[:, 3:6, :].squeeze(0),
#     #     HL_b * tigger_image2[:, 3:6, :].squeeze(0)
#     # ).unsqueeze(0)
#     # 将 HH 与 image1 的 HH 部分进行加权融合
#     back_img[:, 3 * 3:3 * 3 + 3, :] = torch.add(
#         (1 - HH_b) * image1[:, 9:12, :].squeeze(0),
#         HH_b * tigger_image2[:, 9:12, :].squeeze(0)
#     ).unsqueeze(0)
#
#     iwt = IWT()  # 逆离散小波变换
#     back_img_tensor = iwt(back_img)
#
#
#     # 将图像范围缩放回 [0, 1]
#     back_img_tensor = back_img_tensor / 255
#     back_img_tensor = torch.clamp(back_img_tensor, 0, 1)
#     hh = F.interpolate(hh, size=(32, 32), mode='bilinear', align_corners=False)
#     hh = hh/255
#     hh = torch.clamp(hh, 0, 1)
#
#     # 返回合成的图像和 HH 部分
#
#     return back_img_tensor, hh

def merge_N_HH(image1, trigger_image2):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. 离散小波变换（直接处理标准化后的张量）
    dwt = DWT()  # 假定您已正确定义了 DWT 类
    trigger_image2 = dwt(trigger_image2).to(device)
    image1 = dwt(image1).to(device)

    # 2. 初始化 back_img 张量，大小与 image1 相同
    batch_size, C, H, W = image1.size()
    back_img = torch.zeros_like(image1).float().to(device)  # 初始化为和 image1 大小相同的张量
    num_channels_per_level = C // 4  # 假设有四个级别 (LL, LH, HL, HH)

    # 3. 只对 HH 部分进行融合，将 trigger_image2 的 HH 部分加入
    HH_b = 0.2  # 降低加权融合的比例，减少对高频部分的影响，保留更多细节
    back_img[:, num_channels_per_level * 3:num_channels_per_level * 4, :, :] = (
        (1 - HH_b) * image1[:, num_channels_per_level * 3:num_channels_per_level * 4, :, :] +
        HH_b * trigger_image2[:, num_channels_per_level * 3:num_channels_per_level * 4, :, :]
    )

    # 保留 LL, LH, HL 的部分
    back_img[:, 0 * num_channels_per_level:1 * num_channels_per_level, :, :] = image1[:, 0 * num_channels_per_level:1 * num_channels_per_level, :, :]
    back_img[:, 1 * num_channels_per_level:2 * num_channels_per_level, :, :] = image1[:, 1 * num_channels_per_level:2 * num_channels_per_level, :, :]
    back_img[:, 2 * num_channels_per_level:3 * num_channels_per_level, :, :] = image1[:, 2 * num_channels_per_level:3 * num_channels_per_level, :, :]

    # 4. 逆离散小波变换
    iwt = IWT()  # 假定您已正确定义了 IWT 类
    back_img_tensor = iwt(back_img)

    # 5. 确保数值范围仍然符合模型训练的标准化范围
    # 这里假设原来的标准化范围在 [-1, 1] 或其他范围中，通常不需要再裁剪到 [0, 1]
    # 如果模型在训练时需要特定的范围，例如 [-1, 1] 或 [0, 1]，可以使用 clamp 操作
    # back_img_tensor = torch.clamp(back_img_tensor, -1, 1)  # 根据模型的实际需要调整数值范围

    # 6. 调整 HH 部分大小以匹配输出，用于可视化或其他目的
    hh_trigger = trigger_image2[:, num_channels_per_level * 3:num_channels_per_level * 4, :, :].clone()
    hh_trigger = F.interpolate(hh_trigger, size=(32, 32), mode='bilinear', align_corners=False)
    # hh_trigger = torch.clamp(hh_trigger, -1, 1)  # 根据模型的范围限制调整数值

    # 返回合成的图像和 HH 部分
    return back_img_tensor, hh_trigger


# def merge_N_HH(image1,tigger_image2):
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#
#     # 1. 离散小波变换（直接处理标准化后的张量）
#     dwt = DWT()  # 假定您已正确定义了 DWT 类
#     image1 = dwt(image1).to(device)
#
#     # 2. 初始化 back_img 张量，大小与 image1 相同
#     batch_size, C, H, W = image1.size()
#     back_img = torch.zeros_like(image1).float().to(device)  # 初始化为和 image1 大小相同的张量
#     num_channels_per_level = C // 4  # 假设有四个级别 (LL, LH, HL, HH)
#
#     # 3. 生成随机噪声，并只对 HH 部分进行融合
#     HH_b = 0.1  # 降低加权融合的比例，减少对高频部分的影响，保留更多细节
#     random_noise = torch.randn((batch_size, num_channels_per_level, H, W)).to(device)  # 生成随机噪声
#
#     # 将 image1 和随机噪声进行融合，替代原先的 trigger_image2
#     back_img[:, num_channels_per_level * 3:num_channels_per_level * 4, :, :] = (
#             (1 - HH_b) * image1[:, num_channels_per_level * 3:num_channels_per_level * 4, :, :] +
#             HH_b * random_noise
#     )
#
#     # 保留 LL, LH, HL 的部分
#     back_img[:, 0 * num_channels_per_level:1 * num_channels_per_level, :, :] = image1[:,
#                                                                                0 * num_channels_per_level:1 * num_channels_per_level,
#                                                                                :, :]
#     back_img[:, 1 * num_channels_per_level:2 * num_channels_per_level, :, :] = image1[:,
#                                                                                1 * num_channels_per_level:2 * num_channels_per_level,
#                                                                                :, :]
#     back_img[:, 2 * num_channels_per_level:3 * num_channels_per_level, :, :] = image1[:,
#                                                                                2 * num_channels_per_level:3 * num_channels_per_level,
#                                                                                :, :]
#
#     # 4. 逆离散小波变换
#     iwt = IWT()  # 假定您已正确定义了 IWT 类
#     back_img_tensor = iwt(back_img)
#
#     # 5. 确保数值范围仍然符合模型训练的标准化范围
#     # 这里假设原来的标准化范围在 [-1, 1] 或其他范围中，通常不需要再裁剪到 [0, 1]
#     # 如果模型在训练时需要特定的范围，例如 [-1, 1] 或 [0, 1]，可以使用 clamp 操作
#     # back_img_tensor = torch.clamp(back_img_tensor, -1, 1)  # 根据模型的实际需要调整数值范围
#
#     # 6. 调整 HH 部分大小以匹配输出，用于可视化或其他目的
#     hh_trigger = random_noise.clone()  # 使用生成的随机噪声作为 hh_trigger
#     hh_trigger = F.interpolate(hh_trigger, size=(32, 32), mode='bilinear', align_corners=False)
#     # hh_trigger = torch.clamp(hh_trigger, -1, 1)  # 根据模型的范围限制调整数值
#
#     # 返回合成的图像和 HH 部分
#     return back_img_tensor, hh_trigger


# def merge_N_HL(image1, tigger_image2):
#     # torchvision.utils.save_image(image1, './back_tigger-1.jpg')
#     image1 = (image1 - image1.min()) / (image1.max() - image1.min())
#     image1 = image1 * 255
#     tigger_image2=tigger_image2*255
#     dwt = DWT()
#     tigger_image2=dwt(tigger_image2)
#     tigger_image2.to(device)
#     image1 = dwt(image1).to(device)
#     back_img = torch.zeros([1, 12, image1.size(2), image1.size(2)]).float().to(device)
#     # LL
#     back_img[:, 0: 3:, :] = image1[:, 0: 3:, :]
#     HL_tigger1 = rotation(tigger_image2[:, 1 * 3:1 * 3 + 3:, :].squeeze(0), -5)
#     HL_tigger2 = rotation(tigger_image2[:, 1 * 3:1 * 3 + 3:, :].squeeze(0), -10)
#     HL_tigger3 = rotation(tigger_image2[:, 1 * 3:1 * 3 + 3:, :].squeeze(0), 5)
#     HL_tigger4 = rotation(tigger_image2[:, 1 * 3:1 * 3 + 3:, :].squeeze(0), 10)
#     tigger_image2[:, 1 * 3:1 * 3 + 3:, :] = torch.mean(torch.stack([HL_tigger1, HL_tigger2, HL_tigger3, HL_tigger4]),
#                                                        0).unsqueeze(0)
#     back_img[:, 3:6:, :] =torch.add((1 - HL_b) * image1[:, 3:6:, :].squeeze(0) , HL_b * tigger_image2[:,3:6:,:].to(device).squeeze(0)) .unsqueeze(0)
#     # LH
#     back_img[:, 2 * 3:2 * 3 + 3:, :] = image1[:, 2 * 3:2 * 3 + 3:, :]
#     # HH
#     back_img[:, 3 * 3:3 * 3 + 3:, :] = image1[:, 3 * 3:3 * 3 + 3:, :]
#     iwt = IWT()
#     back_img_tensor = iwt(back_img)
#     back_img_tensor = back_img_tensor / 255
#     back_img_tensor = torch.clamp(back_img_tensor, 0, 0.99)
#     # torchvision.utils.save_image(back_img_tensor, './back_tigger-2.jpg')
#     return back_img_tensor

def merge_N_HL(image1, trigger_image2):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. 离散小波变换（直接处理标准化后的张量）
    dwt = DWT()  # 假定您已正确定义了 DWT 类
    trigger_image2 = dwt(trigger_image2).to(device)
    image1 = dwt(image1).to(device)

    # 2. 初始化 back_img 张量，大小与 image1 相同
    batch_size, C, H, W = image1.size()
    back_img = torch.zeros_like(image1).float().to(device)  # 初始化为和 image1 大小相同的张量
    num_channels_per_level = C // 4  # 假设有四个级别 (LL, LH, HL, HH)

    # 3. 只对 HH 部分进行融合，将 trigger_image2 的 HH 部分加入
    HL_b = 0.2  # 降低加权融合的比例，减少对高频部分的影响，保留更多细节
    back_img[:, num_channels_per_level * 1:num_channels_per_level * 2, :, :] = (
        (1 - HL_b) * image1[:, num_channels_per_level * 1:num_channels_per_level * 2, :, :] +
        HL_b * trigger_image2[:, num_channels_per_level * 1:num_channels_per_level * 2, :, :]
    )

    # 保留 LL, LH, HL 的部分
    back_img[:, 0 * num_channels_per_level:1 * num_channels_per_level, :, :] = image1[:, 0 * num_channels_per_level:1 * num_channels_per_level, :, :]
    back_img[:, 3 * num_channels_per_level:4 * num_channels_per_level, :, :] = image1[:, 3 * num_channels_per_level:4 * num_channels_per_level, :, :]
    back_img[:, 2 * num_channels_per_level:3 * num_channels_per_level, :, :] = image1[:, 2 * num_channels_per_level:3 * num_channels_per_level, :, :]

    # 4. 逆离散小波变换
    iwt = IWT()  # 假定您已正确定义了 IWT 类
    back_img_tensor = iwt(back_img)

    # 5. 确保数值范围仍然符合模型训练的标准化范围
    # 这里假设原来的标准化范围在 [-1, 1] 或其他范围中，通常不需要再裁剪到 [0, 1]
    # 如果模型在训练时需要特定的范围，例如 [-1, 1] 或 [0, 1]，可以使用 clamp 操作
    # back_img_tensor = torch.clamp(back_img_tensor, -1, 1)  # 根据模型的实际需要调整数值范围

    # 6. 调整 HH 部分大小以匹配输出，用于可视化或其他目的
    hh_trigger = trigger_image2[:, num_channels_per_level * 1:num_channels_per_level * 2, :, :].clone()
    hh_trigger = F.interpolate(hh_trigger, size=(32, 32), mode='bilinear', align_corners=False)
    # hh_trigger = torch.clamp(hh_trigger, -1, 1)  # 根据模型的范围限制调整数值

    # 返回合成的图像和 HH 部分
    return back_img_tensor, hh_trigger

def merge_N_LH(image1, trigger_image2):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. 离散小波变换（直接处理标准化后的张量）
    dwt = DWT()  # 假定您已正确定义了 DWT 类
    trigger_image2 = dwt(trigger_image2).to(device)
    image1 = dwt(image1).to(device)

    # 2. 初始化 back_img 张量，大小与 image1 相同
    batch_size, C, H, W = image1.size()
    back_img = torch.zeros_like(image1).float().to(device)  # 初始化为和 image1 大小相同的张量
    num_channels_per_level = C // 4  # 假设有四个级别 (LL, LH, HL, HH)

    # 3. 只对 HH 部分进行融合，将 trigger_image2 的 HH 部分加入
    LL_b = 0.2  # 降低加权融合的比例，减少对高频部分的影响，保留更多细节
    back_img[:, num_channels_per_level * 2:num_channels_per_level * 3, :, :] = (
        (1 - LL_b) * image1[:, num_channels_per_level * 2:num_channels_per_level * 3, :, :] +
        LL_b * trigger_image2[:, num_channels_per_level * 2:num_channels_per_level * 3, :, :]
    )

    # 保留 LL, LH, HL 的部分
    back_img[:, 0 * num_channels_per_level:1 * num_channels_per_level, :, :] = image1[:, 0 * num_channels_per_level:1 * num_channels_per_level, :, :]
    back_img[:, 3 * num_channels_per_level:4 * num_channels_per_level, :, :] = image1[:, 3 * num_channels_per_level:4 * num_channels_per_level, :, :]
    back_img[:, 1 * num_channels_per_level:2 * num_channels_per_level, :, :] = image1[:, 1 * num_channels_per_level:2 * num_channels_per_level, :, :]

    # 4. 逆离散小波变换
    iwt = IWT()  # 假定您已正确定义了 IWT 类
    back_img_tensor = iwt(back_img)

    # 5. 确保数值范围仍然符合模型训练的标准化范围
    # 这里假设原来的标准化范围在 [-1, 1] 或其他范围中，通常不需要再裁剪到 [0, 1]
    # 如果模型在训练时需要特定的范围，例如 [-1, 1] 或 [0, 1]，可以使用 clamp 操作
    # back_img_tensor = torch.clamp(back_img_tensor, -1, 1)  # 根据模型的实际需要调整数值范围

    # 6. 调整 HH 部分大小以匹配输出，用于可视化或其他目的
    hh_trigger = trigger_image2[:, num_channels_per_level * 2:num_channels_per_level * 3, :, :].clone()
    hh_trigger = F.interpolate(hh_trigger, size=(32, 32), mode='bilinear', align_corners=False)
    # hh_trigger = torch.clamp(hh_trigger, -1, 1)  # 根据模型的范围限制调整数值

    # 返回合成的图像和 HH 部分
    return back_img_tensor, hh_trigger

def merge_N_LL(image1, trigger_image2):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. 离散小波变换（直接处理标准化后的张量）
    dwt = DWT()  # 假定您已正确定义了 DWT 类
    trigger_image2 = dwt(trigger_image2).to(device)
    image1 = dwt(image1).to(device)

    # 2. 初始化 back_img 张量，大小与 image1 相同
    batch_size, C, H, W = image1.size()
    back_img = torch.zeros_like(image1).float().to(device)  # 初始化为和 image1 大小相同的张量
    num_channels_per_level = C // 4  # 假设有四个级别 (LL, LH, HL, HH)

    # 3. 只对 HH 部分进行融合，将 trigger_image2 的 HH 部分加入
    LL_b = 0.2  # 降低加权融合的比例，减少对高频部分的影响，保留更多细节
    back_img[:, num_channels_per_level * 0:num_channels_per_level * 1, :, :] = (
        (1 - LL_b) * image1[:, num_channels_per_level * 0:num_channels_per_level * 1, :, :] +
        LL_b * trigger_image2[:, num_channels_per_level * 0:num_channels_per_level * 1, :, :]
    )

    # 保留 LL, LH, HL 的部分
    back_img[:, 1 * num_channels_per_level:2 * num_channels_per_level, :, :] = image1[:, 1 * num_channels_per_level:2 * num_channels_per_level, :, :]
    back_img[:, 3 * num_channels_per_level:4 * num_channels_per_level, :, :] = image1[:, 3 * num_channels_per_level:4 * num_channels_per_level, :, :]
    back_img[:, 2 * num_channels_per_level:3 * num_channels_per_level, :, :] = image1[:, 2 * num_channels_per_level:3 * num_channels_per_level, :, :]

    # 4. 逆离散小波变换
    iwt = IWT()  # 假定您已正确定义了 IWT 类
    back_img_tensor = iwt(back_img)

    # 5. 确保数值范围仍然符合模型训练的标准化范围
    # 这里假设原来的标准化范围在 [-1, 1] 或其他范围中，通常不需要再裁剪到 [0, 1]
    # 如果模型在训练时需要特定的范围，例如 [-1, 1] 或 [0, 1]，可以使用 clamp 操作
    # back_img_tensor = torch.clamp(back_img_tensor, -1, 1)  # 根据模型的实际需要调整数值范围

    # 6. 调整 HH 部分大小以匹配输出，用于可视化或其他目的
    LL_trigger = trigger_image2[:, num_channels_per_level * 0:num_channels_per_level * 1, :, :].clone()
    LL_trigger = F.interpolate(LL_trigger, size=(32, 32), mode='bilinear', align_corners=False)
    # hh_trigger = torch.clamp(hh_trigger, -1, 1)  # 根据模型的范围限制调整数值

    # 返回合成的图像和 HH 部分
    return back_img_tensor, LL_trigger

def extract_dwt_parts(image):
    dwt = DWT()
    image_dwt = dwt(image)

    # Assuming image_dwt has 12 channels: LL, HL, LH, HH
    ll = image_dwt[:, 0:3, :, :]
    hl = image_dwt[:, 3:6, :, :]
    lh = image_dwt[:, 6:9, :, :]
    hh = image_dwt[:, 9:12, :, :]

    return ll, hl, lh, hh


def save_image(tensor, filename, normalize=True):
    transform = transforms.ToPILImage()
    if normalize:
        tensor = (tensor - tensor.min()) / (tensor.max() - tensor.min())
    image = transform(tensor.squeeze(0))  # Remove batch dimension and convert to PIL Image
    image.save(filename)


def main():
    image_path = 'DWT/狗.png'
    save_path_prefix = 'dwt_parts_output'

    # Load image
    image = Image.open(image_path).convert('RGB')

    # Transform to Tensor
    transform = transforms.Compose([
        transforms.ToTensor()
    ])
    image_tensor = transform(image).unsqueeze(0)  # Add batch dimension

    # Extract DWT parts
    ll, hl, lh, hh = extract_dwt_parts(image_tensor)

    # Create directory if not exists
    save_dir = os.path.dirname(save_path_prefix)
    if save_dir and not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # Save the extracted parts
    save_image(ll, f'{save_path_prefix}_ll.png')
    save_image(hl, f'{save_path_prefix}_hl.png')
    save_image(lh, f'{save_path_prefix}_lh.png')
    save_image(hh, f'{save_path_prefix}_hh.png')





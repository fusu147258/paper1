import os
import torch
from torchvision import models, transforms
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import os
import re

# 定义输入文件夹路径
# input_images_dir = "/home/WJ/iab/picture/bd/2Badnets_bd2"
# gradcam_output_dir = "/home/WJ/iab/picture/Grad_cam/2gradcam_bd_badnet2"
# input_images_dir = "/home/WJ/iab/gqb_gradcam/clean"
# gradcam_output_dir = "/home/WJ/iab/gqb_gradcam/gradcam_gqb_clean"
input_images_dir = "/home/WJ/iab/picture/bd/7Ours_bd"
gradcam_output_dir = "/home/WJ/iab/picture/Grad_cam/7gradcam_bd"
os.makedirs(gradcam_output_dir, exist_ok=True)

# 自然排序方法
def natural_sort_key(s):
    return [int(text) if text.isdigit() else text.lower() for text in re.split('([0-9]+)', s)]

# 获取文件列表并自然排序
input_images = [
    os.path.join(input_images_dir, file)
    for file in sorted(os.listdir(input_images_dir), key=natural_sort_key)
]

# 加载预训练模型（例如 ResNet18）
model = models.resnet18(pretrained=True)
model.eval()

# 定义目标层（生成 Grad-CAM 的层，例如 ResNet 的最后一层卷积）
target_layer = model.layer4[1].conv2

# 定义预处理步骤
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Grad-CAM 实现
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None

        # 注册前向和反向钩子
        self.target_layer.register_forward_hook(self.forward_hook)
        self.target_layer.register_backward_hook(self.backward_hook)

    def forward_hook(self, module, input, output):
        self.feature_maps = output  # 保存前向传播时的特征图

    def backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]  # 保存反向传播时的梯度

    def generate(self, input_tensor, class_idx):
        # 前向传播
        output = self.model(input_tensor)
        self.model.zero_grad()

        # 对目标类别进行反向传播
        one_hot = torch.zeros_like(output)
        one_hot[0, class_idx] = 1
        output.backward(gradient=one_hot)

        # 获取特征图和梯度
        gradients = self.gradients.detach().cpu().numpy()[0]
        feature_maps = self.feature_maps.detach().cpu().numpy()[0]

        # Grad-CAM 计算
        weights = np.mean(gradients, axis=(1, 2))  # 对梯度进行全局平均池化
        cam = np.sum(weights[:, np.newaxis, np.newaxis] * feature_maps, axis=0)  # 线性加权
        cam = np.maximum(cam, 0)  # ReLU 操作
        cam = cam / np.max(cam)  # 归一化到 [0, 1]
        return cam

# Grad-CAM 实例化
grad_cam = GradCAM(model, target_layer)

# 可视化函数
def overlay_heatmap(img, cam, alpha=0.5):
    heatmap = plt.get_cmap("jet")(cam)[:, :, :3]  # 获取热力图
    heatmap = Image.fromarray((heatmap * 255).astype(np.uint8))
    heatmap = heatmap.resize(img.size, resample=Image.BILINEAR)
    heatmap = np.array(heatmap)

    # 叠加热力图到原始图像
    overlay = (1 - alpha) * np.array(img) + alpha * heatmap
    return Image.fromarray(overlay.astype(np.uint8))

# 遍历输入图片并生成 Grad-CAM
for i, image_path in enumerate(input_images):
    try:
        # 加载图片并进行预处理
        image = Image.open(image_path).convert("RGB")
        input_tensor = transform(image).unsqueeze(0)

        # 使用 Grad-CAM 生成热力图
        cam = grad_cam.generate(input_tensor, class_idx=0)  # 假设目标类别索引为 0

        # 叠加热力图
        result = overlay_heatmap(image, cam)

        # 保存结果
        output_path = os.path.join(gradcam_output_dir, f"gradcam_{i+1}.png")
        result.save(output_path)
        print(f"Grad-CAM saved to {output_path}")
    except Exception as e:
        print(f"Error processing {image_path}: {e}")

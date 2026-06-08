import os
import torch
import torchvision.models as models
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import cv2


import os
import torch
import torchvision.models as models
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


# 设置目录路径
input_images_dir = "/home/gqb/badnets/1Clean"
gradcam_output_dir = "/home/WJ/iab/picture/Grad_cam/0clean"
os.makedirs(gradcam_output_dir, exist_ok=True)

# 加载预训练模型
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model.eval()

# 定义目标层为浅层卷积
target_layer = model.layer2[1].conv2

# 定义预处理步骤
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.target_layer.register_forward_hook(self.forward_hook)
        self.target_layer.register_full_backward_hook(self.backward_hook)

    def forward_hook(self, module, input, output):
        self.feature_maps = output

    def backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(self, input_tensor, class_idx):
        output = self.model(input_tensor)
        self.model.zero_grad()

        one_hot = torch.zeros_like(output)
        one_hot[0, class_idx] = 1
        output.backward(gradient=one_hot)

        gradients = self.gradients.detach().cpu().numpy()[0]
        feature_maps = self.feature_maps.detach().cpu().numpy()[0]

        weights = np.mean(gradients, axis=(1, 2))
        cam = np.sum(weights[:, np.newaxis, np.newaxis] * feature_maps, axis=0)
        cam = np.maximum(cam, 0)
        cam = cam / np.max(cam)
        return cam

grad_cam = GradCAM(model, target_layer)

def overlay_heatmap(img, cam, alpha=0.5):
    heatmap = plt.get_cmap("jet")(cam)[:, :, :3]
    heatmap = Image.fromarray((heatmap * 255).astype(np.uint8))
    heatmap = heatmap.resize(img.size, resample=Image.BILINEAR)
    heatmap = np.array(heatmap)
    overlay = (1 - alpha) * np.array(img) + alpha * heatmap
    return Image.fromarray(overlay.astype(np.uint8))

# 遍历文件夹中的图片
input_images = [os.path.join(input_images_dir, file) for file in os.listdir(input_images_dir) if file.endswith(".png")]

for i, image_path in enumerate(sorted(input_images)):
    image = Image.open(image_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0)
    cam = grad_cam.generate(input_tensor, class_idx=0)  # 假设目标类别索引为 0
    result = overlay_heatmap(image, cam)
    output_path = os.path.join(gradcam_output_dir, f"gradcam_{i+1}.png")
    print(f"Grad-CAM saved to {output_path}")

import os
from PIL import Image

# 定义两个文件夹路径
folder1 = "/home/WJ/iab/picture/gradcam"  # 第一个文件夹路径
folder2 = "/home/WJ/iab/picture/gradcam_bd_WABA"  # 第二个文件夹路径

# folder1 = "/home/WJ/iab/picture/clean"  # 第一个文件夹路径
# folder2 = "/home/WJ/iab/picture/WABA_bd"  # 第二个文件夹路径

# 定义保存输出图片的路径
output_path = "/home/WJ/iab/picture/combined_gradcam_WABA.png"
# output_path = "/home/WJ/iab/picture/combined_WABA_bd.png"

# 设置图片间距和背景颜色
padding = 5  # 图片之间的间隔
background_color = (255, 255, 255)  # 白色背景

# 读取文件夹中的图片并排序
images1 = sorted([os.path.join(folder1, img) for img in os.listdir(folder1) if img.endswith(".png")])
images2 = sorted([os.path.join(folder2, img) for img in os.listdir(folder2) if img.endswith(".png")])

# 确保两个文件夹的图片数量相同
if len(images1) != len(images2):
    raise ValueError("The two folders must contain the same number of images.")

# 打开图片
column1 = [Image.open(img) for img in images1]
column2 = [Image.open(img) for img in images2]

# 获取每张图片的宽高（假设所有图片大小一致）
image_width, image_height = column1[0].size

# 计算组合图片的总宽高
total_width = image_width * 2 + 3 * padding  # 两列图片，加左右和中间的间隔
total_height = len(column1) * image_height + (len(column1) + 1) * padding  # 所有行的高度加上下间隔

# 创建空白画布
combined_image = Image.new("RGB", (total_width, total_height), background_color)

# 粘贴图片到画布
y_offset = padding  # 初始 y 偏移量
for img1, img2 in zip(column1, column2):
    # 粘贴第一列图片
    combined_image.paste(img1, (padding, y_offset))
    # 粘贴第二列图片
    combined_image.paste(img2, (image_width + 2 * padding, y_offset))
    # 更新 y 偏移量
    y_offset += image_height + padding

# 保存组合后的图片
combined_image.save(output_path)
print(f"Combined image saved to {output_path}")

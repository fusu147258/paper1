import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim
import pandas as pd

# 定义每张图片的文件路径
image_files = [

    # "dog_hh_0.3.png",  # 第二张图片
    # "dog_noise_0.3.png",  # 第一张图片
    # "dog_hh_0.1.png",  # 第三张图片
    # "dog_noise_0.1.png",  # 第四张图片
    "/home/WJ/iab/picture/bd/2Badnets_bd/input_tensor_2.png",
    "/home/WJ/iab/picture/bd/3Blended_bd/triggered_tensor_2.png",
    "/home/WJ/iab/picture/bd/4SIG_bd/input_tensor_2.png",
    "/home/WJ/iab/picture/bd/5Wanet_bd/triggered_input_tensor_2.png",
    "/home/WJ/iab/picture/bd/6WABA_bd/input_tensor_2_poisoned.png",
    "/home/WJ/iab/picture/bd/7Ours_bd/inputs_bd_2.png",
    "/home/WJ/iab/picture/bd/1Clean/input_tensor_2.png"  # 最后一张图片
]

# 读取所有图片
images = [(file, cv2.imread(file, cv2.IMREAD_GRAYSCALE)) for file in image_files]

# 最后一张图片
last_image_name, last_image = images[-1]


# 计算MSE
def calculate_mse(imageA, imageB):
    err = np.sum((imageA.astype("float") - imageB.astype("float")) ** 2)
    err /= float(imageA.shape[0] * imageA.shape[1])
    return err


# 计算PSNR
def calculate_psnr(imageA, imageB):
    mse = calculate_mse(imageA, imageB)
    if mse == 0:
        return float('inf')  # 避免除零
    max_pixel = 255.0
    return 20 * np.log10(max_pixel / np.sqrt(mse))


# 计算每张图片与最后一张图片的MSE、PSNR、SSIM
results = []
for i in range(len(images) - 1):  # 遍历前面每张图片
    name, image = images[i]

    # 计算MSE、PSNR、SSIM
    mse_value = calculate_mse(last_image, image)
    psnr_value = calculate_psnr(last_image, image)
    ssim_value = ssim(last_image, image, data_range=image.max() - image.min())

    # 存储结果
    results.append({
        "图片名称": name,
        "MSE": mse_value,
        "PSNR": psnr_value,
        "SSIM": ssim_value
    })

# 将结果保存为 CSV 或打印
df = pd.DataFrame(results)

# 保存到 CSV 文件
df.to_csv("image_comparison_results.csv", index=False, encoding='utf-8-sig')

# 打印结果
print(df)
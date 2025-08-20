import os
import json
import torch
from PIL import Image, ImageDraw
import torchvision.transforms as transforms
from utils.loss_utils import ssim
import numpy as np

# 定义文件夹路径
render_folder = "./gauss_data/car/render/source/train/ours_30000/renders"
gt_folder = "./gauss_data/car/render/source/train/ours_30000/gt"
mask_folder = "./gauss_data/car/data/source/mask"

# 定义图像转换
transform = transforms.Compose([
    transforms.ToTensor()
])

# 初始化 L1 Loss
l1_loss_fn = torch.nn.L1Loss(reduction='none')  # 不进行默认的均值计算

# 获取文件夹中的图像文件名列表
image_files = [f for f in os.listdir(render_folder) if f.endswith(('.png', '.jpg', '.jpeg'))]



for image_file in image_files:
    # 读取图像
    render_image_path = os.path.join(render_folder, image_file)
    gt_image_path = os.path.join(gt_folder, image_file)
    # mask_file_path = os.path.join(mask_folder, image_file.replace('.png', '.json').replace('.jpg', '.json').replace('.jpeg', '.json'))
    base_name = os.path.splitext(image_file)[0]  # 去掉文件扩展名
    mask_file_path = os.path.join(mask_folder, f"{int(base_name):04d}.json")

    render_image = Image.open(render_image_path).convert("RGB")
    gt_image = Image.open(gt_image_path).convert("RGB")
    width, height = render_image.size

    # 转换为张量
    render_tensor = transform(render_image).to("cuda")
    gt_tensor = transform(gt_image).to("cuda")
    
    with open(mask_file_path, 'r') as file:
        json_data = json.load(file)

    # 创建掩码图像
    mask = np.zeros((height, width), dtype=np.uint8)
    img = Image.new('L', (width, height), 0)
    draw = ImageDraw.Draw(img)

    # 遍历 shapes 列表，提取 label 不为 outline 的 points
    for shape in json_data["shapes"]:
        if shape["label"] != "outline":
            polygon_points = [(int(x), int(y)) for x, y in shape["points"]]
            draw.polygon(polygon_points, outline=1, fill=1)

    # 将图像转换为 NumPy 数组
    mask = np.array(img)

    # 将掩码转换为张量
    mask_tensor = torch.tensor(mask, dtype=torch.float32).to("cuda")
    mask_tensor = mask_tensor.unsqueeze(0).expand_as(render_tensor)  # 扩展到与图像相同的通道数

results = []
def calculate_losses(render_tensor, gt_tensor, mask_tensor):
    # 应用掩码
    masked_render_tensor = render_tensor * mask_tensor
    masked_gt_tensor = gt_tensor * mask_tensor

    # 计算 L1 Loss
    l1_loss_per_pixel = l1_loss_fn(masked_render_tensor, masked_gt_tensor)
    # 计算掩码的有效区域
    valid_pixels = mask_tensor.sum()
    # 计算均值 L1 Loss
    l1_loss = l1_loss_per_pixel.sum() / valid_pixels if valid_pixels > 0 else 0.0

    # 计算 SSIM
    # SSIM 需要确保输入张量的值在 [0, 1] 之间
    ssim_value = ssim(masked_render_tensor, masked_gt_tensor)

    # print(f"Image: {image_file}, L1 Loss: {l1_loss.item():.6f}, SSIM: {ssim_value.item():.6f}")

    return l1_loss, ssim_value
    # 存储结果

    
def calculate_avg_loss(results):
    # 计算平均 L1 Loss 和 SSIM
    if results:
        avg_l1_loss = sum(result["l1_loss"] for result in results) / len(results)
        avg_ssim = sum(result["ssim"] for result in results) / len(results)
        print(f"Average L1 Loss: {avg_l1_loss:.6f}, Average SSIM: {avg_ssim:.6f}")

        # 保存结果到文件
        with open("loss_results.txt", "w") as f:
            for result in results:
                f.write(f"Image: {result['image_file']}, L1 Loss: {result['l1_loss']:.6f}, SSIM: {result['ssim']:.6f}\n")
            f.write(f"Average L1 Loss: {avg_l1_loss:.6f}, Average SSIM: {avg_ssim:.6f}\n")
    else:
        print("No results to process.")
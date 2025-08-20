from PIL import Image, ImageDraw
import numpy as np
import torch,os,json

import os

def get_image_filenames(folder_path):
    # 定义常见的图像文件扩展名
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff'}
    
    # 初始化图像文件名列表
    image_filenames = []
    
    # 遍历文件夹中的所有文件
    for filename in os.listdir(folder_path):
        # 获取文件扩展名
        _, ext = os.path.splitext(filename)
        
        # 检查文件扩展名是否在图像扩展名集合中
        if ext.lower() in image_extensions:
            image_filenames.append(filename)
    
    return image_filenames


def segment_with_bg(image_path, mask, output_path):
    # 读取原始图像
    image = Image.open(image_path).convert('RGB')
    image = np.array(image)

    # 确保掩码形状为 (H, W)
    if len(mask.shape) == 3:
        mask = mask[0]

    # 将掩码转换为 PyTorch 张量
    mask = torch.tensor(mask, dtype=torch.bool)

    # 将图像转换为 PyTorch 张量
    image = torch.tensor(image, dtype=torch.uint8)

    # 定义背景颜色
    bg_color = torch.tensor([1, 1, 1], dtype=torch.uint8)

    if mask is not None:
      
        # 将掩码扩展到与图像相同的形状 (H, W, 3)
        mask_expanded = mask.unsqueeze(-1).expand_as(image)

        # 将背景颜色扩展到与图像相同的形状 (H, W, 3)
        bg_expanded = bg_color.view(1, 1, 3).expand_as(image)

        # 使用 torch.where 根据掩码选择像素
        image = torch.where(mask_expanded, image, bg_expanded)

    # 将结果转换回 NumPy 数组并保存为图像
    result_image = Image.fromarray(image.numpy(), mode='RGB')
    result_image.save(output_path)

def create_mask_from_json(json_data, width, height):
    # 创建一个新图像
    img = Image.new('L', (width, height), 0)
    draw = ImageDraw.Draw(img)
    mask = None
    mask_b=None
    # 遍历 shapes 列表，提取 label 不为 outline 的 points
    for shape in json_data["shapes"]:
        if shape["label"] != "outline":
            polygon_points = [(int(x), int(y)) for x, y in shape["points"]]
            draw.polygon(polygon_points, outline=1, fill=1)
        else:
            img_b = Image.new('L', (width, height), 0)
            draw_b = ImageDraw.Draw(img_b)
            polygon_points = [(int(x), int(y)) for x, y in shape["points"]]
            draw_b.polygon(polygon_points, outline=1, fill=1)
            mask_b = np.array(img_b)
    # 将图像转换为 NumPy 数组
    mask = np.array(img)
    return mask, mask_b

folder_path="./gauss_data/milk/data/source/"
images = sorted(get_image_filenames(os.path.join(folder_path,"images")))
for image_name in images:
    
    image_path=os.path.join(folder_path,"images",image_name)
    idx=int(image_name.split('.')[0])
    mask_path=os.path.join(folder_path,'mask',f"{idx:04d}.json")
    with open(mask_path, 'r') as file:
        json_data = json.load(file)
    image = Image.open(image_path)
    width, height = image.size
    mask,_=create_mask_from_json(json_data,width,height)
    segment_with_bg(image_path, mask, os.path.join("/data/robot_coke/rootpath/images/",image_name))
    print(image_name)



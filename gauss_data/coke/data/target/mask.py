import json
import numpy as np
from PIL import Image, ImageDraw

# 读取 JSON 文件
with open('/data/gaussian-splatting/tandt/desk_coke/mask/0000.json', 'r') as file:
    json_data = json.load(file)

# 提取图像尺寸
image_height = json_data["imageHeight"]
image_width = json_data["imageWidth"]

# 创建一个与图像大小相同的二值数组
mask = np.zeros((image_height, image_width), dtype=np.uint8)

# 提取多边形的顶点坐标，并将它们转换为整数
polygon_points = [(int(x), int(y)) for x, y in json_data["shapes"][0]["points"]]

# 使用 PIL 的 ImageDraw 模块填充多边形
img = Image.new('L', (image_width, image_height), 0)
draw = ImageDraw.Draw(img)
draw.polygon(polygon_points, outline=1, fill=1)
mask = np.array(img)

# 将掩码保存为图像文件
output_image_path = '/data/gaussian-splatting/tandt/desk_coke/0000_mask.png'
Image.fromarray(mask * 255).save(output_image_path)

print(f"掩码已保存为 {output_image_path}")
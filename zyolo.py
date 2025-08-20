from ultralytics import YOLO
import cv2
import glob
import os
import json

def predict(chosen_model, img, classes=[], conf=0.5):
    if classes:
        results = chosen_model.predict(img, classes=classes, conf=conf)
    else:
        results = chosen_model.predict(img, conf=conf)

    return results

def predict_and_detect(chosen_model, img, classes=[], conf=0.5, rectangle_thickness=2, text_thickness=1):
    results = predict(chosen_model, img, classes, conf=conf)
    max_area = 0
    max_box = None

    for result in results:
        for box in result.boxes:
            left_top = (int(box.xyxy[0][0]), int(box.xyxy[0][1]))
            right_bottom = (int(box.xyxy[0][2]), int(box.xyxy[0][3]))
            area = (right_bottom[0] - left_top[0]) * (right_bottom[1] - left_top[1])
            if area > max_area:
                max_area = area
                max_box = (left_top, right_bottom)

    if max_box:
        cv2.rectangle(img, max_box[0], max_box[1], (255, 0, 0), rectangle_thickness)
        cv2.putText(img, f"{result.names[int(box.cls[0])]}",
                    (max_box[0][0], max_box[0][1] - 10),
                    cv2.FONT_HERSHEY_PLAIN, 1, (255, 0, 0), text_thickness)

    return img, max_box

model = YOLO("/home/hongq/gaussian-splatting/yolo11s.pt")

# read the image
i = 0
image_folder = '/home/hongq/gaussian-splatting/tandt/table/images'
image_files = sorted(glob.glob(os.path.join(image_folder, '*.png')))  # 可以根据需要调整文件扩展名
output_folder = 'tand/mask'
os.makedirs(output_folder, exist_ok=True)

# 初始化结果列表
results_list = []

for image_path in image_files:
    image = cv2.imread(image_path)
    result_img, max_box = predict_and_detect(model, image, classes=None, conf=0.5)
    
    # 保存带有检测框的图像
    cv2.imwrite(f"{output_folder}/{i}.png", result_img)
    
    # 记录图片序号和最大检测框的坐标
    if max_box:
        result = {
            "image_index": i,
            "left_top": max_box[0],
            "right_bottom": max_box[1]
        }
        results_list.append(result)
    
    cv2.waitKey(0)
    i += 1

# 将结果保存到 JSON 文件中
with open(f"{output_folder}/results.json", "w") as f:
    json.dump(results_list, f, indent=4)
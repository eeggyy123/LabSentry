from ultralytics import YOLO
import os
from dataclasses import dataclass

SAVE_RESULTS = True
base_dir = os.path.dirname(os.path.abspath(__file__))

model_path = "/home/radxa/car_ws/model/yolo11n_3588_rknn_model/" # 注意这里是文件夹，包括 model
test_directory = "/home/radxa/car_ws/model/test_img"


@dataclass
class DetectResult:
    name: str
    xyxy: list
    conf: float

# 获取 test_directory 中的所有图像文件路径
imgs = []
for filename in os.listdir(test_directory):
    if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
        imgs.append(os.path.join(test_directory, filename))

# Load a model
model = YOLO(model_path) 



def pred(image) -> list:
    # 这里的 imgsz = 640 要跟跟模型的输入尺寸一样 (matedata.yaml) ，不然会报错：模型是不是动态输入模型
    # 放弃了动态输入，应该能获取更高的速度。而且 640 的精度应该会更高
    results = model.predict(source=image, stream=True, imgsz=640, conf=0.7, task="detect")  # stream=True to get results as generator

    detections: list = []
    for result in results:
        boxes = result.boxes  # Boxes object for bounding box outputs
        if boxes is None:
            continue

        # 遍历该张图片的每一个检测框
        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i].item())
            detections.append(
                DetectResult(
                    name=result.names[cls_id],
                    xyxy=boxes.xyxy[i].tolist(),  # [x1, y1, x2, y2]
                    conf=float(boxes.conf[i].item()),
                )
            )

        if SAVE_RESULTS:
            result.save(filename="result.jpg")

    return detections



if __name__ == "__main__":
    img = "/home/radxa/car_ws/model/test_img/person.jpg"
    print(f"Processing image: {img}")
    results = pred(img)
    print(f"Number of detections: {len(results)}")
    for r in results:
        print(r)
import time
from numba import jit
import numpy as np
import cv2
from cv2 import dnn
import imutils
import matplotlib.pyplot as plt
import urllib.request
import ssl
from ultralytics import YOLO


def main():
    img = cv2.imread("data/1.png")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, ske = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    fig, axes = plt.subplots(1, 2, figsize=(10, 8), dpi=100)
    axes[0].imshow(imutils.opencv2matplotlib(img))
    axes[1].imshow(imutils.opencv2matplotlib(ske))
    plt.show()


@jit
def do():
    a = 0
    for _ in range(100):
        for i in range(1000000):
            a += i
    print(a)


def test():
    # 读取图像
    img_cv2 = cv2.imread("data/1.png")
    # print("原图像大小: ", img_cv2.shape)

    inWidth = 256
    inHeight = 256

    # 未裁剪版本 (crop=False)
    outBlob1 = cv2.dnn.blobFromImage(
        img_cv2,
        scalefactor=1.0 / 255,
        size=(inWidth, inHeight),
        mean=(0, 0, 0),
        swapRB=False,
        crop=True,
    )
    print("未裁剪输出: ", outBlob1.shape)
    outImg1 = np.transpose(outBlob1[0], (1, 2, 0))

    # 裁剪版本 (crop=True)
    outBlob2 = cv2.dnn.blobFromImage(
        img_cv2,
        1.0 / 255,
        size=(inWidth, inHeight),
        mean=(0, 0, 0),
        swapRB=False,
        crop=True,
    )
    print("裁剪输出: ", outBlob2.shape)
    outImg2 = np.transpose(outBlob2[0], (1, 2, 0))

    # 可视化对比
    plt.figure(figsize=[10, 10])
    plt.subplot(1, 3, 1)
    plt.title("输入图像", fontsize=16)
    plt.imshow(cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB))
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.title("输出图像 - 未裁剪", fontsize=16)
    plt.imshow(cv2.cvtColor(outImg1, cv2.COLOR_BGR2RGB))
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.title("输出图像 - 裁剪", fontsize=16)
    plt.imshow(cv2.cvtColor(outImg2, cv2.COLOR_BGR2RGB))
    plt.axis("off")

    plt.show()


coco_80 = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    4: "airplane",
    5: "bus",
    6: "train",
    7: "truck",
    8: "boat",
    9: "traffic light",
    10: "fire hydrant",
    11: "stop sign",
    12: "parking meter",
    13: "bench",
    14: "bird",
    15: "cat",
    16: "dog",
    17: "horse",
    18: "sheep",
    19: "cow",
    20: "elephant",
    21: "bear",
    22: "zebra",
    23: "giraffe",
    24: "backpack",
    25: "umbrella",
    26: "handbag",
    27: "tie",
    28: "suitcase",
    29: "frisbee",
    30: "skis",
    31: "snowboard",
    32: "sports ball",
    33: "kite",
    34: "baseball bat",
    35: "baseball glove",
    36: "skateboard",
    37: "surfboard",
    38: "tennis racket",
    39: "bottle",
    40: "wine glass",
    41: "cup",
    42: "fork",
    43: "knife",
    44: "spoon",
    45: "bowl",
    46: "banana",
    47: "apple",
    48: "sandwich",
    49: "orange",
    50: "broccoli",
    51: "carrot",
    52: "hot dog",
    53: "pizza",
    54: "donut",
    55: "cake",
    56: "chair",
    57: "couch",
    58: "potted plant",
    59: "bed",
    60: "dining table",
    61: "toilet",
    62: "tv",
    63: "laptop",
    64: "mouse",
    65: "remote",
    66: "keyboard",
    67: "cell phone",
    68: "microwave",
    69: "oven",
    70: "toaster",
    71: "sink",
    72: "refrigerator",
    73: "book",
    74: "clock",
    75: "vase",
    76: "scissors",
    77: "teddy bear",
    78: "hair drier",
    79: "toothbrush",
}

if __name__ == "__main__":
    # # 加载模型
    # model = YOLO("ultralytics/yolov8n.pt")

    # # 训练
    # model.train(
    #     data="./train.yaml",
    #     epochs=100,
    #     batch=16,
    #     device="cpu",
    #     verbose=True,
    #     amp=False,
    # )

    # print("训练完成！")
    # 方法2：逐帧处理（更多控制）
    model = YOLO("ultralytics/yolov8n.pt")
    cap = cv2.VideoCapture("aaa.mp4")
    out = None

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # 检测
        results = model.track(frame, conf=0.5, persist=True)

        print(results)
        print(results[0])
        exit(1)
        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_id = results[0].boxes.id.cpu().numpy()
            classes = results[0].boxes.cls.cpu().numpt()
            confs = results[0].boxes.conf.cpu().numpy()

            annotated_frame = frame.copy()

            for box, track_id.cls, conf in zip():
                pass
        else:
            annotated_frame = frame

        # 显示
        cv2.imshow("Side View Detection", annotated_frame)

        # 按 'q' 退出
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

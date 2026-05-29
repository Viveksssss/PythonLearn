import numpy as np
import cv2

knn = None
def process():
    global knn
    img = cv2.imread('/home/vivek/Pictures/digits.png')
    gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)

    cells = [np.hsplit(row,100) for row in np.vsplit(gray,50)]

    x = np.array(cells)

    train = x[:,:50]
    test = x[:,50:100]

    train = train.reshape(-1,400).astype(np.float32)
    test = test.reshape(-1,400).astype(np.float32)

    k = np.arange(10)

    train_labels = np.repeat(k,250)[:,np.newaxis]  # switch to vector
    test_labels = np.repeat(k,250)[:,np.newaxis]

    knn = cv2.ml.KNearest_create()
    knn.train(train,cv2.ml.ROW_SAMPLE,train_labels)
    res,result,neighbours,dist = knn.findNearest(test,k = 5)

    matched = result == test_labels
    correct = np.sum(matched)
    accuracy = correct*100.0 / result.size



def preprocess_for_knn(frame):
    global knn
    """
        将摄像头画面预处理成 KNN 需要的格式 (1, 400)
        步骤：灰度 -> 二值化 -> resize到20x20 -> 展平
        """
    # 转灰度
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 高斯模糊去噪
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # 自适应二值化（处理光照不均）
    thresh = cv2.adaptiveThreshold(
        blurred, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,  # 黑底白字（与训练数据一致）
        11, 2
    )

    # 或者简单二值化（如果背景干净）
    # _, thresh = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY_INV)

    # 找到数字轮廓
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    predictions = []

    for cnt in contours:
        # 过滤太小的区域（噪声）
        x, y, w, h = cv2.boundingRect(cnt)
        if w < 200 or h < 200:
            continue

        # 提取数字区域
        digit_roi = thresh[y:y + h, x:x + w]

        # 添加边距，保持比例resize到20x20
        # 先扩展到正方形
        size = max(w, h)
        pad_x = (size - w) // 2
        pad_y = (size - h) // 2

        # 创建正方形画布
        square = np.zeros((size, size), dtype=np.uint8)
        square[pad_y:pad_y + h, pad_x:pad_x + w] = digit_roi

        # resize到20x20（与训练数据尺寸一致）
        digit_20x20 = cv2.resize(square, (20, 20), interpolation=cv2.INTER_AREA)

        # 展平成 (1, 400) 并转float32
        digit_flat = digit_20x20.reshape(1, 400).astype(np.float32)

        # KNN预测
        _, result, neighbours, dist = knn.findNearest(digit_flat, k=5)
        predicted_digit = int(result[0][0])

        predictions.append({
            'digit': predicted_digit,
            'rect': (x, y, w, h),
            'confidence': dist[0][0]  # 距离越小越准
        })

    return thresh, predictions

def main():
    cap = cv2.VideoCapture(0)  # 打开摄像头

    if not cap.isOpened():
        print("无法打开摄像头")
        return

    print("按 'q' 退出，按 's' 保存截图")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 镜像显示（更自然）
        # frame = cv2.flip(frame, 1)

        # 预处理并预测
        thresh, predictions = preprocess_for_knn(frame)

        # 在原图上画结果
        display = frame.copy()

        for pred in predictions:
            x, y, w, h = pred['rect']
            digit = pred['digit']
            conf = pred['confidence']

            # 画框
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # 显示数字和置信度（距离）
            label = f"{digit} ({conf:.1f})"
            cv2.putText(display, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # 显示三窗口
        cv2.imshow('Camera', display)
        cv2.imshow('Threshold', thresh)

        # 创建调试视图：显示预处理后的20x20图像
        debug_img = np.zeros((100, 500), dtype=np.uint8)
        for i, pred in enumerate(predictions[:5]):  # 最多显示5个
            # 这里简化显示，实际可以提取预处理后的20x20图像
            pass
        cv2.imshow('Debug', debug_img)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            cv2.imwrite('screenshot.png', frame)
            print("截图已保存")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    process()
    main()
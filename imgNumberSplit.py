import os
import cv2
import numpy as np
from datetime import datetime


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

OUTPUT_DIR = os.path.join(BASE_DIR, "output_digits")
DEBUG_DIR = os.path.join(BASE_DIR, "debug")


def ensure_dirs():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(DEBUG_DIR, exist_ok=True)


def preprocess_image(image_path, save_debug=True):
    """
    整图预处理：
    1. 读取图片
    2. 放大
    3. 灰度化
    4. 二值化
    5. 加白边
    """
    img = cv2.imread(image_path)

    if img is None:
        raise FileNotFoundError(f"图片读取失败：{image_path}")

    # 1. 放大图片
    scale = 4
    resized = cv2.resize(
        img,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_CUBIC
    )

    # 2. 灰度化
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    # 3. 二值化：白底黑字
    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # 4. 加白边，避免边缘数字被裁掉
    binary = cv2.copyMakeBorder(
        binary,
        20,
        20,
        20,
        20,
        cv2.BORDER_CONSTANT,
        value=255
    )

    if save_debug:
        cv2.imwrite(os.path.join(DEBUG_DIR, "debug_1_resized.png"), resized)
        cv2.imwrite(os.path.join(DEBUG_DIR, "debug_2_gray.png"), gray)
        cv2.imwrite(os.path.join(DEBUG_DIR, "debug_3_binary.png"), binary)

    return binary


def normalize_digit_image(digit_img, target_w=60, target_h=90):
    """
    将单个数字放到固定大小的白色画布中。
    这样后续模板匹配或分类模型识别会更稳定。
    """
    inv = 255 - digit_img
    coords = cv2.findNonZero(inv)

    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        digit_img = digit_img[y:y + h, x:x + w]

    h, w = digit_img.shape[:2]

    canvas = np.ones((target_h, target_w), dtype=np.uint8) * 255

    if h == 0 or w == 0:
        return canvas

    scale = min(target_w * 0.8 / w, target_h * 0.8 / h)

    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    resized = cv2.resize(
        digit_img,
        (new_w, new_h),
        interpolation=cv2.INTER_CUBIC
    )

    x_offset = (target_w - new_w) // 2
    y_offset = (target_h - new_h) // 2

    canvas[
        y_offset:y_offset + new_h,
        x_offset:x_offset + new_w
    ] = resized

    return canvas


def segment_digits(binary_img, save_debug=True):
    """
    自动切割数字。
    输入：白底黑字的二值图
    输出：单个数字图片列表
    """

    # 反色：变成黑底白字，方便找轮廓
    inv = 255 - binary_img

    contours, _ = cv2.findContours(
        inv,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    boxes = []

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)

        # 过滤小噪点
        if area < 100:
            continue

        # 过滤太矮的干扰点
        if h < 30:
            continue

        # 过滤太窄的干扰点
        if w < 10:
            continue

        boxes.append((x, y, w, h))

    # 从左到右排序
    boxes = sorted(boxes, key=lambda b: b[0])

    digit_images = []

    for index, (x, y, w, h) in enumerate(boxes):
        pad = 8

        x1 = max(x - pad, 0)
        y1 = max(y - pad, 0)
        x2 = min(x + w + pad, binary_img.shape[1])
        y2 = min(y + h + pad, binary_img.shape[0])

        digit = binary_img[y1:y2, x1:x2]

        # 标准化成统一大小
        digit = normalize_digit_image(digit)

        digit_images.append(digit)

        if save_debug:
            cv2.imwrite(
                os.path.join(DEBUG_DIR, f"debug_digit_{index + 1}.png"),
                digit
            )

    return digit_images


def cut_single_image(image_path):
    """
    自动切割一张图片，并保存每个数字。
    """
    ensure_dirs()

    image_name = os.path.splitext(os.path.basename(image_path))[0]
    time_str = datetime.now().strftime("%Y%m%d_%H%M%S")

    binary_img = preprocess_image(image_path, save_debug=True)

    digit_images = segment_digits(binary_img, save_debug=True)

    print(f"图片：{image_path}")
    print(f"切出的数字数量：{len(digit_images)}")

    saved_paths = []

    for index, digit_img in enumerate(digit_images):
        filename = f"{image_name}_{time_str}_digit_{index + 1}.png"
        save_path = os.path.join(OUTPUT_DIR, filename)

        cv2.imwrite(save_path, digit_img)

        saved_paths.append(save_path)

        print(f"第 {index + 1} 个数字已保存：{save_path}")

    return saved_paths


def main():
    image_path = os.path.join(BASE_DIR, "number7.png")

    cut_single_image(image_path)


if __name__ == "__main__":
    main()
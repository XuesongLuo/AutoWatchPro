import os
import cv2
import numpy as np
import shutil
from datetime import datetime


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TEMPLATE_DIR = os.path.join(BASE_DIR, "templates")
CANDIDATE_DIR = os.path.join(BASE_DIR, "candidates")


def ensure_dirs():
    """
    自动创建 templates/0-9 和 candidates 文件夹
    """
    os.makedirs(CANDIDATE_DIR, exist_ok=True)

    for i in range(10):
        os.makedirs(os.path.join(TEMPLATE_DIR, str(i)), exist_ok=True)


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

    scale = 4
    img = cv2.resize(
        img,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_CUBIC
    )

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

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
        cv2.imwrite(os.path.join(BASE_DIR, "debug_1_resized.png"), img)
        cv2.imwrite(os.path.join(BASE_DIR, "debug_2_gray.png"), gray)
        cv2.imwrite(os.path.join(BASE_DIR, "debug_3_binary.png"), binary)

    return binary


def normalize_digit_image(digit_img, target_w=60, target_h=90):
    """
    将单个数字标准化到固定白色画布中间。
    模板和待识别数字都要经过同样处理，才能公平匹配。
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
    把整张数字图片切割成单个数字图片。
    binary_img: 白底黑字
    """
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

        if h < 30:
            continue

        if w < 10:
            continue

        boxes.append((x, y, w, h))

    boxes = sorted(boxes, key=lambda b: b[0])

    digit_images = []

    for index, (x, y, w, h) in enumerate(boxes):
        pad = 8

        x1 = max(x - pad, 0)
        y1 = max(y - pad, 0)
        x2 = min(x + w + pad, binary_img.shape[1])
        y2 = min(y + h + pad, binary_img.shape[0])

        digit = binary_img[y1:y2, x1:x2]

        # 标准化
        digit = normalize_digit_image(digit)

        digit_images.append(digit)

        if save_debug:
            cv2.imwrite(
                os.path.join(BASE_DIR, f"debug_digit_{index + 1}.png"),
                digit
            )

    print(f"切出的数字数量：{len(digit_images)}")

    return digit_images


def load_templates():
    """
    加载 templates/0-9 里面的模板。
    支持每个数字放多张模板。
    """
    templates = {}

    for digit in range(10):
        digit_str = str(digit)
        digit_dir = os.path.join(TEMPLATE_DIR, digit_str)

        if not os.path.isdir(digit_dir):
            continue

        templates[digit_str] = []

        for filename in os.listdir(digit_dir):
            if not filename.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                continue

            path = os.path.join(digit_dir, filename)

            template = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

            if template is None:
                continue

            _, template_binary = cv2.threshold(
                template,
                0,
                255,
                cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )

            template_binary = normalize_digit_image(template_binary)

            templates[digit_str].append({
                "image": template_binary,
                "path": path
            })

    return templates


def recognize_digit_by_template(digit_img, templates):
    """
    单个数字模板匹配。
    返回：识别数字、最高相似度、匹配到的模板路径
    """
    best_digit = ""
    best_score = -1
    best_template_path = ""

    for digit, template_list in templates.items():
        for template_info in template_list:
            template_img = template_info["image"]

            result = cv2.matchTemplate(
                digit_img,
                template_img,
                cv2.TM_CCOEFF_NORMED
            )

            score = float(result[0][0])

            if score > best_score:
                best_score = score
                best_digit = digit
                best_template_path = template_info["path"]

    return best_digit, best_score, best_template_path


def save_candidates(digit_images):
    """
    把本次切出来的数字保存到 candidates 文件夹。
    用于后续人工归类成模板。
    """
    time_str = datetime.now().strftime("%Y%m%d_%H%M%S")

    saved_paths = []

    for index, digit_img in enumerate(digit_images):
        filename = f"{time_str}_digit_{index + 1}.png"
        path = os.path.join(CANDIDATE_DIR, filename)

        cv2.imwrite(path, digit_img)
        saved_paths.append(path)

    return saved_paths


def recognize_number(image_path, threshold=0.65):
    """
    整体识别流程：
    1. 预处理
    2. 分割数字
    3. 保存候选数字图片
    4. 模板匹配
    """
    ensure_dirs()

    templates = load_templates()

    binary_img = preprocess_image(image_path)

    digit_images = segment_digits(binary_img)

    candidate_paths = save_candidates(digit_images)

    print("本次切割候选图片已保存：")
    for path in candidate_paths:
        print(path)

    if not templates or all(len(v) == 0 for v in templates.values()):
        print("当前 templates 中还没有可用模板。")
        print("请先把 candidates 中的数字图片人工归类到 templates/0-9 文件夹。")
        return ""

    result = ""

    for index, digit_img in enumerate(digit_images):
        digit, score, template_path = recognize_digit_by_template(
            digit_img,
            templates
        )

        if score < threshold:
            print(
                f"第 {index + 1} 个数字匹配不确定："
                f"候选结果={digit}，相似度={score:.4f}"
            )
            print(f"候选图片：{candidate_paths[index]}")
            print("建议人工确认后加入 templates 对应数字文件夹。")
            result += "?"
        else:
            print(
                f"第 {index + 1} 个数字：{digit}，"
                f"相似度：{score:.4f}，"
                f"匹配模板：{template_path}"
            )
            result += digit

    return result


def main():
    image_path = os.path.join(BASE_DIR, "number2.png")

    result = recognize_number(image_path, threshold=0.65)

    print("最终识别结果：", result)


if __name__ == "__main__":
    main()
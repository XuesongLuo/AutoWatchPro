import pyautogui
import time
import webbrowser


LOGIN_URL = "https://你的登录页面"
RESOURCE_URL = "https://你的资源页面"

USERNAME = "你的账号"
PASSWORD = "你的密码"


def click_image(image_path, timeout=15, confidence=0.8):
    """
    在屏幕中查找指定图片，并点击图片中心位置
    image_path: 模板图片路径
    timeout: 最长等待时间
    confidence: 匹配相似度，0.8 表示 80%
    """
    start_time = time.time()

    while time.time() - start_time < timeout:
        location = pyautogui.locateCenterOnScreen(
            image_path,
            confidence=confidence
        )

        if location:
            pyautogui.click(location.x, location.y)
            return True

        time.sleep(0.5)

    print(f"未找到图片：{image_path}")
    return False


def main():
    # 打开登录页
    webbrowser.open(LOGIN_URL)
    time.sleep(5)

    # 点击账号输入框
    if click_image("images/username_box.png"):
        pyautogui.hotkey("ctrl", "a")
        pyautogui.write(USERNAME, interval=0.02)

    time.sleep(0.5)

    # 点击密码输入框
    if click_image("images/password_box.png"):
        pyautogui.hotkey("ctrl", "a")
        pyautogui.write(PASSWORD, interval=0.02)

    time.sleep(0.5)

    # 点击登录按钮
    click_image("images/login_button.png")

    # 等待登录完成
    time.sleep(5)

    # 打开资源页面
    webbrowser.open(RESOURCE_URL)

    print("已完成登录并打开资源页面。")


if __name__ == "__main__":
    main()
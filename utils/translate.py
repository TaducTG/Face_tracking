from PIL import Image, ImageDraw, ImageFont
import cv2
import numpy as np
def draw_vietnamese_text(image, text, position, font_path="arial.ttf", font_size=20, color=(0, 255, 0)):
    # Chuyển từ OpenCV (BGR) sang PIL (RGB)
    image_pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image_pil)
    
    # Load font tiếng Việt
    try:
        font = ImageFont.truetype(font_path, font_size)
    except:
        font = ImageFont.load_default() # Font mặc định nếu không tìm thấy file arial.ttf
        
    # Vẽ chữ
    draw.text(position, text, font=font, fill=color)
    
    # Chuyển ngược lại OpenCV (RGB sang BGR)
    return cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)
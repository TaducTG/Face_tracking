import cv2
import numpy as np

def align_face(image, left_eye, right_eye, output_size=(112, 112)):
    left_eye = np.asarray(left_eye, dtype=np.float32)
    right_eye = np.asarray(right_eye, dtype=np.float32)

    # Chuẩn hóa thứ tự mắt để tránh xoay sai 180 độ khi keypoint bị đảo trái/phải.
    if left_eye[0] > right_eye[0]:
        left_eye, right_eye = right_eye, left_eye

    dy = right_eye[1] - left_eye[1]
    dx = right_eye[0] - left_eye[0]
    actual_dist = np.sqrt(dx * dx + dy * dy)

    if actual_dist < 1e-6:
        return cv2.resize(image, output_size)

    # Xoay ngược chiều góc nghiêng để hai mắt nằm ngang.
    angle = -np.degrees(np.arctan2(dy, dx))

    out_w, out_h = output_size
    desired_left_eye = (0.35, 0.32)
    desired_right_eye_x = 1.0 - desired_left_eye[0]
    desired_dist = (desired_right_eye_x - desired_left_eye[0]) * out_w

    # Zoom out nhẹ để giữ đủ trán/cằm.
    scale = (desired_dist / actual_dist) * 0.92

    eyes_center = (
        float((left_eye[0] + right_eye[0]) * 0.5),
        float((left_eye[1] + right_eye[1]) * 0.5),
    )

    M = cv2.getRotationMatrix2D(eyes_center, angle, scale)
    t_x = out_w * 0.5
    t_y = out_h * desired_left_eye[1]
    M[0, 2] += (t_x - eyes_center[0])
    M[1, 2] += (t_y - eyes_center[1])

    return cv2.warpAffine(
        image,
        M,
        (out_w, out_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
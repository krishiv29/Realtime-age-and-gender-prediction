import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import time

MODEL_PATH = "mobilenet_age_gender_model.keras"
IMG_SIZE = (128, 128)

# ---------- SMOOTHING CONFIG ----------
AGE_EMA_ALPHA = 0.15        # lower = smoother age
CONF_EMA_ALPHA = 0.25       # confidence smoothing
MAX_AGE_STEP = 2            # max age change per frame
AGE_MIN, AGE_MAX = 0, 120
# -------------------------------------


def preprocess_face(bgr_face):
    face = cv2.resize(bgr_face, IMG_SIZE)
    face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    face_rgb = preprocess_input(face_rgb.astype("float32"))
    return face_rgb


def clamp_age(a):
    return max(AGE_MIN, min(AGE_MAX, a))


# ✅ AGE BIAS CORRECTION (unchanged)
def correct_age(age):
    if age >= 50:
        return age + (age - 40) * 0.35
    return age


def main():
    model = load_model(MODEL_PATH, compile=False)
    print("[INFO] Loaded model:", MODEL_PATH)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Webcam not accessible")
        return

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    print("[INFO] Webcam started. Press 'q' to quit.")

    prev_time = time.time()

    smoothed_age = None
    smoothed_conf = None   # ✅ confidence smoothing

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(gray, 1.1, 5)

        for (x, y, w, h) in faces:
            face_img = frame[y:y + h, x:x + w]
            if face_img.size == 0:
                continue

            face_pre = preprocess_face(face_img)
            face_pre = np.expand_dims(face_pre, axis=0)

            pred = model.predict(face_pre, verbose=0)

            # ---------- GENDER + CONFIDENCE ----------
            gender_probs = pred[0][0]
            gender_idx = np.argmax(gender_probs)
            gender_label = "Male" if gender_idx == 0 else "Female"

            conf_raw = gender_probs[gender_idx] * 100.0

            if smoothed_conf is None:
                smoothed_conf = conf_raw
            else:
                smoothed_conf = (
                    (1 - CONF_EMA_ALPHA) * smoothed_conf
                    + CONF_EMA_ALPHA * conf_raw
                )

            final_conf = smoothed_conf

            # ---------- AGE PIPELINE ----------
            age_raw = float(pred[1][0][0])
            age_raw = clamp_age(age_raw)
            age_raw = correct_age(age_raw)
            age_raw = clamp_age(age_raw)

            if smoothed_age is None:
                smoothed_age = age_raw
            else:
                # limit sudden jumps
                diff = age_raw - smoothed_age
                if abs(diff) > MAX_AGE_STEP:
                    age_raw = smoothed_age + np.sign(diff) * MAX_AGE_STEP

                # EMA smoothing
                smoothed_age = (
                    (1 - AGE_EMA_ALPHA) * smoothed_age
                    + AGE_EMA_ALPHA * age_raw
                )

            final_age = int(round(smoothed_age))

            # ---------- DISPLAY ----------
            label = f"{gender_label} ( {final_conf:.1f}% ) Age: {final_age}"

            cv2.putText(
                frame, label,
                (x, y - 10 if y - 10 > 10 else y + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 0),
                2
            )

            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

        # ---------- FPS ----------
        now = time.time()
        fps = 1.0 / (now - prev_time) if (now - prev_time) > 0 else 0
        prev_time = now

        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

        cv2.imshow("Age & Gender Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

# source .venv/bin/activate
# python realtime_predict.py
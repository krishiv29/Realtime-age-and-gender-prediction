import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import random
import time

# ================= CONFIG =================
MODEL_PATH = "mobilenet_age_gender_model.keras"
CASCADE_PATH = "haarcascade_frontalface_default.xml"
IMG_SIZE = (128, 128)

MAX_IMAGES = 5
TTA_PER_IMAGE = 4          # 5 × 4 = 20 total runs (sweet spot)
SLEEP_PER_RUN = 0.12
AGE_MIN, AGE_MAX = 0, 120
# ==========================================


@st.cache_resource
def load_resources():
    model = load_model(MODEL_PATH, compile=False)
    cascade = cv2.CascadeClassifier(CASCADE_PATH)
    return model, cascade


def clamp_age(a):
    return max(AGE_MIN, min(AGE_MAX, a))


def correct_age(age):
    if age < 45:
        return age
    elif age < 60:
        return age + (age - 40) * 0.6
    else:
        return age + (age - 45) * 1.2


def preprocess_face_tta(face):
    face = cv2.resize(face, IMG_SIZE)

    angle = random.uniform(-4, 4)
    h, w = face.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    face = cv2.warpAffine(face, M, (w, h), borderMode=cv2.BORDER_REFLECT)

    alpha = random.uniform(0.9, 1.1)
    face = np.clip(face * alpha, 0, 255).astype(np.uint8)

    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    face = preprocess_input(face.astype("float32"))
    return np.expand_dims(face, axis=0)


# ================= PAGE =================
st.set_page_config(page_title="Age & Gender Classification", layout="centered")
st.title("Age & Gender Classification")
st.caption("Using Test-Time Augmentation (TTA)")

model, face_cascade = load_resources()

# ================= SESSION STATE =================
if "images" not in st.session_state:
    st.session_state.images = []

if "result" not in st.session_state:
    st.session_state.result = {"gender": "—", "confidence": "—", "age": "—"}


# ================= CAPTURE =================
st.subheader("Capture Images")
st.caption("Capture up to 5 images for better accuracy.")

if len(st.session_state.images) < MAX_IMAGES:
    capture_label = (
        "Capture again"
        if len(st.session_state.images) > 0
        else "Capture image"
    )

    img = st.camera_input(
        capture_label,
        key=f"camera_{len(st.session_state.images)}"
    )

    if img is not None:
        arr = np.frombuffer(img.getvalue(), np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        st.session_state.images.append(frame)

st.info(f"Captured images: {len(st.session_state.images)} / {MAX_IMAGES}")


# ================= ANALYSE =================
# ✅ Analyse button appears when at least 2 images are captured
if len(st.session_state.images) >= 2:
    if st.button("🧠 Analyse"):
        age_preds, conf_preds = [], []
        progress = st.progress(0)
        total_runs = len(st.session_state.images) * TTA_PER_IMAGE
        done = 0

        for frame in st.session_state.images:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 5)

            for (x, y, w, h) in faces[:1]:
                face = frame[y:y+h, x:x+w]

                for _ in range(TTA_PER_IMAGE):
                    face_pre = preprocess_face_tta(face)
                    pred = model.predict(face_pre, verbose=0)

                    probs = pred[0][0]
                    idx = np.argmax(probs)
                    conf_preds.append(probs[idx] * 100)

                    age = float(pred[1][0][0])
                    age = clamp_age(correct_age(age))
                    age_preds.append(age)

                    done += 1
                    progress.progress(done / total_runs)
                    time.sleep(SLEEP_PER_RUN)

        final_age = int(round(np.mean(age_preds)))
        final_conf = np.mean(conf_preds)
        gender = "Male" if idx == 0 else "Female"

        st.session_state.result = {
            "gender": gender,
            "confidence": f"{final_conf:.1f}%",
            "age": str(final_age)
        }


# ================= OUTPUT =================
st.subheader("Final Prediction (Aggregated)")

c1, c2, c3 = st.columns(3)
c1.metric("Gender", st.session_state.result["gender"])
c2.metric("Confidence", st.session_state.result["confidence"])
c3.metric("Age", st.session_state.result["age"])


# ================= RESET =================
if st.button("🔄 Reset Session"):
    st.session_state.images = []
    st.session_state.result = {"gender": "—", "confidence": "—", "age": "—"}

# source .venv/bin/activate we use 3.10.19(.venv)
# streamlit run app.py
import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image

st.set_page_config(page_title="SchoolFlow | Мониторинг", layout="centered")
st.title("Мониторинг плотности")
st.write("Загрузите фото или сделайте снимок, чтобы система определила людей.")

@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

model = load_model()

option = st.radio("Выберите способ:", ("Загрузить фото", "Сделать снимок"))

img_file = None
if option == "Загрузить фото":
    img_file = st.file_uploader("Выберите картинку", type=["jpg", "jpeg", "png"])
else:
    img_file = st.camera_input("Сделайте снимок (разрешите доступ к камере)")

if img_file is not None:
    image = Image.open(img_file)
    img_array = np.array(image)
    results = model(img_array, classes=[0], conf=0.4)
    annotated_img = results[0].plot()
    count = len(results[0].boxes)
    st.image(annotated_img, caption="Результат детекции", use_column_width=True)

    st.success(f"**Найдено человек: {count}**")
    MAX_CAPACITY = 15
    density = (count / MAX_CAPACITY) * 100
    if density > 100: density = 100

    if density < 50:
        st.info(f"Статус: Норма (Плотность: {int(density)}%)")
    elif density < 80:
        st.warning(f"Статус: Средняя загруженность (Плотность: {int(density)}%)")
    else:
        st.error(f"Статус: Перегрузка! (Плотность: {int(density)}%)")
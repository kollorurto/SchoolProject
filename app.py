import streamlit as st
from ultralytics import YOLO
import numpy as np
from PIL import Image

st.set_page_config(
page_title="SchoolFlow | Мониторинг",
layout="centered"
)

st.title("🏫 SchoolFlow — Мониторинг плотности")
st.write("Загрузите фотографию или сделайте снимок.")

MAX_CAPACITY = 15

@st.cache_resource
def load_model():
return YOLO("yolov8n.pt")

try:
model = load_model()
except Exception as e:
st.error(f"Ошибка загрузки модели: {e}")
st.stop()

option = st.radio(
"Выберите способ:",
("Загрузить фото", "Сделать снимок")
)

if option == "Загрузить фото":
img_file = st.file_uploader(
"Выберите изображение",
type=["jpg", "jpeg", "png"]
)
else:
img_file = st.camera_input("Сделайте снимок")

if img_file is not None:
try:
image = Image.open(img_file).convert("RGB")
img_array = np.array(image)

with st.spinner("Анализируем изображение..."):
results = model(
img_array,
classes=[0],
conf=0.4
)

annotated_img = results[0].plot()
count = len(results[0].boxes)

st.image(
annotated_img,
caption="Результат детекции",
use_container_width=True
)

st.success(f"Найдено человек: {count}")

density = min(
(count / MAX_CAPACITY) * 100,
100
)

st.metric("Плотность", f"{density:.0f}%")

if density < 50:
st.info("🟢 Норма")
elif density < 80:
st.warning("🟡 Средняя загруженность")
else:
st.error("🔴 Перегрузка!")

except Exception as e:
st.error(f"Ошибка обработки изображения: {e}")

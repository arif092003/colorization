import streamlit as st
import numpy as np
import cv2
from PIL import Image

# === Load Model ===
PROTO = "colorization_deploy_v2.prototxt"
MODEL = "colorization_release_v2.caffemodel"
POINTS = "pts_in_hull.npy"

net = cv2.dnn.readNetFromCaffe(PROTO, MODEL)
pts = np.load(POINTS)

class8 = net.getLayerId("class8_ab")
conv8 = net.getLayerId("conv8_313_rh")

pts = pts.transpose().reshape(2, 313, 1, 1)
net.getLayer(class8).blobs = [pts.astype("float32")]
net.getLayer(conv8).blobs = [np.full([1, 313], 2.606, dtype="float32")]

# === Aplikasi Streamlit ===
st.title("🎨 Warnai Foto Kamu")
st.markdown("Unggah gambar hitam putih untuk diwarnai menggunakan AI.")

uploaded_file = st.file_uploader("", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Memuat gambar
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    loaded_image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    img_rgb = cv2.cvtColor(loaded_image, cv2.COLOR_BGR2RGB)

    # Container untuk dua kolom
    with st.container():
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Gambar Asli**")
            st.image(img_rgb, use_container_width=True)
       
            # Proses pewarnaan
            scaled = loaded_image.astype("float32") / 255.0
            lab = cv2.cvtColor(scaled, cv2.COLOR_BGR2LAB)
            resized = cv2.resize(lab, (224, 224))
            L = cv2.split(resized)[0]
            L -= 50

            net.setInput(cv2.dnn.blobFromImage(L))
            ab = net.forward()[0, :, :, :].transpose((1, 2, 0))
            ab = cv2.resize(ab, (loaded_image.shape[1], loaded_image.shape[0]))

            L_full = cv2.split(lab)[0]
            colorized = np.concatenate((L_full[:, :, np.newaxis], ab), axis=2)

            colorized = cv2.cvtColor(colorized, cv2.COLOR_LAB2RGB)
            colorized = np.clip(colorized, 0, 1)
            colorized_image = (colorized * 255).astype("uint8")

            with col2:
                st.markdown("**Gambar Berwarna**")
                st.image(colorized_image, use_container_width=True)

            # Tombol download
            st.download_button(
                label="💾 Unduh Gambar Berwarna",
                data=cv2.imencode('.jpg', cv2.cvtColor(colorized_image, cv2.COLOR_RGB2BGR))[1].tobytes(),
                file_name="gambar_berwarna.jpg",
                mime="image/jpeg"
            )
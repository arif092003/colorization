# 🎨 Pewarnaan Foto Otomatis

Aplikasi ini memungkinkan kamu **mengubah foto hitam-putih menjadi berwarna** secara otomatis menggunakan **Python** dan model deep learning.

Project ini menggunakan:
- **Streamlit** → Untuk antarmuka web interaktif  
- **OpenCV (cv2)** → Untuk pemrosesan gambar  
- **NumPy** → Untuk manipulasi data gambar  
- **Pillow (PIL)** → Untuk menyimpan dan menampilkan gambar  

---

## 📂 File Project

- `app.py` → File utama aplikasi Streamlit  
- `colorization_deploy_v2.prototxt` → Arsitektur model  
- `colorization_release_v2.caffemodel` → Bobot model pre-trained  
- `pts_in_hull.npy` → Data warna untuk model  

---

## ⚡ Cara Menjalankan

1. Download model pre-trained:  
colorization_release_v2.caffemodel: https://www.dropbox.com/scl/fi/d8zffur3wmd4wet58dp9x/colorization_release_v2.caffemodel?rlkey=iippu6vtsrox3pxkeohcuh4oy&dl=0

2. Install dependencies:  

```bash
pip install streamlit opencv-python pillow numpy

import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import time

# Sayfa ayarları (Mobil uyumlu görünüm)
st.set_page_config(page_title="Enstrüman Tanıyıcı", page_icon="🎸", layout="centered")

st.title("🎵 Müzik Enstrümanı Tanıyıcı")
st.write("Kamerayla bir enstrüman fotoğrafı çekin veya galeriden seçin; yapay zeka modelimiz anında tahmin etsin.")

# Modeli ve sınıf isimlerini bir kez yükle (uygulamayı hızlandırır)
@st.cache_resource
def model_yukle():
    model = tf.keras.models.load_model("enstruman_modeli.keras")
    with open("siniflar.txt", "r") as f:
        siniflar = [satir.strip() for satir in f.readlines()]
    return model, siniflar

model, siniflar = model_yukle()

# Türkçe karşılıklar (arayüz şık dursun diye)
tr_sozluk = {
    "accordion": "Akordeon",
    "banjo": "Banjo",
    "drum": "Davul / Bateri",
    "flute": "Flüt",
    "guitar": "Gitar",
    "harmonica": "Mızıka",
    "saxophone": "Saksafon",
    "sitar": "Sitar",
    "tabla": "Tabla",
    "violin": "Keman"
}

# Kullanıcıdan görüntü alma seçenekleri
secenek = st.radio("Görüntü kaynağı seçin:", ("📷 Kameradan Çek", "🖼️ Galeriden Yükle"), horizontal=True)

resim_dosyasi = None
if secenek == "📷 Kameradan Çek":
    resim_dosyasi = st.camera_input("Enstrümanı kameraya gösterin")
else:
    resim_dosyasi = st.file_uploader("Bir fotoğraf seçin", type=["jpg", "jpeg", "png"])

if resim_dosyasi is not None:
    try:
        image = Image.open(resim_dosyasi).convert("RGB")
        st.image(image, caption="Seçilen Görüntü", use_container_width=True)

        # Ön işleme (eğitimdeki gibi 224x224)
        img_resized = image.resize((224, 224))
        img_array = np.array(img_resized, dtype=np.float32)
        img_array = np.expand_dims(img_array, axis=0)

        # Tahmin ve süre ölçümü (Rubrik Soru 4: tahmin süresi/FPS şartı)
        baslangic = time.time()
        tahminler = model.predict(img_array, verbose=0)[0]
        gecen_sure_ms = (time.time() - baslangic) * 1000

        en_yuksek_idx = np.argmax(tahminler)
        sinif_en = siniflar[en_yuksek_idx]
        sinif_tr = tr_sozluk.get(sinif_en, sinif_en)
        guven = float(tahminler[en_yuksek_idx]) * 100

        # Sonucu ekrana bas
        st.success(f"### Tahmin: **{sinif_tr}** ({sinif_en})")
        st.metric(label="Güven Oranı", value=f"%{guven:.2f}")
        st.caption(f"⏱️ Çıkarım (tahmin) süresi: **{gecen_sure_ms:.1f} ms**")

        # En yüksek 3 olasılığı bar grafiği ile göster
        st.subheader("En Olası 3 Sınıf")
        en_iyi_3 = np.argsort(tahminler)[::-1][:3]
        for idx in en_iyi_3:
            ad = tr_sozluk.get(siniflar[idx], siniflar[idx])
            oran = float(tahminler[idx])
            st.write(f"**{ad}:** %{oran*100:.1f}")
            st.progress(oran)

    except Exception as e:
        st.error(f"Görüntü işlenirken bir hata oluştu: {e}")

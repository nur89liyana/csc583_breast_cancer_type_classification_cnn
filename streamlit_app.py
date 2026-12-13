import json
import os
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(
    page_title="CSC583 Breast Cancer Histopathology Classifier",
    layout="wide",
)

CLINICAL_INFO = {
    "ductal_carcinoma": (
        "Malignant",
        "Invasive breast carcinoma arising from milk ducts; requires urgent pathologist verification and oncologic staging.",
    ),
    "lobular_carcinoma": (
        "Malignant",
        "Invasive carcinoma originating in breast lobules; often infiltrative in subtle linear patterns on histopathology.",
    ),
    "mucinous_carcinoma": (
        "Malignant",
        "Rare invasive carcinoma characterized by clusters of tumor cells suspended in extracellular mucin pools.",
    ),
    "fibroadenoma": (
        "Benign",
        "Common non-cancerous fibroepithelial breast lesion with well-circumscribed stromal and glandular proliferation.",
    ),
    "tubular_adenoma": (
        "Benign",
        "Rare benign breast tumor composed of tightly packed, uniform benign epithelial tubules with sparse stroma.",
    ),
}

SAMPLE_TAGS = {
    "_DC-": "Ductal Carcinoma (Malignant)",
    "_LC-": "Lobular Carcinoma (Malignant)",
    "_MC-": "Mucinous Carcinoma (Malignant)",
    "_F-": "Fibroadenoma (Benign)",
    "_TA-": "Tubular Adenoma (Benign)",
}


def format_label(raw_name: str) -> str:
    return raw_name.replace("_", " ").title()


def friendly_sample_name(filename: str) -> str:
    for code, label in SAMPLE_TAGS.items():
        if code in filename:
            return f"{label} — {filename}"
    return filename


@st.cache_resource
def load_model_and_classes():
    model = tf.keras.models.load_model("tuned_mobilenetv2_cnn.keras", compile=False)
    with open("class_names.json", "r") as f:
        class_names = json.load(f)
    return model, class_names


st.title("Breast Cancer Histopathology CNN Classifier")
st.markdown(
    "Upload a **200X breast tissue biopsy slide** (or choose an unseen BreaKHis test sample) "
    "to classify it across 5 benign and malignant subtypes using our fine-tuned **MobileNetV2** model."
)

model, class_names = load_model_and_classes()
sample_files = sorted(f for f in os.listdir(".") if f.lower().endswith(".png"))

col1, col2 = st.columns(2, gap="large")

with col1:
    uploaded = st.file_uploader(
        "Upload Histopathology Slide (PNG/JPG)",
        type=["png", "jpg", "jpeg"],
    )

    selected_sample = None
    if sample_files:
        choice = st.selectbox(
            "Or select an unseen BreaKHis test sample:",
            options=["-- None --"] + sample_files,
            format_func=lambda x: x if x == "-- None --" else friendly_sample_name(x),
        )
        if choice != "-- None --":
            selected_sample = choice

    img = None
    if uploaded is not None:
        img = Image.open(uploaded)
    elif selected_sample is not None:
        img = Image.open(selected_sample)

    if img is not None:
        st.image(img, caption="Input Histopathology Slide", use_container_width=True)

with col2:
    if img is None:
        st.info("Upload an image or select a sample slide on the left, then click **Classify Slide**.")
    else:
        if st.button("Classify Slide", type="primary", use_container_width=True):
            with st.spinner("Running MobileNetV2 inference..."):
                img_rgb = img.convert("RGB").resize((128, 128))
                img_batch = np.expand_dims(np.array(img_rgb, dtype=np.float32), axis=0)
                probs = model.predict(img_batch, verbose=0)[0]

            top_idx = int(np.argmax(probs))
            top_class = class_names[top_idx]
            top_conf = float(probs[top_idx]) * 100.0
            category, note = CLINICAL_INFO[top_class]
            badge = "🔴 MALIGNANT" if category == "Malignant" else "🟢 BENIGN"

            st.subheader(f"{badge} — {format_label(top_class)}")
            st.markdown(f"**Confidence:** `{top_conf:.2f}%`")
            st.markdown(f"**Histopathology Context:** {note}")
            st.caption(
                "Disclaimer: Academic CSC583 CNN prototype (Test Accuracy: 62.67% on 75 unseen "
                "BreaKHis 200X slides). Not intended for clinical diagnosis."
            )

            st.divider()
            st.markdown("**Class Confidence Scores**")
            ranked = sorted(
                [(class_names[i], float(probs[i])) for i in range(len(class_names))],
                key=lambda x: x[1],
                reverse=True,
            )
            for cls_name, prob in ranked:
                cls_cat = CLINICAL_INFO[cls_name][0]
                st.write(f"{format_label(cls_name)} ({cls_cat}) — **{prob * 100:.1f}%**")
                st.progress(min(max(prob, 0.0), 1.0))

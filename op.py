import streamlit as st
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from sklearn.metrics import roc_curve, auc, confusion_matrix, matthews_corrcoef
import matplotlib.pyplot as plt
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as PDFImage
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
import os

# ================= LOAD MODEL =================
model = tf.keras.models.load_model("oral_cancer_model.h5")

st.title("Oral Cancer Detection Web App")

# ================= IMAGE UPLOAD =================
uploaded_file = st.file_uploader("Upload Oral Image", type=["jpg", "jpeg", "png"])

prediction = confidence = label = None
figures = []

if uploaded_file:
    st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)

    img = load_img(uploaded_file, target_size=(224, 224))
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0

    prediction = model.predict(img_array)[0][0]
    label = "Oral Cancer" if prediction >= 0.5 else "Normal"
    confidence = prediction * 100 if prediction >= 0.5 else (1 - prediction) * 100

    st.subheader("Prediction Result")
    st.write(f"**Prediction:** {label}")
    st.write(f"**Confidence:** {confidence:.2f}%")

    # ================= CONFIDENCE GRAPH =================
    st.subheader("Confidence Graph")
    plt.figure(figsize=(6, 4))
    plt.bar(["Normal", "Oral Cancer"], [1 - prediction, prediction])
    plt.ylim(0, 1)
    plt.ylabel("Confidence")
    plt.title("Confidence Score")
    st.pyplot(plt)
    figures.append(plt.gcf())
    plt.clf()

# ================= TEST DATA UPLOAD =================
st.subheader("Upload Test Data for Performance Evaluation")

x_test_file = st.file_uploader("Upload X_test.npy", type=["npy"])
y_test_file = st.file_uploader("Upload y_test.npy", type=["npy"])

if x_test_file and y_test_file:
    X_test = np.load(x_test_file)
    y_test = np.load(y_test_file)

    y_pred_prob = model.predict(X_test).ravel()
    thresholds = np.linspace(0, 1, 100)

    # ================= ROC CURVE =================
    st.subheader("ROC Curve")
    fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6, 4))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    st.pyplot(plt)
    figures.append(plt.gcf())
    plt.clf()

    # ================= MCC CURVE =================
    st.subheader("MCC Curve")
    mcc_scores = [
        matthews_corrcoef(y_test, (y_pred_prob >= t).astype(int))
        for t in thresholds
    ]

    plt.figure(figsize=(6, 4))
    plt.plot(thresholds, mcc_scores)
    plt.xlabel("Threshold")
    plt.ylabel("MCC")
    plt.title("MCC vs Threshold")
    st.pyplot(plt)
    figures.append(plt.gcf())
    plt.clf()

    # ================= SENSITIVITY & SPECIFICITY =================
    st.subheader("Sensitivity & Specificity Curve")
    sens, spec = [], []

    for t in thresholds:
        y_cls = (y_pred_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, y_cls).ravel()
        sens.append(tp / (tp + fn))
        spec.append(tn / (tn + fp))

    plt.figure(figsize=(6, 4))
    plt.plot(thresholds, sens, label="Sensitivity")
    plt.plot(thresholds, spec, label="Specificity")
    plt.xlabel("Threshold")
    plt.ylabel("Score")
    plt.title("Sensitivity & Specificity")
    plt.legend()
    st.pyplot(plt)
    figures.append(plt.gcf())
    plt.clf()

else:
    st.info("Add 'X_test.npy' and 'y_test.npy' to show performance graphs.")

# ================= PDF DOWNLOAD =================
if st.button("Download PDF Report"):
    pdf_path = "oral_cancer_report.pdf"
    doc = SimpleDocTemplate(pdf_path, pagesize=A4)
    styles = getSampleStyleSheet()
    elements = []

    elements.append(Paragraph("Oral Cancer Detection Report", styles["Title"]))
    elements.append(Spacer(1, 20))

    if label:
        elements.append(Paragraph(f"Prediction: <b>{label}</b>", styles["Normal"]))
        elements.append(Paragraph(f"Confidence: <b>{confidence:.2f}%</b>", styles["Normal"]))
        elements.append(Spacer(1, 20))

    for i, fig in enumerate(figures):
        img_path = f"temp_{i}.png"
        fig.savefig(img_path)
        elements.append(PDFImage(img_path, width=400, height=300))
        elements.append(Spacer(1, 15))
        os.remove(img_path)

    doc.build(elements)

    with open(pdf_path, "rb") as f:
        st.download_button(
            "Download PDF",
            f,
            file_name="oral_cancer_report.pdf",
            mime="application/pdf"
        )

    st.success("PDF generated successfully!")

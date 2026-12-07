import streamlit as st
import sys
import numpy as np
import matplotlib.cm as cm
from pathlib import Path
from PIL import Image

# Project paths and services
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.xray_service import load_xray_model, predict_xray, generate_gradcam
from backend.lits_ct_service import load_lits_model, segment_lits_ct
from backend.mri_single_service import load_single_mri_model, segment_single_mri

st.set_page_config(
    page_title="MedVision AI | Medical Imaging",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# UI styling
st.markdown("""
<style>
.stApp { background-color: #0b1220; color: #e5edf8; }
[data-testid="stSidebar"] { background-color: #111c30; border-right: 1px solid #24344e; }
[data-testid="stSidebar"] * { color: #e5edf8; }
.main-title { font-size: 36px; font-weight: 800; color: #f0f6ff; letter-spacing: -1px; }
.subtitle { color: #91a4bd; font-size: 15px; margin-bottom: 25px; }
.section-title { font-size: 22px; font-weight: 700; color: #eaf2ff; margin-top: 15px; }
.info-card { background: #142239; border: 1px solid #263c5a; padding: 22px; border-radius: 14px; min-height: 150px; }
.info-card h3 { color: #f0f6ff; font-size: 19px; }
.info-card p { color: #9db0c9; font-size: 14px; }
.status-working { color: #45d6a3; font-weight: 700; }
.status-development { color: #f5bd58; font-weight: 700; }
div.stButton > button { background: #2864dc; color: white; border: none; border-radius: 9px; padding: 10px 22px; font-weight: 600; }
div.stButton > button:hover { background: #3979f2; color: white; }
div[data-testid="stMetric"] { background: #142239; border: 1px solid #263c5a; padding: 16px; border-radius: 12px; }
div[data-testid="stFileUploader"] { background: #142239; border-radius: 12px; padding: 12px; }
.disclaimer { background: #18263a; border-left: 4px solid #e5ad43; border-radius: 7px; padding: 13px; color: #c8d5e5; font-size: 13px; }
</style>
""", unsafe_allow_html=True)


# Cache model loading
@st.cache_resource
def get_xray_model():
    return load_xray_model()


@st.cache_resource
def get_ct_model():
    return load_lits_model()


@st.cache_resource
def get_mri_model():
    return load_single_mri_model()


def page_header(title, description):
    st.markdown(f'<div class="main-title">{title}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="subtitle">{description}</div>', unsafe_allow_html=True)


def disclaimer():
    st.markdown("""
    <div class="disclaimer">
    <b>Research Prototype:</b> MedVision AI is developed for academic and
    educational purposes. Its outputs are experimental and must not be used
    as a substitute for professional medical diagnosis.
    </div>
    """, unsafe_allow_html=True)


def module_card(title, description, status, status_class):
    st.markdown(f"""
    <div class="info-card">
        <h3>{title}</h3>
        <p>{description}</p>
        <div class="{status_class}">{status}</div>
    </div>
    """, unsafe_allow_html=True)


# Sidebar navigation — labels must exactly match page conditions below.
st.sidebar.markdown("# 🧠 MedVision AI")
st.sidebar.caption("MEDICAL IMAGING INTELLIGENCE")
st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    ["Dashboard", "MRI Analysis", "X-ray Analysis", "CT Analysis", "About"],
)

st.sidebar.divider()
st.sidebar.caption("PROJECT STATUS")
st.sidebar.markdown('<p class="status-working">● MRI Integration</p>', unsafe_allow_html=True)
st.sidebar.markdown('<p class="status-working">● X-ray Analysis</p>', unsafe_allow_html=True)
st.sidebar.markdown('<p class="status-working">● LiTS CT Segmentation</p>', unsafe_allow_html=True)
st.sidebar.divider()
st.sidebar.caption("Academic Research Project")


# DASHBOARD
if page == "Dashboard":
    page_header("MedVision AI", "Unified AI-powered medical image analysis platform")
    st.markdown("""
    Welcome to **MedVision AI**, an academic research prototype exploring
    deep learning techniques for medical image analysis and segmentation.
    """)
    st.divider()
    col1, col2, col3 = st.columns(3)
    col1.metric("AI Models", "3")
    col2.metric("Imaging Modalities", "3")
    col3.metric("Platform", "Research Prototype")

    st.markdown('<div class="section-title">Analysis Modules</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        module_card("🧠 MRI Analysis", "Single-image brain MRI segmentation using an experimental U-Net model.", "● Integration available", "status-working")
    with c2:
        module_card("🩻 X-ray Analysis", "Chest X-ray classification with Grad-CAM visualization.", "● Working", "status-working")
    with c3:
        module_card("🔬 CT Analysis", "LiTS-based experimental liver tumour segmentation from axial CT slices.", "● V2 Integrated", "status-working")

    st.markdown('<div class="section-title">About the Platform</div>', unsafe_allow_html=True)
    st.write("""
    MedVision AI brings three medical imaging workflows together:
    - Brain MRI: Single-image experimental binary segmentation.
    - Chest X-ray: Normal/Pneumonia classification and model attention visualization.
    - CT Scan: LiTS-based experimental liver tumour segmentation.
    """)
    disclaimer()


# MRI ANALYSIS
elif page == "MRI Analysis":
    page_header(
        "🧠 MRI Brain Segmentation",
        "Single-image experimental brain MRI segmentation"
    )

    st.markdown("""
    Upload one **axial brain MRI slice** as a PNG or JPG image.
    The model was trained using one MRI channel from the BraTS 2020 dataset.
    """)

    st.info(
        "For the most relevant experimental results, use a FLAIR-like axial "
        "brain MRI slice with appearance and preprocessing similar to the "
        "training data. Arbitrary MRI sequences or photographs may produce "
        "unreliable masks."
    )

    with st.container(border=True):
        st.subheader("① Upload MRI image")
        uploaded_file = st.file_uploader(
            "Choose one brain MRI image",
            type=["png", "jpg", "jpeg"],
            key="mri_single_upload",
            help="Supported formats: PNG, JPG and JPEG."
        )

        if uploaded_file is not None:
            preview = Image.open(uploaded_file).convert("L")
            left, right = st.columns([1.35, 1])
            with left:
                st.image(preview, caption="Uploaded MRI slice", use_container_width=True)
            with right:
                st.markdown("**Image details**")
                st.write(f"Dimensions: {preview.width} × {preview.height}")
                st.write("Input: Grayscale MRI")
                st.write("Model: Single-channel U-Net")

            run_mri = st.button(
                "✨ Generate segmentation",
                type="primary",
                use_container_width=True
            )

            if run_mri:
                try:
                    uploaded_file.seek(0)
                    with st.spinner("Loading model and generating the mask..."):
                        model = get_mri_model()
                        uploaded_file.seek(0)
                        result = segment_single_mri(model, uploaded_file)

                    st.success("Segmentation generated.")
                    st.markdown(
                        '<div class="section-title">② Analysis results</div>',
                        unsafe_allow_html=True
                    )

                    tab_overlay, tab_mask, tab_original = st.tabs(
                        ["🔴 Overlay", "Mask", "Original"]
                    )
                    with tab_overlay:
                        st.image(result["overlay"],
                                 caption="Predicted region highlighted in red",
                                 use_container_width=True)
                    with tab_mask:
                        st.image(result["mask"],
                                 caption="Binary predicted mask (white = highlighted region)",
                                 use_container_width=True)
                    with tab_original:
                        st.image(result["original"],
                                 caption="Original uploaded MRI",
                                 use_container_width=True)

                    metric_a, metric_b = st.columns(2)
                    metric_a.metric("Highlighted pixel area",
                                    f'{result["tumor_percentage"]:.2f}%')
                    metric_b.metric("Highlighted pixels",
                                    f'{result["tumor_pixels"]:,}')

                    st.caption(
                        "The highlighted area is the model's experimental "
                        "segmentation output. It does not confirm a tumour "
                        "and is not a medical diagnosis."
                    )
                except Exception as e:
                    st.error(f"MRI segmentation failed: {e}")

    with st.expander("About this MRI model"):
        st.write(
            "This single-channel U-Net was trained on BraTS 2020 HDF5 MRI "
            "slices using binary masks derived from dataset annotations. "
            "Its best validation Dice during training was approximately 0.88. "
            "This does not guarantee performance on images from other scanners, "
            "sequences, or preprocessing pipelines."
        )

    disclaimer()


# X-RAY ANALYSIS
elif page == "X-ray Analysis":
    page_header("🩻 X-ray Analysis", "Experimental chest X-ray classification and visualization")
    st.info("The model classifies chest X-rays into Normal or Pneumonia categories.")
    uploaded_file = st.file_uploader("Upload Chest X-ray", type=["png", "jpg", "jpeg"], key="xray_upload")

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.subheader("Uploaded X-ray")
        st.image(image, caption="Original Chest X-ray", width=450)

        if st.button("Analyze X-ray", type="primary", use_container_width=True):
            try:
                with st.spinner("Analyzing image and generating Grad-CAM..."):
                    model = get_xray_model()
                    result = predict_xray(image, model)
                    cam = generate_gradcam(model, image)

                cam = np.maximum(cam, 0)
                cam = cam - cam.min()
                cam = cam / (cam.max() + 1e-8)
                cam = np.where(cam > 0.50, cam, 0)
                heatmap_array = (cm.jet(cam)[:, :, :3] * 255).astype(np.uint8)
                heatmap = Image.fromarray(heatmap_array).resize(image.size, Image.Resampling.BILINEAR)
                overlay = Image.blend(image, heatmap, alpha=0.30)

                st.divider()
                st.subheader("Classification Results")
                prediction = result["prediction"]
                confidence = result["confidence"]
                probabilities = result["probabilities"]

                if prediction == "Pneumonia":
                    st.error("Predicted Class: Pneumonia")
                else:
                    st.success("Predicted Class: Normal")

                a, b = st.columns(2)
                a.metric("Prediction Confidence", f"{confidence:.2f}%")
                b.metric("Pneumonia Probability", f"{probabilities[1] * 100:.2f}%")

                st.write("Class Probabilities")
                st.progress(float(probabilities[0]))
                st.caption(f"Normal: {probabilities[0] * 100:.2f}%")
                st.progress(float(probabilities[1]))
                st.caption(f"Pneumonia: {probabilities[1] * 100:.2f}%")

                st.divider()
                st.subheader("Grad-CAM Visualization")
                a, b = st.columns(2)
                a.image(image, caption="Original X-ray", use_container_width=True)
                b.image(overlay, caption="Grad-CAM Heatmap", use_container_width=True)
                st.caption(
                    "Grad-CAM highlights image regions that influenced the model "
                    "prediction. It is not a pixel-level disease segmentation."
                )
                disclaimer()
            except Exception as e:
                st.error(f"X-ray analysis failed: {e}")


# CT ANALYSIS
elif page == "CT Analysis":
    page_header(
        "🔬 CT Liver Tumour Segmentation",
        "LiTS V2 • Experimental 2D segmentation of liver tumour regions",
    )

    st.info(
        "This module uses the LiTS (Liver Tumor Segmentation) dataset-trained "
        "V2 model. It is intended for axial abdominal CT slices, not brain CT, "
        "chest CT, lung nodules, or arbitrary medical images."
    )
    st.warning(
        "Input requirement: upload a PNG/JPG axial abdominal CT slice that has "
        "already been windowed to the same approximate liver window used during "
        "training (-100 to 240 HU) and exported as an image. The model does not "
        "read raw DICOM or NIfTI scans directly."
    )

    uploaded_file = st.file_uploader(
        "Upload preprocessed axial abdominal CT slice",
        type=["png", "jpg", "jpeg"],
        key="ct_upload",
        help="Use a LiTS-style liver-windowed CT slice saved as PNG or JPG.",
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("L")
        st.subheader("Uploaded CT slice")
        st.image(image, caption="Original liver-windowed CT slice", width=450)
        st.caption(f"Image dimensions: {image.width} × {image.height}")

        if st.button(
            "Generate LiTS V2 segmentation",
            type="primary",
            use_container_width=True,
        ):
            try:
                with st.spinner("Loading LiTS V2 model and generating segmentation..."):
                    model = get_ct_model()
                    mask, overlay_image, probability, stats = segment_lits_ct(image, model)

                st.divider()
                st.subheader("LiTS V2 Results")
                col1, col2, col3 = st.columns(3)
                col1.image(image, caption="Original CT", use_container_width=True)
                col2.image(mask, caption="Predicted tumour mask", use_container_width=True)
                col3.image(overlay_image, caption="Overlay (red = predicted region)", use_container_width=True)

                metric_a, metric_b = st.columns(2)
                metric_a.metric("Predicted pixels", f'{stats["predicted_pixels"]:,}')
                metric_b.metric("Predicted image area", f'{stats["area_percent"]:.2f}%')

                with st.expander("View probability map"):
                    st.image(
                        probability,
                        caption="Model probability map (higher values indicate stronger predicted foreground)",
                        clamp=True,
                        use_container_width=True,
                    )

                st.caption(
                    "The red region is the model's predicted liver-tumour mask. "
                    "It may contain false positives or miss tumour regions; "
                    "pixel area is not a tumour volume or clinical measurement."
                )
            except Exception as e:
                st.error(f"LiTS V2 CT segmentation failed: {e}")

    with st.expander("About the LiTS V2 model"):
        st.write(
            "This experimental 2D U-Net uses a ResNet34 encoder and was trained "
            "on LiTS liver CT slices with annotated tumour masks. Its best "
            "validation tumour Dice during the reported training run was about "
            "0.647. Performance can vary across scans, image windowing, slice "
            "selection, and preprocessing."
        )

    disclaimer()


# ABOUT
elif page == "About":
    page_header("About MedVision AI", "Academic research project in deep learning and medical imaging")
    st.markdown("""
    ## Project Overview

    MedVision AI is an academic research prototype that explores deep learning
    techniques for medical image analysis and segmentation.

    ### Technologies Used
    - Python
    - PyTorch
    - Streamlit
    - NumPy
    - OpenCV / PIL
    - Deep Learning and U-Net architectures

    ### Project Modules

    **MRI Analysis**
    - Single PNG/JPG brain MRI slice input.
    - Single-channel U-Net binary segmentation.
    - Experimental predicted mask and overlay visualization.

    **X-ray Analysis**
    - Normal/Pneumonia classification.
    - Grad-CAM visualization.

    **CT Analysis**
    - LiTS-based 2D liver tumour segmentation.
    - Experimental ResNet34 U-Net with predicted mask and overlay.

    ### Project Purpose
    The project demonstrates the application of artificial intelligence and
    deep learning in medical image analysis for educational and research purposes.
    """)
    st.divider()
    st.subheader("Important Disclaimer")
    disclaimer()
    st.caption("MedVision AI | Academic Research Prototype | 2026")
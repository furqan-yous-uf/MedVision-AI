# MedVision AI

**An AI-powered medical image analysis platform for academic research and educational purposes.**

MedVision AI is a Streamlit-based application that brings together three experimental medical-imaging workflows: brain MRI segmentation, chest X-ray classification with Grad-CAM visualization, and liver tumour segmentation from CT slices using a LiTS-trained model.

> **Important:** MedVision AI is an academic research prototype. It is not a medical device and must not be used to diagnose, treat, or make clinical decisions. Model outputs are experimental and require review by qualified medical professionals.

---

## Features

### 1. Brain MRI Segmentation
- Accepts a single axial brain MRI image in PNG or JPG format.
- Uses a single-channel U-Net segmentation model.
- Produces a predicted binary mask and a red-highlighted overlay.
- The MRI model was trained using data from the BraTS 2020 dataset.
- Best validation Dice reported during the project's training run: approximately **0.88**.

**Input guidance:** Use an axial brain MRI slice with appearance and preprocessing similar to the model's training data, particularly a FLAIR-like image. Results may be unreliable for other MRI sequences or unfamiliar preprocessing.

### 2. Chest X-ray Analysis
- Accepts chest X-ray images in PNG or JPG format.
- Classifies images into **Normal** or **Pneumonia**.
- Displays prediction confidence and class probabilities.
- Generates a Grad-CAM heatmap to visualize image regions that influenced the prediction.

**Reported evaluation results:**
- Accuracy: **89.74%**
- Balanced accuracy: **86.92%**
- Normal-class recall: **76%**
- Pneumonia-class recall: **98%**

Grad-CAM is an attention visualization. It is **not** a pixel-level disease segmentation mask and does not confirm the presence or location of disease.

### 3. CT Liver Tumour Segmentation (LiTS V2)
- Accepts a single preprocessed axial abdominal CT slice in PNG or JPG format.
- Uses an experimental 2D U-Net with a ResNet34 encoder.
- Trained using the LiTS liver tumour segmentation dataset.
- Displays the predicted binary mask, red overlay, and predicted foreground pixel area.
- Best validation tumour Dice reported during training: approximately **0.647**.

**Input guidance:** The current workflow expects an axial abdominal CT slice already exported as an image and windowed similarly to the training pipeline (approximately **-100 to 240 HU**). It does not directly process raw DICOM or NIfTI volumes. This model is specifically for the LiTS liver-tumour task; it is not a general-purpose CT disease detector.

---

## Application Screens

The application includes:
- **Dashboard** — overview of the platform and its analysis modules.
- **MRI Analysis** — brain MRI segmentation.
- **X-ray Analysis** — Normal/Pneumonia classification and Grad-CAM.
- **CT Analysis** — LiTS-based liver tumour segmentation.
- **About** — project overview, technologies, and disclaimer.

---

## Technology Stack

- Python
- Streamlit
- PyTorch
- Segmentation Models PyTorch
- NumPy
- Pillow (PIL)
- Matplotlib

The models use deep-learning architectures for image classification and segmentation.

---

## Project Structure

```text
MedVision_AI/
│
├── app.py
│
├── backend/
│   ├── xray_service.py
│   ├── mri_single_service.py
│   └── lits_ct_service.py
│
├── src/
│   └── mri/
│       ├── model.py
│       ├── predict.py
│       └── dataset.py
│
├── artifacts/
│   ├── xray/
│   │   └── xray_model.pth
│   ├── mri/
│   │   └── [MRI model checkpoint]
│   └── ct/
│       └── liver_unet_v2.pth
│
├── requirements.txt
├── .gitignore
└── README.md
```

Your local project may contain additional source files, checkpoints, notebooks, and data folders. Keep the file paths used by the services consistent with the actual project structure.

---

## Installation and Local Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/MedVision-AI.git
cd MedVision-AI
```

Replace `YOUR_USERNAME` with your GitHub username.

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Linux/macOS:

```bash
source venv/bin/activate
```

On Windows:

```powershell
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

If `requirements.txt` is not yet present, install the core packages:

```bash
pip install streamlit torch torchvision segmentation-models-pytorch numpy pillow matplotlib
```

### 4. Add model checkpoints

Place the trained model checkpoint files in the locations expected by the corresponding backend services.

For example, the LiTS V2 checkpoint should be located at:

```text
artifacts/ct/liver_unet_v2.pth
```

Model checkpoint files are not necessarily included in the Git repository. If they are stored separately, download or configure access to them before running the application.

### 5. Run the application

```bash
streamlit run app.py
```

Streamlit will print a local URL in the terminal, usually:

```text
http://localhost:8501
```

Open that address in your browser.

---

## Deployment

MedVision AI can be deployed using **Streamlit Community Cloud**.

General deployment steps:

1. Push the project source code to a GitHub repository.
2. Ensure `app.py` and `requirements.txt` are in the repository root.
3. Make sure all required model checkpoints are accessible to the deployed application.
4. Open [Streamlit Community Cloud](https://share.streamlit.io/).
5. Connect the GitHub repository and select `app.py` as the main file.
6. Deploy the application.

### Important deployment notes
- Do not upload your virtual environment (`venv/`) or original training datasets to GitHub.
- GitHub has a 100 MB per-file limit for regular Git repositories. Large model checkpoints may need Git LFS or external model storage.
- Check that the hosting environment has enough memory and compatible Python/PyTorch dependencies to load all models.
- Never commit API keys, passwords, tokens, or private credentials.

---

## Model Evaluation and Limitations

The metrics in this README are results reported from the project's training or evaluation workflow. They should not be interpreted as proof of clinical performance.

- MRI, X-ray, and CT models were trained for specific datasets and tasks.
- Performance may change with image quality, scanner settings, image orientation, modality, preprocessing, and patient population.
- The CT validation Dice and MRI validation Dice are from different datasets and tasks; they should not be compared as if they measured the same problem.
- A predicted mask or heatmap may contain false positives or miss relevant regions.
- Pixel-area percentages are image-level visualization statistics, not clinical measurements or tumour volumes.
- The application does not replace radiologist review, clinical examination, or validated diagnostic systems.

---

## Datasets and Acknowledgements

The project uses or is based on workflows involving the following research datasets:

- **BraTS 2020** — brain tumour MRI segmentation research data.
- **PneumoniaMNIST** — chest X-ray classification research data.
- **LiTS (Liver Tumor Segmentation)** — liver CT tumour segmentation research data.

Please consult each dataset's official source for its citation requirements, access conditions, and licence. Dataset ownership and terms remain with their respective providers.

---

## Academic Project

MedVision AI is developed as a student academic project to explore the use of deep learning in medical image analysis. It demonstrates image classification, segmentation, model inference, and visualization through a unified web interface.

**Project status:** Research prototype  
**Application framework:** Streamlit  
**Primary language:** Python

---

## Disclaimer

This software is provided for educational and research purposes only, without any warranty. It is not intended for clinical use, diagnosis, screening, treatment selection, or emergency decision-making. Do not rely on its outputs for medical decisions. Always consult qualified healthcare professionals.

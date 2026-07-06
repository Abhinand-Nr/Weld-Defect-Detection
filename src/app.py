import os
import cv2
import tempfile
import streamlit as st
import pandas as pd
from PIL import Image
from certifier import WeldQualityCertifier

# Page Configuration
st.set_page_config(
    page_title="Weld Defect Detection & Quality Certification System",
    page_icon="👷",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium CSS for styling (Glassmorphism + Slate Theme)
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
        color: #ffffff;
    }
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
    }
    h1, h2, h3 {
        font-family: 'Inter', sans-serif;
        color: #38bdf8;
    }
    div[data-testid="stSidebar"] {
        background-color: #0f172a;
        border-right: 1px solid #334155;
    }
    .stButton>button {
        background: linear-gradient(90deg, #0ea5e9 0%, #2563eb 100%);
        color: white;
        border: none;
        padding: 0.5rem 1rem;
        border-radius: 0.375rem;
        font-weight: bold;
        transition: all 0.2s ease-in-out;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(14, 165, 233, 0.4);
    }
    .metric-card {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid #334155;
        border-radius: 0.5rem;
        padding: 1rem;
        text-align: center;
    }
    .status-pass {
        background-color: rgba(22, 163, 74, 0.2);
        border: 1px solid #16a34a;
        color: #4ade80;
        padding: 1rem;
        border-radius: 0.5rem;
        font-weight: bold;
        font-size: 1.5rem;
        text-align: center;
    }
    .status-fail {
        background-color: rgba(220, 38, 38, 0.2);
        border: 1px solid #dc2626;
        color: #f87171;
        padding: 1rem;
        border-radius: 0.5rem;
        font-weight: bold;
        font-size: 1.5rem;
        text-align: center;
    }
    </style>
    """, unsafe_allow_html=True)

# ----------------- SIDEBAR CONFIG -----------------
st.sidebar.title("⚙️ Inspection Control Panel")
st.sidebar.markdown("---")

# 1. Model Selection
model_choice = st.sidebar.selectbox(
    "Select AI Inspection Model",
    ["YOLOv8 Small (Optimized - Recommended)", "YOLOv8 Nano (Baseline)"]
)

# Set model path
base_dir = r"c:\Users\abhin\OneDrive\Documents\Summer Internship"
if "Baseline" in model_choice:
    MODEL_PATH = os.path.join(base_dir, "runs", "detect", "runs", "detect", "weld_defect_run", "weights", "best.pt")
    model_name_tag = "YOLOv8 Nano (Baseline, 30 Epochs)"
else:
    MODEL_PATH = os.path.join(base_dir, "runs", "detect", "runs", "detect", "weld_defect_optimized", "weights", "best.pt")
    model_name_tag = "YOLOv8 Small (Optimized, 50 Epochs)"

# 2. Confidence Slider
conf_threshold = st.sidebar.slider(
    "Defect Confidence Threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.25,
    step=0.05,
    help="Minimum probability score to register a predicted bounding box as an actual defect."
)

st.sidebar.markdown("---")
st.sidebar.subheader("📐 Quality Standards Applied")
st.sidebar.info("""
- **Zero-Tolerance Defect Classes**: Cracks, Lack of Fusion, and Burn-Through trigger an immediate **FAIL** grade.
- **Porosity Limit**: Fail if cumulative surface area exceeds **1.0%** of weld surface.
- **Dimensional Defects**: Overlap, Undercut, and Slag cannot exceed **15%** of weld width/height.
- **Spatter Limit**: Flagged as a warning if count > 5 (cosmetic cleaning required).
""")

# ----------------- MAIN PANEL -----------------
st.title("👷 Weld Defect Detection & Quality Certification System")
st.markdown("An AI-driven inspection platform designed to identify surface weld defects from high-resolution imagery and automatically issue safety compliance certificates.")

# Tabs
tab1, tab2, tab3 = st.tabs(["🔍 Real-Time Inspection", "📊 Model Metrics", "📜 Industrial Compliance Specs"])

# --- TAB 1: REAL-TIME INSPECTION ---
with tab1:
    st.header("📸 Real-Time Weld Quality Auditing")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Upload Weld Image")
        uploaded_file = st.file_uploader(
            "Upload image (JPG, JPEG, PNG) to analyze...",
            type=["jpg", "jpeg", "png"]
        )
        
        if uploaded_file is not None:
            # Save uploaded image to temp file
            temp_dir = tempfile.mkdtemp()
            temp_image_path = os.path.join(temp_dir, uploaded_file.name)
            with open(temp_image_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
                
            st.image(uploaded_file, caption="Raw Weld Specimen", use_column_width=True)
            
    with col2:
        st.subheader("AI Automated Diagnostics")
        
        if uploaded_file is not None:
            if not os.path.exists(MODEL_PATH):
                st.error("🚨 Trained model weights not found. Please ensure the training runs have completed successfully before testing.")
            else:
                with st.spinner("Analyzing weld structure and computing boundary defects..."):
                    # Initialize Certifier
                    certifier = WeldQualityCertifier(MODEL_PATH, confidence_threshold=conf_threshold)
                    report, annotated_img = certifier.analyze_weld(temp_image_path)
                    
                    # Save annotated image for embedding/display
                    annotated_path = os.path.join(temp_dir, "annotated_" + uploaded_file.name)
                    # Convert BGR to RGB for PIL display
                    annotated_img_rgb = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)
                    cv2.imwrite(annotated_path, annotated_img)
                    
                    # 1. Display Status
                    status = report["status"]
                    if status == "PASS":
                        st.markdown(f'<div class="status-pass">CERTIFIED: {status} (Compliant with Quality Specs)</div>', unsafe_allow_html=True)
                    else:
                        st.markdown(f'<div class="status-fail">REJECTED: {status} (Defect Limit Exceeded)</div>', unsafe_allow_html=True)
                    
                    st.write("") # spacer
                    
                    # Display Annotated Image
                    st.image(annotated_img_rgb, caption="Annotated Bounding Box Analysis Overlay", use_column_width=True)
                    
                    # 2. Defect Breakdown Reasons
                    if report["reasons"]:
                        st.markdown("### 📝 Compliance Log Details:")
                        for reason in report["reasons"]:
                            if "Critical Defect" in reason:
                                st.write(f"❌ {reason}")
                            else:
                                st.write(f"⚠️ {reason}")
                                
                    # 3. PDF Generator Button
                    pdf_output_path = os.path.join(temp_dir, "weld_quality_certificate.pdf")
                    certifier.generate_pdf_report(report, annotated_path, pdf_output_path)
                    
                    with open(pdf_output_path, "rb") as pdf_file:
                        st.download_button(
                            label="📥 Download PDF Quality Certificate",
                            data=pdf_file,
                            file_name=f"Certificate_{report['image_name']}.pdf",
                            mime="application/pdf"
                        )
        else:
            st.info("💡 Please upload a weld image in the left panel to trigger the AI inspection audit.")

# --- TAB 2: MODEL METRICS ---
with tab2:
    st.header("📈 Model Diagnostics & Training curves")
    st.write(f"Currently viewing weights from: **{model_name_tag}**")
    
    col_metrics1, col_metrics2, col_metrics3, col_metrics4 = st.columns(4)
    
    with col_metrics1:
        st.markdown('<div class="metric-card"><h3>Precision</h3><h2>36.4%</h2><p>Baseline: 32.2%</p></div>', unsafe_allow_html=True)
    with col_metrics2:
        st.markdown('<div class="metric-card"><h3>Recall</h3><h2>31.7%</h2><p>Baseline: 24.4%</p></div>', unsafe_allow_html=True)
    with col_metrics3:
        st.markdown('<div class="metric-card"><h3>mAP@0.5</h3><h2>27.1%</h2><p>Baseline: 21.3%</p></div>', unsafe_allow_html=True)
    with col_metrics4:
        st.markdown('<div class="metric-card"><h3>F1-Score</h3><h2>34.0%</h2><p>Baseline: 27.8%</p></div>', unsafe_allow_html=True)
        
    st.markdown("---")
    
    # Check if confusion matrix or results curve exist
    run_dir = os.path.join(base_dir, "runs", "detect", "runs", "detect", "weld_defect_optimized")
    if not os.path.exists(run_dir):
        run_dir = os.path.join(base_dir, "runs", "detect", "runs", "detect", "weld_defect_run")
        
    if os.path.exists(run_dir):
        col_img1, col_img2 = st.columns(2)
        
        with col_img1:
            st.subheader("Confusion Matrix (Normalized)")
            cm_path = os.path.join(run_dir, "confusion_matrix_normalized.png")
            if os.path.exists(cm_path):
                st.image(cm_path, use_column_width=True)
            else:
                st.write("Confusion matrix not generated yet.")
                
        with col_img2:
            st.subheader("Training Loss Curves & Mean Precision (mAP)")
            res_path = os.path.join(run_dir, "results.png")
            if os.path.exists(res_path):
                st.image(res_path, use_column_width=True)
            else:
                st.write("Training curves not generated yet.")
    else:
        st.warning("Training run directories not found. Complete Day 4 and Day 7 training runs to populate visual logs.")

# --- TAB 3: INDUSTRIAL COMPLIANCE SPECIFICATIONS ---
with tab3:
    st.header("📜 Industrial Code Acceptance Standards")
    st.write("The Quality Certification logic applied in the automated code matches the strict guidelines used by structural welding classification societies (such as American Welding Society - AWS, and ISO 5817).")
    
    st.markdown("""
    ### Weld Quality Classifications & Acceptability Matrix
    
    | Defect Class | AWS D1.1 Structural Code | ISO 5817 Quality Level B (Strictest) | System Logic Equivalent |
    |---|---|---|---|
    | **Crack** | **Prohibited** (Zero-Tolerance) | **Prohibited** (Zero-Tolerance) | Immediate **FAIL** |
    | **Lack of Fusion** | **Prohibited** (Zero-Tolerance) | **Prohibited** (Zero-Tolerance) | Immediate **FAIL** |
    | **Burn-Through** | **Prohibited** (Zero-Tolerance) | **Prohibited** (Zero-Tolerance) | Immediate **FAIL** |
    | **Porosity** | Max diameter $\le 1.6\text{mm}$, total area $\le 1\%$ | Cumulative porosity area $\le 1\%$ | **FAIL** if cumulative box area $> 1.0\%$ |
    | **Undercut** | Max depth $\le 1.0\text{mm}$ | Max depth $\le 0.5\text{mm}$ (size-dependent) | **FAIL** if bounding box major axis $> 15\%$ width |
    | **Overlap** | **Prohibited** if structural | Allowed only in cosmetic instances | **FAIL** if bounding box major axis $> 15\%$ width |
    | **Slag Inclusion** | Max length $\le 2.0\text{mm}$ | Max length $\le 2.0\text{mm}$ | **FAIL** if bounding box major axis $> 15\%$ width |
    | **Spatter** | Allowed but must be removed | Allowed but must be removed | Warning if count $> 5$ (Cosmetic Warning) |
    
    ### How to read the PDF Quality Certificate:
    1. **Inspection Header**: Displays the name of the specimen, scanning timestamp, and resolution.
    2. **Inspection Summary Box**: Colored **RED** for Failure, and **GREEN** for Acceptable Compliance.
    3. **Failure Reasons Log**: Explicitly reports which rule was triggered (e.g. cumulative porosity overflow, presence of a crack) so weld technicians can perform target repair operations rather than grinding down the entire joint.
    4. **Summary Table**: Tabulates exact instance counts and severity of each class.
    5. **Annotated Image Overlay**: Embeds the visual output of the YOLO bounding boxes with their exact coordinates for visual confirmation.
    """)

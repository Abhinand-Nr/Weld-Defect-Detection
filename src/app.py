import os
import sys
import cv2
import tempfile
import streamlit as st
import pandas as pd
from PIL import Image

# Add src/ to path so certifier can be imported when running from repo root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from certifier import WeldQualityCertifier

# ── Resolve paths relative to THIS file (works locally AND on Streamlit Cloud) ──
SRC_DIR    = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT  = os.path.dirname(SRC_DIR)
MODELS_DIR = os.path.join(REPO_ROOT, "models")

OPTIMIZED_MODEL = os.path.join(MODELS_DIR, "best.pt")
BASELINE_MODEL  = os.path.join(MODELS_DIR, "baseline.pt")

RUNS_DIR_OPTIMIZED = os.path.join(REPO_ROOT, "runs", "detect", "runs", "detect", "weld_defect_extended")
RUNS_DIR_BASELINE  = os.path.join(REPO_ROOT, "runs", "detect", "runs", "detect", "weld_defect_run")

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Weld Defect Detection and Quality Certification System",
    page_icon="W",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Premium Industrial Kiwi Theme Custom CSS ─────────────────────────────────
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Sora:wght@600;700&display=swap');
    
    /* Base configuration and content background */
    .stApp {
        background-color: #FAFAF8 !important;
        color: #1F2937 !important;
        font-family: 'Inter', sans-serif !important;
    }
    
    /* Wide layout max width containment for large displays */
    .block-container {
        max-width: 1280px !important;
        padding-top: 1.5rem !important;
        padding-bottom: 2rem !important;
        margin: 0 auto !important;
    }
    
    /* Typography type scale definitions */
    h1, h2, h3 {
        font-family: 'Sora', sans-serif !important;
        color: #028174 !important;
        border-bottom: none !important;
    }
    
    h2 {
        font-size: 20px !important;
        font-weight: 600 !important;
        margin-top: 1rem !important;
        margin-bottom: 1rem !important;
    }
    
    h3 {
        font-size: 16px !important;
        font-weight: 600 !important;
        margin-top: 0.8rem !important;
        margin-bottom: 0.8rem !important;
    }
    
    p, span, label, li {
        font-family: 'Inter', sans-serif !important;
        font-size: 14px !important;
        color: #1F2937 !important;
    }
    
    /* App top banner header block */
    .app-banner {
        background-color: #028174;
        padding: 24px 32px;
        border-radius: 10px;
        margin-bottom: 24px;
        color: #FAFAF8;
        box-shadow: 0 4px 6px -1px rgba(2, 129, 116, 0.15);
    }
    
    .app-banner h1 {
        color: #FAFAF8 !important;
        margin: 0 !important;
        font-size: 28px !important;
        font-weight: 700 !important;
    }
    
    .app-banner p {
        color: #FAFAF8 !important;
        opacity: 0.9;
        margin: 6px 0 0 0 !important;
        font-size: 15px !important;
    }
    
    /* Sidebar layout overrides to match Kiwi theme background color */
    div[data-testid="stSidebar"] {
        background-color: #028174 !important;
        border-right: 1px solid #0AB68B !important;
    }
    
    div[data-testid="stSidebar"] h1,
    div[data-testid="stSidebar"] h2,
    div[data-testid="stSidebar"] h3,
    div[data-testid="stSidebar"] label,
    div[data-testid="stSidebar"] p,
    div[data-testid="stSidebar"] span,
    div[data-testid="stSidebar"] div {
        color: #FAFAF8 !important;
    }
    
    /* Styling input sliders and selects inside dark sidebar */
    div[data-testid="stSidebar"] div[data-baseweb="select"] > div {
        background-color: rgba(255, 255, 255, 0.1) !important;
        border: 1px solid rgba(255, 255, 255, 0.2) !important;
        color: #FAFAF8 !important;
        border-radius: 6px !important;
    }
    
    /* Container cards */
    .custom-card {
        background-color: #FFFFFF !important;
        border: 1px solid #E5E7EB !important;
        border-radius: 10px !important;
        padding: 24px !important;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -1px rgba(0, 0, 0, 0.03) !important;
        margin-bottom: 24px !important;
    }
    
    .warm-highlight-card {
        background-color: #FFE3B3 !important;
        border: 1px solid #FFE3B3 !important;
        border-radius: 10px !important;
        padding: 20px !important;
        color: #1F2937 !important;
        margin-bottom: 20px !important;
        box-shadow: 0 2px 4px rgba(255, 227, 179, 0.1) !important;
    }
    
    .warm-highlight-card label,
    .warm-highlight-card p,
    .warm-highlight-card span,
    .warm-highlight-card div {
        color: #1F2937 !important;
    }
    
    /* Metric dashboard styling card */
    .metric-card {
        background-color: #FFFFFF !important;
        border: 1px solid #E5E7EB !important;
        border-radius: 10px !important;
        padding: 20px !important;
        text-align: center !important;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05) !important;
    }
    
    .metric-card h3 {
        font-size: 13px !important;
        color: #6B7280 !important;
        margin: 0 0 6px 0 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.05em !important;
    }
    
    .metric-card h2 {
        font-size: 30px !important;
        color: #028174 !important;
        font-weight: 700 !important;
        margin: 0 !important;
    }
    
    .metric-card p {
        font-size: 12px !important;
        color: #9CA3AF !important;
        margin: 4px 0 0 0 !important;
    }
    
    /* Status pass/fail badge styling */
    .status-pass {
        background-color: rgba(10, 182, 139, 0.15) !important;
        border: 2px solid #0AB68B !important;
        color: #028174 !important;
        padding: 12px !important;
        border-radius: 8px !important;
        font-weight: 700 !important;
        font-size: 16px !important;
        text-align: center !important;
        margin-bottom: 20px !important;
    }
    
    .status-fail {
        background-color: rgba(220, 38, 38, 0.08) !important;
        border: 2px solid #dc2626 !important;
        color: #991B1B !important;
        padding: 12px !important;
        border-radius: 8px !important;
        font-weight: 700 !important;
        font-size: 16px !important;
        text-align: center !important;
        margin-bottom: 20px !important;
    }
    
    /* Custom chips for defects display */
    .defect-chip-header {
        font-size: 12px !important;
        font-weight: 600 !important;
        text-transform: uppercase !important;
        color: #6B7280 !important;
        margin-bottom: 8px !important;
    }
    
    .defect-chip-critical {
        display: inline-block !important;
        background-color: rgba(220, 38, 38, 0.1) !important;
        color: #B91C1C !important;
        font-weight: 600 !important;
        font-size: 12px !important;
        padding: 4px 10px !important;
        border-radius: 15px !important;
        border: 1px solid rgba(220, 38, 38, 0.3) !important;
        margin-right: 6px !important;
        margin-bottom: 6px !important;
    }
    
    .defect-chip-warning {
        display: inline-block !important;
        background-color: rgba(245, 158, 11, 0.1) !important;
        color: #D97706 !important;
        font-weight: 600 !important;
        font-size: 12px !important;
        padding: 4px 10px !important;
        border-radius: 15px !important;
        border: 1px solid rgba(245, 158, 11, 0.3) !important;
        margin-right: 6px !important;
        margin-bottom: 6px !important;
    }
    
    /* Industrial primary buttons styling matching Kiwi palette */
    .stButton > button {
        background-color: #028174 !important;
        color: #FAFAF8 !important;
        border: 1px solid #028174 !important;
        padding: 0.5rem 1.4rem !important;
        border-radius: 6px !important;
        font-weight: 600 !important;
        font-size: 14px !important;
        transition: all 0.25s ease-in-out !important;
        width: 100% !important;
    }
    
    .stButton > button:hover {
        background-color: #0AB68B !important;
        border-color: #0AB68B !important;
        color: #FAFAF8 !important;
        box-shadow: 0 4px 12px rgba(10, 182, 139, 0.2) !important;
    }
    
    /* File uploader custom drag area */
    div[data-testid="stFileUploader"] {
        border: 2px dashed #0AB68B !important;
        border-radius: 10px !important;
        padding: 20px !important;
        background-color: #FAFAF8 !important;
    }
    
    /* Images rounded borders and shadow framing */
    img {
        border-radius: 8px !important;
        border: 1px solid #E5E7EB !important;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05) !important;
    }
    
    /* Native streamlit tabs restyling */
    div[data-baseweb="tab-list"] {
        border-bottom: 2px solid #E5E7EB !important;
        margin-bottom: 24px !important;
        gap: 24px !important;
    }
    
    div[data-baseweb="tab-list"] button {
        font-family: 'Sora', sans-serif !important;
        font-size: 15px !important;
        font-weight: 600 !important;
        color: #6B7280 !important;
        padding: 12px 4px !important;
        background: transparent !important;
        border: none !important;
    }
    
    div[data-baseweb="tab-list"] button[aria-selected="true"] {
        color: #028174 !important;
        border-bottom: 3px solid #028174 !important;
    }
    
    /* Custom vertical spacing */
    .vertical-spacer {
        margin: 24px 0 !important;
    }
    
    /* App footer layout styling */
    .app-footer {
        font-size: 12px !important;
        color: #6B7280 !important;
        text-align: center !important;
        margin-top: 4rem !important;
        padding-top: 1.5rem !important;
        border-top: 1px solid #E5E7EB !important;
    }
    </style>
    """, unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("Inspection Control Panel")
st.sidebar.markdown("---")

model_choice = st.sidebar.selectbox(
    "Select AI Inspection Model",
    ["YOLOv8 Small (Optimized — Recommended)", "YOLOv8 Nano (Baseline)"]
)

if "Baseline" in model_choice:
    MODEL_PATH     = BASELINE_MODEL
    model_name_tag = "YOLOv8 Nano — Baseline (30 Epochs)"
    RUNS_DIR       = RUNS_DIR_BASELINE
else:
    MODEL_PATH     = OPTIMIZED_MODEL
    model_name_tag = "YOLOv8 Small — Extended (100 Epochs, AdamW)"
    RUNS_DIR       = RUNS_DIR_OPTIMIZED

conf_threshold = st.sidebar.slider(
    "Defect Confidence Threshold", 0.10, 0.90, 0.25, 0.05,
    help="Minimum probability to register a predicted box as a real defect."
)

st.sidebar.markdown("---")
st.sidebar.subheader("Quality Standards Applied")
st.sidebar.info("""
**Zero-Tolerance (Immediate FAIL):**
- Crack, Lack of Fusion, Burn-Through

**Area Limit:**
- Porosity cumulative area > 1%

**Dimension Limit:**
- Undercut / Overlap / Slag > 15% of weld size

**Warning:**
- Spatter count > 5 (cosmetic cleaning needed)
""")

# ── Main Header Banner ────────────────────────────────────────────────────────
st.markdown("""
<div class="app-banner">
    <h1>Weld Defect Detection and Quality Certification System</h1>
    <p>AI-Powered NDT Surface Integrity Auditing and Compliance Certification</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["Real-Time Inspection", "Model Metrics", "Compliance Standards"])

# ═══════════════════════════════════════════════════════════════════
# TAB 1 — REAL-TIME INSPECTION
# ═══════════════════════════════════════════════════════════════════
with tab1:
    col_left, col_right = st.columns([1, 1])

    with col_left:
        # Wrap left column content inside a styled container card
        st.markdown('<div class="custom-card">', unsafe_allow_html=True)
        st.subheader("Weld Specimen Upload")
        uploaded_file = st.file_uploader(
            "Upload a weld image (JPG / JPEG / PNG)",
            type=["jpg", "jpeg", "png"]
        )
        if uploaded_file:
            st.markdown('<div style="margin-top: 16px;"></div>', unsafe_allow_html=True)
            st.image(uploaded_file, caption="Raw Weld Specimen", use_column_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_right:
        if not uploaded_file:
            st.markdown('<div class="custom-card">', unsafe_allow_html=True)
            st.subheader("AI Automated Diagnostics")
            st.info("Upload a weld image on the left to trigger the AI inspection audit.")
            st.markdown('</div>', unsafe_allow_html=True)
        elif not os.path.exists(MODEL_PATH):
            st.markdown('<div class="custom-card">', unsafe_allow_html=True)
            st.subheader("AI Automated Diagnostics")
            st.error(
                f"Model weights not found at `{MODEL_PATH}`. "
                "Make sure `models/best.pt` exists in the repository."
            )
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            # We separate card elements to allow streamlit widgets inside
            st.markdown('<div class="custom-card">', unsafe_allow_html=True)
            st.subheader("AI Automated Diagnostics")
            
            with st.spinner("Analyzing weld structure — detecting defects..."):
                # Save to temp file
                tmp_dir  = tempfile.mkdtemp()
                tmp_path = os.path.join(tmp_dir, uploaded_file.name)
                with open(tmp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                certifier = WeldQualityCertifier(MODEL_PATH, confidence_threshold=conf_threshold)
                report, annotated_bgr = certifier.analyze_weld(tmp_path)

                # Save annotated image
                ann_path = os.path.join(tmp_dir, "annotated_" + uploaded_file.name)
                cv2.imwrite(ann_path, annotated_bgr)
                annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

                # Status badge
                status = report["status"]
                if status == "PASS":
                    st.markdown(
                        f'<div class="status-pass">CERTIFIED — PASS (Compliant with Quality Specs)</div>',
                        unsafe_allow_html=True
                    )
                else:
                    st.markdown(
                        f'<div class="status-fail">REJECTED — FAIL (Defect Limit Exceeded)</div>',
                        unsafe_allow_html=True
                    )

                # Annotated preview
                st.image(annotated_rgb, caption="Bounding Box Analysis Overlay", use_column_width=True)
                st.markdown('</div>', unsafe_allow_html=True) # End of upper right card
                
                # Second card for logs and summary metrics
                st.markdown('<div class="custom-card">', unsafe_allow_html=True)
                
                # Failure reasons (styled as chips/badges)
                if report["reasons"]:
                    st.markdown('<div class="defect-chip-header">Compliance Log Details</div>', unsafe_allow_html=True)
                    for reason in report["reasons"]:
                        if "Critical" in reason:
                            st.markdown(f'<div class="defect-chip-critical">FAIL: {reason}</div>', unsafe_allow_html=True)
                        else:
                            st.markdown(f'<div class="defect-chip-warning">WARNING: {reason}</div>', unsafe_allow_html=True)
                    st.markdown('<div style="margin-top: 16px;"></div>', unsafe_allow_html=True)
                
                st.markdown("### Defect Summary")
                df = pd.DataFrame(
                    [(cls, cnt) for cls, cnt in report["defect_counts"].items()],
                    columns=["Defect Class", "Detected Count"]
                )
                st.dataframe(df, use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True) # End of second card
                
                # Third card for download button only
                st.markdown('<div class="custom-card">', unsafe_allow_html=True)
                pdf_path = os.path.join(tmp_dir, "weld_certificate.pdf")
                certifier.generate_pdf_report(report, ann_path, pdf_path)
                with open(pdf_path, "rb") as pdf_file:
                    st.download_button(
                        label="Download PDF Quality Certificate",
                        data=pdf_file,
                        file_name=f"Certificate_{report['image_name']}.pdf",
                        mime="application/pdf"
                    )
                st.markdown('</div>', unsafe_allow_html=True) # End of third card

# ═══════════════════════════════════════════════════════════════════
# TAB 2 — MODEL METRICS
# ═══════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="custom-card">', unsafe_allow_html=True)
    st.subheader("Performance Metric Dashboard")
    st.write(f"Active model: **{model_name_tag}**")
    st.markdown('<div style="margin-top: 16px;"></div>', unsafe_allow_html=True)
    
    # Metric cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown('<div class="metric-card"><h3>Precision</h3><h2>41.0%</h2><p>Baseline: 32.2%</p></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="metric-card"><h3>Recall</h3><h2>36.2%</h2><p>Baseline: 24.4%</p></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="metric-card"><h3>mAP@0.5</h3><h2>33.1%</h2><p>Baseline: 21.3%</p></div>', unsafe_allow_html=True)
    with c4:
        st.markdown('<div class="metric-card"><h3>F1-Score</h3><h2>38.4%</h2><p>Baseline: 27.8%</p></div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # Per-class table card
    st.markdown('<div class="custom-card">', unsafe_allow_html=True)
    st.subheader("Per-Class mAP@0.5 Performance Matrix")
    class_data = {
        "Class": ["crack", "porosity", "undercut", "burn_through", "spatter", "overlap", "lack_of_fusion", "slag_inclusion"],
        "Precision": [0.426, 0.334, 0.416, 0.582, 0.383, 0.320, 0.417, 0.402],
        "Recall":    [0.500, 0.377, 0.320, 0.597, 0.291, 0.354, 0.286, 0.171],
        "mAP@0.5":  [0.372, 0.312, 0.292, 0.611, 0.279, 0.294, 0.321, 0.170],
        "Severity":  ["Critical","Medium","High","Critical","Low","Medium","Critical","High"],
    }
    st.dataframe(pd.DataFrame(class_data), use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # Training plots card (if runs folder exists locally)
    if os.path.exists(RUNS_DIR):
        st.markdown('<div class="custom-card">', unsafe_allow_html=True)
        st.subheader("Training Convergence Visualizations")
        img_col1, img_col2 = st.columns(2)
        with img_col1:
            st.markdown("### Confusion Matrix (Normalized)")
            cm = os.path.join(RUNS_DIR, "confusion_matrix_normalized.png")
            if os.path.exists(cm):
                st.image(cm, use_column_width=True)
        with img_col2:
            st.markdown("### Training Loss & mAP Curves")
            res = os.path.join(RUNS_DIR, "results.png")
            if os.path.exists(res):
                st.image(res, use_column_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="custom-card">', unsafe_allow_html=True)
        st.info("Training curve plots are only available when running locally after completing training.")
        st.markdown('</div>', unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════
# TAB 3 — COMPLIANCE STANDARDS
# ═══════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="custom-card">', unsafe_allow_html=True)
    st.subheader("Industrial Compliance Specifications")
    st.write(
        "The certification logic mirrors the acceptance criteria defined in "
        "AWS D1.1 Structural Welding Code and ISO 5817 Quality Level B."
    )
    st.markdown("""
| Defect | AWS D1.1 Criterion | ISO 5817 Level B | System Rule |
|---|---|---|---|
| **Crack** | Zero-tolerance | Zero-tolerance | Immediate **FAIL** |
| **Lack of Fusion** | Zero-tolerance | Zero-tolerance | Immediate **FAIL** |
| **Burn-Through** | Zero-tolerance | Zero-tolerance | Immediate **FAIL** |
| **Porosity** | Cumulative area <= 1% | Cumulative area <= 1% | FAIL if box area sum > 1% |
| **Undercut** | Depth <= 1.0 mm | Depth <= 0.5 mm | FAIL if bbox > 15% weld width |
| **Overlap** | Prohibited (structural) | Cosmetic only | FAIL if bbox > 15% weld width |
| **Slag Inclusion** | Length <= 2.0 mm | Length <= 2.0 mm | FAIL if bbox > 15% weld width |
| **Spatter** | Must be removed | Must be removed | Warning if count > 5 |

### How to Read the PDF Certificate
1. **Header** — Specimen file name and image resolution
2. **Status Badge** — Green (PASS) or Red (FAIL)
3. **Failure Reasons** — Explicit rule triggered (e.g. "2 Crack(s) detected — Zero-Tolerance")
4. **Summary Table** — Instance counts and compliance status per class
5. **Annotated Overlay** — YOLO bounding boxes embedded for visual confirmation
    """)
    st.markdown('</div>', unsafe_allow_html=True)

# ── Footer ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-footer">
    <p>Weld Defect Detection and Quality Certification System • Version 1.2.0</p>
    <p>Developed as an independent portfolio project by abhinand nair</p>
</div>
""", unsafe_allow_html=True)

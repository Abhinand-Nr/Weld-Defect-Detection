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

RUNS_DIR_OPTIMIZED = os.path.join(REPO_ROOT, "runs", "detect", "runs", "detect", "weld_defect_optimized")
RUNS_DIR_BASELINE  = os.path.join(REPO_ROOT, "runs", "detect", "runs", "detect", "weld_defect_run")

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Weld Defect Detection & Quality Certification System",
    page_icon="👷",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Premium Dark CSS ─────────────────────────────────────────────────────────
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .stApp { background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%); }
    h1, h2, h3 { color: #38bdf8 !important; }
    div[data-testid="stSidebar"] {
        background-color: #0f172a;
        border-right: 1px solid #334155;
    }
    .stButton > button {
        background: linear-gradient(90deg, #0ea5e9 0%, #2563eb 100%);
        color: white; border: none; padding: 0.5rem 1.2rem;
        border-radius: 0.4rem; font-weight: 700;
        transition: all 0.2s ease-in-out;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 14px rgba(14, 165, 233, 0.45);
    }
    .metric-card {
        background: rgba(30, 41, 59, 0.75);
        border: 1px solid #334155; border-radius: 0.6rem;
        padding: 1.1rem; text-align: center;
    }
    .status-pass {
        background-color: rgba(22, 163, 74, 0.18);
        border: 1px solid #16a34a; color: #4ade80;
        padding: 1rem; border-radius: 0.5rem;
        font-weight: 700; font-size: 1.4rem; text-align: center;
    }
    .status-fail {
        background-color: rgba(220, 38, 38, 0.18);
        border: 1px solid #dc2626; color: #f87171;
        padding: 1rem; border-radius: 0.5rem;
        font-weight: 700; font-size: 1.4rem; text-align: center;
    }
    </style>
    """, unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("⚙️ Inspection Control Panel")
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
    model_name_tag = "YOLOv8 Small — Optimized (50 Epochs, AdamW)"
    RUNS_DIR       = RUNS_DIR_OPTIMIZED

conf_threshold = st.sidebar.slider(
    "Defect Confidence Threshold", 0.10, 0.90, 0.25, 0.05,
    help="Minimum probability to register a predicted box as a real defect."
)

st.sidebar.markdown("---")
st.sidebar.subheader("📐 Quality Standards Applied")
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

# ── Main Title ────────────────────────────────────────────────────────────────
st.title("👷 Weld Defect Detection & Quality Certification System")
st.markdown(
    "An AI-driven inspection platform that identifies surface weld defects "
    "from imagery and automatically issues industrial safety compliance certificates."
)

tab1, tab2, tab3 = st.tabs(["🔍 Real-Time Inspection", "📊 Model Metrics", "📜 Compliance Standards"])

# ═══════════════════════════════════════════════════════════════════
# TAB 1 — REAL-TIME INSPECTION
# ═══════════════════════════════════════════════════════════════════
with tab1:
    st.header("📸 Real-Time Weld Quality Auditing")
    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.subheader("Upload Weld Image")
        uploaded_file = st.file_uploader(
            "Upload a weld image (JPG / JPEG / PNG)",
            type=["jpg", "jpeg", "png"]
        )
        if uploaded_file:
            st.image(uploaded_file, caption="Raw Weld Specimen", use_column_width=True)

    with col_right:
        st.subheader("AI Automated Diagnostics")

        if not uploaded_file:
            st.info("💡 Upload a weld image on the left to trigger the AI inspection audit.")
        elif not os.path.exists(MODEL_PATH):
            st.error(
                f"🚨 Model weights not found at `{MODEL_PATH}`. "
                "Make sure `models/best.pt` exists in the repository."
            )
        else:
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
                        f'<div class="status-pass">✅ CERTIFIED — PASS (Compliant with Quality Specs)</div>',
                        unsafe_allow_html=True
                    )
                else:
                    st.markdown(
                        f'<div class="status-fail">❌ REJECTED — FAIL (Defect Limit Exceeded)</div>',
                        unsafe_allow_html=True
                    )

                st.write("")

                # Annotated preview
                st.image(annotated_rgb, caption="Bounding Box Analysis Overlay", use_column_width=True)

                # Failure reasons
                if report["reasons"]:
                    st.markdown("### 📝 Compliance Log:")
                    for reason in report["reasons"]:
                        icon = "❌" if "Critical" in reason else "⚠️"
                        st.write(f"{icon} {reason}")

                # Defect count table
                st.markdown("### 🔢 Defect Summary")
                df = pd.DataFrame(
                    [(cls, cnt) for cls, cnt in report["defect_counts"].items()],
                    columns=["Defect Class", "Detected Count"]
                )
                st.dataframe(df, use_container_width=True)

                # PDF download
                pdf_path = os.path.join(tmp_dir, "weld_certificate.pdf")
                certifier.generate_pdf_report(report, ann_path, pdf_path)
                with open(pdf_path, "rb") as pdf_file:
                    st.download_button(
                        label="📥 Download PDF Quality Certificate",
                        data=pdf_file,
                        file_name=f"Certificate_{report['image_name']}.pdf",
                        mime="application/pdf"
                    )

# ═══════════════════════════════════════════════════════════════════
# TAB 2 — MODEL METRICS
# ═══════════════════════════════════════════════════════════════════
with tab2:
    st.header("📈 Model Diagnostics & Training Curves")
    st.write(f"Active model: **{model_name_tag}**")

    # Metric cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown('<div class="metric-card"><h3>Precision</h3><h2>36.4%</h2><p>Baseline: 32.2%</p></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="metric-card"><h3>Recall</h3><h2>31.7%</h2><p>Baseline: 24.4%</p></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="metric-card"><h3>mAP@0.5</h3><h2>27.1%</h2><p>Baseline: 21.3%</p></div>', unsafe_allow_html=True)
    with c4:
        st.markdown('<div class="metric-card"><h3>F1-Score</h3><h2>34.0%</h2><p>Baseline: 27.8%</p></div>', unsafe_allow_html=True)

    st.markdown("---")

    # Per-class table
    st.subheader("Per-Class mAP@0.5 (Optimized Model)")
    class_data = {
        "Class": ["crack", "porosity", "undercut", "burn_through", "spatter", "overlap", "lack_of_fusion", "slag_inclusion"],
        "Precision": [0.294, 0.296, 0.382, 0.478, 0.392, 0.352, 0.391, 0.326],
        "Recall":    [0.404, 0.416, 0.234, 0.490, 0.274, 0.369, 0.273, 0.073],
        "mAP@0.5":  [0.294, 0.303, 0.211, 0.492, 0.236, 0.294, 0.272, 0.066],
        "Severity":  ["Critical","Medium","High","Critical","Low","Medium","Critical","High"],
    }
    st.dataframe(pd.DataFrame(class_data), use_container_width=True)

    st.markdown("---")

    # Training plots (if runs folder exists locally)
    if os.path.exists(RUNS_DIR):
        img_col1, img_col2 = st.columns(2)
        with img_col1:
            st.subheader("Confusion Matrix (Normalized)")
            cm = os.path.join(RUNS_DIR, "confusion_matrix_normalized.png")
            if os.path.exists(cm):
                st.image(cm, use_column_width=True)
        with img_col2:
            st.subheader("Training Loss & mAP Curves")
            res = os.path.join(RUNS_DIR, "results.png")
            if os.path.exists(res):
                st.image(res, use_column_width=True)
    else:
        st.info("Training curve plots are only available when running locally after completing training.")

# ═══════════════════════════════════════════════════════════════════
# TAB 3 — COMPLIANCE STANDARDS
# ═══════════════════════════════════════════════════════════════════
with tab3:
    st.header("📜 Industrial Compliance Specifications")
    st.write(
        "The certification logic mirrors the acceptance criteria defined in "
        "**AWS D1.1 Structural Welding Code** and **ISO 5817 Quality Level B**."
    )
    st.markdown("""
| Defect | AWS D1.1 Criterion | ISO 5817 Level B | System Rule |
|---|---|---|---|
| **Crack** | Zero-tolerance | Zero-tolerance | Immediate **FAIL** |
| **Lack of Fusion** | Zero-tolerance | Zero-tolerance | Immediate **FAIL** |
| **Burn-Through** | Zero-tolerance | Zero-tolerance | Immediate **FAIL** |
| **Porosity** | Cumulative area ≤ 1% | Cumulative area ≤ 1% | FAIL if box area sum > 1% |
| **Undercut** | Depth ≤ 1.0 mm | Depth ≤ 0.5 mm | FAIL if bbox > 15% weld width |
| **Overlap** | Prohibited (structural) | Cosmetic only | FAIL if bbox > 15% weld width |
| **Slag Inclusion** | Length ≤ 2.0 mm | Length ≤ 2.0 mm | FAIL if bbox > 15% weld width |
| **Spatter** | Must be removed | Must be removed | Warning if count > 5 |

### How to Read the PDF Certificate
1. **Header** — Specimen file name and image resolution
2. **Status Badge** — Green (PASS) or Red (FAIL)
3. **Failure Reasons** — Explicit rule triggered (e.g. *"2 Crack(s) detected — Zero-Tolerance"*)
4. **Summary Table** — Instance counts and compliance status per class
5. **Annotated Overlay** — YOLO bounding boxes embedded for visual confirmation
    """)

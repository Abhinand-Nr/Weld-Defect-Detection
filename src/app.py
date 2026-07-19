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

# ── Premium Industrial Kiwi Theme — Full CSS Reset & Design System ────────────
st.markdown("""
    <style>
    /* ── Google Fonts ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Sora:wght@600;700&display=swap');

    /* ── 1. Base / Reset ── */
    .stApp {
        background-color: #FAFAF8 !important;
        color: #1F2937 !important;
        font-family: 'Inter', sans-serif !important;
    }

    .block-container {
        max-width: 1280px !important;
        padding-top: 1.5rem !important;
        padding-bottom: 3rem !important;
        margin: 0 auto !important;
    }

    /* ── 2. Typography scale ── */
    h1, h2, h3, h4 {
        font-family: 'Sora', sans-serif !important;
        border-bottom: none !important;
        line-height: 1.3 !important;
    }

    /* Default heading colors — overridden inside .app-banner */
    h1 { font-size: 26px !important; font-weight: 700 !important; color: #028174 !important; margin: 0 0 8px 0 !important; }
    h2 { font-size: 20px !important; font-weight: 600 !important; color: #028174 !important; margin: 0 0 12px 0 !important; }
    h3 { font-size: 15px !important; font-weight: 600 !important; color: #1F2937 !important; margin: 0 0 8px 0 !important; }

    p, li {
        font-family: 'Inter', sans-serif !important;
        font-size: 14px !important;
        color: #1F2937 !important;
        line-height: 1.6 !important;
    }

    /* ── 3. App Header Banner ── */
    /*
     * FIX #2: Header contrast.
     * Streamlit injects headings wrapped in .stMarkdown > div > h1, which picks up
     * the global `h1 { color: #028174 }` rule at higher specificity than .app-banner h1.
     * We use the full specificity chain here to guarantee white text on the dark teal bg.
     */
    .app-banner {
        background: linear-gradient(135deg, #028174 0%, #026b60 100%);
        padding: 28px 32px 24px 32px;
        border-radius: 12px;
        margin-bottom: 28px;
        box-shadow: 0 4px 16px rgba(2, 129, 116, 0.2);
    }

    .app-banner h1,
    .app-banner .stMarkdown h1,
    .app-banner .stMarkdown div h1,
    .app-banner * h1 {
        color: #FFFFFF !important;
        margin: 0 0 6px 0 !important;
        font-size: 28px !important;
        font-weight: 700 !important;
        text-shadow: 0 1px 2px rgba(0,0,0,0.15);
    }

    .app-banner p,
    .app-banner .stMarkdown p,
    .app-banner * p {
        color: #FFFFFF !important;
        opacity: 0.88;
        margin: 0 !important;
        font-size: 14px !important;
        font-weight: 400;
    }

    .banner-inner {
        display: flex;
        align-items: center;
        gap: 20px;
    }

    .banner-icon {
        font-size: 40px;
        line-height: 1;
        flex-shrink: 0;
    }

    .banner-title {
        color: #FFFFFF !important;
        font-family: 'Sora', sans-serif !important;
        font-size: 26px !important;
        font-weight: 700 !important;
        margin: 0 0 4px 0 !important;
        text-shadow: 0 1px 2px rgba(0,0,0,0.15);
    }

    .banner-subtitle {
        color: rgba(255,255,255,0.88) !important;
        font-family: 'Inter', sans-serif !important;
        font-size: 14px !important;
        font-weight: 400 !important;
        margin: 0 !important;
    }

    .banner-badges {
        display: flex;
        gap: 8px;
        margin-top: 10px;
        flex-wrap: wrap;
    }

    .banner-badge {
        background: rgba(255,255,255,0.15);
        border: 1px solid rgba(255,255,255,0.3);
        color: #FFFFFF !important;
        font-size: 11px !important;
        font-weight: 600 !important;
        padding: 3px 10px;
        border-radius: 20px;
        font-family: 'Inter', sans-serif !important;
    }

    /* ── 4. Sidebar ── */
    /*
     * FIX #1: Broken sidebar toggle icon.
     * The broad `div[data-testid="stSidebar"] div { color: #FAFAF8 }` rule was overriding
     * the Material Symbols font color on the toggle button's <span> (which holds an icon
     * codepoint). We now use specific selectors for sidebar text elements only, and
     * explicitly exempt the toggle button and its children from color overrides.
     */
    div[data-testid="stSidebar"] {
        background-color: #028174 !important;
        border-right: 1px solid rgba(10, 182, 139, 0.4) !important;
    }

    /* Target text elements specifically — NOT all divs */
    div[data-testid="stSidebar"] h1,
    div[data-testid="stSidebar"] h2,
    div[data-testid="stSidebar"] h3,
    div[data-testid="stSidebar"] label,
    div[data-testid="stSidebar"] p,
    div[data-testid="stSidebar"] .stMarkdown p,
    div[data-testid="stSidebar"] .stMarkdown span:not([class*="material"]),
    div[data-testid="stSidebar"] > section > div > div > div {
        color: #FAFAF8 !important;
    }

    /* Explicitly preserve icon font on sidebar toggle button */
    button[data-testid="stSidebarCollapseButton"],
    button[data-testid="stSidebarCollapseButton"] *,
    button[data-testid="stSidebarNavToggleButton"],
    button[data-testid="stSidebarNavToggleButton"] *,
    [data-testid="stSidebar"] button[kind="header"],
    [data-testid="stSidebar"] button[kind="header"] * {
        color: #FAFAF8 !important;
        font-family: 'Material Symbols Rounded', 'Material Icons', sans-serif !important;
    }

    /* Sidebar selectbox and slider controls */
    div[data-testid="stSidebar"] div[data-baseweb="select"] > div {
        background-color: rgba(255, 255, 255, 0.12) !important;
        border: 1px solid rgba(255, 255, 255, 0.25) !important;
        color: #FAFAF8 !important;
        border-radius: 8px !important;
    }

    div[data-testid="stSidebar"] div[data-baseweb="select"] svg {
        fill: #FAFAF8 !important;
    }

    div[data-testid="stSidebar"] .stSlider [data-testid="stSliderThumb"] {
        background-color: #92DE8B !important;
    }

    div[data-testid="stSidebar"] .stSlider [data-testid="stSliderTrackFill"] {
        background-color: #0AB68B !important;
    }

    /* Sidebar info box — override Streamlit's default blue */
    div[data-testid="stSidebar"] div[data-testid="stNotification"],
    div[data-testid="stSidebar"] div[data-testid="stInfo"] {
        background-color: rgba(255, 255, 255, 0.12) !important;
        border: 1px solid rgba(255, 255, 255, 0.25) !important;
        border-left: 3px solid #92DE8B !important;
        color: #FAFAF8 !important;
        border-radius: 8px !important;
    }

    div[data-testid="stSidebar"] div[data-testid="stNotification"] p,
    div[data-testid="stSidebar"] div[data-testid="stInfo"] p,
    div[data-testid="stSidebar"] div[data-testid="stNotification"] span,
    div[data-testid="stSidebar"] div[data-testid="stInfo"] span,
    div[data-testid="stSidebar"] [data-testid="stAlert"] p,
    div[data-testid="stSidebar"] [data-testid="stAlert"] span {
        color: #FAFAF8 !important;
    }

    /* ── 5. Unified Card System ── */
    /*
     * FIX #6: One consistent card style used everywhere.
     * All content containers use this: white bg, 12px radius, subtle shadow, 24px padding.
     */
    .card {
        background-color: #FFFFFF !important;
        border: 1px solid #E8ECEF !important;
        border-radius: 12px !important;
        padding: 24px !important;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06), 0 4px 8px rgba(0,0,0,0.04) !important;
        margin-bottom: 20px !important;
    }

    /* Upload card variant — same card + dashed teal inner zone (dropzone indicator) */
    .card-upload {
        background-color: #FFFFFF !important;
        border: 1px solid #E8ECEF !important;
        border-radius: 12px !important;
        padding: 24px !important;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06), 0 4px 8px rgba(0,0,0,0.04) !important;
        margin-bottom: 20px !important;
    }

    /* Stat / metric mini card used in quick-stats row */
    .stat-card {
        background-color: #FFFFFF !important;
        border: 1px solid #E8ECEF !important;
        border-radius: 12px !important;
        padding: 20px 16px !important;
        text-align: center !important;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06) !important;
    }

    .stat-card-icon {
        font-size: 28px;
        display: block;
        margin-bottom: 6px;
    }

    .stat-card-value {
        font-family: 'Sora', sans-serif !important;
        font-size: 22px !important;
        font-weight: 700 !important;
        color: #028174 !important;
        display: block;
        line-height: 1.2;
    }

    .stat-card-label {
        font-size: 12px !important;
        color: #6B7280 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.06em !important;
        margin-top: 4px !important;
        display: block;
    }

    /* Metric dashboard card (larger, performance tab) */
    .metric-card {
        background-color: #FFFFFF !important;
        border: 1px solid #E8ECEF !important;
        border-radius: 12px !important;
        padding: 20px !important;
        text-align: center !important;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06) !important;
    }

    .metric-card-label {
        font-size: 11px !important;
        font-weight: 600 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.07em !important;
        color: #6B7280 !important;
        margin: 0 0 6px 0 !important;
    }

    .metric-card-value {
        font-family: 'Sora', sans-serif !important;
        font-size: 32px !important;
        font-weight: 700 !important;
        color: #028174 !important;
        line-height: 1;
        margin: 0 0 4px 0 !important;
    }

    .metric-card-sub {
        font-size: 12px !important;
        color: #9CA3AF !important;
        margin: 0 !important;
    }

    /* ── 6. File Uploader ── */
    /*
     * FIX #3: Duplicate "uploadUpload" label.
     * Streamlit renders the file uploader section label AND a separate drag-area button.
     * We style the outer wrapper subtly (no extra border — the card wrapper handles that)
     * and target only the inner dropzone section for the dashed teal border.
     * We do NOT inject ::before/::after pseudo-content that would duplicate labels.
     */
    div[data-testid="stFileUploader"] {
        background-color: transparent !important;
        border: none !important;
        padding: 0 !important;
    }

    div[data-testid="stFileUploader"] section {
        border: 2px dashed #0AB68B !important;
        border-radius: 10px !important;
        background-color: rgba(10, 182, 139, 0.03) !important;
        padding: 16px !important;
        transition: border-color 0.2s ease, background-color 0.2s ease !important;
    }

    div[data-testid="stFileUploader"] section:hover {
        border-color: #028174 !important;
        background-color: rgba(10, 182, 139, 0.07) !important;
    }

    div[data-testid="stFileUploadDropzone"] {
        background-color: transparent !important;
    }

    /* ── 7. Buttons ── */
    /* Primary action buttons — consistent radius, padding, hover */
    .stButton > button,
    .stDownloadButton > button {
        background-color: #028174 !important;
        color: #FAFAF8 !important;
        border: none !important;
        padding: 10px 20px !important;
        border-radius: 8px !important;
        font-family: 'Inter', sans-serif !important;
        font-weight: 600 !important;
        font-size: 14px !important;
        letter-spacing: 0.01em !important;
        transition: all 0.2s ease-in-out !important;
        width: 100% !important;
        box-shadow: 0 1px 3px rgba(2,129,116,0.2) !important;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        background-color: #0AB68B !important;
        box-shadow: 0 4px 12px rgba(10, 182, 139, 0.3) !important;
        transform: translateY(-1px) !important;
    }

    .stButton > button:active,
    .stDownloadButton > button:active {
        transform: translateY(0) !important;
        box-shadow: 0 1px 3px rgba(2,129,116,0.2) !important;
    }

    /* ── 8. Custom Info / Alert (replaces st.info blue) ── */
    /*
     * FIX #5: Replace Streamlit's default blue st.info() styling.
     * Used as a custom HTML div instead of st.info() in the code below.
     */
    .teal-info {
        background-color: #E8F7F1 !important;
        border-left: 4px solid #0AB68B !important;
        border-radius: 0 8px 8px 0 !important;
        padding: 14px 18px !important;
        color: #1F2937 !important;
        font-size: 14px !important;
        line-height: 1.6 !important;
        margin: 8px 0 16px 0 !important;
    }

    .teal-info strong {
        color: #028174 !important;
        font-weight: 600 !important;
    }

    /* Override any remaining Streamlit default alert colors globally */
    div[data-testid="stInfo"],
    div[data-testid="stAlert"][kind="info"],
    .stAlert[kind="info"] {
        background-color: #E8F7F1 !important;
        border-color: #0AB68B !important;
        color: #1F2937 !important;
    }

    /* ── 9. Status Badges ── */
    .status-pass {
        background-color: rgba(10, 182, 139, 0.1) !important;
        border: 2px solid #0AB68B !important;
        border-left: 6px solid #0AB68B !important;
        color: #028174 !important;
        padding: 14px 18px !important;
        border-radius: 8px !important;
        font-family: 'Sora', sans-serif !important;
        font-weight: 700 !important;
        font-size: 15px !important;
        text-align: center !important;
        margin-bottom: 16px !important;
        letter-spacing: 0.02em !important;
    }

    .status-fail {
        background-color: rgba(220, 38, 38, 0.06) !important;
        border: 2px solid #DC2626 !important;
        border-left: 6px solid #DC2626 !important;
        color: #991B1B !important;
        padding: 14px 18px !important;
        border-radius: 8px !important;
        font-family: 'Sora', sans-serif !important;
        font-weight: 700 !important;
        font-size: 15px !important;
        text-align: center !important;
        margin-bottom: 16px !important;
        letter-spacing: 0.02em !important;
    }

    /* ── 10. Defect Chips ── */
    .chips-header {
        font-size: 11px !important;
        font-weight: 600 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.07em !important;
        color: #6B7280 !important;
        margin: 0 0 10px 0 !important;
    }

    .chip-critical {
        display: inline-block !important;
        background-color: rgba(220, 38, 38, 0.08) !important;
        color: #B91C1C !important;
        font-weight: 600 !important;
        font-size: 12px !important;
        padding: 4px 12px !important;
        border-radius: 20px !important;
        border: 1px solid rgba(220, 38, 38, 0.25) !important;
        margin: 0 6px 6px 0 !important;
    }

    .chip-warning {
        display: inline-block !important;
        background-color: rgba(245, 158, 11, 0.08) !important;
        color: #B45309 !important;
        font-weight: 600 !important;
        font-size: 12px !important;
        padding: 4px 12px !important;
        border-radius: 20px !important;
        border: 1px solid rgba(245, 158, 11, 0.25) !important;
        margin: 0 6px 6px 0 !important;
    }

    /* ── 11. Tabs ── */
    div[data-baseweb="tab-list"] {
        border-bottom: 2px solid #E8ECEF !important;
        margin-bottom: 24px !important;
        gap: 8px !important;
        background: transparent !important;
    }

    div[data-baseweb="tab-list"] button {
        font-family: 'Inter', sans-serif !important;
        font-size: 14px !important;
        font-weight: 600 !important;
        color: #6B7280 !important;
        padding: 10px 16px !important;
        background: transparent !important;
        border: none !important;
        border-radius: 6px 6px 0 0 !important;
        transition: color 0.15s ease !important;
    }

    div[data-baseweb="tab-list"] button:hover {
        color: #028174 !important;
        background: rgba(2, 129, 116, 0.05) !important;
    }

    div[data-baseweb="tab-list"] button[aria-selected="true"] {
        color: #028174 !important;
        border-bottom: 3px solid #028174 !important;
    }

    /* ── 12. Table / Dataframe ── */
    div[data-testid="stDataFrame"] {
        border-radius: 8px !important;
        overflow: hidden !important;
        border: 1px solid #E8ECEF !important;
    }

    /* ── 13. Images ── */
    img {
        border-radius: 8px !important;
    }

    /* ── 14. Dividers ── */
    hr {
        border: none !important;
        border-top: 1px solid #E8ECEF !important;
        margin: 20px 0 !important;
    }

    /* ── 15. Section headers inside tabs ── */
    .section-label {
        font-family: 'Inter', sans-serif !important;
        font-size: 11px !important;
        font-weight: 600 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.08em !important;
        color: #9CA3AF !important;
        margin: 0 0 12px 0 !important;
    }

    /* ── 16. Footer ── */
    /*
     * FIX #8: Proper footer styling.
     */
    .app-footer {
        font-family: 'Inter', sans-serif !important;
        font-size: 12px !important;
        color: #9CA3AF !important;
        text-align: center !important;
        margin-top: 40px !important;
        padding: 20px 0 8px 0 !important;
        border-top: 1px solid #E8ECEF !important;
        line-height: 1.8 !important;
    }

    .app-footer a {
        color: #028174 !important;
        text-decoration: none !important;
        font-weight: 600 !important;
    }

    .app-footer a:hover {
        color: #0AB68B !important;
        text-decoration: underline !important;
    }

    /* ── 17. Streamlit element overrides / clean-up ── */
    /* Remove default red top-border from st.error */
    div[data-testid="stException"] {
        border-left: 4px solid #DC2626 !important;
        border-radius: 0 8px 8px 0 !important;
        background-color: rgba(220,38,38,0.06) !important;
    }

    /* Column containers — ensure transparent, no phantom boxes */
    div[data-testid="column"] {
        background: transparent !important;
        padding: 0 8px !important;
    }

    /* Remove Streamlit's default top-level padding that causes dead space */
    .main .block-container {
        padding-top: 1rem !important;
    }

    /* Spinner color override */
    div[data-testid="stSpinner"] > div {
        border-top-color: #028174 !important;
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
# FIX #2: Header uses raw HTML with inline styles to guarantee white text on dark
# teal — bypasses any Streamlit-injected h1/p color overrides entirely.
st.markdown("""
<div class="app-banner">
    <div class="banner-inner">
        <div class="banner-icon">&#128269;</div>
        <div>
            <div class="banner-title">Weld Defect Detection & Quality Certification</div>
            <div class="banner-subtitle">AI-Powered NDT Surface Integrity Auditing and Compliance Certification</div>
            <div class="banner-badges">
                <span class="banner-badge">YOLOv8</span>
                <span class="banner-badge">AWS D1.1</span>
                <span class="banner-badge">ISO 5817 Level B</span>
                <span class="banner-badge">PDF Certificate</span>
            </div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Quick-Stat Strip ──────────────────────────────────────────────────────────
# FIX #4: Replace the two empty white boxes with actual populated stat cards.
# These sit between the banner and the tab bar — giving the header-to-tabs
# transition a clear purpose and filling the dead space.
sc1, sc2, sc3, sc4 = st.columns(4)
with sc1:
    st.markdown("""
    <div class="stat-card">
        <span class="stat-card-icon">&#128200;</span>
        <span class="stat-card-value">33.1%</span>
        <span class="stat-card-label">mAP@0.5 (Optimized)</span>
    </div>""", unsafe_allow_html=True)
with sc2:
    st.markdown("""
    <div class="stat-card">
        <span class="stat-card-icon">&#127919;</span>
        <span class="stat-card-value">41.0%</span>
        <span class="stat-card-label">Precision</span>
    </div>""", unsafe_allow_html=True)
with sc3:
    st.markdown("""
    <div class="stat-card">
        <span class="stat-card-icon">&#128101;</span>
        <span class="stat-card-value">8</span>
        <span class="stat-card-label">Defect Classes</span>
    </div>""", unsafe_allow_html=True)
with sc4:
    st.markdown("""
    <div class="stat-card">
        <span class="stat-card-icon">&#128196;</span>
        <span class="stat-card-value">PDF</span>
        <span class="stat-card-label">Quality Certificate</span>
    </div>""", unsafe_allow_html=True)

st.markdown('<div style="height:24px"></div>', unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["Real-Time Inspection", "Model Metrics", "Compliance Standards"])

# ═══════════════════════════════════════════════════════════════════
# TAB 1 — REAL-TIME INSPECTION
# ═══════════════════════════════════════════════════════════════════
with tab1:
    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        # FIX #6: Use unified .card class — same border-radius, shadow, padding as all others
        st.markdown('<div class="card card-upload">', unsafe_allow_html=True)
        st.markdown('<div class="section-label">Weld Specimen Upload</div>', unsafe_allow_html=True)
        # FIX #3: Only the native st.file_uploader label is used — no custom ::before/overlay
        uploaded_file = st.file_uploader(
            "Drop a weld image here or browse",
            type=["jpg", "jpeg", "png"],
            label_visibility="visible"
        )
        if uploaded_file:
            st.markdown('<div style="height:12px"></div>', unsafe_allow_html=True)
            st.image(uploaded_file, caption="Raw Weld Specimen", use_column_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_right:
        if not uploaded_file:
            # FIX #5: Custom teal info card replaces st.info() blue default
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown('<div class="section-label">AI Automated Diagnostics</div>', unsafe_allow_html=True)
            st.markdown("""
            <div class="teal-info">
                <strong>Ready to inspect.</strong> Upload a weld image on the left to trigger
                the AI inspection pipeline. The model will detect surface defects, evaluate them
                against AWS D1.1 / ISO 5817 criteria, and generate a downloadable PDF certificate.
            </div>
            """, unsafe_allow_html=True)
            # FIX #7: Fill the dead space with a quick-reference guide so the panel feels complete
            st.markdown("""
            <div style="margin-top:16px;">
                <div class="section-label">Supported Defect Classes</div>
                <div style="display:flex;flex-wrap:wrap;gap:8px;margin-top:8px;">
                    <span class="chip-critical">Crack</span>
                    <span class="chip-critical">Lack of Fusion</span>
                    <span class="chip-critical">Burn-Through</span>
                    <span class="chip-warning">Porosity</span>
                    <span class="chip-warning">Undercut</span>
                    <span class="chip-warning">Overlap</span>
                    <span class="chip-warning">Slag Inclusion</span>
                    <span class="chip-warning">Spatter</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        elif not os.path.exists(MODEL_PATH):
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown('<div class="section-label">AI Automated Diagnostics</div>', unsafe_allow_html=True)
            st.error(
                f"Model weights not found at `{MODEL_PATH}`. "
                "Make sure `models/best.pt` exists in the repository."
            )
            st.markdown('</div>', unsafe_allow_html=True)

        else:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown('<div class="section-label">AI Automated Diagnostics</div>', unsafe_allow_html=True)

            with st.spinner("Analyzing weld structure — detecting defects..."):
                tmp_dir  = tempfile.mkdtemp()
                tmp_path = os.path.join(tmp_dir, uploaded_file.name)
                with open(tmp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                certifier = WeldQualityCertifier(MODEL_PATH, confidence_threshold=conf_threshold)
                report, annotated_bgr = certifier.analyze_weld(tmp_path)

                ann_path = os.path.join(tmp_dir, "annotated_" + uploaded_file.name)
                cv2.imwrite(ann_path, annotated_bgr)
                annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

                status = report["status"]
                if status == "PASS":
                    st.markdown(
                        '<div class="status-pass">CERTIFIED — PASS &nbsp;|&nbsp; Compliant with Quality Specifications</div>',
                        unsafe_allow_html=True
                    )
                else:
                    st.markdown(
                        '<div class="status-fail">REJECTED — FAIL &nbsp;|&nbsp; Defect Limit Exceeded</div>',
                        unsafe_allow_html=True
                    )

                st.image(annotated_rgb, caption="Bounding Box Analysis Overlay", use_column_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

            # Compliance log card
            st.markdown('<div class="card">', unsafe_allow_html=True)
            if report["reasons"]:
                st.markdown('<div class="chips-header">Compliance Log Details</div>', unsafe_allow_html=True)
                for reason in report["reasons"]:
                    css_cls = "chip-critical" if "Critical" in reason else "chip-warning"
                    prefix  = "FAIL" if "Critical" in reason else "WARNING"
                    st.markdown(
                        f'<span class="{css_cls}">{prefix}: {reason}</span>',
                        unsafe_allow_html=True
                    )
                st.markdown('<div style="height:16px"></div>', unsafe_allow_html=True)

            st.markdown('<div class="section-label">Defect Summary</div>', unsafe_allow_html=True)
            df = pd.DataFrame(
                [(cls, cnt) for cls, cnt in report["defect_counts"].items()],
                columns=["Defect Class", "Detected Count"]
            )
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.markdown('</div>', unsafe_allow_html=True)

            # Download card
            st.markdown('<div class="card">', unsafe_allow_html=True)
            pdf_path = os.path.join(tmp_dir, "weld_certificate.pdf")
            certifier.generate_pdf_report(report, ann_path, pdf_path)
            with open(pdf_path, "rb") as pdf_file:
                st.download_button(
                    label="Download PDF Quality Certificate",
                    data=pdf_file,
                    file_name=f"Certificate_{report['image_name']}.pdf",
                    mime="application/pdf"
                )
            st.markdown('</div>', unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════
# TAB 2 — MODEL METRICS
# ═══════════════════════════════════════════════════════════════════
with tab2:
    # Top metric cards
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="section-label">Performance Metric Dashboard</div>', unsafe_allow_html=True)
    st.markdown(f'<p style="margin:0 0 16px 0;color:#6B7280;font-size:13px;">Active model: <strong style="color:#028174;">{model_name_tag}</strong></p>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    metrics = [
        ("Precision", "41.0%", "Baseline: 32.2%"),
        ("Recall",    "36.2%", "Baseline: 24.4%"),
        ("mAP@0.5",  "33.1%", "Baseline: 21.3%"),
        ("F1-Score",  "38.4%", "Baseline: 27.8%"),
    ]
    for col, (label, value, sub) in zip([c1, c2, c3, c4], metrics):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-card-label">{label}</div>
                <div class="metric-card-value">{value}</div>
                <div class="metric-card-sub">{sub}</div>
            </div>""", unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # Per-class table
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="section-label">Per-Class mAP@0.5 Performance Matrix</div>', unsafe_allow_html=True)
    class_data = {
        "Class":       ["crack", "porosity", "undercut", "burn_through", "spatter", "overlap", "lack_of_fusion", "slag_inclusion"],
        "Precision":   [0.426, 0.334, 0.416, 0.582, 0.383, 0.320, 0.417, 0.402],
        "Recall":      [0.500, 0.377, 0.320, 0.597, 0.291, 0.354, 0.286, 0.171],
        "mAP@0.5":    [0.372, 0.312, 0.292, 0.611, 0.279, 0.294, 0.321, 0.170],
        "Severity":    ["Critical", "Medium", "High", "Critical", "Low", "Medium", "Critical", "High"],
    }
    st.dataframe(pd.DataFrame(class_data), use_container_width=True, hide_index=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # Training plots
    if os.path.exists(RUNS_DIR):
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="section-label">Training Convergence Visualizations</div>', unsafe_allow_html=True)
        img_col1, img_col2 = st.columns(2, gap="large")
        with img_col1:
            st.markdown('<p style="font-weight:600;color:#028174;margin-bottom:8px;">Confusion Matrix (Normalized)</p>', unsafe_allow_html=True)
            cm = os.path.join(RUNS_DIR, "confusion_matrix_normalized.png")
            if os.path.exists(cm):
                st.image(cm, use_column_width=True)
        with img_col2:
            st.markdown('<p style="font-weight:600;color:#028174;margin-bottom:8px;">Training Loss & mAP Curves</p>', unsafe_allow_html=True)
            res = os.path.join(RUNS_DIR, "results.png")
            if os.path.exists(res):
                st.image(res, use_column_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("""
        <div class="teal-info">
            Training curve plots are only available when running locally after completing model training.
            The plots include a normalized confusion matrix and convergence curves for loss and mAP.
        </div>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════
# TAB 3 — COMPLIANCE STANDARDS
# ═══════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="section-label">Industrial Compliance Specifications</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="teal-info" style="margin-bottom:20px;">
        The certification logic mirrors the acceptance criteria defined in
        <strong>AWS D1.1 Structural Welding Code</strong> and <strong>ISO 5817 Quality Level B</strong>.
    </div>
    """, unsafe_allow_html=True)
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
    """)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="section-label">How to Read the PDF Certificate</div>', unsafe_allow_html=True)
    st.markdown("""
1. **Header** — Specimen file name and image resolution
2. **Status Badge** — Green (PASS) or Red (FAIL)
3. **Failure Reasons** — Explicit rule triggered (e.g. "2 Crack(s) detected — Zero-Tolerance")
4. **Summary Table** — Instance counts and compliance status per class
5. **Annotated Overlay** — YOLO bounding boxes embedded for visual confirmation
    """)
    st.markdown('</div>', unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
# FIX #8: Styled footer with proper font size, muted color, top border divider.
st.markdown("""
<div class="app-footer">
    <p>Weld Defect Detection & Quality Certification System &nbsp;|&nbsp; Version 1.2.0</p>
    <p>Developed by <strong style="color:#028174;">abhinand nair</strong> &nbsp;&mdash;&nbsp;
    Independent Portfolio Project &nbsp;|&nbsp;
    Models: YOLOv8 Nano (Baseline) &amp; YOLOv8 Small (Optimized, 100 Epochs, AdamW)</p>
</div>
""", unsafe_allow_html=True)

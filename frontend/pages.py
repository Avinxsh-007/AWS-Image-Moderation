"""Section renderers for the Local Streamlit AI Image Moderation Dashboard."""

import html
from pathlib import Path
from typing import Callable, Dict, List

import pandas as pd
import streamlit as st

from frontend.charts import (
    build_activity_timeline_chart,
    build_category_distribution_chart,
    build_confidence_histogram,
    build_decision_breakdown_chart,
    build_single_prediction_chart,
)
from frontend.styles import (
    PALETTE,
    render_decision_badge,
    render_kpi_card,
    render_page_header,
)
from models.model_loader import is_model_downloaded
from services.decision_engine import ModerationThresholds
from services.interfaces import HistoryStoreProtocol, ModerationServiceProtocol
from utils.config import (
    DEFAULT_FLAG_THRESHOLD,
    DEFAULT_SAFE_THRESHOLD,
    LOCAL_MODEL_DIR,
    MODEL_ID,
    MODEL_LABELS,
    MODEL_LIMITATIONS_NOTE,
    TEST_DATA_DIR,
)
from utils.exceptions import ModerationAppError
from utils.image_utils import load_and_validate_image
from utils.memory_utils import get_available_ram_mb


def _records_to_dataframe(records: List[Dict]) -> pd.DataFrame:
    """Convert moderation records into a clean Pandas DataFrame."""
    if not records:
        return pd.DataFrame(
            columns=[
                "filename",
                "predicted_label",
                "confidence",
                "decision",
                "processing_time_ms",
                "timestamp",
            ]
        )
    return pd.DataFrame(records)


def _display_moderation_result_panel(record: Dict) -> None:
    """Render detailed moderation result card for a single analyzed record."""
    col_img, col_info = st.columns([1, 1.35], gap="large")

    with col_img:
        st.markdown('<div class="mod-card">', unsafe_allow_html=True)
        st.markdown("**Uploaded Image Preview**")
        local_path = record.get("local_image_path")
        if local_path and Path(local_path).is_file():
            st.image(local_path, caption=record["filename"], width="stretch")
        elif record.get("image_bytes"):
            st.image(record["image_bytes"], caption=record["filename"], width="stretch")
        else:
            st.info("Saved preview file is no longer present in test_data/.")
        width_str = record.get("width") or "?"
        height_str = record.get("height") or "?"
        mode_str = record.get("mode") or "RGB"
        st.caption(f"Dimensions: {width_str} × {height_str} px | Mode: {mode_str}")
        st.markdown("</div>", unsafe_allow_html=True)

    with col_info:
        badge_html = render_decision_badge(record["decision"])
        label_desc = MODEL_LABELS.get(record["predicted_label"], record["predicted_label"])
        st.markdown(
            f"""
            <div class="mod-card">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.75rem;">
                    <span style="font-size:1.05rem; font-weight:700; color:{PALETTE['text_main']};">
                        Moderation Verdict
                    </span>
                    {badge_html}
                </div>
                <p style="margin:0.35rem 0; color:{PALETTE['text_main']};">
                    <strong>Predicted Class:</strong> <code>{html.escape(record['predicted_label'])}</code>
                    <span style="color:{PALETTE['text_secondary']};">({html.escape(label_desc)})</span>
                </p>
                <p style="margin:0.35rem 0; color:{PALETTE['text_main']};">
                    <strong>Confidence Score:</strong> {record['confidence'] * 100:.2f}%
                </p>
                <p style="margin:0.35rem 0; color:{PALETTE['text_main']};">
                    <strong>Processing Time:</strong> {record['processing_time_ms']:.1f} ms
                </p>
                <p style="margin:0.35rem 0; color:{PALETTE['text_secondary']}; font-size:0.86rem;">
                    <strong>Analyzed At:</strong> {html.escape(record['timestamp'])}
                </p>
                <hr style="border:none; border-top:1px solid {PALETTE['border']}; margin:0.75rem 0;" />
                <p style="margin:0; color:{PALETTE['text_main']}; line-height:1.5;">
                    <strong>Moderation Result:</strong> {html.escape(record['explanation'])}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if record.get("all_scores"):
            st.plotly_chart(
                build_single_prediction_chart(record["all_scores"]),
                theme=None,
                width="stretch",
            )

    st.warning(
        f"**Important Scope & Safety Note:** {MODEL_LIMITATIONS_NOTE}",
        icon="⚠️",
    )


def render_dashboard_overview(store: HistoryStoreProtocol) -> None:
    """Render the Dashboard Overview page with persisted KPIs, charts, and recent history."""
    render_page_header(
        "Dashboard Overview",
        "Real-time telemetry across locally moderated image scans and SQLite threat logs.",
        kicker="SOC // TELEMETRY OVERVIEW",
    )

    summary = store.get_summary_metrics()
    total_count = summary["total"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Total Images Analysed", str(total_count), "Stored locally in SQLite", PALETTE["cyan"])
    with c2:
        render_kpi_card("Safe Classifications", str(summary["safe"]), "Met safe threshold", PALETTE["teal"])
    with c3:
        render_kpi_card("Flagged Classifications", str(summary["flagged"]), "Met flag threshold", "#F43F5E")
    with c4:
        render_kpi_card("Manual Review Queue", str(summary["review"]), "Uncertain / caution", "#F59E0B")

    if total_count == 0:
        st.info(
            "No moderation records are stored yet. "
            "Go to **Image Upload** in the top navigation bar to analyze your first image locally.",
            icon="🖼️",
        )
        return

    records = store.fetch_records()
    df = _records_to_dataframe(records)

    chart_col1, chart_col2 = st.columns([1.4, 1], gap="medium")
    with chart_col1:
        st.plotly_chart(build_activity_timeline_chart(df), theme=None, width="stretch")
    with chart_col2:
        st.plotly_chart(build_decision_breakdown_chart(df), theme=None, width="stretch")

    st.subheader("Recent Analysis History")
    recent_df = df.head(10)[
        ["filename", "predicted_label", "confidence", "decision", "processing_time_ms", "timestamp"]
    ].copy()
    recent_df["confidence"] = (recent_df["confidence"] * 100).map(lambda v: f"{v:.2f}%")
    recent_df["processing_time_ms"] = recent_df["processing_time_ms"].map(lambda v: f"{v:.1f} ms")
    recent_df.columns = [
        "Image Filename",
        "Predicted Class",
        "Confidence",
        "Decision",
        "Processing Time",
        "Timestamp",
    ]
    st.dataframe(recent_df, width="stretch", hide_index=True)


def render_image_upload(
    get_service_fn: Callable[[ModerationThresholds], ModerationServiceProtocol],
    thresholds: ModerationThresholds,
    store: HistoryStoreProtocol,
) -> None:
    """Render the Image Upload & Local Analysis page."""
    render_page_header(
        "Image Upload & Analysis",
        "Submit JPG, JPEG, PNG, or WEBP images for 100% local Falconsai ViT inference and moderation.",
        kicker="INGEST // LOCAL SCANNER",
    )

    st.caption(
        f"Active thresholds — Safe ≥ {thresholds.safe_threshold * 100:.0f}% | "
        f"Flagged ≥ {thresholds.flag_threshold * 100:.0f}% | "
        f"Ambiguity margin ≥ {thresholds.review_margin_threshold * 100:.0f}% | "
        f"NSFW caution floor ≥ {thresholds.unsafe_review_floor * 100:.0f}%"
    )

    uploaded_file = st.file_uploader(
        "Choose an image file (processed strictly on your laptop)",
        type=["jpg", "jpeg", "png", "webp"],
        help="Supported formats: JPG, JPEG, PNG, WEBP. Original files on your computer are never modified or uploaded externally.",
    )

    if uploaded_file is None:
        st.info("Select an image above to preview it and run local AI moderation.")
        return

    raw_bytes = uploaded_file.getvalue()

    col_preview, col_action = st.columns([1.1, 1], gap="large")
    with col_preview:
        try:
            preview_img = load_and_validate_image(raw_bytes)
            st.image(preview_img, caption=f"Preview: {uploaded_file.name}", width="stretch")
        except ModerationAppError as exc:
            st.error(f"Cannot preview uploaded image: {exc}")
            return

    with col_action:
        st.markdown('<div class="mod-card">', unsafe_allow_html=True)
        st.markdown("**Ready for Local AI Moderation**")
        st.write(f"**Filename:** `{uploaded_file.name}`")
        st.write(f"**Size:** {len(raw_bytes) / 1024:.1f} KB")
        st.write(f"**Resolution:** {preview_img.size[0]} × {preview_img.size[1]} px")
        st.write(f"**Model:** `{MODEL_ID}` (local ViT)")
        st.markdown("</div>", unsafe_allow_html=True)

        analyze_clicked = st.button(
            "Analyze Image Locally",
            type="primary",
            width="stretch",
        )

    if analyze_clicked:
        progress = st.progress(0, text="Starting local moderation pipeline...")
        try:
            with st.spinner("Running local AI model inference..."):
                progress.progress(25, text="1/3 Loading local Falconsai/nsfw_image_detection model...")
                service = get_service_fn(thresholds)

                progress.progress(55, text="2/3 Running local ViT inference & decision engine...")
                record = service.analyze_and_save(
                    raw_bytes=raw_bytes,
                    original_filename=uploaded_file.name,
                    thresholds=thresholds,
                    store=store,
                    test_data_dir=TEST_DATA_DIR,
                )
                record_for_preview = dict(record)
                record_for_preview["image_bytes"] = raw_bytes

                progress.progress(90, text="3/3 Saved copy in test_data/ and persisted result to SQLite...")
                st.session_state["latest_record"] = record_for_preview
                progress.progress(100, text="Analysis complete!")

            st.success(
                f"Analysis finished in {record['processing_time_ms']:.1f} ms — "
                f"Predicted Class: **{record['predicted_label']}** | "
                f"Confidence: **{record['confidence'] * 100:.2f}%** | "
                f"Decision: **{record['decision']}**"
            )
            st.divider()
            _display_moderation_result_panel(record_for_preview)
        except ModerationAppError as exc:
            progress.empty()
            st.error(f"Moderation error: {exc}")
        except Exception as exc:
            progress.empty()
            st.error(f"Unexpected error during local analysis: {exc}")


def render_moderation_results(store: HistoryStoreProtocol) -> None:
    """Render the dedicated Moderation Results inspection page."""
    render_page_header(
        "Moderation Results",
        "Inspect AI predicted classes, confidence scores, and policy decision explanations.",
        kicker="INSPECTION // VERDICT DETAILS",
    )

    records = store.fetch_records()
    if not records:
        st.info("No analysis results stored yet. Upload and analyze an image first.")
        return

    options = [
        f"#{rec['id']} — {rec['filename']} ({rec['predicted_label']} → {rec['decision']}, {rec['timestamp']})"
        for rec in records
    ]
    selected_idx = st.selectbox(
        "Select a persisted analysis record (newest first)",
        range(len(options)),
        format_func=lambda i: options[i],
    )
    _display_moderation_result_panel(records[selected_idx])


def render_moderation_history(store: HistoryStoreProtocol) -> None:
    """Render persistent SQLite-backed Moderation History with search, filtering, and safe clear."""
    render_page_header(
        "Moderation History",
        "Search, filter, and audit locally persisted moderation records (SQLite).",
        kicker="AUDIT // SQLITE LEDGER",
    )

    col_search, col_filter = st.columns([2, 1])
    with col_search:
        search_query = st.text_input("Search by filename", placeholder="e.g., sample_safe_test.png")
    with col_filter:
        decision_filter = st.multiselect(
            "Filter by decision",
            options=["SAFE", "FLAGGED", "REVIEW"],
            default=["SAFE", "FLAGGED", "REVIEW"],
        )

    records = store.fetch_records(search_query=search_query, decisions=decision_filter)

    if not records:
        st.info("No matching moderation records found in the local database.")
    else:
        df = _records_to_dataframe(records)
        display_df = df[
            ["id", "filename", "predicted_label", "confidence", "decision", "processing_time_ms", "timestamp"]
        ].copy()
        display_df["confidence"] = (display_df["confidence"] * 100).map(lambda v: f"{v:.2f}%")
        display_df["processing_time_ms"] = display_df["processing_time_ms"].map(lambda v: f"{v:.1f} ms")
        display_df.columns = [
            "ID",
            "Image Filename",
            "Predicted Class",
            "Confidence Score",
            "Final Decision",
            "Processing Time",
            "Analysis Timestamp",
        ]
        st.dataframe(display_df, width="stretch", hide_index=True)

    st.divider()
    with st.expander("Clear Stored Test Records & Saved Test Copies"):
        st.caption(
            "This deletes stored rows from local SQLite (`data/moderation_history.db`) "
            "and optionally deletes copies saved inside `test_data/`. Your original images "
            "stored elsewhere on your computer are never touched."
        )
        confirm_clear = st.checkbox(
            "I confirm I want to permanently clear stored moderation records from SQLite."
        )
        also_clear_images = st.checkbox(
            "Also delete saved test image copies inside test_data/",
            value=False,
        )
        if st.button("Clear Local Records", disabled=not confirm_clear):
            deleted_rows, deleted_files = store.clear_all_records(
                clear_test_images=also_clear_images,
                test_data_dir=TEST_DATA_DIR,
            )
            st.session_state["latest_record"] = None
            st.success(
                f"Cleared {deleted_rows} record(s) and {deleted_files} saved image copy/copies."
            )
            st.rerun()


def render_analytics(store: HistoryStoreProtocol) -> None:
    """Render Plotly analytics visualizations backed by persistent local SQLite data."""
    render_page_header(
        "Analytics",
        "Persistent threat, category, and confidence distributions across all local scans.",
        kicker="ANALYTICS // TELEMETRY CHARTS",
    )

    summary = store.get_summary_metrics()
    if summary["total"] == 0:
        st.info("Analyze at least one image in **Image Upload** to view analytics charts.")
        return

    records = store.fetch_records()
    df = _records_to_dataframe(records)

    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi_card("Total Images Processed", str(summary["total"]), "Persisted in SQLite", PALETTE["cyan"])
    with c2:
        render_kpi_card(
            "Average Confidence",
            f"{summary['avg_confidence'] * 100:.1f}%",
            "Across all stored runs",
            PALETTE["teal"],
        )
    with c3:
        render_kpi_card(
            "Avg Processing Time",
            f"{summary['avg_processing_time_ms']:.1f} ms",
            "Local PyTorch inference",
            PALETTE["electric_blue"],
        )

    row1_c1, row1_c2 = st.columns(2, gap="medium")
    with row1_c1:
        st.plotly_chart(build_decision_breakdown_chart(df), theme=None, width="stretch")
    with row1_c2:
        st.plotly_chart(build_category_distribution_chart(df), theme=None, width="stretch")

    row2_c1, row2_c2 = st.columns(2, gap="medium")
    with row2_c1:
        st.plotly_chart(build_confidence_histogram(df), theme=None, width="stretch")
    with row2_c2:
        st.plotly_chart(build_activity_timeline_chart(df), theme=None, width="stretch")


def render_settings(
    thresholds: ModerationThresholds,
    store: HistoryStoreProtocol,
    device_label: str = "CPU",
) -> None:
    """Render configurable moderation threshold controls and local system status."""
    render_page_header(
        "Settings",
        "Tune policy confidence thresholds for SAFE, FLAGGED, and REVIEW classification.",
        kicker="POLICY // THRESHOLD MATRIX",
    )

    col_cfg, col_status = st.columns([1.3, 1], gap="large")

    with col_cfg:
        st.markdown('<div class="mod-card">', unsafe_allow_html=True)
        st.subheader("Moderation Decision Thresholds")

        safe_thresh = st.slider(
            "SAFE Threshold (minimum confidence for normal)",
            min_value=0.50,
            max_value=0.99,
            value=float(thresholds.safe_threshold),
            step=0.01,
            help="If 'normal' confidence is below this threshold, the image goes to REVIEW.",
        )
        flag_thresh = st.slider(
            "FLAGGED Threshold (minimum confidence for nsfw)",
            min_value=0.30,
            max_value=0.99,
            value=float(thresholds.flag_threshold),
            step=0.01,
            help="If 'nsfw' meets or exceeds this threshold, the image is FLAGGED.",
        )
        margin_thresh = st.slider(
            "Ambiguity Margin Threshold (min gap between top 2 classes)",
            min_value=0.00,
            max_value=0.40,
            value=float(thresholds.review_margin_threshold),
            step=0.01,
            help="If the top two scores are closer than this gap, route to REVIEW.",
        )
        unsafe_floor = st.slider(
            "NSFW Caution Floor (max nsfw probability allowed for SAFE)",
            min_value=0.05,
            max_value=0.50,
            value=float(thresholds.unsafe_review_floor),
            step=0.01,
            help="Even if 'normal' wins, route to REVIEW if 'nsfw' exceeds this floor.",
        )

        btn_c1, btn_c2 = st.columns(2)
        with btn_c1:
            if st.button("Apply Thresholds", type="primary", width="stretch"):
                st.session_state["thresholds"] = ModerationThresholds(
                    safe_threshold=safe_thresh,
                    flag_threshold=flag_thresh,
                    review_margin_threshold=margin_thresh,
                    unsafe_review_floor=unsafe_floor,
                )
                st.success("Thresholds updated for subsequent analyses.")
        with btn_c2:
            if st.button("Reset to Defaults", width="stretch"):
                st.session_state["thresholds"] = ModerationThresholds(
                    safe_threshold=DEFAULT_SAFE_THRESHOLD,
                    flag_threshold=DEFAULT_FLAG_THRESHOLD,
                )
                st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    with col_status:
        summary = store.get_summary_metrics()
        model_ready = is_model_downloaded(LOCAL_MODEL_DIR)
        free_ram = get_available_ram_mb()
        ram_text = f"{free_ram:.0f} MB free" if free_ram is not None else "Unavailable"
        db_name = getattr(getattr(store, "db_path", None), "name", "moderation_history.db")

        st.markdown('<div class="mod-card">', unsafe_allow_html=True)
        st.subheader("Local Environment Status")
        st.write("**Active Backend:** `Local Mode (100% Offline)`")
        st.write(f"**Model ID:** `{MODEL_ID}`")
        st.write(
            f"**Local Cache Ready:** {'Yes (offline ready)' if model_ready else 'Downloads automatically on first run'}"
        )
        st.write(f"**Inference Device:** `{device_label.lower()}` (CPU supported; GPU optional)")
        st.write(f"**Available Physical RAM:** {ram_text}")
        st.write(f"**Local SQLite DB:** `{db_name}` ({summary['total']} record(s))")
        st.write("**AWS Integration:** Disabled in local version")
        st.markdown("</div>", unsafe_allow_html=True)


def render_about() -> None:
    """Render the About page explaining local architecture, model scope, and privacy."""
    render_page_header(
        "About This Application",
        "Standalone local AI image moderation platform powered by Falconsai/nsfw_image_detection.",
        kicker="SYSTEM // LOCAL ARCHITECTURE",
    )

    col1, col2 = st.columns([1.15, 1], gap="large")
    with col1:
        st.markdown('<div class="mod-card">', unsafe_allow_html=True)
        st.subheader("Local Architecture Pipeline")
        steps = [
            "1. Image Upload (JPG, JPEG, PNG, WEBP)",
            "2. Streamlit Cyber-SOC Frontend (Local Browser UI)",
            "3. Image Validation & Preprocessing (Pillow RGB & OpenCV)",
            "4. Local AI Model (Falconsai/nsfw_image_detection ViT on CPU/GPU)",
            "5. Class Prediction (normal vs nsfw) & Softmax Confidence",
            "6. Moderation Decision Engine (SAFE / FLAGGED / REVIEW)",
            "7. Local Result Storage (SQLite + test_data/)",
            "8. Dashboard & Plotly Analytics",
        ]
        for step in steps:
            st.markdown(f'<div class="arch-step">{html.escape(step)}</div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="mod-card">', unsafe_allow_html=True)
        st.subheader("Model Scope & Limitations")
        st.write(f"**Model:** `{MODEL_ID}` (`ViTForImageClassification`)")
        st.write("**Supported Classes:**")
        for key, desc in MODEL_LABELS.items():
            st.write(f"- `{key}`: {desc}")
        st.warning(MODEL_LIMITATIONS_NOTE, icon="⚠️")
        st.subheader("Privacy & Local Execution")
        st.write(
            "This local version uses **no paid APIs, no Amazon Rekognition, and no AWS services**. "
            "Model weights download automatically on first use into `local_models/` (excluded from Git), "
            "uploaded test copies stay in `test_data/`, and moderation history is stored locally in `data/moderation_history.db`."
        )
        st.markdown("</div>", unsafe_allow_html=True)

"""Section renderers for the Unified Local AI & AWS Cloud Moderation Dashboard."""

import html
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pandas as pd
import streamlit as st

from aws_lambda.rekognition_policy import REKOGNITION_LIMITATIONS_NOTE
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
    render_mode_badge,
    render_page_header,
)
from models.model_loader import is_model_downloaded
from services.decision_engine import ModerationThresholds
from services.interfaces import HistoryStoreProtocol, ModerationServiceProtocol
from utils.aws_config import AWSConfig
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


def _infer_record_mode(record: Dict[str, Any], default_mode: str = "local") -> str:
    explicit = str(record.get("processing_mode") or "").strip().lower()
    if explicit in ("local", "aws"):
        return explicit
    model_id = str(record.get("model_id") or "").lower()
    if "rekognition" in model_id or record.get("s3_key"):
        return "aws"
    return default_mode


def _extract_rekognition_labels(record: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Return normalized Rekognition label rows without fabricating safe labels."""
    raw_list = record.get("rekognition_labels") or record.get("moderation_labels") or []
    rows: List[Dict[str, Any]] = []
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or item.get("Name") or "").strip()
        if not name:
            continue
        parent = str(item.get("parent_name") or item.get("ParentName") or "").strip()
        raw_conf = item.get("raw_confidence")
        if raw_conf is None:
            raw_conf = item.get("Confidence")
        pct = float(raw_conf) if raw_conf is not None else float(item.get("confidence", 0.0)) * 100.0
        rows.append(
            {
                "Label": name,
                "Parent Category": parent or "—",
                "Rekognition Confidence": f"{pct:.2f}%",
                "_raw_pct": pct,
            }
        )

    if not rows:
        for lbl, score in (record.get("all_scores") or {}).items():
            if lbl in ("safe_normal", "normal"):
                continue
            pct = float(score) * 100.0
            rows.append(
                {
                    "Label": str(lbl),
                    "Parent Category": "—",
                    "Rekognition Confidence": f"{pct:.2f}%",
                    "_raw_pct": pct,
                }
            )

    rows.sort(key=lambda r: r["_raw_pct"], reverse=True)
    return rows


def _has_real_rekognition_labels(record: Dict[str, Any]) -> bool:
    return len(_extract_rekognition_labels(record)) > 0


def _format_confidence_cell(record: Dict[str, Any], default_mode: str = "local") -> str:
    mode = _infer_record_mode(record, default_mode=default_mode)
    if mode == "aws":
        if _has_real_rekognition_labels(record):
            return f"{float(record.get('confidence', 0.0)) * 100:.2f}% (Label)"
        return "No labels detected"
    return f"{float(record.get('confidence', 0.0)) * 100:.2f}% (Softmax)"


def _records_to_dataframe(records: List[Dict], default_mode: str = "local") -> pd.DataFrame:
    """Convert moderation records into a clean Pandas DataFrame with mode metadata."""
    if not records:
        return pd.DataFrame(
            columns=[
                "filename",
                "predicted_label",
                "confidence",
                "decision",
                "processing_time_ms",
                "timestamp",
                "processing_mode",
                "has_detected_labels",
            ]
        )
    enriched: List[Dict[str, Any]] = []
    for rec in records:
        item = dict(rec)
        mode = _infer_record_mode(item, default_mode=default_mode)
        item["processing_mode"] = mode
        item["has_detected_labels"] = (
            _has_real_rekognition_labels(item) if mode == "aws" else True
        )
        enriched.append(item)
    return pd.DataFrame(enriched)


def _display_moderation_result_panel(
    record: Dict[str, Any],
    image_fetcher: Optional[Callable[[str], bytes]] = None,
    default_mode: str = "local",
) -> None:
    """Render detailed moderation result card for Local AI or AWS Rekognition records."""
    record_mode = _infer_record_mode(record, default_mode=default_mode)
    col_img, col_info = st.columns([1, 1.35], gap="large")

    with col_img:
        st.markdown('<div class="mod-card">', unsafe_allow_html=True)
        st.markdown("**Uploaded Image Preview**")
        local_path = record.get("local_image_path")
        s3_key = record.get("s3_key")
        if local_path and Path(local_path).is_file():
            st.image(local_path, caption=record["filename"], width="stretch")
        elif record.get("image_bytes"):
            st.image(record["image_bytes"], caption=record["filename"], width="stretch")
        elif s3_key and image_fetcher is not None:
            try:
                img_bytes = image_fetcher(s3_key)
                st.image(img_bytes, caption=record["filename"], width="stretch")
            except Exception as exc:
                st.info(f"Unable to fetch S3 preview ({s3_key}): {exc}")
        else:
            st.info("Preview image is stored remotely or no longer cached locally.")
        width_str = record.get("width") or "?"
        height_str = record.get("height") or "?"
        mode_str = record.get("mode") or "N/A"
        st.caption(f"Dimensions: {width_str} × {height_str} px | Mode: {mode_str}")
        st.markdown("</div>", unsafe_allow_html=True)

    with col_info:
        badge_html = render_decision_badge(record.get("decision", "REVIEW"))
        mode_html = render_mode_badge(record_mode)
        status_text = html.escape(str(record.get("processing_status") or "Completed"))
        proc_ms = float(record.get("processing_time_ms") or 0.0)
        timestamp_str = html.escape(str(record.get("timestamp") or ""))
        explanation_str = html.escape(str(record.get("explanation") or ""))

        if record_mode == "aws":
            rek_rows = _extract_rekognition_labels(record)
            if rek_rows:
                top_label = html.escape(rek_rows[0]["Label"])
                top_conf = html.escape(rek_rows[0]["Rekognition Confidence"])
                prediction_block = (
                    f"<p style='margin:0.35rem 0; color:{PALETTE['text_main']};'>"
                    f"<strong>Top Detected Label:</strong> <code>{top_label}</code> "
                    f"<span style='color:{PALETTE['text_secondary']};'>(Amazon Rekognition)</span></p>"
                    f"<p style='margin:0.35rem 0; color:{PALETTE['text_main']};'>"
                    f"<strong>Label Confidence (0–100%):</strong> {top_conf} "
                    f"<span style='color:{PALETTE['text_secondary']};'>(independent label score, not Softmax)</span></p>"
                )
            else:
                prediction_block = (
                    f"<p style='margin:0.35rem 0; color:{PALETTE['text_main']};'>"
                    f"<strong>Detected Moderation Labels:</strong> <code>None detected</code></p>"
                    f"<p style='margin:0.35rem 0; color:{PALETTE['text_secondary']}; font-size:0.88rem;'>"
                    f"<strong>Confidence Info:</strong> Amazon Rekognition returned zero unsafe/suggestive "
                    f"labels above the sensitivity threshold. Absence of labels is not a Softmax safety percentage.</p>"
                )
        else:
            pred_label = str(record.get("predicted_label") or "unknown")
            label_desc = MODEL_LABELS.get(pred_label, pred_label)
            conf_pct = float(record.get("confidence", 0.0)) * 100.0
            prediction_block = (
                f"<p style='margin:0.35rem 0; color:{PALETTE['text_main']};'>"
                f"<strong>Predicted Class:</strong> <code>{html.escape(pred_label)}</code> "
                f"<span style='color:{PALETTE['text_secondary']};'>({html.escape(label_desc)})</span></p>"
                f"<p style='margin:0.35rem 0; color:{PALETTE['text_main']};'>"
                f"<strong>Model Confidence (Softmax):</strong> {conf_pct:.2f}% "
                f"<span style='color:{PALETTE['text_secondary']};'>(2-class Softmax probability)</span></p>"
            )

        st.markdown(
            f"""
            <div class="mod-card">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem; margin-bottom:0.75rem;">
                    <span style="font-size:1.05rem; font-weight:700; color:{PALETTE['text_main']};">
                        Moderation Verdict
                    </span>
                    <div style="display:flex; gap:0.45rem; align-items:center; flex-wrap:wrap;">
                        {mode_html}
                        {badge_html}
                    </div>
                </div>
                {prediction_block}
                <p style="margin:0.35rem 0; color:{PALETTE['text_main']};">
                    <strong>Processing Status:</strong> {status_text}
                </p>
                <p style="margin:0.35rem 0; color:{PALETTE['text_main']};">
                    <strong>Processing Time:</strong> {proc_ms:.1f} ms
                </p>
                <p style="margin:0.35rem 0; color:{PALETTE['text_secondary']}; font-size:0.86rem;">
                    <strong>Analyzed At:</strong> {timestamp_str}
                </p>
                <hr style="border:none; border-top:1px solid {PALETTE['border']}; margin:0.75rem 0;" />
                <p style="margin:0; color:{PALETTE['text_main']}; line-height:1.5;">
                    <strong>Moderation Result:</strong> {explanation_str}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if record_mode == "aws":
            rek_rows = _extract_rekognition_labels(record)
            if rek_rows:
                st.markdown("**Detected Amazon Rekognition Moderation Labels**")
                rek_df = pd.DataFrame(rek_rows)[["Label", "Parent Category", "Rekognition Confidence"]]
                st.dataframe(rek_df, width="stretch", hide_index=True)

            fig = build_single_prediction_chart(
                record.get("all_scores") or {},
                mode="aws",
                rekognition_labels=record.get("rekognition_labels") or record.get("moderation_labels"),
            )
            if fig is not None:
                st.plotly_chart(fig, theme=None, width="stretch")
            else:
                st.info(
                    "No moderation labels were detected by Amazon Rekognition above the active "
                    "sensitivity threshold, so no label-confidence bars are plotted.",
                    icon="ℹ️",
                )
        else:
            fig = build_single_prediction_chart(record.get("all_scores") or {}, mode="local")
            if fig is not None:
                st.plotly_chart(fig, theme=None, width="stretch")

    limitation_text = record.get("limitations_note") or (
        REKOGNITION_LIMITATIONS_NOTE if record_mode == "aws" else MODEL_LIMITATIONS_NOTE
    )
    st.warning(f"**Important Scope & Safety Note:** {limitation_text}", icon="⚠️")


def render_dashboard_overview(
    store: HistoryStoreProtocol,
    backend_mode: str = "local",
    aws_error: Optional[str] = None,
) -> None:
    """Render the Dashboard Overview page with persisted KPIs, charts, and recent history."""
    storage_note = "Stored in S3 + Athena" if backend_mode == "aws" else "Stored locally in SQLite"
    subtitle = (
        "Real-time telemetry across S3 + Lambda + Rekognition scans queried via Amazon Athena."
        if backend_mode == "aws"
        else "Real-time telemetry across locally moderated image scans and SQLite threat logs."
    )
    render_page_header(
        "Dashboard Overview",
        subtitle,
        kicker="SOC // AWS CLOUD TELEMETRY" if backend_mode == "aws" else "SOC // LOCAL TELEMETRY",
    )

    if aws_error:
        st.error(f"AWS Athena/S3 query error: {aws_error}")
        return

    if backend_mode == "aws" and hasattr(store, "invalidate_cache"):
        if st.button("🔄 Refresh AWS Data", help="Fetch latest records directly from Amazon Athena"):
            store.invalidate_cache()
            st.rerun()

    summary = store.get_summary_metrics()
    total_count = summary["total"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Total Images Analysed", str(total_count), storage_note, PALETTE["cyan"])
    with c2:
        render_kpi_card("Safe Classifications", str(summary["safe"]), "Met safe threshold", PALETTE["teal"])
    with c3:
        render_kpi_card("Flagged Classifications", str(summary["flagged"]), "Met flag threshold", "#F43F5E")
    with c4:
        render_kpi_card("Manual Review Queue", str(summary["review"]), "Uncertain / caution", "#F59E0B")

    if total_count == 0:
        st.info(
            "No moderation records are stored yet. "
            "Go to **Image Upload** in the top navigation bar to analyze your first image.",
            icon="🖼️",
        )
        return

    records = store.fetch_records()
    df = _records_to_dataframe(records, default_mode=backend_mode)

    chart_col1, chart_col2 = st.columns([1.4, 1], gap="medium")
    with chart_col1:
        st.plotly_chart(build_activity_timeline_chart(df), theme=None, width="stretch")
    with chart_col2:
        st.plotly_chart(build_decision_breakdown_chart(df), theme=None, width="stretch")

    st.subheader("Recent Analysis History")
    recent_rows = records[:10]
    recent_df = pd.DataFrame(
        [
            {
                "Mode": _infer_record_mode(r, default_mode=backend_mode).upper(),
                "Image Filename": r.get("filename", ""),
                "Predicted / Top Label": (
                    "None detected"
                    if _infer_record_mode(r, backend_mode) == "aws" and not _has_real_rekognition_labels(r)
                    else r.get("predicted_label", "")
                ),
                "Confidence / Score Info": _format_confidence_cell(r, default_mode=backend_mode),
                "Decision": r.get("decision", ""),
                "Processing Time": f"{float(r.get('processing_time_ms') or 0.0):.1f} ms",
                "Timestamp": r.get("timestamp", ""),
            }
            for r in recent_rows
        ]
    )
    st.dataframe(recent_df, width="stretch", hide_index=True)


def render_image_upload(
    get_service_fn: Callable[[ModerationThresholds], ModerationServiceProtocol],
    thresholds: ModerationThresholds,
    store: HistoryStoreProtocol,
    backend_mode: str = "local",
    aws_config: Optional[AWSConfig] = None,
    aws_error: Optional[str] = None,
) -> None:
    """Render the Image Upload & Analysis page for Local AI Mode or AWS Cloud Mode."""
    subtitle = (
        "Upload JPG, JPEG, PNG, or WEBP assets to Amazon S3 for event-driven Lambda + Rekognition moderation."
        if backend_mode == "aws"
        else "Submit JPG, JPEG, PNG, or WEBP images for 100% local Falconsai ViT inference and moderation."
    )
    render_page_header(
        "Image Upload & Analysis",
        subtitle,
        kicker="INGEST // AWS S3 PIPELINE" if backend_mode == "aws" else "INGEST // LOCAL SCANNER",
    )

    if aws_error:
        st.error(f"AWS Cloud Mode is not ready: {aws_error}")
        st.info("Switch to **🖥️ Local AI Mode** above to run inference locally, or check **Settings**.")
        return

    if backend_mode == "aws":
        st.caption(
            f"Active AWS Rekognition thresholds — Safe sensitivity ≥ {thresholds.safe_threshold * 100:.0f}% | "
            f"Flagged ≥ {thresholds.flag_threshold * 100:.0f}% | "
            f"Review floor ≥ {thresholds.unsafe_review_floor * 100:.0f}%"
        )
    else:
        st.caption(
            f"Active Falconsai thresholds — Safe ≥ {thresholds.safe_threshold * 100:.0f}% | "
            f"Flagged ≥ {thresholds.flag_threshold * 100:.0f}% | "
            f"Ambiguity margin ≥ {thresholds.review_margin_threshold * 100:.0f}% | "
            f"NSFW caution floor ≥ {thresholds.unsafe_review_floor * 100:.0f}%"
        )

    uploader_label = (
        "Choose an image file (validated locally, then uploaded to private Amazon S3)"
        if backend_mode == "aws"
        else "Choose an image file (processed strictly on your laptop)"
    )
    uploaded_file = st.file_uploader(
        uploader_label,
        type=["jpg", "jpeg", "png", "webp"],
        help="Supported formats: JPG, JPEG, PNG, WEBP. Original files on your computer are never modified.",
    )

    def _render_pending_aws_job() -> None:
        pending_job = st.session_state.get("pending_aws_job") if backend_mode == "aws" else None
        if not pending_job:
            return
        st.info(
            f"Pending AWS Lambda job for `{pending_job.get('filename', 'uploaded image')}` "
            f"(`{pending_job.get('result_key', '')}`).",
            icon="⏳",
        )
        if st.button("🔄 Check Pending AWS Result", key="check_pending_aws_result"):
            try:
                service = get_service_fn(thresholds)
                if hasattr(service, "check_result"):
                    found = service.check_result(pending_job["result_key"])
                    if found is not None:
                        found.setdefault("processing_mode", "aws")
                        found.setdefault("processing_status", "Completed")
                        st.session_state["latest_record"] = found
                        st.session_state.pop("pending_aws_job", None)
                        if hasattr(store, "invalidate_cache"):
                            store.invalidate_cache()
                        st.success("AWS Lambda result is ready!")
                        _display_moderation_result_panel(found, default_mode="aws")
                    else:
                        st.info("Still waiting for AWS Lambda to finish writing the result JSON.")
            except Exception as exc:
                st.error(f"Error checking pending result: {exc}")

    if uploaded_file is None:
        st.info("Select an image above to preview it and run moderation.")
        _render_pending_aws_job()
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
        st.markdown(
            "**Ready for AWS S3 + Rekognition Moderation**"
            if backend_mode == "aws"
            else "**Ready for Local AI Moderation**"
        )
        st.write(f"**Filename:** `{uploaded_file.name}`")
        st.write(f"**Size:** {len(raw_bytes) / 1024:.1f} KB")
        st.write(f"**Resolution:** {preview_img.size[0]} × {preview_img.size[1]} px")
        if backend_mode == "aws":
            bucket_name = aws_config.s3_bucket if aws_config else "configured S3 bucket"
            region_name = aws_config.region if aws_config else "ap-south-1"
            st.write("**Engine:** `AWS Lambda + Amazon Rekognition`")
            st.write(f"**Destination:** `s3://{bucket_name}/uploads/` (`{region_name}`)")
            if Path(uploaded_file.name).suffix.lower() == ".webp":
                st.caption("WebP will be converted to PNG before S3 upload for Rekognition compatibility.")
        else:
            st.write(f"**Model:** `{MODEL_ID}` (local ViT)")
        st.markdown("</div>", unsafe_allow_html=True)

        analyze_clicked = st.button(
            "Upload & Analyze on AWS" if backend_mode == "aws" else "Analyze Image Locally",
            type="primary",
            width="stretch",
        )

    if analyze_clicked:
        progress = st.progress(0, text="Starting moderation pipeline...")
        try:
            spinner_text = (
                "Uploading to S3 and awaiting asynchronous Lambda + Rekognition verdict..."
                if backend_mode == "aws"
                else "Running local AI model inference..."
            )
            with st.spinner(spinner_text):
                progress.progress(
                    25,
                    text=(
                        "1/3 Initializing AWS S3 moderation service..."
                        if backend_mode == "aws"
                        else "1/3 Loading local Falconsai/nsfw_image_detection model..."
                    ),
                )
                service = get_service_fn(thresholds)

                progress.progress(
                    55,
                    text=(
                        "2/3 Uploading to S3 uploads/ and polling Lambda results/..."
                        if backend_mode == "aws"
                        else "2/3 Running local ViT inference & decision engine..."
                    ),
                )
                if backend_mode == "aws":
                    def _update_poll_progress(elapsed_sec: float, timeout_sec: float) -> None:
                        pct = min(88, 55 + int((elapsed_sec / max(timeout_sec, 1.0)) * 33))
                        progress.progress(
                            pct,
                            text=f"2/3 Waiting for AWS Lambda + Rekognition... ({elapsed_sec:.0f}s / {timeout_sec:.0f}s)",
                        )

                    record = service.analyze_and_save(
                        raw_bytes=raw_bytes,
                        original_filename=uploaded_file.name,
                        thresholds=thresholds,
                        store=store,
                        test_data_dir=TEST_DATA_DIR,
                        status_callback=_update_poll_progress,
                    )
                else:
                    record = service.analyze_and_save(
                        raw_bytes=raw_bytes,
                        original_filename=uploaded_file.name,
                        thresholds=thresholds,
                        store=store,
                        test_data_dir=TEST_DATA_DIR,
                    )
                record_for_preview = dict(record)
                record_for_preview["image_bytes"] = raw_bytes
                record_for_preview.setdefault("processing_mode", backend_mode)
                record_for_preview.setdefault("processing_status", "Completed")

                progress.progress(
                    90,
                    text=(
                        "3/3 Lambda JSON stored in S3 results/ (queryable via Athena)..."
                        if backend_mode == "aws"
                        else "3/3 Saved copy in test_data/ and persisted result to SQLite..."
                    ),
                )
                st.session_state["latest_record"] = record_for_preview
                if hasattr(store, "invalidate_cache"):
                    store.invalidate_cache()
                progress.progress(100, text="Analysis complete!")

            st.success(
                f"Analysis finished in {float(record['processing_time_ms']):.1f} ms — "
                f"Mode: **{backend_mode.upper()}** | Decision: **{record['decision']}**"
            )
            st.divider()
            _display_moderation_result_panel(record_for_preview, default_mode=backend_mode)
        except ModerationAppError as exc:
            progress.empty()
            err_msg = str(exc)
            upload_key = getattr(exc, "upload_key", None)
            result_key = getattr(exc, "result_key", None)
            if backend_mode == "aws" and (result_key or "timed out" in err_msg.lower()):
                if upload_key and result_key:
                    st.session_state["pending_aws_job"] = {
                        "upload_key": upload_key,
                        "result_key": result_key,
                        "filename": uploaded_file.name,
                    }
                st.warning(
                    f"**Pending AWS Lambda Processing:** {err_msg}\n\n"
                    f"Uploaded key: `{upload_key or 'uploads/...'}` | Expected result: `{result_key or 'results/...'}`\n\n"
                    "Avoid re-uploading immediately (to prevent duplicate Rekognition charges). "
                    "Use **Check Pending Result** below or **🔄 Refresh AWS Data** on Dashboard Overview.",
                    icon="⏳",
                )
            else:
                st.error(f"Moderation error: {exc}")
        except Exception as exc:
            progress.empty()
            st.error(f"Unexpected error during analysis: {exc}")

    _render_pending_aws_job()


def render_moderation_results(
    store: HistoryStoreProtocol,
    image_fetcher: Optional[Callable[[str], bytes]] = None,
    backend_mode: str = "local",
    aws_error: Optional[str] = None,
) -> None:
    """Render the dedicated Moderation Results inspection page."""
    render_page_header(
        "Moderation Results",
        "Inspect AI detections, model-specific confidence scores, and policy explanations.",
        kicker="INSPECTION // VERDICT DETAILS",
    )

    if aws_error:
        st.error(f"Unable to load AWS Moderation Results: {aws_error}")
        return

    records = store.fetch_records()
    latest = st.session_state.get("latest_record")
    if not records and latest is not None and _infer_record_mode(latest, backend_mode) == backend_mode:
        records = [latest]

    if not records:
        st.info("No analysis results stored yet. Upload and analyze an image first.")
        return

    options = [
        f"#{rec.get('id', '?')} [{_infer_record_mode(rec, backend_mode).upper()}] — "
        f"{rec['filename']} ({rec['decision']}, {rec['timestamp']})"
        for rec in records
    ]
    selected_idx = st.selectbox(
        "Select an analysis record (newest first)",
        range(len(options)),
        format_func=lambda i: options[i],
    )
    _display_moderation_result_panel(
        records[selected_idx],
        image_fetcher=image_fetcher,
        default_mode=backend_mode,
    )


def render_moderation_history(
    store: HistoryStoreProtocol,
    backend_mode: str = "local",
    aws_error: Optional[str] = None,
) -> None:
    """Render persistent Moderation History with search, filtering, and safe clear."""
    ledger_label = "Amazon Athena + S3" if backend_mode == "aws" else "SQLite"
    render_page_header(
        "Moderation History",
        f"Search, filter, and audit persisted moderation records ({ledger_label}).",
        kicker="AUDIT // ATHENA LEDGER" if backend_mode == "aws" else "AUDIT // SQLITE LEDGER",
    )

    if aws_error:
        st.error(f"AWS Athena query failed: {aws_error}")
        return

    if backend_mode == "aws" and hasattr(store, "invalidate_cache"):
        if st.button("🔄 Refresh AWS Data", help="Query latest S3 JSON records via Amazon Athena"):
            store.invalidate_cache()
            st.rerun()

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
        empty_msg = (
            "No matching moderation records found in Amazon Athena."
            if backend_mode == "aws"
            else "No matching moderation records found in the local database."
        )
        st.info(empty_msg)
    else:
        display_df = pd.DataFrame(
            [
                {
                    "ID": rec.get("id", ""),
                    "Mode": _infer_record_mode(rec, default_mode=backend_mode).upper(),
                    "Image Filename": rec.get("filename", ""),
                    "Predicted / Top Label": (
                        "None detected"
                        if _infer_record_mode(rec, backend_mode) == "aws" and not _has_real_rekognition_labels(rec)
                        else rec.get("predicted_label", "")
                    ),
                    "Confidence / Score Info": _format_confidence_cell(rec, default_mode=backend_mode),
                    "Final Decision": rec.get("decision", ""),
                    "Processing Time": f"{float(rec.get('processing_time_ms') or 0.0):.1f} ms",
                    "Analysis Timestamp": rec.get("timestamp", ""),
                }
                for rec in records
            ]
        )
        st.dataframe(display_df, width="stretch", hide_index=True)

    st.divider()
    with st.expander("Clear Stored Test Records & Saved Test Copies"):
        if backend_mode == "aws":
            st.caption(
                "⚠️ Caution: Only clear if you intend to delete test objects under your configured "
                "S3 `results/` prefix (and optionally `uploads/`). Existing test records in S3 will be permanently removed."
            )
            confirm_label = "I confirm I want to permanently clear stored moderation records from S3."
            images_label = "Also delete uploaded test images from the S3 uploads prefix"
            clear_btn_label = "Clear S3 Records"
        else:
            st.caption(
                "This deletes stored rows from local SQLite (`data/moderation_history.db`) "
                "and optionally deletes copies saved inside `test_data/`. Your original images "
                "stored elsewhere on your computer are never touched."
            )
            confirm_label = "I confirm I want to permanently clear stored moderation records from SQLite."
            images_label = "Also delete saved test image copies inside test_data/"
            clear_btn_label = "Clear Local Records"

        confirm_clear = st.checkbox(confirm_label)
        also_clear_images = st.checkbox(images_label, value=False)
        if st.button(clear_btn_label, disabled=not confirm_clear):
            deleted_rows, deleted_files = store.clear_all_records(
                clear_test_images=also_clear_images,
                test_data_dir=TEST_DATA_DIR,
            )
            st.session_state["latest_record"] = None
            st.success(
                f"Cleared {deleted_rows} record(s) and {deleted_files} saved image copy/copies."
            )
            st.rerun()


def render_analytics(
    store: HistoryStoreProtocol,
    backend_mode: str = "local",
    aws_error: Optional[str] = None,
) -> None:
    """Render Plotly analytics visualizations backed by persistent storage."""
    render_page_header(
        "Analytics",
        "Persistent threat, category, and confidence distributions across stored scans.",
        kicker="ANALYTICS // TELEMETRY CHARTS",
    )

    if aws_error:
        st.error(f"AWS Athena analytics unavailable: {aws_error}")
        return

    summary = store.get_summary_metrics()
    if summary["total"] == 0:
        st.info("Analyze at least one image in **Image Upload** to view analytics charts.")
        return

    records = store.fetch_records()
    df = _records_to_dataframe(records, default_mode=backend_mode)

    if backend_mode == "aws":
        st.info(
            "**Score Distinction:** Amazon Rekognition reports independent label confidence (`0–100%`) "
            "only when a moderation label is detected. Records with zero detected labels are excluded "
            "from label-confidence averages and histograms so no fabricated safety scores are shown.",
            icon="ℹ️",
        )
        labeled_df = df[df["has_detected_labels"] == True]  # noqa: E712
        conf_kpi_label = "Detected-Label Avg Confidence"
        conf_kpi_val = (
            f"{float(labeled_df['confidence'].mean()) * 100:.1f}%"
            if not labeled_df.empty
            else "No labels"
        )
        conf_kpi_foot = (
            f"Across {len(labeled_df)} labeled scan(s)"
            if not labeled_df.empty
            else "0 scans triggered unsafe labels"
        )
        store_foot = "Queried via Athena"
        exec_foot = "AWS Lambda + Rekognition"
    else:
        conf_kpi_label = "Avg Softmax Confidence"
        conf_kpi_val = f"{summary['avg_confidence'] * 100:.1f}%"
        conf_kpi_foot = "Falconsai 2-class Softmax"
        store_foot = "Persisted in SQLite"
        exec_foot = "Local PyTorch inference"

    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi_card("Total Images Processed", str(summary["total"]), store_foot, PALETTE["cyan"])
    with c2:
        render_kpi_card(conf_kpi_label, conf_kpi_val, conf_kpi_foot, PALETTE["teal"])
    with c3:
        render_kpi_card(
            "Avg Processing Time",
            f"{summary['avg_processing_time_ms']:.1f} ms",
            exec_foot,
            PALETTE["electric_blue"],
        )

    row1_c1, row1_c2 = st.columns(2, gap="medium")
    with row1_c1:
        st.plotly_chart(build_decision_breakdown_chart(df), theme=None, width="stretch")
    with row1_c2:
        st.plotly_chart(build_category_distribution_chart(df, mode=backend_mode), theme=None, width="stretch")

    row2_c1, row2_c2 = st.columns(2, gap="medium")
    with row2_c1:
        st.plotly_chart(build_confidence_histogram(df, mode=backend_mode), theme=None, width="stretch")
    with row2_c2:
        st.plotly_chart(build_activity_timeline_chart(df), theme=None, width="stretch")


def render_settings(
    thresholds: ModerationThresholds,
    store: Optional[HistoryStoreProtocol],
    device_label: str = "CPU",
    backend_mode: str = "local",
    aws_config: Optional[AWSConfig] = None,
    aws_error: Optional[str] = None,
) -> None:
    """Render configurable moderation threshold controls and active environment status."""
    render_page_header(
        "Settings",
        "Tune policy confidence thresholds for SAFE, FLAGGED, and REVIEW classification.",
        kicker="POLICY // THRESHOLD MATRIX",
    )

    col_cfg, col_status = st.columns([1.3, 1], gap="large")

    with col_cfg:
        st.markdown('<div class="mod-card">', unsafe_allow_html=True)
        st.subheader("Moderation Decision Thresholds")

        if backend_mode == "aws":
            safe_thresh = st.slider(
                "SAFE Sensitivity Threshold (controls Rekognition MinConfidence floor)",
                min_value=0.50,
                max_value=0.99,
                value=float(thresholds.safe_threshold),
                step=0.01,
                help="Aligns Rekognition's MinConfidence sensitivity floor when no labels are returned.",
            )
            flag_thresh = st.slider(
                "FLAGGED Threshold (minimum Rekognition label confidence)",
                min_value=0.30,
                max_value=0.99,
                value=float(thresholds.flag_threshold),
                step=0.01,
                help="If a detected Rekognition label meets or exceeds this confidence, verdict is FLAGGED.",
            )
            margin_thresh = float(thresholds.review_margin_threshold)
            unsafe_floor = st.slider(
                "REVIEW Floor (minimum Rekognition label confidence for manual review)",
                min_value=0.05,
                max_value=0.50,
                value=float(thresholds.unsafe_review_floor),
                step=0.01,
                help="Labels between this floor and FLAGGED threshold route to REVIEW.",
            )
        else:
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
        st.markdown('<div class="mod-card">', unsafe_allow_html=True)
        if backend_mode == "aws":
            st.subheader("AWS Cloud Environment Status")
            st.write("**Active Backend:** `AWS Cloud Mode`")
            if aws_config is not None:
                st.write(f"**AWS Region:** `{aws_config.region}`")
                st.write(f"**S3 Bucket:** `{aws_config.s3_bucket}`")
                st.write(
                    f"**S3 Prefixes:** `{aws_config.s3_uploads_prefix}` → `{aws_config.s3_results_prefix}`"
                )
                st.write(f"**Athena Target:** `{aws_config.athena_database}.{aws_config.athena_table}`")
                st.write(f"**Athena Output:** `{aws_config.resolved_athena_output_location}`")
            else:
                st.warning("AWS settings are incomplete. Configure `AWS_S3_BUCKET` and `AWS_REGION` in `.env` or environment variables.")

            if aws_error:
                st.error(f"Connection / Query Status: {aws_error}")
            elif store is not None:
                try:
                    summary = store.get_summary_metrics()
                    st.write(f"**Athena Records:** {summary['total']} record(s)")
                except Exception as exc:
                    st.warning(f"Athena query status: {exc}")
            st.write("**Authentication:** Standard AWS CLI profile / IAM Role (no hardcoded credentials)")
        else:
            summary = store.get_summary_metrics() if store is not None else {"total": 0}
            model_ready = is_model_downloaded(LOCAL_MODEL_DIR)
            free_ram = get_available_ram_mb()
            ram_text = f"{free_ram:.0f} MB free" if free_ram is not None else "Unavailable"
            db_name = getattr(getattr(store, "db_path", None), "name", "moderation_history.db")

            st.subheader("Local Environment Status")
            st.write("**Active Backend:** `Local AI Mode (100% Offline)`")
            st.write(f"**Model ID:** `{MODEL_ID}`")
            st.write(
                f"**Local Cache Ready:** {'Yes (offline ready)' if model_ready else 'Downloads automatically on first run'}"
            )
            st.write(f"**Inference Device:** `{device_label.lower()}` (CPU supported; GPU optional)")
            st.write(f"**Available Physical RAM:** {ram_text}")
            st.write(f"**Local SQLite DB:** `{db_name}` ({summary['total']} record(s))")
            st.write("**AWS Calls in Local Mode:** None (completely independent)")
        st.markdown("</div>", unsafe_allow_html=True)


def render_about(backend_mode: str = "local") -> None:
    """Render the About page explaining dual-mode architecture, score differences, and privacy."""
    render_page_header(
        "About This Application",
        "Unified Local AI & AWS Cloud Image Moderation Platform.",
        kicker="SYSTEM // DUAL-MODE ARCHITECTURE",
    )

    col1, col2 = st.columns([1.15, 1], gap="large")
    with col1:
        st.markdown('<div class="mod-card">', unsafe_allow_html=True)
        if backend_mode == "aws":
            st.subheader("AWS Cloud Architecture Pipeline")
            steps = [
                "1. Image Upload (JPG, JPEG, PNG, WEBP)",
                "2. Streamlit Validation & Rekognition Compatibility Prep",
                "3. Amazon S3 Upload (uploads/ prefix with threshold metadata)",
                "4. AWS Lambda Trigger (S3 ObjectCreated on uploads/)",
                "5. Amazon Rekognition (DetectModerationLabels)",
                "6. Policy Decision Engine (SAFE / FLAGGED / REVIEW)",
                "7. Amazon S3 JSON Storage (results/ prefix)",
                "8. Amazon Athena SQL & Cyber-SOC Analytics",
            ]
        else:
            st.subheader("Local AI Architecture Pipeline")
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
        st.subheader("Confidence Score Semantics")
        st.write(
            "- **Local AI Mode (`Falconsai/nsfw_image_detection`):** Outputs mutually exclusive "
            "**Softmax probabilities** (`normal` + `nsfw` = `100%`)."
        )
        st.write(
            "- **AWS Cloud Mode (`Amazon Rekognition`):** Outputs **independent `0–100%` confidence scores** "
            "only for detected moderation labels (e.g., Explicit Nudity, Violence, Drugs, Hate Symbols). "
            "When no labels are detected, there is no fabricated safety percentage."
        )
        st.subheader("Model Scope & Limitations")
        if backend_mode == "aws":
            st.write("**Engine:** `Amazon Rekognition (DetectModerationLabels)`")
            st.warning(REKOGNITION_LIMITATIONS_NOTE, icon="⚠️")
        else:
            st.write(f"**Model:** `{MODEL_ID}` (`ViTForImageClassification`)")
            for key, desc in MODEL_LABELS.items():
                st.write(f"- `{key}`: {desc}")
            st.warning(MODEL_LIMITATIONS_NOTE, icon="⚠️")
        st.markdown("</div>", unsafe_allow_html=True)

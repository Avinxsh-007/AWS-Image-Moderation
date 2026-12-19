"""Main Streamlit entry point for the Unified Local AI & AWS Cloud Moderation Dashboard."""

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from frontend.pages import (
    render_about,
    render_analytics,
    render_dashboard_overview,
    render_image_upload,
    render_moderation_history,
    render_moderation_results,
    render_settings,
)
from frontend.styles import inject_custom_css, render_soc_banner
from models.classifier import LocalImageModeratorModel
from services.backend_factory import BackendBundle, build_backend
from services.decision_engine import ModerationThresholds
from services.interfaces import RemotePreviewProtocol
from utils.aws_config import get_moderation_backend, load_aws_config, with_backend_mode
from utils.config import MODEL_ID

st.set_page_config(
    page_title="AI Image Moderator | Cyber SOC",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

NAV_ICONS = {
    "Dashboard Overview": "📡",
    "Image Upload": "⬆️",
    "Moderation Results": "🔍",
    "Moderation History": "🗂️",
    "Analytics": "📊",
    "Settings": "⚙️",
    "About": "ℹ️",
}

MODE_OPTIONS = {
    "local": "🖥️ Local AI Mode",
    "aws": "☁️ AWS Cloud Mode",
}


@st.cache_resource(show_spinner="Loading Falconsai/nsfw_image_detection model into memory...")
def get_cached_moderator_model() -> LocalImageModeratorModel:
    """Load Falconsai/nsfw_image_detection once (downloading automatically on first use)."""
    model = LocalImageModeratorModel(allow_download=True)
    model.load()
    return model


def _init_session_state() -> None:
    """Initialize UI state for mode switching, active page, thresholds, and preview."""
    if "processing_mode" not in st.session_state:
        try:
            st.session_state["processing_mode"] = get_moderation_backend()
        except ValueError:
            st.session_state["processing_mode"] = "local"
    if "active_page" not in st.session_state or st.session_state["active_page"] not in NAV_ICONS:
        st.session_state["active_page"] = "Dashboard Overview"
    if "latest_record" not in st.session_state:
        st.session_state["latest_record"] = None
    if "thresholds" not in st.session_state:
        st.session_state["thresholds"] = ModerationThresholds()


def _select_page(page_name: str) -> None:
    """Switch the active dashboard page when a top-navbar link is clicked."""
    st.session_state["active_page"] = page_name


def _select_mode(mode_name: str) -> None:
    """Switch between Local AI Mode and AWS Cloud Mode without restarting Streamlit."""
    if st.session_state.get("processing_mode") != mode_name:
        st.session_state["processing_mode"] = mode_name
        st.session_state["latest_record"] = None


def _render_mode_switcher(active_mode: str) -> str:
    """Render live Local AI Mode vs AWS Cloud Mode toggle pills."""
    with st.container(horizontal=True, wrap=True, key="mode_switcher"):
        for mode_key, label in MODE_OPTIONS.items():
            btn_key = f"mode_active_{mode_key}" if mode_key == active_mode else f"mode_{mode_key}"
            st.button(
                label,
                key=btn_key,
                type="secondary",
                on_click=_select_mode,
                args=(mode_key,),
            )
    return str(st.session_state["processing_mode"])


def _render_top_navbar(active_page: str) -> str:
    """Render a clean text-based horizontal website navigation bar."""
    with st.container(horizontal=True, wrap=True, key="top_navbar"):
        for name, icon in NAV_ICONS.items():
            slug = name.lower().replace(" ", "_")
            btn_key = f"nav_active_{slug}" if name == active_page else f"nav_{slug}"
            st.button(
                f"{icon} {name}",
                key=btn_key,
                type="tertiary",
                on_click=_select_page,
                args=(name,),
            )
    return str(st.session_state["active_page"])


def _resolve_backend(active_mode: str) -> tuple[BackendBundle | None, str | None]:
    """Resolve active Local or AWS backend cleanly without crashing the UI."""
    if active_mode == "aws":
        try:
            cfg = with_backend_mode(load_aws_config(), "aws")
            cached: BackendBundle | None = st.session_state.get("aws_backend_bundle")
            if cached is not None and cached.aws_config == cfg:
                return cached, None
            bundle = build_backend(local_model_loader=get_cached_moderator_model, mode="aws")
            st.session_state["aws_backend_bundle"] = bundle
            return bundle, None
        except (ValueError, RuntimeError) as exc:
            st.session_state.pop("aws_backend_bundle", None)
            return None, str(exc)

    st.session_state.pop("aws_backend_bundle", None)
    return build_backend(local_model_loader=get_cached_moderator_model, mode="local"), None


def main() -> None:
    """Render SOC banner, mode switcher, top navigation bar, and active page."""
    inject_custom_css()
    _init_session_state()

    active_mode = str(st.session_state["processing_mode"])
    backend, backend_error = _resolve_backend(active_mode)

    total_records = 0
    store_error = backend_error
    if backend is not None:
        try:
            summary = backend.store.get_summary_metrics()
            total_records = int(summary["total"])
        except Exception as exc:
            store_error = str(exc)

    render_soc_banner(
        total_records=total_records,
        model_id=(
            backend.model_label
            if backend is not None
            else ("Amazon Rekognition (Setup Required)" if active_mode == "aws" else MODEL_ID)
        ),
        backend_mode=active_mode,
        storage_label=(
            backend.storage_label
            if backend is not None
            else ("S3 + Athena (Not Connected)" if active_mode == "aws" else "SQLite + Local Vault")
        ),
        device_label=backend.device_label if backend is not None else ("AWS CLOUD" if active_mode == "aws" else "CPU"),
    )

    active_mode = _render_mode_switcher(active_mode)
    page = _render_top_navbar(str(st.session_state["active_page"]))

    thresholds: ModerationThresholds = st.session_state["thresholds"]

    if backend is None:
        if page == "Settings":
            render_settings(
                thresholds,
                None,
                device_label="AWS CLOUD",
                backend_mode="aws",
                aws_error=store_error,
            )
        elif page == "About":
            render_about(backend_mode="aws")
        else:
            st.error(f"AWS Cloud Mode configuration error: {store_error}")
            st.info(
                "Click **🖥️ Local AI Mode** above to continue using the local `Falconsai/nsfw_image_detection` "
                "pipeline offline, or set `AWS_S3_BUCKET`, `AWS_REGION`, `AWS_ATHENA_DATABASE`, and "
                "`AWS_ATHENA_TABLE` in your environment."
            )
        return

    image_fetcher = None
    if backend.mode == "aws":
        def _fetch_remote_image(s3_key: str) -> bytes:
            svc = backend.get_service(thresholds)
            if isinstance(svc, RemotePreviewProtocol):
                return svc.fetch_image_bytes(s3_key)
            raise RuntimeError("Active service does not support remote S3 previews.")

        image_fetcher = _fetch_remote_image

    if page == "Dashboard Overview":
        render_dashboard_overview(backend.store, backend_mode=backend.mode, aws_error=store_error)
    elif page == "Image Upload":
        render_image_upload(
            backend.get_service,
            thresholds,
            backend.store,
            backend_mode=backend.mode,
            aws_config=backend.aws_config,
            aws_error=store_error,
        )
    elif page == "Moderation Results":
        render_moderation_results(
            backend.store,
            image_fetcher=image_fetcher,
            backend_mode=backend.mode,
            aws_error=store_error,
        )
    elif page == "Moderation History":
        render_moderation_history(backend.store, backend_mode=backend.mode, aws_error=store_error)
    elif page == "Analytics":
        render_analytics(backend.store, backend_mode=backend.mode, aws_error=store_error)
    elif page == "Settings":
        render_settings(
            thresholds,
            backend.store,
            device_label=backend.device_label,
            backend_mode=backend.mode,
            aws_config=backend.aws_config,
            aws_error=store_error,
        )
    elif page == "About":
        render_about(backend_mode=backend.mode)


if __name__ == "__main__":
    main()

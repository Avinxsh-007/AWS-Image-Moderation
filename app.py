"""Main Streamlit entry point for the Local AI Image Moderation Application."""

import streamlit as st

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
from services.backend_factory import build_backend
from services.decision_engine import ModerationThresholds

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


@st.cache_resource(show_spinner="Loading Falconsai/nsfw_image_detection model into memory...")
def get_cached_moderator_model() -> LocalImageModeratorModel:
    """Load Falconsai/nsfw_image_detection once (downloading automatically on first use)."""
    model = LocalImageModeratorModel(allow_download=True)
    model.load()
    return model


def _init_session_state() -> None:
    """Initialize UI state for active page, thresholds, and latest preview."""
    if "active_page" not in st.session_state or st.session_state["active_page"] not in NAV_ICONS:
        st.session_state["active_page"] = "Dashboard Overview"
    if "latest_record" not in st.session_state:
        st.session_state["latest_record"] = None
    if "thresholds" not in st.session_state:
        st.session_state["thresholds"] = ModerationThresholds()


def _select_page(page_name: str) -> None:
    """Switch the active dashboard page when a top-navbar link is clicked."""
    st.session_state["active_page"] = page_name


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


def main() -> None:
    """Render SOC telemetry strip, horizontal top navigation bar, and active page."""
    inject_custom_css()
    _init_session_state()

    try:
        backend = build_backend(local_model_loader=get_cached_moderator_model)
        summary = backend.store.get_summary_metrics()
    except ValueError as exc:
        st.error(f"Backend configuration error: {exc}")
        st.info(
            "This local version runs strictly offline with `Falconsai/nsfw_image_detection` "
            "and SQLite (`MODERATION_BACKEND=local`)."
        )
        return

    render_soc_banner(
        total_records=summary["total"],
        model_id=backend.model_label,
        storage_label=backend.storage_label,
        device_label=backend.device_label,
    )

    page = _render_top_navbar(str(st.session_state["active_page"]))

    thresholds: ModerationThresholds = st.session_state["thresholds"]

    if page == "Dashboard Overview":
        render_dashboard_overview(backend.store)
    elif page == "Image Upload":
        render_image_upload(backend.get_service, thresholds, backend.store)
    elif page == "Moderation Results":
        render_moderation_results(backend.store)
    elif page == "Moderation History":
        render_moderation_history(backend.store)
    elif page == "Analytics":
        render_analytics(backend.store)
    elif page == "Settings":
        render_settings(thresholds, backend.store, device_label=backend.device_label)
    elif page == "About":
        render_about()


if __name__ == "__main__":
    main()

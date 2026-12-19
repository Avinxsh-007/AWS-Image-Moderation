"""Cyber-security operations center (SOC) styling and UI components."""

import html
import streamlit as st

PALETTE = {
    "background": "#0B111E",
    "sidebar": "#0F172A",
    "cards": "#111C2D",
    "card_elevated": "#162338",
    "cyan": "#22D3EE",
    "teal": "#14B8A6",
    "electric_blue": "#3B82F6",
    "accent": "#22D3EE",
    "text_main": "#E2E8F0",
    "text_secondary": "#94A3B8",
    "border": "rgba(56, 189, 248, 0.18)",
    "border_strong": "rgba(34, 211, 238, 0.38)",
    "safe_bg": "rgba(16, 185, 129, 0.14)",
    "safe_fg": "#34D399",
    "safe_border": "rgba(20, 184, 166, 0.45)",
    "flagged_bg": "rgba(244, 63, 94, 0.14)",
    "flagged_fg": "#FB7185",
    "flagged_border": "rgba(244, 63, 94, 0.45)",
    "review_bg": "rgba(245, 158, 11, 0.14)",
    "review_fg": "#FBBF24",
    "review_border": "rgba(245, 158, 11, 0.45)",
}


def inject_custom_css() -> None:
    """Apply restrained cyber-SOC dark styling, glowing borders, and modern typography."""
    st.markdown(
        f"""
        <style>
            /* Global canvas with subtle cyber atmospheric top radial glow */
            .stApp {{
                background:
                    radial-gradient(circle at 18% 0%, rgba(34, 211, 238, 0.08), transparent 38%),
                    radial-gradient(circle at 85% 5%, rgba(59, 130, 246, 0.08), transparent 36%),
                    {PALETTE['background']};
                color: {PALETTE['text_main']};
            }}

            /* Compact Streamlit chrome so header never wastes vertical space */
            header[data-testid="stHeader"] {{
                background: transparent !important;
                height: 2.1rem !important;
            }}

            .block-container {{
                padding-top: 1.85rem;
                padding-bottom: 2.25rem;
                max-width: 1240px;
            }}

            /* Hide left sidebar navigation completely */
            section[data-testid="stSidebar"],
            [data-testid="stSidebarCollapsedControl"] {{
                display: none !important;
            }}

            /* Traditional Horizontal Website Navigation Bar (no boxes, pills, or radio circles) */
            .st-key-top_navbar {{
                display: flex !important;
                flex-direction: row !important;
                flex-wrap: wrap !important;
                align-items: center !important;
                gap: 0.25rem 1.35rem !important;
                padding: 0.15rem 0.15rem 0 0.15rem !important;
                margin-bottom: 1.05rem !important;
                border-bottom: 1px solid rgba(56, 189, 248, 0.20) !important;
            }}
            .st-key-top_navbar > div {{
                width: auto !important;
                flex: 0 0 auto !important;
            }}
            .st-key-top_navbar button {{
                background: transparent !important;
                border: none !important;
                border-bottom: 2px solid transparent !important;
                border-radius: 0 !important;
                box-shadow: none !important;
                padding: 0.42rem 0.15rem 0.5rem 0.15rem !important;
                min-height: 0 !important;
                height: auto !important;
                line-height: 1.25 !important;
                white-space: nowrap !important;
                color: {PALETTE['text_secondary']} !important;
                transition: color 0.16s ease, border-color 0.16s ease !important;
            }}
            .st-key-top_navbar button p {{
                color: {PALETTE['text_secondary']} !important;
                font-size: 0.9rem !important;
                font-weight: 500 !important;
                margin: 0 !important;
                white-space: nowrap !important;
            }}
            .st-key-top_navbar button:hover {{
                background: transparent !important;
                border-bottom: 2px solid rgba(34, 211, 238, 0.45) !important;
                box-shadow: none !important;
            }}
            .st-key-top_navbar button:hover p {{
                color: {PALETTE['text_main']} !important;
            }}
            .st-key-top_navbar button:focus,
            .st-key-top_navbar button:focus-visible {{
                outline: none !important;
                box-shadow: none !important;
            }}

            /* Active navigation item underline + cyan text accent */
            .st-key-top_navbar div[class*="st-key-nav_active_"] button {{
                border-bottom: 2px solid {PALETTE['cyan']} !important;
            }}
            .st-key-top_navbar div[class*="st-key-nav_active_"] button p {{
                color: {PALETTE['cyan']} !important;
                font-weight: 600 !important;
            }}

            /* Processing Mode Switcher Bar (Local AI vs AWS Cloud) */
            .st-key-mode_switcher {{
                display: flex !important;
                flex-direction: row !important;
                flex-wrap: wrap !important;
                align-items: center !important;
                gap: 0.45rem !important;
                margin-bottom: 0.45rem !important;
            }}
            .st-key-mode_switcher > div {{
                width: auto !important;
                flex: 0 0 auto !important;
            }}
            .st-key-mode_switcher button {{
                background-color: rgba(17, 28, 45, 0.78) !important;
                border: 1px solid rgba(148, 163, 184, 0.24) !important;
                border-radius: 999px !important;
                padding: 0.28rem 0.85rem !important;
                min-height: 0 !important;
                height: auto !important;
                line-height: 1.25 !important;
                box-shadow: none !important;
            }}
            .st-key-mode_switcher button p {{
                color: {PALETTE['text_secondary']} !important;
                font-size: 0.8rem !important;
                font-weight: 500 !important;
                margin: 0 !important;
                white-space: nowrap !important;
            }}
            .st-key-mode_switcher button:hover {{
                border-color: {PALETTE['border_strong']} !important;
            }}
            .st-key-mode_switcher div[class*="st-key-mode_active_"] button {{
                background: linear-gradient(135deg, rgba(34, 211, 238, 0.18) 0%, rgba(59, 130, 246, 0.18) 100%) !important;
                border: 1px solid rgba(34, 211, 238, 0.6) !important;
                box-shadow: 0 0 12px rgba(34, 211, 238, 0.15) !important;
            }}
            .st-key-mode_switcher div[class*="st-key-mode_active_"] button p {{
                color: #F8FAFC !important;
                font-weight: 600 !important;
            }}

            @media (max-width: 768px) {{
                .block-container {{
                    padding-top: 1.65rem;
                    padding-left: 1rem;
                    padding-right: 1rem;
                }}
                .st-key-top_navbar {{
                    gap: 0.15rem 0.9rem !important;
                    padding-bottom: 0.2rem !important;
                }}
                .st-key-top_navbar button {{
                    padding: 0.35rem 0.1rem 0.4rem 0.1rem !important;
                }}
                .st-key-top_navbar button p {{
                    font-size: 0.83rem !important;
                }}
            }}

            /* Compact single-row SOC Header Bar */
            .soc-banner {{
                display: flex;
                flex-wrap: wrap;
                justify-content: space-between;
                align-items: center;
                gap: 0.4rem 1rem;
                background: linear-gradient(90deg, rgba(17, 28, 45, 0.94) 0%, rgba(20, 32, 52, 0.92) 100%);
                border: 1px solid {PALETTE['border']};
                border-left: 3px solid {PALETTE['cyan']};
                border-radius: 8px;
                padding: 0.45rem 0.9rem;
                margin-bottom: 0.35rem;
                box-shadow: 0 3px 12px rgba(0, 0, 0, 0.22);
            }}
            .soc-brand-row {{
                display: flex;
                flex-wrap: wrap;
                align-items: baseline;
                gap: 0.35rem 0.7rem;
            }}
            .soc-banner-title {{
                font-size: 0.9rem;
                font-weight: 700;
                letter-spacing: 0.04em;
                text-transform: uppercase;
                color: {PALETTE['text_main']};
                white-space: nowrap;
            }}
            .soc-banner-sub {{
                font-size: 0.78rem;
                color: {PALETTE['text_secondary']};
            }}
            .soc-status-group {{
                display: flex;
                flex-wrap: wrap;
                align-items: center;
                gap: 0.4rem 0.85rem;
                font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
                font-size: 0.74rem;
                color: {PALETTE['text_secondary']};
            }}
            .soc-status-online {{
                display: inline-flex;
                align-items: center;
                gap: 0.35rem;
                color: {PALETTE['cyan']};
                font-weight: 600;
            }}
            .soc-dot {{
                width: 7px;
                height: 7px;
                border-radius: 50%;
                background-color: {PALETTE['teal']};
                box-shadow: 0 0 8px {PALETTE['teal']};
                display: inline-block;
            }}

            /* Headings & typography */
            h1, h2, h3, h4 {{
                color: {PALETTE['text_main']};
                letter-spacing: -0.015em;
            }}
            .page-header-wrap {{
                margin-bottom: 1.1rem;
            }}
            .page-kicker {{
                font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
                font-size: 0.72rem;
                font-weight: 600;
                letter-spacing: 0.12em;
                text-transform: uppercase;
                color: {PALETTE['cyan']};
                margin-bottom: 0.2rem;
            }}
            .page-subtitle {{
                color: {PALETTE['text_secondary']};
                font-size: 0.96rem;
                margin-top: -0.25rem;
                margin-bottom: 0.5rem;
            }}

            /* Cyber cards with subtle glowing border */
            .mod-card {{
                background: linear-gradient(180deg, {PALETTE['cards']} 0%, rgba(13, 22, 38, 0.96) 100%);
                border: 1px solid {PALETTE['border']};
                border-radius: 12px;
                padding: 1.15rem 1.3rem;
                box-shadow: 0 8px 24px rgba(0, 0, 0, 0.28), inset 0 1px 0 rgba(255, 255, 255, 0.03);
                margin-bottom: 1rem;
            }}

            /* Telemetry KPI cards */
            .kpi-card {{
                background: linear-gradient(180deg, {PALETTE['card_elevated']} 0%, {PALETTE['cards']} 100%);
                border: 1px solid {PALETTE['border']};
                border-top: 3px solid {PALETTE['cyan']};
                border-radius: 12px;
                padding: 1rem 1.15rem;
                box-shadow: 0 6px 20px rgba(0, 0, 0, 0.26), 0 0 16px rgba(34, 211, 238, 0.04);
                margin-bottom: 0.75rem;
            }}
            .kpi-label {{
                color: {PALETTE['text_secondary']};
                font-size: 0.76rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.08em;
                margin-bottom: 0.35rem;
            }}
            .kpi-value {{
                color: {PALETTE['text_main']};
                font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
                font-size: 1.9rem;
                font-weight: 700;
                line-height: 1.15;
            }}
            .kpi-foot {{
                color: {PALETTE['text_secondary']};
                font-size: 0.78rem;
                margin-top: 0.3rem;
            }}

            /* Status badges */
            .decision-badge {{
                display: inline-block;
                padding: 0.28rem 0.85rem;
                border-radius: 999px;
                font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
                font-size: 0.82rem;
                font-weight: 700;
                letter-spacing: 0.06em;
            }}
            .badge-SAFE {{
                background-color: {PALETTE['safe_bg']};
                color: {PALETTE['safe_fg']};
                border: 1px solid {PALETTE['safe_border']};
                box-shadow: 0 0 12px rgba(20, 184, 166, 0.16);
            }}
            .badge-FLAGGED {{
                background-color: {PALETTE['flagged_bg']};
                color: {PALETTE['flagged_fg']};
                border: 1px solid {PALETTE['flagged_border']};
                box-shadow: 0 0 12px rgba(244, 63, 94, 0.18);
            }}
            .badge-REVIEW {{
                background-color: {PALETTE['review_bg']};
                color: {PALETTE['review_fg']};
                border: 1px solid {PALETTE['review_border']};
                box-shadow: 0 0 12px rgba(245, 158, 11, 0.16);
            }}
            .mode-pill {{
                display: inline-block;
                padding: 0.22rem 0.65rem;
                border-radius: 999px;
                font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
                font-size: 0.72rem;
                font-weight: 600;
                letter-spacing: 0.05em;
            }}
            .mode-pill-local {{
                background-color: rgba(20, 184, 166, 0.14);
                color: #5EEAD4;
                border: 1px solid rgba(20, 184, 166, 0.4);
            }}
            .mode-pill-aws {{
                background-color: rgba(59, 130, 246, 0.16);
                color: #60A5FA;
                border: 1px solid rgba(59, 130, 246, 0.45);
            }}

            /* Buttons */
            .stButton > button[kind="primary"] {{
                background: linear-gradient(90deg, #0EA5E9 0%, #14B8A6 100%);
                border: 1px solid rgba(34, 211, 238, 0.55);
                color: #06101B;
                font-weight: 700;
                border-radius: 8px;
                box-shadow: 0 0 16px rgba(34, 211, 238, 0.22);
            }}
            .stButton > button[kind="primary"]:hover {{
                filter: brightness(1.08);
                box-shadow: 0 0 22px rgba(34, 211, 238, 0.36);
            }}

            /* File uploader & dataframe polish */
            section[data-testid="stFileUploaderDropzone"] {{
                background-color: rgba(17, 28, 45, 0.85);
                border: 1px dashed rgba(34, 211, 238, 0.35);
                border-radius: 12px;
            }}
            div[data-testid="stDataFrame"] {{
                border: 1px solid {PALETTE['border']};
                border-radius: 10px;
                overflow: hidden;
            }}

            /* Architecture pipeline steps */
            .arch-step {{
                background-color: rgba(15, 23, 42, 0.85);
                border: 1px solid {PALETTE['border']};
                border-left: 3px solid {PALETTE['cyan']};
                border-radius: 8px;
                padding: 0.62rem 0.95rem;
                margin-bottom: 0.42rem;
                color: {PALETTE['text_main']};
                font-size: 0.9rem;
                font-weight: 500;
            }}

            /* Inline code styling */
            code {{
                color: {PALETTE['cyan']};
                background-color: rgba(34, 211, 238, 0.08);
                padding: 0.12rem 0.38rem;
                border-radius: 5px;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_soc_banner(
    total_records: int,
    model_id: str,
    backend_mode: str = "local",
    storage_label: str = "SQLite + Local Vault",
    device_label: str = "CPU",
) -> None:
    """Render a compact single-row cyber-security operations header for Local or AWS mode."""
    safe_model = html.escape(model_id)
    safe_storage = html.escape(storage_label)
    safe_device = html.escape(device_label.upper())

    if backend_mode == "aws":
        status_text = "AWS CLOUD MODE"
        dot_style = "background-color:#3B82F6; box-shadow:0 0 8px #3B82F6;"
    else:
        status_text = f"LOCAL {safe_device} ONLINE"
        dot_style = ""

    st.markdown(
        f"""
        <div class="soc-banner">
            <div class="soc-brand-row">
                <span class="soc-banner-title">🛡️ AI Image Moderator — Cyber SOC</span>
                <span class="soc-banner-sub">Engine: <code>{safe_model}</code></span>
            </div>
            <div class="soc-status-group">
                <span class="soc-status-online"><span class="soc-dot" style="{dot_style}"></span> {status_text}</span>
                <span>{safe_storage} • {total_records} record(s)</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str, kicker: str = "MODULE // LOCAL SOC") -> None:
    """Render a consistent cyber-styled page title, kicker label, and muted subtitle."""
    st.markdown(
        f"""
        <div class="page-header-wrap">
            <div class="page-kicker">{html.escape(kicker)}</div>
            <h2 style="margin-top:0; margin-bottom:0.35rem;">{html.escape(title)}</h2>
            <p class="page-subtitle">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    footnote: str = "",
    accent_color: str = PALETTE["cyan"],
) -> None:
    """Render a dark cyber KPI metric card with monospace telemetry value."""
    safe_label = html.escape(str(label))
    safe_value = html.escape(str(value))
    safe_foot = html.escape(str(footnote))
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top-color: {accent_color};">
            <div class="kpi-label">{safe_label}</div>
            <div class="kpi-value">{safe_value}</div>
            <div class="kpi-foot">{safe_foot}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_decision_badge(decision: str) -> str:
    """Return HTML markup for glowing SAFE / FLAGGED / REVIEW pill badge."""
    clean = html.escape(decision.upper())
    css_class = f"badge-{clean}" if clean in {"SAFE", "FLAGGED", "REVIEW"} else "badge-REVIEW"
    return f'<span class="decision-badge {css_class}">{clean}</span>'


def render_mode_badge(mode: str) -> str:
    """Return HTML markup distinguishing Local AI Mode vs AWS Cloud Mode."""
    if str(mode).lower() == "aws":
        return '<span class="mode-pill mode-pill-aws">AWS CLOUD • REKOGNITION</span>'
    return '<span class="mode-pill mode-pill-local">LOCAL AI • FALCONSAI</span>'

"""Streamlit app to view LLM traces from traces.jsonl files."""

import json
from pathlib import Path

import streamlit as st

# Page config
st.set_page_config(
    page_title="LLM Traces",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for dark, slick UI
st.markdown(
    """
<style>
    /* Main container */
    .stApp {
        background-color: #0e1117;
    }
    
    /* Metric cards */
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #1a1f2e 0%, #252b3b 100%);
        border: 1px solid #2d3748;
        border-radius: 12px;
        padding: 16px;
    }
    
    div[data-testid="stMetric"] label {
        color: #8b95a5 !important;
        font-size: 0.85rem !important;
    }
    
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #e2e8f0 !important;
        font-weight: 600 !important;
    }
    
    /* Text areas */
    .stTextArea textarea {
        background-color: #1a1f2e !important;
        border: 1px solid #2d3748 !important;
        border-radius: 8px !important;
        color: #e2e8f0 !important;
        font-family: 'JetBrains Mono', 'Fira Code', monospace !important;
        font-size: 13px !important;
    }
    
    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f1218 0%, #141820 100%);
        border-right: 1px solid #2d3748;
    }
    
    section[data-testid="stSidebar"] .stSelectbox label {
        color: #8b95a5 !important;
    }
    
    /* Headers */
    h1, h2, h3 {
        color: #f1f5f9 !important;
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        background-color: #1a1f2e !important;
        border-radius: 8px !important;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: transparent;
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: #1a1f2e;
        border-radius: 8px 8px 0 0;
        border: 1px solid #2d3748;
        border-bottom: none;
        color: #8b95a5;
        padding: 10px 20px;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: #252b3b !important;
        color: #60a5fa !important;
        border-color: #3b82f6 !important;
    }
    
    /* Info/success/warning boxes */
    .stAlert {
        border-radius: 8px !important;
    }
    
    /* Code blocks */
    code {
        background-color: #1e2530 !important;
        color: #60a5fa !important;
        padding: 2px 6px !important;
        border-radius: 4px !important;
    }
    
    /* Divider */
    hr {
        border-color: #2d3748 !important;
    }
    
    /* Badge-like spans */
    .badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 500;
    }
    .badge-success { background: #065f46; color: #6ee7b7; }
    .badge-error { background: #7f1d1d; color: #fca5a5; }
    .badge-info { background: #1e3a5f; color: #7dd3fc; }
    
    /* Trace card */
    .trace-card {
        background: linear-gradient(135deg, #1a1f2e 0%, #1f2937 100%);
        border: 1px solid #2d3748;
        border-radius: 12px;
        padding: 20px;
        margin: 10px 0;
    }
    
    /* Markdown container styling */
    div[data-testid="stVerticalBlockBorderWrapper"] > div {
        background-color: #0d1117;
        border: 1px solid #21262d;
        border-radius: 8px;
        padding: 16px;
    }
    
    /* Better markdown rendering */
    .stMarkdown p {
        color: #c9d1d9;
        line-height: 1.7;
    }
    
    .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4 {
        color: #f0f6fc !important;
        border-bottom: 1px solid #21262d;
        padding-bottom: 8px;
        margin-top: 24px;
    }
    
    .stMarkdown ul, .stMarkdown ol {
        color: #c9d1d9;
    }
    
    .stMarkdown blockquote {
        border-left: 4px solid #3b82f6;
        padding-left: 16px;
        color: #8b949e;
        background-color: #161b22;
        margin: 16px 0;
        padding: 12px 16px;
        border-radius: 0 8px 8px 0;
    }
    
    .stMarkdown pre {
        background-color: #161b22 !important;
        border: 1px solid #21262d;
        border-radius: 8px;
        padding: 16px;
    }
    
    .stMarkdown strong {
        color: #f0f6fc;
    }
    
    .trace-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 12px;
    }
    
    .trace-meta {
        color: #8b95a5;
        font-size: 0.85rem;
    }
    
    /* Scrollable content */
    .content-box {
        background-color: #0d1117;
        border: 1px solid #21262d;
        border-radius: 8px;
        padding: 16px;
        max-height: 500px;
        overflow-y: auto;
        font-family: 'JetBrains Mono', monospace;
        font-size: 13px;
        line-height: 1.6;
        white-space: pre-wrap;
        color: #c9d1d9;
    }
</style>
""",
    unsafe_allow_html=True,
)


def load_traces(file_path: Path) -> list[dict]:
    """Load traces from JSONL file."""
    traces = []
    if file_path.exists():
        with open(file_path) as f:
            for line in f:
                if line.strip():
                    traces.append(json.loads(line))
    return traces


def load_traces_from_bytes(content: bytes) -> list[dict]:
    """Load traces from uploaded file bytes."""
    traces = []
    for line in content.decode("utf-8").splitlines():
        if line.strip():
            traces.append(json.loads(line))
    return traces


def format_tokens(tokens: dict) -> tuple[int, int, int]:
    """Extract token counts."""
    return (
        tokens.get("prompt", 0),
        tokens.get("completion", 0),
        tokens.get("total", 0),
    )


def format_latency(latency_ms: float) -> str:
    """Format latency."""
    if latency_ms < 1000:
        return f"{latency_ms:.0f}ms"
    return f"{latency_ms / 1000:.1f}s"


def render_trace_card(trace: dict, idx: int) -> bool:
    """Render a trace as a clickable card. Returns True if selected."""
    error = trace.get("error")
    status_class = "badge-error" if error else "badge-success"
    status_text = "Error" if error else "Success"

    col1, col2, col3 = st.columns([3, 2, 1])
    with col1:
        st.markdown(f"**Paper {trace.get('paper_id', '?')}** · `{trace.get('strategy', '?')}`")
    with col2:
        tokens = trace.get("tokens", {})
        st.caption(f"🎯 {tokens.get('total', 0):,} tokens · ⏱️ {format_latency(trace.get('latency_ms', 0))}")
    with col3:
        st.markdown(
            f'<span class="badge {status_class}">{status_text}</span>',
            unsafe_allow_html=True,
        )
    return True


def main():
    # Sidebar
    with st.sidebar:
        st.markdown("## 🔍 LLM Traces")
        st.markdown("---")

        # Source selection
        source = st.radio(
            "Source",
            ["📂 Browse outputs", "📤 Upload file"],
            horizontal=True,
            label_visibility="collapsed",
        )

        traces = []
        source_name = ""

        if source == "📤 Upload file":
            uploaded_file = st.file_uploader(
                "Upload traces.jsonl",
                type=["jsonl", "json"],
                help="Upload a JSONL file with LLM traces",
            )
            if uploaded_file:
                traces = load_traces_from_bytes(uploaded_file.getvalue())
                source_name = uploaded_file.name
            else:
                st.info("Upload a `.jsonl` file to view traces")

        else:
            # Find all traces.jsonl files
            base_dir = Path(__file__).parent.parent / "outputs"
            trace_files = sorted(base_dir.rglob("traces.jsonl"), reverse=True)

            if not trace_files:
                st.warning("No trace files in outputs/")
                st.info("Upload a file instead →")
            else:
                st.markdown("### 📁 Select Run")
                file_paths = [str(f.relative_to(base_dir)) for f in trace_files]
                selected_file = st.selectbox(
                    "Trace file",
                    options=file_paths,
                    format_func=lambda x: x.split("/")[0],
                    label_visibility="collapsed",
                )

                if selected_file:
                    full_path = base_dir / selected_file
                    traces = load_traces(full_path)
                    source_name = selected_file.split("/")[0]

        if not traces:
            return

        st.success(f"📄 **{source_name}** · {len(traces)} traces")
        st.markdown("---")
        st.markdown("### 🎛️ Filters")

        # Filters
        strategies = sorted(set(t.get("strategy", "?") for t in traces))
        selected_strategy = st.selectbox("Strategy", ["All"] + strategies)

        models = sorted(set(t.get("model", "?") for t in traces))
        selected_model = st.selectbox("Model", ["All"] + models)

        paper_ids = sorted(set(t.get("paper_id", "?") for t in traces))
        selected_paper = st.selectbox("Paper", ["All"] + paper_ids)

        show_errors_only = st.checkbox("Errors only", value=False)

        # Apply filters
        filtered = traces
        if selected_strategy != "All":
            filtered = [t for t in filtered if t.get("strategy") == selected_strategy]
        if selected_model != "All":
            filtered = [t for t in filtered if t.get("model") == selected_model]
        if selected_paper != "All":
            filtered = [t for t in filtered if t.get("paper_id") == selected_paper]
        if show_errors_only:
            filtered = [t for t in filtered if t.get("error")]

        st.markdown("---")
        st.caption(f"Showing **{len(filtered)}** of {len(traces)} traces")

    # Main content
    if not filtered:
        st.info("No traces match the selected filters.")
        return

    # Header stats
    st.markdown("# 📊 Run Overview")

    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Traces", len(filtered))
    with col2:
        total_tokens = sum(t.get("tokens", {}).get("total", 0) for t in filtered)
        st.metric("Total Tokens", f"{total_tokens:,}")
    with col3:
        prompt_tokens = sum(t.get("tokens", {}).get("prompt", 0) for t in filtered)
        st.metric("Prompt Tokens", f"{prompt_tokens:,}")
    with col4:
        avg_latency = sum(t.get("latency_ms", 0) for t in filtered) / len(filtered)
        st.metric("Avg Latency", format_latency(avg_latency))
    with col5:
        errors = sum(1 for t in filtered if t.get("error"))
        st.metric("Errors", errors, delta=None if errors == 0 else f"-{errors}", delta_color="inverse")

    st.markdown("---")

    # Trace list and detail view
    col_list, col_detail = st.columns([1, 2])

    with col_list:
        st.markdown("### 📋 Traces")
        trace_idx = st.radio(
            "Select trace",
            range(len(filtered)),
            format_func=lambda i: f"#{i+1} · Paper {filtered[i].get('paper_id', '?')} · {filtered[i].get('strategy', '?')}",
            label_visibility="collapsed",
        )

    with col_detail:
        trace = filtered[trace_idx]

        # Trace header
        error = trace.get("error")
        status_emoji = "❌" if error else "✅"
        st.markdown(f"### {status_emoji} Trace Details")

        # Metadata grid
        meta_col1, meta_col2, meta_col3 = st.columns(3)
        with meta_col1:
            st.markdown(f"**Call ID**  \n`{trace.get('call_id', 'N/A')}`")
            st.markdown(f"**Paper**  \n`{trace.get('paper_id', 'N/A')}`")
        with meta_col2:
            st.markdown(f"**Strategy**  \n`{trace.get('strategy', 'N/A')}`")
            st.markdown(f"**Model**  \n`{trace.get('model', 'N/A')}`")
        with meta_col3:
            tokens = trace.get("tokens", {})
            st.markdown(f"**Tokens**  \n`{tokens.get('prompt', 0):,}` → `{tokens.get('completion', 0):,}`")
            st.markdown(f"**Latency**  \n`{format_latency(trace.get('latency_ms', 0))}`")

        if error:
            st.error(f"**Error:** {error}")

        st.markdown("---")

        # Tabs for prompt/response
        tab_prompt, tab_response, tab_raw = st.tabs(["📝 Prompt", "💬 Response", "🔧 Raw JSON"])

        with tab_prompt:
            prompt = trace.get("prompt", "No prompt available")
            col_toggle, col_dl = st.columns([3, 1])
            with col_toggle:
                render_prompt = st.toggle("Render as Markdown", value=True, key=f"render_prompt_{trace_idx}")
            with col_dl:
                st.download_button(
                    "⬇️ Download",
                    prompt,
                    file_name=f"prompt_{trace.get('call_id', 'unknown')}.md",
                    mime="text/markdown",
                )

            if render_prompt:
                with st.container(height=500):
                    st.markdown(prompt)
            else:
                st.text_area(
                    "Prompt content",
                    prompt,
                    height=450,
                    label_visibility="collapsed",
                    key=f"prompt_raw_{trace_idx}",
                )

        with tab_response:
            response = trace.get("response")
            if response:
                col_toggle, col_dl = st.columns([3, 1])
                with col_toggle:
                    render_response = st.toggle("Render as Markdown", value=True, key=f"render_response_{trace_idx}")
                with col_dl:
                    st.download_button(
                        "⬇️ Download",
                        response,
                        file_name=f"response_{trace.get('call_id', 'unknown')}.md",
                        mime="text/markdown",
                    )

                if render_response:
                    with st.container(height=500):
                        st.markdown(response)
                else:
                    st.text_area(
                        "Response content",
                        response,
                        height=450,
                        label_visibility="collapsed",
                        key=f"response_raw_{trace_idx}",
                    )
            else:
                st.warning("No response available")

        with tab_raw:
            st.json(trace)
            st.download_button(
                "⬇️ Download JSON",
                json.dumps(trace, indent=2),
                file_name=f"trace_{trace.get('call_id', 'unknown')}.json",
                mime="application/json",
            )


if __name__ == "__main__":
    main()
